"""SSHExecutionBackend implementing SandboxBackendProtocol + InteractiveExecutionBackend."""

from __future__ import annotations

import asyncio
import base64
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass
import logging
from pathlib import Path
import posixpath
import threading
from typing import Any, cast

from deepagents.backends.protocol import (
    DeleteResult,
    EditResult,
    ExecuteResponse,
    FileData,
    FileDownloadResponse,
    FileInfo,
    FileUploadResponse,
    GlobResult,
    GrepMatch,
    GrepResult,
    LsResult,
    ReadResult,
    SandboxBackendProtocol,
    WriteResult,
)

from agent.core.proc_sampler import Service
from agent.core.repo_search import GitSummary, parse_git_status as parse_status
from agent.execution.environment import EnvironmentSnapshot
from agent.execution.filesystem import _ReadOnlyFilesystemBackend
from agent.execution.layout import _component_within
from agent.execution.mutations import BatchEditResult, EditOp, EditOpOutcome, record_edit_position
from agent.execution.pool import SandboxLostError, SandboxPool, SandboxStartError
from agent.execution.ports import PooledExecutionMixin
from agent.execution.process import LocalExecuteResponse, _effective_timeout, _run_in_sandbox
from agent.execution.service_observation import OWNER, OWNER_VARIABLE
from agent.execution.types import SKILLS_ROOT
from agent.redaction import SecretRef, redact_diagnostic_text
from agent.runtime.permissions import PermissionMode
from agent.ssh.config import SSHHostProfile, SSHScope, validate_scope
from agent.ssh.transport import (
    MAX_TRANSFER_BYTES,
    SSHConnection,
    SSHDisconnectedError,
    SSHError,
    build_remote_worker_bootstrap,
)

LOG = logging.getLogger(__name__)


@dataclass(frozen=True)
class RemoteTelemetrySnapshot:
    metrics: tuple[int | None, int | None, int | None, int | None]
    disk_bytes: dict[str, int] | None
    services: tuple[Service, ...]
    connected: bool = True
    busy: bool = False


class SSHExecutionBackend(PooledExecutionMixin, SandboxBackendProtocol):
    """Remote SSH backend sharing Worker JSON IPC for execute, files, telemetry, and Companion."""

    _READONLY_FS_ACTIONS = frozenset({"ls", "read", "read_bytes", "glob", "grep", "stat"})

    def __init__(
        self, profile: SSHHostProfile, connection: SSHConnection, *,
        local_workspace: Path, protected_local_paths: Sequence[Path] = (),
        local_skills_dir: Path | None = None, timeout_seconds: int | None = 120,
        max_output_bytes: int = 100_000, reconnect_callback: Callable[[], SSHConnection | None] | None = None,
        worker_pool_override: SandboxPool | None = None, bootstrap_bytes: bytes | None = None,
    ) -> None:
        self.profile = profile
        self.connection = connection
        self.local_workspace = local_workspace.expanduser().resolve()
        self.protected_local_paths = tuple(p.expanduser().resolve() for p in protected_local_paths)
        self.skills_dir = local_skills_dir.expanduser().resolve() if local_skills_dir is not None else None
        self._skills_backend = (
            _ReadOnlyFilesystemBackend(self.skills_dir, reason="skills directory is read-only")
            if self.skills_dir is not None and self.skills_dir.is_dir() else None
        )
        self.timeout_seconds = timeout_seconds
        self.max_output_bytes = max_output_bytes
        self.scope: SSHScope = profile.scope
        self.workspace_root: str = profile.remote_dir
        self.remote_info: dict[str, Any] = {}
        self.disconnected = False
        self.disconnect_reason = ""
        self._id = f"ssh-{profile.alias}"
        self._bootstrap = bootstrap_bytes if bootstrap_bytes is not None else build_remote_worker_bootstrap()
        self._reconnect_callback = reconnect_callback
        self._reconnect_lock = threading.Lock()
        self._closed = False
        self._reconnect_attempted = False
        self._restore_forwards_on_activate = False
        self._saved_forwards_for_restore: dict[int, int] = {}
        self._telemetry_in_flight = threading.Lock()
        self._redaction_provider: Callable[[], Iterable[SecretRef]] | None = None
        self._redaction_hold_hooks: tuple[Callable[[], None], Callable[[], Any]] | None = None
        self._custom_pool = worker_pool_override is not None
        self.pool = worker_pool_override or self._make_pool()

    def _make_pool(self, conn: SSHConnection | None = None) -> SandboxPool:
        target = conn or self.connection
        return SandboxPool(
            lambda _: target.worker_launch_args(len(self._bootstrap)),
            bootstrap_provider=lambda _: self._bootstrap,
            id_prefix=f"ssh-{self.profile.alias}",
            start_timeout=20.0,
        )

    @property
    def id(self) -> str:
        return self._id

    @property
    def target_key(self) -> str:
        return f"ssh:{self.profile.alias}"

    def set_secret_provider(self, sandbox_env_provider=None, redaction_provider=None, redaction_hold_hooks=None) -> None:
        del sandbox_env_provider  # Never forward local sandbox secrets onto a remote SSH host.
        self._redaction_provider = redaction_provider
        self._redaction_hold_hooks = redaction_hold_hooks

    def initialize(self) -> dict[str, Any]:
        if not self._custom_pool and not self.connection.is_alive():
            self.mark_disconnected(self.connection.last_error or "SSH connection is not alive")
            raise SSHDisconnectedError(self._disconnected_error_text())
        try:
            reply = self.pool.run(True, lambda w: w.rpc(
                "init_remote", {"remote_dir": self.profile.remote_dir, "scope": self.scope, "owner_prefix": f"{OWNER_VARIABLE}={OWNER}:"}, timeout=15.0,
            ))
        except (SandboxLostError, SandboxStartError) as exc:
            self.mark_disconnected(str(exc))
            raise SSHDisconnectedError(self._disconnected_error_text()) from exc
        except TimeoutError as exc:
            self.mark_disconnected(str(exc))
            raise SSHError(f"Remote SSH worker initialization timed out for {self.profile.alias}: {exc}") from exc
        if not reply.get("ok"):
            raise SSHError(reply.get("error") or "Failed to initialize remote SSH worker")
        self.remote_info = dict(reply.get("result") or {})
        self.workspace_root = str(self.remote_info.get("workspace") or self.profile.remote_dir)
        self.disconnected, self.disconnect_reason, self._reconnect_attempted = False, "", False
        return self.remote_info

    def set_scope(self, scope: SSHScope) -> SSHScope:
        validated = validate_scope(scope)
        reply = self._rpc("set_scope", {"scope": validated}, timeout=10.0, idempotent=True)
        if not reply.get("ok"):
            raise SSHError(reply.get("error") or "Failed to update remote SSH scope")
        self.scope = validated
        return validated

    def mark_disconnected(self, reason: str) -> None:
        self.disconnected = True
        self.disconnect_reason = reason or "SSH connection lost"

    def _disconnected_error_text(self) -> str:
        detail = f" ({self.disconnect_reason})" if self.disconnect_reason else ""
        return (
            f"Error: SSH connection to {self.profile.alias} is disconnected{detail}. "
            "Run /ssh reconnect or /ssh disconnect (local execution is never used automatically)."
        )

    @staticmethod
    def _quiet(fn: Callable[[], Any]) -> None:
        try:
            fn()
        except Exception:  # noqa: BLE001
            pass

    def _attempt_silent_reconnect(self) -> bool:
        if self._custom_pool or self._reconnect_callback is None:
            return False
        with self._reconnect_lock:
            if self._closed:
                return False
            if not self.disconnected and self.connection.is_alive():
                return True
            if self._reconnect_attempted:
                return False
            self._reconnect_attempted = True
            saved_forwards = self.connection.list_forwards()
            try:
                new_conn = self._reconnect_callback()
            except Exception as exc:  # noqa: BLE001
                self.mark_disconnected(str(exc))
                return False
            if new_conn is None or not new_conn.is_alive():
                if new_conn is not None:
                    self._quiet(new_conn.close)
                self.mark_disconnected("reconnect unavailable")
                return False
            old_conn, old_pool, new_pool = self.connection, self.pool, self._make_pool(new_conn)
            self.connection, self.pool = new_conn, new_pool
            self._quiet(lambda: old_pool.shutdown("ssh reconnecting"))
            self._quiet(old_conn.close)
            try:
                self.initialize()
            except BaseException as exc:
                self._quiet(lambda: new_pool.shutdown("ssh reconnect init failed"))
                self._quiet(new_conn.close)
                if saved_forwards:
                    self._saved_forwards_for_restore, self._restore_forwards_on_activate = dict(saved_forwards), True
                self.mark_disconnected(str(exc))
                if isinstance(exc, Exception):
                    return False
                raise
            for lp, rp in saved_forwards.items():
                try:
                    self.connection.forward_port(lp, rp)
                except Exception as exc:  # noqa: BLE001
                    LOG.warning("Failed to restore SSH forward 127.0.0.1:%s->remote:%s after silent reconnect: %s", lp, rp, exc)
            return True

    def _ensure_connected(self, *, allow_reconnect: bool = True) -> None:
        if self._closed:
            raise SSHDisconnectedError(self._disconnected_error_text())
        if self._custom_pool:
            if self.disconnected:
                raise SSHDisconnectedError(self._disconnected_error_text())
            return
        if not self.disconnected and self.connection.is_alive():
            return
        if allow_reconnect and self._attempt_silent_reconnect():
            return
        self.mark_disconnected(self.disconnect_reason or self.connection.last_error or "connection lost")
        raise SSHDisconnectedError(self._disconnected_error_text())

    def _rpc(
        self, op: str, payload: dict[str, Any] | None = None, *,
        timeout: float = 15.0, allow_reconnect: bool = True, idempotent: bool = False,
    ) -> dict[str, Any]:
        self._ensure_connected(allow_reconnect=allow_reconnect)
        label = f"{op}:{payload.get('action')}" if isinstance(payload, dict) and payload.get("action") else op
        try:
            return self.pool.run(True, lambda w: w.rpc(op, payload, timeout=timeout))
        except TimeoutError as exc:
            if not idempotent:
                raise TimeoutError(
                    f"Error: SSH request '{label}' to {self.profile.alias} timed out after {timeout:g}s "
                    "(remote outcome unknown; side-effecting operation was NOT automatically replayed). Verify remote state before retrying."
                ) from exc
            raise
        except (SandboxLostError, SandboxStartError, SSHDisconnectedError) as exc:
            self.mark_disconnected(str(exc))
            if idempotent and allow_reconnect and self._attempt_silent_reconnect():
                try:
                    return self.pool.run(True, lambda w: w.rpc(op, payload, timeout=timeout))
                except (SandboxLostError, SandboxStartError) as retry_exc:
                    self.mark_disconnected(str(retry_exc))
                    raise SSHDisconnectedError(self._disconnected_error_text()) from retry_exc
            if not idempotent:
                raise SSHDisconnectedError(
                    f"Error: SSH connection to {self.profile.alias} dropped after sending '{label}' "
                    "(remote outcome unknown; side-effecting operation was NOT automatically replayed). "
                    "Verify remote state and run /ssh reconnect or /ssh disconnect."
                ) from exc
            raise SSHDisconnectedError(self._disconnected_error_text()) from exc

    def execute(
        self, command: str, *, timeout: int | None = None, yield_time: float | None = None, stdin_mode: str = "none",
        secret_refs: Sequence[str] | None = None,
    ) -> ExecuteResponse:
        if not command or not isinstance(command, str):
            return LocalExecuteResponse("Error: Command must be a non-empty string.", 1, False, termination_reason="spawn_error")
        if secret_refs:
            return LocalExecuteResponse(
                "Error: Local sandbox credentials (secret_refs) cannot be forwarded to remote SSH commands.",
                1, False, termination_reason="spawn_error",
            )
        try:
            self._ensure_connected(allow_reconnect=True)
        except SSHDisconnectedError as exc:
            return LocalExecuteResponse(str(exc), 125, False, termination_reason="sandbox_lost")
        effective_timeout, pool = _effective_timeout(timeout, self.timeout_seconds), self.pool
        try:
            response = pool.run(True, lambda w: _run_in_sandbox(
                pool, w, command, timeout=effective_timeout, max_output_bytes=self.max_output_bytes,
                workspace=self.local_workspace, yield_time=yield_time, stdin_mode=stdin_mode, network=True,
                sandbox_mode="remote-ssh", sandbox_env_provider=None,
                redaction_provider=self._redaction_provider, redaction_hold_hooks=self._redaction_hold_hooks,
            ))
            if getattr(response, "termination_reason", None) == "sandbox_lost" and not self._custom_pool and not self.connection.is_alive():
                self.mark_disconnected("SSH connection dropped during execution")
            return response
        except (SandboxStartError, SSHDisconnectedError) as exc:
            self.mark_disconnected(str(exc))
            return LocalExecuteResponse(self._disconnected_error_text(), 125, False, termination_reason="sandbox_lost")
        except ValueError as exc:
            return LocalExecuteResponse(f"Error: {exc}", 1, False, termination_reason="spawn_error")

    def _fs_call(self, action: str, payload: dict[str, Any], *, timeout: float = 15.0) -> dict[str, Any]:
        try:
            reply = self._rpc("fs", {"action": action, **payload}, timeout=timeout, idempotent=action in self._READONLY_FS_ACTIONS)
        except (SSHDisconnectedError, TimeoutError, SSHError) as exc:
            return {"error": str(exc)}
        return dict(reply.get("result") or {}) if reply.get("ok") else {"error": reply.get("error") or f"Remote {action} failed"}

    @staticmethod
    def _is_within_dir(target: str, root: str) -> bool:
        r = posixpath.normpath(root).rstrip("/") or "/"
        t = posixpath.normpath(target).rstrip("/") or "/"
        return t.startswith("/") if r == "/" else (t == r or t.startswith(r + "/"))

    def is_workspace_mutation(self, file_path: str | None) -> bool:
        if not isinstance(file_path, str) or not (raw := file_path.strip()) or "\x00" in raw or ".." in raw.split("/"):
            return False
        if raw == "~" or raw.startswith("~/"):
            remote_home = str(self.remote_info.get("home") or "").strip()
            if not remote_home.startswith("/"):
                return False
            return self._is_within_dir(remote_home if raw == "~" else posixpath.join(remote_home, raw[2:]), self.workspace_root)
        return True if not raw.startswith("/") else self._is_within_dir(raw, self.workspace_root)

    def _local_skill_subpath(self, path: str | None) -> str | None:
        if self._skills_backend is None or not isinstance(path, str):
            return None
        virtual = path if path.startswith("/") else f"/{path}"
        if not _component_within(virtual, SKILLS_ROOT):
            return None
        suffix = virtual[len(SKILLS_ROOT):]
        return suffix if suffix.startswith("/") else f"/{suffix}"

    def ls(self, path: str) -> LsResult:
        if (skill_sub := self._local_skill_subpath(path)) is not None and self._skills_backend is not None:
            result = self._skills_backend.ls(skill_sub)
            if result.entries is None:
                return result
            return LsResult(entries=[
                cast(FileInfo, {**entry, "path": f"{SKILLS_ROOT}/{raw_p.lstrip('/')}" if (raw_p := str(entry.get("path") or "")) else SKILLS_ROOT})
                for entry in result.entries
            ])
        res = self._fs_call("ls", {"path": path})
        return LsResult(error=str(res["error"]), entries=None) if res.get("error") else LsResult(entries=cast(list[FileInfo], list(res.get("entries") or [])))

    def read(self, file_path: str, offset: int = 0, limit: int = 2000) -> ReadResult:
        if (skill_sub := self._local_skill_subpath(file_path)) is not None and self._skills_backend is not None:
            return self._skills_backend.read(skill_sub, offset=offset, limit=limit)
        res = self._fs_call("read", {"path": file_path, "offset": offset, "limit": limit})
        if res.get("error"):
            return ReadResult(error=str(res["error"]))
        file_data = cast(FileData, res.get("file_data") or {"content": "", "encoding": "utf-8"})
        if res.get("no_lines_requested"):
            return ReadResult(file_data=file_data, no_lines_requested=True)
        return ReadResult(
            file_data=file_data, total_lines=res.get("total_lines"), start_line=res.get("start_line"),
            end_line=res.get("end_line"), next_offset=res.get("next_offset"),
        )

    def write(self, file_path: str, content: str) -> WriteResult:
        if self._local_skill_subpath(file_path) is not None and self._skills_backend is not None:
            return WriteResult(error="Error: skills directory is read-only")
        res = self._fs_call("write", {"path": file_path, "content": content})
        return WriteResult(error=str(res["error"])) if res.get("error") else WriteResult(path=str(res.get("path") or file_path))

    def edit(self, file_path: str, old_string: str, new_string: str, replace_all: bool = False) -> EditResult:
        if self._local_skill_subpath(file_path) is not None and self._skills_backend is not None:
            return EditResult(error="Error: skills directory is read-only")
        res = self._fs_call("edit", {"path": file_path, "old_string": old_string, "new_string": new_string, "replace_all": replace_all})
        if res.get("error"):
            return EditResult(error=str(res["error"]))
        occurrences = int(res.get("occurrences") or 0)
        if (start_lines := tuple(int(n) for n in (res.get("start_lines") or ()))):
            record_edit_position(start_lines=start_lines, occurrences=occurrences)
        return EditResult(path=str(res.get("path") or file_path), occurrences=occurrences)

    def edit_batch(self, file_path: str, ops: Sequence[EditOp]) -> BatchEditResult:
        if self._local_skill_subpath(file_path) is not None and self._skills_backend is not None:
            return BatchEditResult(error="Error: skills directory is read-only")
        res = self._fs_call("edit_batch", {
            "path": file_path,
            "ops": [{"old_string": o.old_string, "new_string": o.new_string, "replace_all": bool(o.replace_all)} for o in ops],
        })
        if res.get("error"):
            return BatchEditResult(error=str(res["error"]), failed_index=res.get("failed_index"))
        outcomes = tuple(
            EditOpOutcome(occurrences=int(i.get("occurrences") or 0), start_lines=tuple(int(n) for n in (i.get("start_lines") or ())))
            for i in (res.get("outcomes") or ())
        )
        return BatchEditResult(path=str(res.get("path") or file_path), outcomes=outcomes)

    async def aedit_batch(self, file_path: str, ops: Sequence[EditOp]) -> BatchEditResult:
        return await asyncio.to_thread(self.edit_batch, file_path, ops)

    def delete(self, file_path: str) -> DeleteResult:
        if self._local_skill_subpath(file_path) is not None and self._skills_backend is not None:
            return DeleteResult(error="Error: skills directory is read-only")
        res = self._fs_call("delete", {"path": file_path})
        return DeleteResult(error=str(res["error"])) if res.get("error") else DeleteResult(path=str(res.get("path") or file_path))

    def glob(self, pattern: str, path: str | None = None) -> GlobResult:
        if path is not None and (skill_sub := self._local_skill_subpath(path)) is not None and self._skills_backend is not None:
            result = self._skills_backend.glob(pattern, path=skill_sub)
            if result.matches is None:
                return result
            return GlobResult(
                matches=[
                    cast(FileInfo, {**entry, "path": f"{SKILLS_ROOT}/{raw_p.lstrip('/')}" if (raw_p := str(entry.get("path") or "")) else SKILLS_ROOT})
                    for entry in result.matches
                ],
                truncated=result.truncated,
                truncation_reason=result.truncation_reason,
            )
        res = self._fs_call("glob", {"pattern": pattern, "path": path}, timeout=20.0)
        if res.get("error"):
            return GlobResult(error=str(res["error"]), matches=None)
        return GlobResult(matches=cast(list[FileInfo], list(res.get("matches") or [])), truncated=bool(res.get("truncated")), truncation_reason=res.get("truncation_reason"))

    def grep(self, pattern: str, path: str | None = None, glob: str | None = None, *, max_count: int | None = None) -> GrepResult:
        if path is not None and (skill_sub := self._local_skill_subpath(path)) is not None and self._skills_backend is not None:
            result = self._skills_backend.grep(pattern, path=skill_sub, glob=glob)
            if result.matches is None:
                return result
            remapped = [
                cast(GrepMatch, {**m, "path": f"{SKILLS_ROOT}/{raw_p.lstrip('/')}" if (raw_p := str(m.get("path") or "")) else SKILLS_ROOT})
                for m in result.matches
            ]
            if max_count is not None and max_count >= 0 and len(remapped) > max_count:
                return GrepResult(matches=remapped[:max_count], truncated=True)
            return GrepResult(matches=remapped, truncated=result.truncated)
        res = self._fs_call("grep", {"pattern": pattern, "path": path, "glob": glob, "max_count": max_count}, timeout=20.0)
        if res.get("error"):
            return GrepResult(error=str(res["error"]), matches=None)
        return GrepResult(matches=cast(list[GrepMatch], list(res.get("matches") or [])), truncated=bool(res.get("truncated")))

    def upload_files(self, files: list[tuple[str, bytes]]) -> list[FileUploadResponse]:
        out: list[FileUploadResponse] = []
        for path, content in files:
            try:
                text = content.decode("utf-8")
            except UnicodeDecodeError:
                out.append(FileUploadResponse(path=path, error="binary content requires ssh_upload"))
                continue
            out.append(FileUploadResponse(path=path, error=self.write(path, text).error))
        return out

    def download_files(self, paths: list[str]) -> list[FileDownloadResponse]:
        out: list[FileDownloadResponse] = []
        for path in paths:
            res = self._fs_call("read_bytes", {"path": path}, timeout=20.0)
            if res.get("error") or not isinstance(res.get("content_b64"), str):
                out.append(FileDownloadResponse(path=path, content=None, error=res.get("error") or "file_not_found"))
                continue
            try:
                raw = base64.b64decode(res["content_b64"].encode("ascii"))
            except (ValueError, UnicodeEncodeError):
                out.append(FileDownloadResponse(path=path, content=None, error="invalid binary payload"))
                continue
            out.append(FileDownloadResponse(path=path, content=raw))
        return out

    def _validate_local_transfer_path(self, raw_local: str, *, for_write: bool) -> Path:
        text = str(raw_local or "").strip()
        if not text or any(c in text for c in ("\x00", "\n", "\r")):
            raise ValueError("Invalid local path")
        cand = Path(text).expanduser()
        if not cand.is_absolute():
            cand = self.local_workspace / cand
        resolved = cand.resolve()
        for protected in self.protected_local_paths:
            if resolved == protected or resolved.is_relative_to(protected):
                raise PermissionError(f"Permission denied: local path is protected ({protected})")
        if resolved != self.local_workspace and not resolved.is_relative_to(self.local_workspace):
            raise PermissionError(f"Permission denied: local transfer path must stay under {self.local_workspace}")
        if for_write and cand.is_symlink():
            raise PermissionError(f"Refusing to overwrite local symlink: {cand}")
        return resolved

    @staticmethod
    def _validate_remote_path_syntax(raw_remote: str) -> str:
        text = str(raw_remote or "").strip()
        if not text or any(c in text for c in ("\x00", "\n", "\r")):
            raise ValueError("Invalid remote path")
        return text

    @staticmethod
    def _raise_remote_fs_error(error_text: str) -> None:
        low = error_text.lower()
        if any(t in low for t in ("permission denied", "refusing to", "escaped target")):
            raise PermissionError(error_text)
        if "is a directory" in low:
            raise IsADirectoryError(error_text)
        if "not found" in low:
            raise FileNotFoundError(error_text)
        if "disconnected" in low or "dropped after sending" in low:
            raise SSHDisconnectedError(error_text)
        raise SSHError(error_text)

    def upload_local_file(self, local_path: str, remote_path: str, *, max_bytes: int = MAX_TRANSFER_BYTES) -> dict[str, Any]:
        self._ensure_connected(allow_reconnect=True)
        resolved_local = self._validate_local_transfer_path(local_path, for_write=False)
        raw_remote = self._validate_remote_path_syntax(remote_path)
        prep = self._fs_call("prepare_upload", {"path": raw_remote})
        if prep.get("error"):
            self._raise_remote_fs_error(str(prep["error"]))
        target_remote, temp_remote = str(prep.get("path") or raw_remote), str(prep.get("temp_path") or "")
        if not temp_remote:
            raise SSHError("Remote worker failed to allocate staged upload path")
        try:
            size = self.connection.upload_file(resolved_local, temp_remote, max_bytes=max_bytes)
            commit = self._fs_call("commit_upload", {"path": target_remote, "temp_path": temp_remote})
            if commit.get("error"):
                self._raise_remote_fs_error(str(commit["error"]))
            return {"local_path": str(resolved_local), "remote_path": str(commit.get("path") or target_remote), "bytes": size}
        except BaseException as exc:
            if not self.disconnected and not isinstance(exc, SSHDisconnectedError):
                self._quiet(lambda: self._fs_call("abort_upload", {"temp_path": temp_remote}, timeout=5.0))
            raise

    def download_remote_file(self, remote_path: str, local_path: str, *, max_bytes: int = MAX_TRANSFER_BYTES) -> dict[str, Any]:
        self._ensure_connected(allow_reconnect=True)
        raw_remote = self._validate_remote_path_syntax(remote_path)
        resolved_local = self._validate_local_transfer_path(local_path, for_write=True)
        st = self._fs_call("stat", {"path": raw_remote})
        if st.get("error"):
            self._raise_remote_fs_error(str(st["error"]))
        canonical = str(st.get("path") or raw_remote)
        if st.get("is_dir"):
            raise IsADirectoryError(f"Remote path is a directory: {canonical}")
        if int(st.get("size") or 0) > max_bytes:
            raise ValueError(f"Remote file exceeds transfer limit ({st['size']} > {max_bytes} bytes)")
        size = self.connection.download_file(canonical, resolved_local, max_bytes=max_bytes)
        return {"remote_path": canonical, "local_path": str(resolved_local), "bytes": size}

    def _service_from_dict(self, row: dict[str, Any], forwards_by_remote: dict[int, tuple[int, ...]]) -> Service:
        ports = tuple(int(p) for p in (row.get("ports") or ()))
        fwds = tuple((lp, rp) for rp in ports for lp in forwards_by_remote.get(rp, ()))
        hpid, started = int(row.get("host_pid") or 0), str(row.get("started") or "0")
        rpid, rstarted, ext = int(row.get("root_pid") or hpid), str(row.get("root_started") or started), bool(row.get("external"))
        opt = lambda k, fn: fn(row[k]) if row.get(k) is not None else None
        return Service(
            host_pid=hpid, started=started, pid=int(row.get("pid") or hpid), name=str(row.get("name") or "process"),
            sandbox=False, ports=ports, target=self.target_key, forwarded_ports=fwds, proc_count=max(1, int(row.get("proc_count") or 1)),
            cpu_pct=opt("cpu_pct", float), ram_bytes=opt("ram_bytes", int), ram_pct=opt("ram_pct", float),
            gpu_pct=opt("gpu_pct", int), vram_bytes=opt("vram_bytes", int), vram_total_bytes=opt("vram_total_bytes", int),
            io_read_bps=opt("io_read_bps", float), io_write_bps=opt("io_write_bps", float),
            io_read_total=opt("io_read_total", int), io_write_total=opt("io_write_total", int),
            external=ext, watch_key=f"{f'{self.target_key}:ext' if ext else self.target_key}:{rpid}:{rstarted}",
        )

    def _forwards_by_remote_port(self) -> dict[int, tuple[int, ...]]:
        mapping: dict[int, list[int]] = {}
        for lp, rp in self.connection.list_forwards().items():
            mapping.setdefault(rp, []).append(lp)
        return {rp: tuple(sorted(lps)) for rp, lps in mapping.items()}

    def sample_telemetry(self, *, watches: Sequence[str] = (), timeout: float = 1.5) -> RemoteTelemetrySnapshot:
        empty = (None, None, None, None)
        if self.disconnected or (not self._custom_pool and not self.connection.is_alive()):
            self.mark_disconnected(self.disconnect_reason or "connection lost")
            return RemoteTelemetrySnapshot(empty, None, (), connected=False)
        if not self._telemetry_in_flight.acquire(blocking=False):
            return RemoteTelemetrySnapshot(empty, None, (), connected=True, busy=True)
        try:
            reply = self._rpc("telemetry", {"watches": list(watches)} if watches else {}, timeout=timeout, allow_reconnect=False, idempotent=True)
            if not reply.get("ok"):
                return RemoteTelemetrySnapshot(empty, None, (), connected=not self.disconnected)
            data = dict(reply.get("result") or {})
            if data.get("busy"):
                return RemoteTelemetrySnapshot(empty, None, (), connected=True, busy=True)
            raw_m = (list(data.get("metrics") or []) + [None, None, None, None])[:4]
            fwd_map = self._forwards_by_remote_port()
            rows = tuple(self._service_from_dict(it, fwd_map) for it in (data.get("services") or ()) if isinstance(it, dict))
            return RemoteTelemetrySnapshot((raw_m[0], raw_m[1], raw_m[2], raw_m[3]), data.get("disk_bytes"), rows, connected=True)
        except (SSHDisconnectedError, TimeoutError, SSHError):
            return RemoteTelemetrySnapshot(empty, None, (), connected=not self.disconnected)
        finally:
            self._telemetry_in_flight.release()

    def list_remote_services(self, *, timeout: float = 2.0) -> tuple[Service, ...]:
        snap = self.sample_telemetry(timeout=timeout)
        return snap.services if snap.connected and not snap.busy else ()

    def stop_remote_services(self, *, timeout: float = 4.0) -> dict[str, Any]:
        try:
            reply = self._rpc("stop_services", {}, timeout=timeout, allow_reconnect=False)
            if reply.get("ok"):
                return dict(reply.get("result") or {"stopped": [], "remaining": []})
        except (SSHDisconnectedError, TimeoutError, SSHError):
            pass
        return {"stopped": [], "remaining": []}

    def git_status(self, *, timeout: float = 5.0) -> GitSummary:
        if self.disconnected or (not self._custom_pool and not self.connection.is_alive()):
            return GitSummary(error="ssh disconnected")
        try:
            reply = self._rpc("git_status", {}, timeout=timeout, allow_reconnect=False, idempotent=True)
        except TimeoutError:
            return GitSummary(error="git timeout")
        except (SSHDisconnectedError, SSHError):
            return GitSummary(error="ssh disconnected")
        if not reply.get("ok"):
            return GitSummary(error="git error")
        data = dict(reply.get("result") or {})
        code, stdout, stderr = int(data.get("returncode") or 0), str(data.get("stdout") or ""), str(data.get("stderr") or "")
        if code == 0:
            return parse_status(stdout)
        if "not a git repository" in stderr.lower():
            return GitSummary()
        return GitSummary(error="git timeout" if code == 124 else ("git unavailable" if code == 127 else "git error"))

    def _repo_query(self, payload: dict[str, Any], *, fail_msg: str, default_text: str, secrets: Sequence[SecretRef], timeout: float) -> str:
        try:
            reply = self._rpc("repo_query", payload, timeout=timeout, allow_reconnect=False, idempotent=True)
            if not reply.get("ok"):
                return fail_msg
            text = str((reply.get("result") or {}).get("text") or default_text)
            return redact_diagnostic_text(text, secrets) if secrets else text
        except (SSHDisconnectedError, TimeoutError, SSHError):
            return "Remote SSH host unavailable."

    def remote_repository_read(
        self, path: str, start: int = 1, limit: int = 50, *, secrets: Sequence[SecretRef] = (), timeout: float = 4.0,
    ) -> str:
        return self._repo_query(
            {"kind": "read", "path": path, "start": start, "limit": limit},
            fail_msg="File unavailable.", default_text="File unavailable.", secrets=secrets, timeout=timeout,
        )

    def remote_repository_search(
        self, term: str, *, directory: str = "", paths_only: bool = False, secrets: Sequence[SecretRef] = (), timeout: float = 4.0,
    ) -> str:
        return self._repo_query(
            {"kind": "search", "term": term, "directory": directory, "paths_only": paths_only},
            fail_msg="Remote source search unavailable.", default_text="No match in the inspected source.", secrets=secrets, timeout=timeout,
        )

    def target_header(self) -> tuple[str, str]:
        distro = str(self.remote_info.get("distribution") or self.remote_info.get("os_name") or "").strip()
        return (f"SSH·{self.profile.alias} [OFFLINE]" if self.disconnected else f"SSH·{self.profile.alias}"), distro

    def environment_snapshot(self, permission: PermissionMode) -> EnvironmentSnapshot:
        info = self.remote_info
        fwds = self.connection.list_forwards()
        fwd_summary = ",".join(f"127.0.0.1:{lp}->remote:{rp}" for lp, rp in fwds.items()) if fwds else "none"
        return EnvironmentSnapshot(
            os_name=str(info.get("os_name") or "unknown"), kernel=str(info.get("kernel") or "unknown"),
            runtime=f"SSH ({self.profile.alias}, {self.profile.display_target()})",
            architecture=str(info.get("arch") or "unknown"), user=str(info.get("user") or self.profile.user or "unknown"),
            uid=str(info.get("uid") or "unknown"), gid=str(info.get("gid") or "unknown"), root=str(info.get("root") or "unknown"),
            workspace=self.workspace_root, git_repository=str(info.get("git_repository") or "unknown"),
            sandbox_mode=f"remote-ssh ({self.scope}, no local bwrap sandbox)", home=str(info.get("home") or "unknown"),
            home_storage="remote-host", tmp=str(info.get("tmp") or "/tmp"), fs_system="remote-host-permissions",
            extra_mounts=f"forwards={fwd_summary}", agent_config="local-host-only", agent_install="",
            shell=str(info.get("shell") or "/bin/sh"), permission=permission.value, network="remote-host-network",
        )

    def close(self, *, stop_services: bool = False) -> dict[str, Any]:
        result: dict[str, Any] = {"stopped_services": [], "remaining_services": []}
        with self._reconnect_lock:
            self._closed = True
            should_stop = stop_services and not self.disconnected
        if should_stop:
            stopped = self.stop_remote_services()
            result["stopped_services"] = list(stopped.get("stopped") or [])
            result["remaining_services"] = list(stopped.get("remaining") or [])
        pool_closed = False
        try:
            pool_closed = bool(self.pool.shutdown("ssh disconnected"))
        except Exception:  # noqa: BLE001
            LOG.warning("SSH pool shutdown raised during disconnect for %s", self.profile.alias, exc_info=True)
        if not pool_closed:
            LOG.warning("SSH pool shutdown could not confirm termination for %s", self.profile.alias)
        result["pool_shutdown_confirmed"] = pool_closed
        if not self._custom_pool:
            self.connection.close()
        self.disconnected, self.disconnect_reason = True, "disconnected"
        return result
