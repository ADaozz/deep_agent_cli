"""SSHExecutionBackend implementing SandboxBackendProtocol + InteractiveExecutionBackend."""

from __future__ import annotations

import asyncio
import base64
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass
import logging
import os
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

from agent.cli.gitinfo import GitSummary, parse_status
from agent.companion.monitor import Service
from agent.companion.redaction import redact_diagnostic_text
from agent.execution.environment import EnvironmentSnapshot
from agent.execution.filesystem import _ReadOnlyFilesystemBackend
from agent.execution.layout import _component_within
from agent.execution.lifecycle import StdinAction, interact
from agent.execution.mutations import BatchEditResult, EditOp, EditOpOutcome, record_edit_position
from agent.execution.pool import PersistentSandbox, SandboxLostError, SandboxPool, SandboxStartError
from agent.execution.process import LocalExecuteResponse, _effective_timeout, _run_in_sandbox
from agent.execution.service_observation import OWNER, OWNER_VARIABLE
from agent.execution.types import SKILLS_ROOT
from agent.redaction import SecretRef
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


class SSHExecutionBackend(SandboxBackendProtocol):
    """Remote SSH backend sharing Worker JSON IPC for execute, files, telemetry, and Lain."""

    supports_interactive_execution = True

    def __init__(
        self,
        profile: SSHHostProfile,
        connection: SSHConnection,
        *,
        local_workspace: Path,
        protected_local_paths: Sequence[Path] = (),
        local_skills_dir: Path | None = None,
        timeout_seconds: int | None = 120,
        max_output_bytes: int = 100_000,
        reconnect_callback: Callable[[], SSHConnection | None] | None = None,
        worker_pool_override: SandboxPool | None = None,
        bootstrap_bytes: bytes | None = None,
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
        self.disconnected: bool = False
        self.disconnect_reason: str = ""
        self._id = f"ssh-{profile.alias}"
        self._bootstrap = bootstrap_bytes if bootstrap_bytes is not None else build_remote_worker_bootstrap()
        self._reconnect_callback = reconnect_callback
        self._reconnect_lock = threading.Lock()
        self._reconnect_attempted = False
        self._restore_forwards_on_activate: bool = False
        self._saved_forwards_for_restore: dict[int, int] = {}
        self._telemetry_in_flight = threading.Lock()
        self._redaction_provider: Callable[[], Iterable[SecretRef]] | None = None
        self._redaction_hold_hooks: tuple[Callable[[], None], Callable[[], Any]] | None = None
        self._custom_pool = worker_pool_override is not None
        self.pool = worker_pool_override or self._make_pool()

    def _make_pool(self, conn: SSHConnection | None = None) -> SandboxPool:
        target_conn = conn or self.connection
        return SandboxPool(
            lambda _network: target_conn.worker_launch_args(len(self._bootstrap)),
            bootstrap_provider=lambda _network: self._bootstrap,
            id_prefix=f"ssh-{self.profile.alias}",
            start_timeout=20.0,
        )

    @property
    def id(self) -> str:
        return self._id

    @property
    def target_key(self) -> str:
        return f"ssh:{self.profile.alias}"

    def set_secret_provider(
        self,
        sandbox_env_provider=None,
        redaction_provider=None,
        redaction_hold_hooks=None,
    ) -> None:
        # Never forward local sandbox secrets blindly onto a remote SSH host;
        # keep redaction active so host & SSH credentials are still scrubbed from remote output.
        del sandbox_env_provider
        self._redaction_provider = redaction_provider
        self._redaction_hold_hooks = redaction_hold_hooks

    def initialize(self) -> dict[str, Any]:
        """Start the remote Worker, resolve remote_dir, and probe remote OS/runtime details."""
        if not self._custom_pool and not self.connection.is_alive():
            self.mark_disconnected(self.connection.last_error or "SSH connection is not alive")
            raise SSHDisconnectedError(self._disconnected_error_text())
        owner_prefix = f"{OWNER_VARIABLE}={OWNER}:"
        try:
            reply = self.pool.run(
                True,
                lambda worker: worker.rpc(
                    "init_remote",
                    {
                        "remote_dir": self.profile.remote_dir,
                        "scope": self.scope,
                        "owner_prefix": owner_prefix,
                    },
                    timeout=15.0,
                ),
            )
        except (SandboxLostError, SandboxStartError) as exc:
            self.mark_disconnected(str(exc))
            raise SSHDisconnectedError(self._disconnected_error_text()) from exc
        except TimeoutError as exc:
            self.mark_disconnected(str(exc))
            raise SSHError(f"Remote SSH worker initialization timed out for {self.profile.alias}: {exc}") from exc
        if not reply.get("ok"):
            raise SSHError(reply.get("error") or "Failed to initialize remote SSH worker")
        info = dict(reply.get("result") or {})
        self.remote_info = info
        self.workspace_root = str(info.get("workspace") or self.profile.remote_dir)
        self.disconnected = False
        self.disconnect_reason = ""
        self._reconnect_attempted = False
        return info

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

    def _attempt_silent_reconnect(self) -> bool:
        """Attempt at most one bounded silent reconnect per disconnect event."""
        if self._custom_pool or self._reconnect_callback is None:
            return False
        with self._reconnect_lock:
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
                    try:
                        new_conn.close()
                    except Exception:  # noqa: BLE001
                        pass
                self.mark_disconnected("reconnect unavailable")
                return False
            old_conn = self.connection
            old_pool = self.pool
            new_pool = self._make_pool(new_conn)
            self.connection = new_conn
            self.pool = new_pool
            try:
                old_pool.shutdown("ssh reconnecting")
            except Exception:  # noqa: BLE001
                pass
            try:
                old_conn.close()
            except Exception:  # noqa: BLE001
                pass
            try:
                self.initialize()
            except BaseException as exc:
                try:
                    new_pool.shutdown("ssh reconnect init failed")
                except Exception:  # noqa: BLE001
                    pass
                try:
                    new_conn.close()
                except Exception:  # noqa: BLE001
                    pass
                if saved_forwards:
                    self._saved_forwards_for_restore = dict(saved_forwards)
                    self._restore_forwards_on_activate = True
                self.mark_disconnected(str(exc))
                if isinstance(exc, Exception):
                    return False
                raise
            for local_port, remote_port in saved_forwards.items():
                try:
                    self.connection.forward_port(local_port, remote_port)
                except Exception as exc:  # noqa: BLE001
                    LOG.warning(
                        "Failed to restore SSH forward 127.0.0.1:%s->remote:%s after silent reconnect: %s",
                        local_port,
                        remote_port,
                        exc,
                    )
            return True

    def _ensure_connected(self, *, allow_reconnect: bool = True) -> None:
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
        self,
        op: str,
        payload: dict[str, Any] | None = None,
        *,
        timeout: float = 15.0,
        allow_reconnect: bool = True,
        idempotent: bool = False,
    ) -> dict[str, Any]:
        self._ensure_connected(allow_reconnect=allow_reconnect)
        action_label = f"{op}:{payload.get('action')}" if isinstance(payload, dict) and payload.get("action") else op
        try:
            return self.pool.run(True, lambda worker: worker.rpc(op, payload, timeout=timeout))
        except TimeoutError as exc:
            if not idempotent:
                raise TimeoutError(
                    f"Error: SSH request '{action_label}' to {self.profile.alias} timed out after {timeout:g}s "
                    "(remote outcome unknown; side-effecting operation was NOT automatically replayed). "
                    "Verify remote state before retrying."
                ) from exc
            raise
        except (SandboxLostError, SandboxStartError, SSHDisconnectedError) as exc:
            self.mark_disconnected(str(exc))
            if idempotent and allow_reconnect and self._attempt_silent_reconnect():
                try:
                    return self.pool.run(True, lambda worker: worker.rpc(op, payload, timeout=timeout))
                except (SandboxLostError, SandboxStartError) as retry_exc:
                    self.mark_disconnected(str(retry_exc))
                    raise SSHDisconnectedError(self._disconnected_error_text()) from retry_exc
            if not idempotent:
                raise SSHDisconnectedError(
                    f"Error: SSH connection to {self.profile.alias} dropped after sending '{action_label}' "
                    "(remote outcome unknown; side-effecting operation was NOT automatically replayed). "
                    "Verify remote state and run /ssh reconnect or /ssh disconnect."
                ) from exc
            raise SSHDisconnectedError(self._disconnected_error_text()) from exc

    # ---- Execute & InteractiveExecutionBackend ----

    def execute(
        self,
        command: str,
        *,
        timeout: int | None = None,
        yield_time: float | None = None,
        stdin_mode: str = "none",
    ) -> ExecuteResponse:
        if not command or not isinstance(command, str):
            return LocalExecuteResponse(
                "Error: Command must be a non-empty string.", 1, False, termination_reason="spawn_error",
            )
        try:
            self._ensure_connected(allow_reconnect=True)
        except SSHDisconnectedError as exc:
            return LocalExecuteResponse(str(exc), 125, False, termination_reason="sandbox_lost")

        effective_timeout = _effective_timeout(timeout, self.timeout_seconds)
        pool = self.pool
        try:
            response = pool.run(True, lambda worker: _run_in_sandbox(
                pool,
                worker,
                command,
                timeout=effective_timeout,
                max_output_bytes=self.max_output_bytes,
                workspace=self.local_workspace,
                yield_time=yield_time,
                stdin_mode=stdin_mode,
                network=True,
                sandbox_mode="remote-ssh",
                sandbox_env_provider=None,
                redaction_provider=self._redaction_provider,
                redaction_hold_hooks=self._redaction_hold_hooks,
            ))
            if getattr(response, "termination_reason", None) == "sandbox_lost":
                if not self._custom_pool and not self.connection.is_alive():
                    self.mark_disconnected("SSH connection dropped during execution")
            return response
        except (SandboxStartError, SSHDisconnectedError) as exc:
            self.mark_disconnected(str(exc))
            return LocalExecuteResponse(self._disconnected_error_text(), 125, False, termination_reason="sandbox_lost")
        except ValueError as exc:
            return LocalExecuteResponse(f"Error: {exc}", 1, False, termination_reason="spawn_error")

    async def aexecute(
        self,
        command: str,
        *,
        timeout: int | None = None,
        yield_time: float | None = None,
        stdin_mode: str = "none",
    ) -> ExecuteResponse:
        return await asyncio.to_thread(
            self.execute, command, timeout=timeout, yield_time=yield_time, stdin_mode=stdin_mode,
        )

    def write_stdin(
        self,
        execution_id: str,
        *,
        chars: str = "",
        yield_time: float = 1.0,
        action: str = "write",
        write_timeout: float = 15.0,
        thread_id: str | None = None,
    ) -> LocalExecuteResponse:
        if yield_time < 0:
            raise ValueError("yield_time must be non-negative")
        if action in {"close", "cancel"} and chars:
            raise ValueError(f"{action} cannot include chars")
        session = self.pool.executions.require(execution_id, thread_id=thread_id)
        return interact(
            session,
            chars=chars,
            yield_time=yield_time,
            action=cast(StdinAction, action),
            write_timeout=write_timeout,
        )

    def execution_info(self, execution_id: str, *, thread_id: str | None = None) -> dict[str, object] | None:
        from agent.execution.ownership import execution_thread_id

        if not execution_id:
            return None
        owner = execution_thread_id() if thread_id is None else thread_id
        session = self.pool.executions.get(execution_id)
        if session is None or not session.owns(owner):
            return None
        return session.execution_info()

    def execution_metadata(self, execution_id: str, *, thread_id: str | None = None) -> dict[str, object] | None:
        from agent.execution.ownership import execution_thread_id

        if not execution_id:
            return None
        owner = execution_thread_id() if thread_id is None else thread_id
        session = self.pool.executions.get(execution_id)
        if session is None or not session.owns(owner):
            return None
        return session.execution_metadata()

    def execution_snapshots(self, thread_id: str) -> dict[str, dict[str, object]]:
        if not thread_id:
            return {}
        return {
            session.execution_id: session.restore_snapshot()
            for session in self.pool.executions.list_for_thread(thread_id)
        }

    def list_active_executions(self, thread_id: str) -> list[dict[str, object]]:
        if not thread_id:
            return []
        return [
            {
                "execution_id": session.execution_id,
                "stdin_mode": session.stdin_mode,
                "command": session.command,
                "network": True,
                "sandbox_mode": "remote-ssh",
            }
            for session in self.pool.executions.active_interactive_for_thread(thread_id)
        ]

    def send_execution_input(
        self,
        execution_id: str,
        *,
        chars: str = "",
        action: str = "write",
        write_timeout: float = 15.0,
        thread_id: str | None = None,
    ) -> None:
        session = self.pool.executions.require(execution_id, thread_id=thread_id)
        session.apply_stdin(chars=chars, action=cast(StdinAction, action), write_timeout=write_timeout)

    def resize_execution(
        self,
        execution_id: str,
        rows: int,
        cols: int,
        *,
        thread_id: str | None = None,
    ) -> None:
        session = self.pool.executions.require(execution_id, thread_id=thread_id)
        if session.stdin_mode == "pty":
            session.resize(rows, cols)

    def cleanup_executions(self, thread_id: str, *, join_timeout: float = 2.0) -> int:
        return self.pool.executions.cleanup_owner(thread_id, join_timeout=join_timeout)

    # ---- BackendProtocol File Tools ----

    _READONLY_FS_ACTIONS = frozenset({"ls", "read", "read_bytes", "glob", "grep", "stat"})

    def _fs_call(self, action: str, payload: dict[str, Any], *, timeout: float = 15.0) -> dict[str, Any]:
        try:
            reply = self._rpc(
                "fs",
                {"action": action, **payload},
                timeout=timeout,
                idempotent=action in self._READONLY_FS_ACTIONS,
            )
        except (SSHDisconnectedError, TimeoutError, SSHError) as exc:
            return {"error": str(exc)}
        if not reply.get("ok"):
            return {"error": reply.get("error") or f"Remote {action} failed"}
        return dict(reply.get("result") or {})

    @staticmethod
    def _is_within_dir(target: str, root: str) -> bool:
        """Match remote_ext._is_within_dir semantics, including root == '/'."""
        root_norm = posixpath.normpath(root).rstrip("/") or "/"
        target_norm = posixpath.normpath(target).rstrip("/") or "/"
        if root_norm == "/":
            return target_norm.startswith("/")
        return target_norm == root_norm or target_norm.startswith(root_norm + "/")

    def is_workspace_mutation(self, file_path: str | None) -> bool:
        """Check whether a remote mutation path stays inside remote_dir."""
        if not isinstance(file_path, str) or not file_path.strip():
            return False
        raw = file_path.strip()
        if "\x00" in raw or ".." in raw.split("/"):
            return False
        if raw == "~" or raw.startswith("~/"):
            remote_home = str(self.remote_info.get("home") or "").strip()
            if not remote_home.startswith("/"):
                return False
            expanded = remote_home if raw == "~" else posixpath.join(remote_home, raw[2:])
            return self._is_within_dir(expanded, self.workspace_root)
        if not raw.startswith("/"):
            return True
        return self._is_within_dir(raw, self.workspace_root)

    def _local_skill_subpath(self, path: str | None) -> str | None:
        if self._skills_backend is None or not isinstance(path, str):
            return None
        virtual = path if path.startswith("/") else f"/{path}"
        if not _component_within(virtual, SKILLS_ROOT):
            return None
        suffix = virtual[len(SKILLS_ROOT):]
        return suffix if suffix.startswith("/") else f"/{suffix}"

    def ls(self, path: str) -> LsResult:
        skill_sub = self._local_skill_subpath(path)
        if skill_sub is not None and self._skills_backend is not None:
            result = self._skills_backend.ls(skill_sub)
            if result.entries is not None:
                prefixed: list[FileInfo] = []
                for entry in result.entries:
                    item = dict(entry)
                    raw_p = str(item.get("path") or "")
                    item["path"] = f"{SKILLS_ROOT}/{raw_p.lstrip('/')}" if raw_p else SKILLS_ROOT
                    prefixed.append(cast(FileInfo, item))
                return LsResult(entries=prefixed)
            return result
        res = self._fs_call("ls", {"path": path})
        if res.get("error"):
            return LsResult(error=str(res["error"]), entries=None)
        return LsResult(entries=cast(list[FileInfo], list(res.get("entries") or [])))

    async def als(self, path: str) -> LsResult:
        return await asyncio.to_thread(self.ls, path)

    def read(self, file_path: str, offset: int = 0, limit: int = 2000) -> ReadResult:
        skill_sub = self._local_skill_subpath(file_path)
        if skill_sub is not None and self._skills_backend is not None:
            return self._skills_backend.read(skill_sub, offset=offset, limit=limit)
        res = self._fs_call("read", {"path": file_path, "offset": offset, "limit": limit})
        if res.get("error"):
            return ReadResult(error=str(res["error"]))
        file_data = cast(FileData, res.get("file_data") or {"content": "", "encoding": "utf-8"})
        if res.get("no_lines_requested"):
            return ReadResult(file_data=file_data, no_lines_requested=True)
        return ReadResult(
            file_data=file_data,
            total_lines=res.get("total_lines"),
            start_line=res.get("start_line"),
            end_line=res.get("end_line"),
            next_offset=res.get("next_offset"),
        )

    async def aread(self, file_path: str, offset: int = 0, limit: int = 2000) -> ReadResult:
        return await asyncio.to_thread(self.read, file_path, offset, limit)

    def write(self, file_path: str, content: str) -> WriteResult:
        res = self._fs_call("write", {"path": file_path, "content": content})
        if res.get("error"):
            return WriteResult(error=str(res["error"]))
        return WriteResult(path=str(res.get("path") or file_path))

    async def awrite(self, file_path: str, content: str) -> WriteResult:
        return await asyncio.to_thread(self.write, file_path, content)

    def edit(
        self,
        file_path: str,
        old_string: str,
        new_string: str,
        replace_all: bool = False,
    ) -> EditResult:
        res = self._fs_call(
            "edit",
            {
                "path": file_path,
                "old_string": old_string,
                "new_string": new_string,
                "replace_all": replace_all,
            },
        )
        if res.get("error"):
            return EditResult(error=str(res["error"]))
        occurrences = int(res.get("occurrences") or 0)
        start_lines = tuple(int(n) for n in (res.get("start_lines") or ()))
        if start_lines:
            record_edit_position(start_lines=start_lines, occurrences=occurrences)
        return EditResult(path=str(res.get("path") or file_path), occurrences=occurrences)

    async def aedit(
        self,
        file_path: str,
        old_string: str,
        new_string: str,
        replace_all: bool = False,
    ) -> EditResult:
        return await asyncio.to_thread(self.edit, file_path, old_string, new_string, replace_all)

    def edit_batch(self, file_path: str, ops: Sequence[EditOp]) -> BatchEditResult:
        res = self._fs_call(
            "edit_batch",
            {
                "path": file_path,
                "ops": [
                    {
                        "old_string": op.old_string,
                        "new_string": op.new_string,
                        "replace_all": bool(op.replace_all),
                    }
                    for op in ops
                ],
            },
        )
        if res.get("error"):
            return BatchEditResult(
                error=str(res["error"]),
                failed_index=res.get("failed_index"),
            )
        outcomes = tuple(
            EditOpOutcome(
                occurrences=int(item.get("occurrences") or 0),
                start_lines=tuple(int(n) for n in (item.get("start_lines") or ())),
            )
            for item in (res.get("outcomes") or ())
        )
        return BatchEditResult(path=str(res.get("path") or file_path), outcomes=outcomes)

    async def aedit_batch(self, file_path: str, ops: Sequence[EditOp]) -> BatchEditResult:
        return await asyncio.to_thread(self.edit_batch, file_path, ops)

    def delete(self, file_path: str) -> DeleteResult:
        res = self._fs_call("delete", {"path": file_path})
        if res.get("error"):
            return DeleteResult(error=str(res["error"]))
        return DeleteResult(path=str(res.get("path") or file_path))

    async def adelete(self, file_path: str) -> DeleteResult:
        return await asyncio.to_thread(self.delete, file_path)

    def glob(self, pattern: str, path: str | None = None) -> GlobResult:
        res = self._fs_call("glob", {"pattern": pattern, "path": path}, timeout=20.0)
        if res.get("error"):
            return GlobResult(error=str(res["error"]), matches=None)
        return GlobResult(
            matches=cast(list[FileInfo], list(res.get("matches") or [])),
            truncated=bool(res.get("truncated")),
            truncation_reason=res.get("truncation_reason"),
        )

    async def aglob(self, pattern: str, path: str | None = None) -> GlobResult:
        return await asyncio.to_thread(self.glob, pattern, path)

    def grep(
        self,
        pattern: str,
        path: str | None = None,
        glob: str | None = None,
        *,
        max_count: int | None = None,
    ) -> GrepResult:
        res = self._fs_call(
            "grep",
            {"pattern": pattern, "path": path, "glob": glob, "max_count": max_count},
            timeout=20.0,
        )
        if res.get("error"):
            return GrepResult(error=str(res["error"]), matches=None)
        return GrepResult(
            matches=cast(list[GrepMatch], list(res.get("matches") or [])),
            truncated=bool(res.get("truncated")),
        )

    async def agrep(
        self,
        pattern: str,
        path: str | None = None,
        glob: str | None = None,
        *,
        max_count: int | None = None,
    ) -> GrepResult:
        return await asyncio.to_thread(self.grep, pattern, path, glob, max_count=max_count)

    def upload_files(self, files: list[tuple[str, bytes]]) -> list[FileUploadResponse]:
        responses: list[FileUploadResponse] = []
        for path, content in files:
            try:
                text = content.decode("utf-8")
            except UnicodeDecodeError:
                responses.append(FileUploadResponse(path=path, error="binary content requires ssh_upload"))
                continue
            res = self.write(path, text)
            responses.append(FileUploadResponse(path=path, error=res.error))
        return responses

    def download_files(self, paths: list[str]) -> list[FileDownloadResponse]:
        responses: list[FileDownloadResponse] = []
        for path in paths:
            res = self._fs_call("read_bytes", {"path": path}, timeout=20.0)
            if res.get("error") or not isinstance(res.get("content_b64"), str):
                responses.append(FileDownloadResponse(path=path, content=None, error=res.get("error") or "file_not_found"))
                continue
            try:
                raw_bytes = base64.b64decode(res["content_b64"].encode("ascii"))
            except (ValueError, UnicodeEncodeError):
                responses.append(FileDownloadResponse(path=path, content=None, error="invalid binary payload"))
                continue
            responses.append(FileDownloadResponse(path=path, content=raw_bytes))
        return responses

    # ---- Controlled Local <-> Remote SFTP Transfer ----

    def _validate_local_transfer_path(self, raw_local: str, *, for_write: bool) -> Path:
        text = str(raw_local or "").strip()
        if not text or "\x00" in text or "\n" in text or "\r" in text:
            raise ValueError("Invalid local path")
        candidate = Path(text).expanduser()
        if not candidate.is_absolute():
            candidate = self.local_workspace / candidate
        resolved = candidate.resolve()
        for protected in self.protected_local_paths:
            if resolved == protected or resolved.is_relative_to(protected):
                raise PermissionError(f"Permission denied: local path is protected ({protected})")
        if resolved != self.local_workspace and not resolved.is_relative_to(self.local_workspace):
            raise PermissionError(f"Permission denied: local transfer path must stay under {self.local_workspace}")
        if for_write and candidate.is_symlink():
            raise PermissionError(f"Refusing to overwrite local symlink: {candidate}")
        return resolved

    @staticmethod
    def _validate_remote_path_syntax(raw_remote: str) -> str:
        text = str(raw_remote or "").strip()
        if not text or "\x00" in text or "\n" in text or "\r" in text:
            raise ValueError("Invalid remote path")
        return text

    @staticmethod
    def _raise_remote_fs_error(error_text: str) -> None:
        lower = error_text.lower()
        if "permission denied" in lower or "refusing to" in lower or "escaped target" in lower:
            raise PermissionError(error_text)
        if "is a directory" in lower:
            raise IsADirectoryError(error_text)
        if "not found" in lower:
            raise FileNotFoundError(error_text)
        if "disconnected" in lower or "dropped after sending" in lower:
            raise SSHDisconnectedError(error_text)
        raise SSHError(error_text)

    def upload_local_file(self, local_path: str, remote_path: str, *, max_bytes: int = MAX_TRANSFER_BYTES) -> dict[str, Any]:
        self._ensure_connected(allow_reconnect=True)
        resolved_local = self._validate_local_transfer_path(local_path, for_write=False)
        raw_remote = self._validate_remote_path_syntax(remote_path)
        prep = self._fs_call("prepare_upload", {"path": raw_remote})
        if prep.get("error"):
            self._raise_remote_fs_error(str(prep["error"]))
        target_remote = str(prep.get("path") or raw_remote)
        temp_remote = str(prep.get("temp_path") or "")
        if not temp_remote:
            raise SSHError("Remote worker failed to allocate staged upload path")
        try:
            size = self.connection.upload_file(resolved_local, temp_remote, max_bytes=max_bytes)
            commit = self._fs_call("commit_upload", {"path": target_remote, "temp_path": temp_remote})
            if commit.get("error"):
                self._raise_remote_fs_error(str(commit["error"]))
            final_remote = str(commit.get("path") or target_remote)
            return {"local_path": str(resolved_local), "remote_path": final_remote, "bytes": size}
        except BaseException:
            try:
                if not self.disconnected:
                    self._fs_call("abort_upload", {"temp_path": temp_remote}, timeout=5.0)
            except Exception:  # noqa: BLE001
                pass
            raise

    def download_remote_file(self, remote_path: str, local_path: str, *, max_bytes: int = MAX_TRANSFER_BYTES) -> dict[str, Any]:
        self._ensure_connected(allow_reconnect=True)
        raw_remote = self._validate_remote_path_syntax(remote_path)
        resolved_local = self._validate_local_transfer_path(local_path, for_write=True)
        stat_res = self._fs_call("stat", {"path": raw_remote})
        if stat_res.get("error"):
            self._raise_remote_fs_error(str(stat_res["error"]))
        canonical_remote = str(stat_res.get("path") or raw_remote)
        if stat_res.get("is_dir"):
            raise IsADirectoryError(f"Remote path is a directory: {canonical_remote}")
        if int(stat_res.get("size") or 0) > max_bytes:
            raise ValueError(f"Remote file exceeds transfer limit ({stat_res['size']} > {max_bytes} bytes)")
        size = self.connection.download_file(canonical_remote, resolved_local, max_bytes=max_bytes)
        return {"remote_path": canonical_remote, "local_path": str(resolved_local), "bytes": size}

    # ---- Companion Telemetry, Git & Talk To Companion ----

    def _service_from_dict(self, row: dict[str, Any], forwards_by_remote: dict[int, tuple[int, ...]]) -> Service:
        ports = tuple(int(p) for p in (row.get("ports") or ()))
        fwd_pairs: list[tuple[int, int]] = []
        for rport in ports:
            for lport in forwards_by_remote.get(rport, ()):
                fwd_pairs.append((lport, rport))
        host_pid = int(row.get("host_pid") or 0)
        started = str(row.get("started") or "0")
        root_pid = int(row.get("root_pid") or host_pid)
        root_started = str(row.get("root_started") or started)
        external = bool(row.get("external"))
        key_prefix = f"{self.target_key}:ext" if external else self.target_key
        return Service(
            host_pid=host_pid,
            started=started,
            pid=int(row.get("pid") or host_pid),
            name=str(row.get("name") or "process"),
            sandbox=False,
            ports=ports,
            target=self.target_key,
            forwarded_ports=tuple(fwd_pairs),
            proc_count=max(1, int(row.get("proc_count") or 1)),
            cpu_pct=float(row["cpu_pct"]) if row.get("cpu_pct") is not None else None,
            ram_bytes=int(row["ram_bytes"]) if row.get("ram_bytes") is not None else None,
            ram_pct=float(row["ram_pct"]) if row.get("ram_pct") is not None else None,
            gpu_pct=int(row["gpu_pct"]) if row.get("gpu_pct") is not None else None,
            vram_bytes=int(row["vram_bytes"]) if row.get("vram_bytes") is not None else None,
            vram_total_bytes=int(row["vram_total_bytes"]) if row.get("vram_total_bytes") is not None else None,
            io_read_bps=float(row["io_read_bps"]) if row.get("io_read_bps") is not None else None,
            io_write_bps=float(row["io_write_bps"]) if row.get("io_write_bps") is not None else None,
            io_read_total=int(row["io_read_total"]) if row.get("io_read_total") is not None else None,
            io_write_total=int(row["io_write_total"]) if row.get("io_write_total") is not None else None,
            external=external,
            watch_key=f"{key_prefix}:{root_pid}:{root_started}",
        )

    def _forwards_by_remote_port(self) -> dict[int, tuple[int, ...]]:
        mapping: dict[int, list[int]] = {}
        for local_port, remote_port in self.connection.list_forwards().items():
            mapping.setdefault(remote_port, []).append(local_port)
        return {rport: tuple(sorted(lports)) for rport, lports in mapping.items()}

    def sample_telemetry(
        self,
        *,
        watches: Sequence[str] = (),
        timeout: float = 1.5,
    ) -> RemoteTelemetrySnapshot:
        """Non-blocking single-in-flight remote resource + service sample for Companion."""
        if self.disconnected or (not self._custom_pool and not self.connection.is_alive()):
            self.mark_disconnected(self.disconnect_reason or "connection lost")
            return RemoteTelemetrySnapshot((None, None, None, None), None, (), connected=False)
        if not self._telemetry_in_flight.acquire(blocking=False):
            return RemoteTelemetrySnapshot((None, None, None, None), None, (), connected=True, busy=True)
        try:
            payload = {"watches": list(watches)} if watches else {}
            reply = self._rpc("telemetry", payload, timeout=timeout, allow_reconnect=False, idempotent=True)
            if not reply.get("ok"):
                return RemoteTelemetrySnapshot((None, None, None, None), None, (), connected=not self.disconnected)
            data = dict(reply.get("result") or {})
            if data.get("busy"):
                return RemoteTelemetrySnapshot((None, None, None, None), None, (), connected=True, busy=True)
            raw_metrics = list(data.get("metrics") or [None, None, None, None])
            while len(raw_metrics) < 4:
                raw_metrics.append(None)
            metrics = (raw_metrics[0], raw_metrics[1], raw_metrics[2], raw_metrics[3])
            fwd_map = self._forwards_by_remote_port()
            rows = tuple(
                self._service_from_dict(item, fwd_map)
                for item in (data.get("services") or ())
                if isinstance(item, dict)
            )
            return RemoteTelemetrySnapshot(
                metrics=metrics,
                disk_bytes=data.get("disk_bytes"),
                services=rows,
                connected=True,
            )
        except (SSHDisconnectedError, TimeoutError, SSHError):
            return RemoteTelemetrySnapshot((None, None, None, None), None, (), connected=not self.disconnected)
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
        code = int(data.get("returncode") or 0)
        stdout = str(data.get("stdout") or "")
        stderr = str(data.get("stderr") or "")
        if code == 0:
            return parse_status(stdout)
        if "not a git repository" in stderr.lower():
            return GitSummary()
        if code == 124:
            return GitSummary(error="git timeout")
        if code == 127:
            return GitSummary(error="git unavailable")
        return GitSummary(error="git error")

    def remote_repository_read(
        self,
        path: str,
        start: int = 1,
        limit: int = 50,
        *,
        secrets: Sequence[SecretRef] = (),
        timeout: float = 4.0,
    ) -> str:
        try:
            reply = self._rpc(
                "repo_query",
                {"kind": "read", "path": path, "start": start, "limit": limit},
                timeout=timeout,
                allow_reconnect=False,
                idempotent=True,
            )
            if not reply.get("ok"):
                return "File unavailable."
            text = str((reply.get("result") or {}).get("text") or "File unavailable.")
            return redact_diagnostic_text(text, secrets) if secrets else text
        except (SSHDisconnectedError, TimeoutError, SSHError):
            return "Remote SSH host unavailable."

    def remote_repository_search(
        self,
        term: str,
        *,
        directory: str = "",
        paths_only: bool = False,
        secrets: Sequence[SecretRef] = (),
        timeout: float = 4.0,
    ) -> str:
        try:
            reply = self._rpc(
                "repo_query",
                {"kind": "search", "term": term, "directory": directory, "paths_only": paths_only},
                timeout=timeout,
                allow_reconnect=False,
                idempotent=True,
            )
            if not reply.get("ok"):
                return "Remote source search unavailable."
            text = str((reply.get("result") or {}).get("text") or "No match in the inspected source.")
            return redact_diagnostic_text(text, secrets) if secrets else text
        except (SSHDisconnectedError, TimeoutError, SSHError):
            return "Remote SSH host unavailable."

    def target_header(self) -> tuple[str, str]:
        """Return (runtime_label, distribution_label) for the Companion header."""
        state = "DISCONNECTED" if self.disconnected else self.profile.alias
        distro = str(self.remote_info.get("distribution") or self.remote_info.get("os_name") or "").strip()
        if self.disconnected:
            return f"SSH·{self.profile.alias} [OFFLINE]", distro
        return f"SSH·{state}", distro

    def environment_snapshot(self, permission: PermissionMode) -> EnvironmentSnapshot:
        """Build an honest EnvironmentSnapshot for the remote SSH host (no bwrap)."""
        info = self.remote_info
        forwards = self.connection.list_forwards()
        fwd_summary = (
            ",".join(f"127.0.0.1:{lp}->remote:{rp}" for lp, rp in forwards.items())
            if forwards else "none"
        )
        return EnvironmentSnapshot(
            os_name=str(info.get("os_name") or "unknown"),
            kernel=str(info.get("kernel") or "unknown"),
            runtime=f"SSH ({self.profile.alias}, {self.profile.display_target()})",
            architecture=str(info.get("arch") or "unknown"),
            user=str(info.get("user") or self.profile.user or "unknown"),
            uid=str(info.get("uid") or "unknown"),
            gid=str(info.get("gid") or "unknown"),
            root=str(info.get("root") or "unknown"),
            workspace=self.workspace_root,
            git_repository=str(info.get("git_repository") or "unknown"),
            sandbox_mode=f"remote-ssh ({self.scope}, no local bwrap sandbox)",
            home=str(info.get("home") or "unknown"),
            home_storage="remote-host",
            tmp=str(info.get("tmp") or "/tmp"),
            fs_system="remote-host-permissions",
            extra_mounts=f"forwards={fwd_summary}",
            agent_config="local-host-only",
            agent_install="",
            shell=str(info.get("shell") or "/bin/sh"),
            permission=permission.value,
            network="remote-host-network",
        )

    def close(self, *, stop_services: bool = False) -> dict[str, Any]:
        result: dict[str, Any] = {"stopped_services": [], "remaining_services": []}
        if stop_services and not self.disconnected:
            stopped = self.stop_remote_services()
            result["stopped_services"] = list(stopped.get("stopped") or [])
            result["remaining_services"] = list(stopped.get("remaining") or [])
        try:
            self.pool.shutdown("ssh disconnected")
        except Exception:  # noqa: BLE001
            pass
        if not self._custom_pool:
            self.connection.close()
        self.disconnected = True
        self.disconnect_reason = "disconnected"
        return result
