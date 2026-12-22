"""Authorized file routing and atomic publication of access policies."""

from __future__ import annotations

import asyncio
from collections.abc import Sequence
from dataclasses import dataclass, replace
from datetime import datetime
import logging
import os
from pathlib import Path, PurePosixPath
import stat
from typing import Any, cast

from deepagents.backends import CompositeBackend, FilesystemBackend
from deepagents.backends.protocol import (
    BackendProtocol,
    DeleteResult,
    EditResult,
    ExecuteResponse,
    FileDownloadResponse,
    FileInfo,
    FileUploadResponse,
    GlobResult,
    GrepResult,
    LsResult,
    ReadResult,
    SandboxBackendProtocol,
    WriteResult,
)
from deepagents.backends.utils import InvalidGlobPatternError, compile_grep_include_glob

from agent.core.path_rules import atomic_write_beneath, open_file_beneath
from agent.execution.layout import (
    CONFIG_DENIED,
    INSTALL_READ_ONLY,
    _MountPoint,
    _component_within,
    _is_within,
    _mount_points,
    _resolved_protected_files,
    _validate_config,
    _validated_skills_dir,
    agent_install_paths,
    sandbox_config_dir,
    sandbox_environment,
    sandbox_runtime_dir,
)
from agent.execution.mutations import (
    BatchEditResult,
    EditOp,
    apply_edit_batch,
    match_start_lines,
    path_mutation_lock,
    record_edit_position,
)
from agent.execution.policy import SandboxConfig, SandboxMode, sandbox_workspace_root
from agent.execution.ports import InteractiveExecutionBackend, ManagedExecutor, interactive_backend
from agent.execution.types import SANDBOX_ROOT, SKILLS_ROOT

LOG = logging.getLogger(__name__)
_PATH_ESCAPE = "Permission denied: path escapes its authorized mount"
_MOUNT_DELETE = "Permission denied: cannot delete a sandbox mount point"
_match_start_lines = match_start_lines


def _write_in_place_beneath(root: Path, rel_parts: Sequence[str], data: bytes) -> None:
    fd = open_file_beneath(root, rel_parts, flags=os.O_WRONLY | os.O_CREAT | os.O_TRUNC, create_parents=True)
    try:
        view, written = memoryview(data), 0
        while written < len(view):
            written += os.write(fd, view[written:])
    finally:
        os.close(fd)


def filesystem_edit_batch(
    backend: FilesystemBackend, file_path: str, ops: Sequence[EditOp], *, preserve_inode: bool = False,
) -> BatchEditResult:
    try:
        resolved_path = backend._resolve_path(file_path)
    except (OSError, RuntimeError) as exc:
        return BatchEditResult(error=f"Error editing file '{file_path}': {exc}")
    root = backend.cwd.resolve()
    with path_mutation_lock(f"host:{resolved_path}"):
        try:
            try:
                rel_parts = resolved_path.relative_to(root).parts
            except ValueError:
                return BatchEditResult(error=f"Error editing file '{file_path}': path escapes root")
            if not rel_parts:
                return BatchEditResult(error=f"Error: File '{file_path}' not found")
            try:
                fd = open_file_beneath(root, rel_parts, flags=os.O_RDONLY | getattr(os, "O_NONBLOCK", 0))
            except FileNotFoundError:
                return BatchEditResult(error=f"Error: File '{file_path}' not found")
            try:
                if not stat.S_ISREG(os.fstat(fd).st_mode):
                    os.close(fd)
                    return BatchEditResult(error=f"Error: File '{file_path}' not found")
            except BaseException:
                os.close(fd)
                raise
            with os.fdopen(fd, "r", encoding="utf-8") as handle:
                content = handle.read()
            merged = apply_edit_batch(content, ops)
            if isinstance(merged[0], int):
                return BatchEditResult(error=merged[1], failed_index=merged[0])
            encoded = merged[0].encode("utf-8")
            if preserve_inode:
                _write_in_place_beneath(root, rel_parts, encoded)
            else:
                atomic_write_beneath(root, rel_parts, encoded, create_parents=False, allow_overwrite=True)
            return BatchEditResult(path=file_path, outcomes=merged[1])
        except (OSError, UnicodeDecodeError, UnicodeEncodeError) as exc:
            return BatchEditResult(error=f"Error editing file '{file_path}': {exc}")


class LineNumberedFilesystemBackend(FilesystemBackend):
    def __init__(self, *args: Any, preserve_inode: bool = False, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self._preserve_inode = preserve_inode

    def write(self, file_path: str, content: str) -> WriteResult:
        try:
            resolved_path = self._resolve_path(file_path)
        except (OSError, RuntimeError) as exc:
            return WriteResult(error=f"Error writing file '{file_path}': {exc}")
        root = self.cwd.resolve()
        try:
            rel_parts = resolved_path.relative_to(root).parts
        except ValueError:
            return WriteResult(error=f"Error writing file '{file_path}': path escapes root")
        if not rel_parts:
            return WriteResult(error=f"Error writing file '{file_path}': target is root directory")
        with path_mutation_lock(f"host:{resolved_path}"):
            try:
                encoded = content.encode("utf-8")
                if self._preserve_inode:
                    _write_in_place_beneath(root, rel_parts, encoded)
                else:
                    atomic_write_beneath(root, rel_parts, encoded, create_parents=True, allow_overwrite=True)
                return WriteResult(path=file_path)
            except (OSError, UnicodeEncodeError) as exc:
                return WriteResult(error=f"Error writing file '{file_path}': {exc}")

    def edit(self, file_path: str, old_string: str, new_string: str, replace_all: bool = False) -> EditResult:
        batch = filesystem_edit_batch(self, file_path, (EditOp(old_string, new_string, replace_all),), preserve_inode=self._preserve_inode)
        if batch.error is not None:
            return EditResult(error=batch.error)
        out = batch.outcomes[0]
        record_edit_position(start_lines=out.start_lines, occurrences=out.occurrences)
        return EditResult(path=file_path, occurrences=out.occurrences)

    def edit_batch(self, file_path: str, ops: Sequence[EditOp]) -> BatchEditResult:
        return filesystem_edit_batch(self, file_path, ops, preserve_inode=self._preserve_inode)

    async def aedit_batch(self, file_path: str, ops: Sequence[EditOp]) -> BatchEditResult:
        return await asyncio.to_thread(self.edit_batch, file_path, ops)


def _permission_denied(directories: tuple[str, ...], files: tuple[str, ...] = ()) -> str:
    roots = list(dict.fromkeys((*directories, *sorted(set(files) - set(directories))))) or [SANDBOX_ROOT]
    listing = roots[0] if len(roots) == 1 else (f"{roots[0]} or {roots[1]}" if len(roots) == 2 else ", ".join(roots[:-1]) + f", or {roots[-1]}")
    return f"Permission denied: paths must be under {listing}"


def _glob_literal_directory(pattern: str) -> str | None:
    if not pattern.startswith("/"):
        return None
    literal: list[str] = []
    for part in pattern.split("/")[1:]:
        if part == "" or any(ch in part for ch in "*?["):
            break
        literal.append(part)
    return "/" + "/".join(literal) if literal else "/"


def _host_contains(root: Path, path: Path) -> bool:
    return path == root or path.is_relative_to(root)


def _unfollowed_host_path(backend: BackendProtocol, key: str) -> tuple[Path, Path, bool]:
    vpath = key if key.startswith("/") else f"/{key}"
    if len(vpath) > 1:
        vpath = vpath.rstrip("/") or "/"
    if ".." in vpath.split("/") or "\x00" in vpath or vpath.startswith("/~"):
        raise ValueError("Permission denied: invalid virtual path")
    if vpath in {"/", ""}:
        return backend.cwd, backend.cwd, backend.cwd.is_symlink()
    parent_virtual, name = vpath.rsplit("/", 1)
    if name in {"", ".", ".."}:
        raise ValueError("Permission denied: invalid virtual path")
    parent = backend._resolve_path(parent_virtual or "/")
    candidate = parent / name
    return parent, candidate, candidate.is_symlink()


class _DeniedBackend(BackendProtocol):
    denies_mutation = True

    def __init__(self, error: str = CONFIG_DENIED) -> None:
        self.denied = self.mutation_error = error

    def ls(self, path: str) -> LsResult:
        return LsResult(error=self.denied, entries=None)

    def read(self, file_path: str, offset: int = 0, limit: int = 2000) -> ReadResult:
        return ReadResult(error=self.denied)

    def grep(self, pattern: str, path: str | None = None, glob: str | None = None, *, max_count: int | None = None) -> GrepResult:
        return GrepResult(error=self.denied)

    def glob(self, pattern: str, path: str | None = None) -> GlobResult:
        return GlobResult(error=self.denied, matches=None)

    def write(self, file_path: str, content: str) -> WriteResult:
        return WriteResult(error=self.denied)

    def edit(self, file_path: str, old_string: str, new_string: str, replace_all: bool = False) -> EditResult:
        return EditResult(error=self.denied)

    def edit_batch(self, file_path: str, ops: Sequence[EditOp]) -> BatchEditResult:
        return BatchEditResult(error=self.denied)

    def delete(self, file_path: str) -> DeleteResult:
        return DeleteResult(error=self.denied)

    def upload_files(self, files: list[tuple[str, bytes]]) -> list[FileUploadResponse]:
        return [FileUploadResponse(path=p, error=self.denied) for p, _ in files]

    def download_files(self, paths: list[str]) -> list[FileDownloadResponse]:
        return [FileDownloadResponse(path=p, error=self.denied) for p in paths]


class _OutsideWorkspaceBackend(_DeniedBackend):
    def __init__(self, directories: tuple[str, ...] = (SANDBOX_ROOT,), files: tuple[str, ...] = ()) -> None:
        self._directories, self._files = directories, files
        super().__init__(_permission_denied(directories, files))

    def _allows(self, path: str) -> bool:
        return any(_component_within(path, r) for r in self._directories) or (path.rstrip("/") or "/") in self._files

    def ls(self, path: str) -> LsResult:
        return LsResult(entries=[]) if path == "/" else LsResult(error=self.denied, entries=None)

    def grep(self, pattern: str, path: str | None = None, glob: str | None = None, *, max_count: int | None = None) -> GrepResult:
        return GrepResult(matches=[]) if path in (None, "/") or self._allows(path) else GrepResult(error=self.denied)

    def glob(self, pattern: str, path: str | None = None) -> GlobResult:
        if path not in (None, "/"):
            return GlobResult(matches=[]) if self._allows(path) else GlobResult(error=self.denied, matches=None)
        prefix = _glob_literal_directory(pattern)
        return GlobResult(matches=[]) if prefix in (None, "/") or self._allows(prefix) else GlobResult(error=self.denied, matches=None)


class _ReadOnlyFilesystemBackend(FilesystemBackend):
    denies_mutation = True

    def __init__(self, root: Path, *, reason: str) -> None:
        super().__init__(root_dir=root, virtual_mode=True, max_file_size_mb=10)
        self.mutation_error = f"Permission denied: {reason}"

    def write(self, file_path: str, content: str) -> WriteResult:
        return WriteResult(error=self.mutation_error)

    def edit(self, file_path: str, old_string: str, new_string: str, replace_all: bool = False) -> EditResult:
        return EditResult(error=self.mutation_error)

    def edit_batch(self, file_path: str, ops: Sequence[EditOp]) -> BatchEditResult:
        return BatchEditResult(error=self.mutation_error)

    def delete(self, file_path: str) -> DeleteResult:
        return DeleteResult(error=self.mutation_error)

    def upload_files(self, files: list[tuple[str, bytes]]) -> list[FileUploadResponse]:
        return [FileUploadResponse(path=p, error=self.mutation_error) for p, _ in files]


class _ExactFileBackend(BackendProtocol):
    _OUTSIDE = "Permission denied: path is outside the mounted file"
    mutation_error = "Permission denied: mount is read-only"

    def __init__(self, source: Path, *, read_only: bool) -> None:
        self.source, self.host_dir = source, source.parent
        self.cwd, self.filename, self.max_file_size_bytes = source.parent, source.name, 10 * 1024 * 1024
        self.denies_mutation = read_only
        self._files = LineNumberedFilesystemBackend(root_dir=self.host_dir, virtual_mode=True, max_file_size_mb=10, preserve_inode=True)
        self._virtual = f"/{self.filename}"

    def _exact(self, path: str) -> bool:
        return (path if path.startswith("/") else f"/{path}") == "/"

    def _mutation_error(self, path: str) -> str | None:
        return self.mutation_error if self.denies_mutation else (None if self._exact(path) else self._OUTSIDE)

    def _resolve_path(self, key: str) -> Path:
        if not self._exact(key):
            raise ValueError(self._OUTSIDE)
        return self._files._resolve_path(self._virtual)

    def ls(self, path: str) -> LsResult:
        return LsResult(error=f"Path '{path}': not_a_directory" if self._exact(path) else self._OUTSIDE, entries=None)

    def read(self, file_path: str, offset: int = 0, limit: int = 2000) -> ReadResult:
        return self._files.read(self._virtual, offset=offset, limit=limit) if self._exact(file_path) else ReadResult(error=self._OUTSIDE)

    def grep(self, pattern: str, path: str | None = None, glob: str | None = None, *, max_count: int | None = None) -> GrepResult:
        return self._files.grep(pattern, self._virtual, glob, max_count=max_count) if path in (None, "/", self._virtual) else GrepResult(error=self._OUTSIDE)

    def glob(self, pattern: str, path: str | None = None) -> GlobResult:
        return GlobResult(matches=[])

    def write(self, file_path: str, content: str) -> WriteResult:
        return WriteResult(error=err) if (err := self._mutation_error(file_path)) else self._files.write(self._virtual, content)

    def edit(self, file_path: str, old_string: str, new_string: str, replace_all: bool = False) -> EditResult:
        return EditResult(error=err) if (err := self._mutation_error(file_path)) else self._files.edit(self._virtual, old_string, new_string, replace_all=replace_all)

    def edit_batch(self, file_path: str, ops: Sequence[EditOp]) -> BatchEditResult:
        return BatchEditResult(error=err) if (err := self._mutation_error(file_path)) else self._files.edit_batch(self._virtual, ops)

    def delete(self, file_path: str) -> DeleteResult:
        return DeleteResult(error=_MOUNT_DELETE if self._exact(file_path) else self._OUTSIDE)

    def upload_files(self, files: list[tuple[str, bytes]]) -> list[FileUploadResponse]:
        return [FileUploadResponse(path=p, error=self._mutation_error(p) or self._files.upload_files([(self._virtual, c)])[0].error) for p, c in files]

    def download_files(self, paths: list[str]) -> list[FileDownloadResponse]:
        out: list[FileDownloadResponse] = []
        for p in paths:
            if not self._exact(p):
                out.append(FileDownloadResponse(path=p, error="permission_denied"))
            else:
                res = self._files.download_files([self._virtual])[0]
                out.append(FileDownloadResponse(path=p, content=res.content, error=res.error))
        return out


def _directory_backend(point: _MountPoint, executor: SandboxBackendProtocol) -> BackendProtocol:
    if point.virtual == sandbox_workspace_root(executor.config.workspace):
        return executor
    return _ReadOnlyFilesystemBackend(point.source, reason="mount is read-only") if point.read_only else LineNumberedFilesystemBackend(root_dir=point.source, virtual_mode=True, max_file_size_mb=10)


@dataclass(frozen=True)
class _RouteState:
    default: BackendProtocol
    routes: dict[str, BackendProtocol]
    points: tuple[_MountPoint, ...]
    files: dict[str, _MountPoint]
    directories: tuple[str, ...]
    hidden_roots: tuple[Path, ...]
    install_roots: tuple[Path, ...]


class WorkspaceCompositeBackend(CompositeBackend, SandboxBackendProtocol):
    def __init__(self, executor: SandboxBackendProtocol, *, skills_dir: Path | None) -> None:
        config = getattr(executor, "config", None)
        self.workspace_root = sandbox_workspace_root(config.workspace) if isinstance(config, SandboxConfig) else SANDBOX_ROOT
        self.executor, self.skills_dir = executor, skills_dir
        self._hidden_roots: tuple[Path, ...] = ()
        self._install_roots: tuple[Path, ...] = ()
        state = self._route_state()
        super().__init__(default=state.default, routes=state.routes, artifacts_root=f"{self.workspace_root}/.deepagents")
        self._publish_route_state(state)

    def apply_sandbox_mode(self, mode: SandboxMode) -> None:
        config = getattr(self.executor, "config", None)
        if not isinstance(config, SandboxConfig) or not isinstance(self.executor, ManagedExecutor):
            raise ValueError("Sandbox mode can only be changed for a Bubblewrap backend")
        updated = replace(config, mode=mode)
        _validate_config(updated)
        skills, env = _validated_skills_dir(updated.workspace), sandbox_environment(updated)
        state = self._route_state(config=updated, skills_dir=skills)
        try:
            self.executor.reconfigure(updated, skills, env)
        except Exception as exc:
            raise RuntimeError(f"sandbox mode was not changed; the current sandbox did not stop: {exc}") from exc
        self.skills_dir = skills
        self._publish_route_state(state)

    def _publish_route_state(self, state: _RouteState) -> None:
        self.default, self.routes = state.default, state.routes
        self.sorted_routes = sorted(state.routes.items(), key=lambda i: len(i[0]), reverse=True)
        self._mount_points, self._file_mounts, self._directory_roots = state.points, state.files, state.directories
        self._denied = getattr(state.default, "denied", CONFIG_DENIED)
        self._hidden_roots, self._install_roots = state.hidden_roots, state.install_roots

    def _route_state(self, config: SandboxConfig | None = None, skills_dir: Path | None = None) -> _RouteState:
        executor = self.executor
        config = getattr(executor, "config", None) if config is None else config
        skills_dir = self.skills_dir if skills_dir is None else skills_dir
        points = _mount_points(config, skills_dir) if isinstance(config, SandboxConfig) else ()
        expose = isinstance(executor, ManagedExecutor)
        full_access = expose and isinstance(config, SandboxConfig) and config.mode == "full-access"
        routes: dict[str, BackendProtocol] = {}
        dirs: list[str] = []
        files: dict[str, _MountPoint] = {}
        active_points = points if expose else tuple(p for p in points if p.virtual in {self.workspace_root, SKILLS_ROOT})
        if expose:
            for p in active_points:
                if p.is_file:
                    files[p.virtual] = p
                    routes[p.virtual + "/"] = _ExactFileBackend(p.source, read_only=p.read_only)
                else:
                    dirs.append(p.virtual)
                    routes[p.virtual + "/"] = _directory_backend(p, executor)
        else:
            routes[f"{self.workspace_root}/"] = executor
            dirs.append(self.workspace_root)
            if skills_dir is not None:
                routes[f"{SKILLS_ROOT}/"] = FilesystemBackend(root_dir=skills_dir, virtual_mode=True, max_file_size_mb=10)
                dirs.append(SKILLS_ROOT)
        hidden_roots: tuple[Path, ...] = ()
        install_roots: tuple[Path, ...] = ()
        if full_access and isinstance(config, SandboxConfig):
            install_roots = agent_install_paths()
            cfg_dir = sandbox_config_dir(config)
            rt_dir = sandbox_runtime_dir(config)
            raw_hidden = [cfg_dir, *(p for p in config.protected_files if p.is_dir())]
            if not _is_within(cfg_dir, rt_dir):
                raw_hidden.append(rt_dir)
            hidden_roots = tuple(dict.fromkeys(raw_hidden))
            for root in install_roots:
                posix = root.as_posix()
                if root.is_dir():
                    routes[f"{posix}/"] = _ReadOnlyFilesystemBackend(root, reason=INSTALL_READ_ONLY)
                    dirs.append(posix)
                else:
                    routes[f"{posix}/"] = _ExactFileBackend(root, read_only=True)
                    files[posix] = _MountPoint(PurePosixPath(posix), root, True, True)
            denied = _DeniedBackend()
            for root in hidden_roots:
                routes[f"{root.as_posix()}/"] = denied
                dirs.append(root.as_posix())
            for path in _resolved_protected_files(config):
                if not path.is_dir():
                    posix = path.as_posix()
                    routes[f"{posix}/"] = denied
                    files[posix] = _MountPoint(PurePosixPath(posix), path, True, True)
            default: BackendProtocol = FilesystemBackend(root_dir=Path("/"), virtual_mode=True, max_file_size_mb=10)
        else:
            default = _OutsideWorkspaceBackend(tuple(dirs), tuple(files))
        return _RouteState(default, routes, active_points, files, tuple(dirs), hidden_roots, install_roots)

    def _covered_by_directory(self, dest: str) -> bool:
        return any(_component_within(dest, r) and dest.rstrip("/") != r.rstrip("/") for r in self._directory_roots)

    def _file_info(self, point: _MountPoint) -> FileInfo:
        info: FileInfo = {"path": point.virtual, "is_dir": False}
        try:
            st = point.source.lstat()
            info["size"], info["modified_at"] = int(st.st_size), datetime.fromtimestamp(st.st_mtime).isoformat()
        except OSError:
            pass
        return info

    def _present_ls(self, path: str, result: LsResult) -> LsResult:
        if path != "/" or result.error or not result.entries or not self._file_mounts:
            return result
        entries: list[FileInfo] = []
        for entry in result.entries:
            route = str(entry.get("path", "")).rstrip("/")
            if (point := self._file_mounts.get(route)) is None:
                entries.append(cast(FileInfo, dict(entry)))
            elif not self._covered_by_directory(route):
                entries.append(self._file_info(point))
        entries.sort(key=lambda i: str(i.get("path", "")))
        return LsResult(entries=entries)

    def _is_entry_hidden(self, entry_path: str) -> bool:
        return self._full_access() and self._protection_error(entry_path, write=False) == CONFIG_DENIED

    def ls(self, path: str) -> LsResult:
        if self._full_access():
            if (path.rstrip("/") or "/") == "/":
                return self._ls_host_root()
            if (prot := self._protection_error(path, write=False)) is not None:
                return LsResult(error=prot, entries=None)
        try:
            result = super().ls(path)
        except ValueError:
            return LsResult(error=_PATH_ESCAPE, entries=None)
        presented = self._present_ls(path, result)
        if presented.error or not presented.entries or not self._full_access():
            return presented
        return LsResult(entries=[e for e in presented.entries if not self._is_entry_hidden(str(e.get("path", "")))])

    async def als(self, path: str) -> LsResult:
        return await asyncio.to_thread(self.ls, path)

    def grep(self, pattern: str, path: str | None = None, glob: str | None = None, *, max_count: int | None = None) -> GrepResult:
        if self._full_access() and path and (prot := self._protection_error(path, write=False)) is not None:
            return GrepResult(error=prot)
        try:
            result = super().grep(pattern, path, glob, **({"max_count": max_count} if max_count is not None else {}))
        except ValueError:
            return GrepResult(error=_PATH_ESCAPE)
        if result.error or not result.matches or not self._full_access():
            return result
        return GrepResult(matches=[m for m in result.matches if not self._is_entry_hidden(str(m.get("path", "")))])

    async def agrep(self, pattern: str, path: str | None = None, glob: str | None = None, *, max_count: int | None = None) -> GrepResult:
        return await asyncio.to_thread(self.grep, pattern, path, glob, max_count=max_count)

    def _file_relative(self, dest: str, path: str | None) -> str | None:
        if path in (None, "/"):
            return dest.lstrip("/")
        base = path.rstrip("/") or "/"
        if dest.rstrip("/") == base:
            return PurePosixPath(dest).name
        return dest[len(base) :].lstrip("/") if _component_within(dest, base) and dest.rstrip("/") != base else None

    def _uncovered_file_matches(self, pattern: str, path: str | None) -> list[FileInfo]:
        if not self._file_mounts:
            return []
        try:
            matcher = compile_grep_include_glob(pattern)
        except InvalidGlobPatternError:
            return []
        return [
            self._file_info(point)
            for dest, point in self._file_mounts.items()
            if not self._covered_by_directory(dest) and (rel := self._file_relative(dest, path)) is not None and matcher(rel)
        ]

    def glob(self, pattern: str, path: str | None = None) -> GlobResult:
        if self._full_access() and path and (prot := self._protection_error(path, write=False)) is not None:
            return GlobResult(error=prot, matches=None)
        try:
            result = super().glob(pattern, path)
        except ValueError:
            return GlobResult(error=_PATH_ESCAPE, matches=None)
        if result.error:
            return result
        extra = self._uncovered_file_matches(pattern, path)
        matches = [*(result.matches or []), *extra]
        if self._full_access() and matches:
            matches = [m for m in matches if not self._is_entry_hidden(str(m.get("path", "")))]
        if extra:
            matches.sort(key=lambda i: str(i.get("path", "")))
        return GlobResult(matches=matches, truncated=result.truncated, truncation_reason=result.truncation_reason)

    async def aglob(self, pattern: str, path: str | None = None) -> GlobResult:
        return await asyncio.to_thread(self.glob, pattern, path)

    def _route_point(self, file_path: str) -> _MountPoint | None:
        virtual = file_path if file_path.startswith("/") else f"/{file_path}"
        matches = [p for p in self._mount_points if _component_within(virtual, p.virtual)]
        return max(matches, key=lambda p: len(p.destination.parts)) if matches else None

    def _is_mount_virtual(self, file_path: str) -> bool:
        norm = (file_path if file_path.startswith("/") else f"/{file_path}").rstrip("/") or "/"
        return any((p.virtual.rstrip("/") or "/") == norm for p in self._mount_points)

    def _more_specific_mount(self, route: _MountPoint, host_path: Path) -> _MountPoint | None:
        nested = [
            p for p in self._mount_points
            if p.destination != route.destination and p.destination.is_relative_to(route.destination)
            and p.source != route.source and p.source.is_relative_to(route.source) and _host_contains(p.source, host_path)
        ]
        return max(nested, key=lambda p: (len(p.source.parts), len(p.destination.parts))) if nested else None

    def _full_access(self) -> bool:
        return isinstance(cfg := getattr(self.executor, "config", None), SandboxConfig) and cfg.mode == "full-access"

    def _ls_host_root(self) -> LsResult:
        result = self.default.ls("/")
        if result.error:
            return result
        entries = [cast(FileInfo, dict(e)) for e in (result.entries or ()) if not self._is_entry_hidden(str(e.get("path", "")))]
        seen = {str(e.get("path", "")).rstrip("/") or "/" for e in entries}
        hidden_txt = tuple(p.as_posix() for p in self._hidden_roots)
        for route in self.routes:
            prefix = route.rstrip("/") or "/"
            if prefix.count("/") == 1 and prefix not in seen and not any(_component_within(prefix, r) and prefix != r.rstrip("/") for r in hidden_txt):
                entries.append({"path": prefix, "is_dir": True, "size": 0, "modified_at": ""})
                seen.add(prefix)
        entries.sort(key=lambda i: str(i.get("path", "")))
        return LsResult(entries=entries)

    def _protection_error(self, file_path: str, *, write: bool) -> str | None:
        if not self._full_access():
            return None
        norm_v = os.path.normpath(file_path if file_path.startswith("/") else f"/{file_path}")
        try:
            backend, stripped = self._get_backend_and_key(norm_v)
            host = resolve(stripped) if (resolve := getattr(backend, "_resolve_path", None)) is not None else None
        except (ValueError, OSError):
            host = None
        if host is None:
            return CONFIG_DENIED if any(_component_within(norm_v, p.as_posix()) for p in self._hidden_roots) else None
        if self.skills_dir is not None and _component_within(norm_v, SKILLS_ROOT) and _is_within(self.skills_dir, host):
            return None
        if self._touches_hidden(host, write=write):
            return CONFIG_DENIED
        return INSTALL_READ_ONLY if (write and self._touches_install(host)) else None

    def _touches_hidden(self, host: Path, *, write: bool) -> bool:
        for root in self._hidden_roots:
            if _is_within(root, host) or (write and _is_within(host, root) and host != root):
                return True
        if isinstance(cfg := getattr(self.executor, "config", None), SandboxConfig):
            for path in _resolved_protected_files(cfg):
                if host == path or _is_within(path, host) or (write and _is_within(host, path) and host != path):
                    return True
        return False

    def _touches_install(self, host: Path) -> bool:
        return any(_is_within(r, host) or (_is_within(host, r) and host != r) for r in self._install_roots)

    def is_workspace_mutation(self, file_path: object) -> bool:
        if not isinstance(file_path, str) or not file_path.startswith(self.workspace_root + "/"):
            return False
        plan = self._mutation_plan(file_path)
        return isinstance(plan, tuple) and plan[0] is self.executor

    def _mutation_plan(self, file_path: str) -> tuple[BackendProtocol, str] | str:
        if (prot := self._protection_error(file_path, write=True)) is not None:
            return prot
        backend, stripped = self._get_backend_and_key(file_path)
        if (resolve := getattr(backend, "_resolve_path", None)) is None:
            return getattr(backend, "mutation_error", "Permission denied: mount is read-only") if getattr(backend, "denies_mutation", False) else (backend, stripped)
        try:
            host_path = resolve(stripped)
        except (ValueError, OSError):
            return _PATH_ESCAPE
        route = self._route_point(file_path)
        owner = self._more_specific_mount(route, host_path) if route is not None else None
        if owner is not None and owner.read_only:
            return getattr(self._get_backend_and_key(owner.virtual)[0], "mutation_error", "Permission denied: mount is read-only")
        if owner is not None:
            rel = host_path.relative_to(owner.source).as_posix()
            return self._get_backend_and_key(owner.virtual if rel in {"", "."} else f"{owner.virtual}/{rel}")
        return getattr(backend, "mutation_error", "Permission denied: mount is read-only") if getattr(backend, "denies_mutation", False) else (backend, stripped)

    def _deletion_removes_mount_source(self, host_path: Path) -> bool:
        try:
            real = host_path.resolve()
        except OSError:
            return True
        return any(p.source == real or p.source.is_relative_to(real) for p in self._mount_points)

    def read(self, file_path: str, offset: int = 0, limit: int = 2000) -> ReadResult:
        if (prot := self._protection_error(file_path, write=False)) is not None:
            return ReadResult(error=prot)
        try:
            return super().read(file_path, offset=offset, limit=limit)
        except ValueError:
            return ReadResult(error=_PATH_ESCAPE)

    async def aread(self, file_path: str, offset: int = 0, limit: int = 2000) -> ReadResult:
        return await asyncio.to_thread(self.read, file_path, offset, limit)

    def write(self, file_path: str, content: str) -> WriteResult:
        if isinstance(plan := self._mutation_plan(file_path), str):
            return WriteResult(error=plan)
        try:
            res = plan[0].write(plan[1], content)
        except ValueError:
            return WriteResult(error=_PATH_ESCAPE)
        if res.path is not None:
            res.path = file_path
        return res

    async def awrite(self, file_path: str, content: str) -> WriteResult:
        return await asyncio.to_thread(self.write, file_path, content)

    def edit(self, file_path: str, old_string: str, new_string: str, replace_all: bool = False) -> EditResult:
        if isinstance(plan := self._mutation_plan(file_path), str):
            return EditResult(error=plan)
        try:
            res = plan[0].edit(plan[1], old_string, new_string, replace_all=replace_all)
        except ValueError:
            return EditResult(error=_PATH_ESCAPE)
        if res.path is not None:
            res.path = file_path
        return res

    async def aedit(self, file_path: str, old_string: str, new_string: str, replace_all: bool = False) -> EditResult:
        return await asyncio.to_thread(self.edit, file_path, old_string, new_string, replace_all)

    def edit_batch(self, file_path: str, ops: Sequence[EditOp]) -> BatchEditResult:
        if isinstance(plan := self._mutation_plan(file_path), str):
            return BatchEditResult(error=plan)
        backend, stripped = plan
        try:
            if callable(fn := getattr(backend, "edit_batch", None)):
                res = fn(stripped, ops)
            elif isinstance(backend, FilesystemBackend):
                res = filesystem_edit_batch(backend, stripped, ops)
            else:
                return BatchEditResult(error=f"Error editing file '{file_path}': backend does not support atomic batch edits")
        except ValueError:
            return BatchEditResult(error=_PATH_ESCAPE)
        return replace(res, path=file_path) if res.path is not None else res

    async def aedit_batch(self, file_path: str, ops: Sequence[EditOp]) -> BatchEditResult:
        return await asyncio.to_thread(self.edit_batch, file_path, ops)

    def delete(self, file_path: str) -> DeleteResult:
        backend, stripped = self._get_backend_and_key(file_path)
        if getattr(backend, "_resolve_path", None) is None:
            if (prot := self._protection_error(file_path, write=True)) is not None:
                return DeleteResult(error=prot)
            if getattr(backend, "denies_mutation", False):
                return DeleteResult(error=getattr(backend, "mutation_error", "Permission denied: mount is read-only"))
            try:
                return backend.delete(stripped)
            except ValueError:
                return DeleteResult(error=_PATH_ESCAPE)
        if self._is_mount_virtual(file_path) or stripped in {"/", ""}:
            return DeleteResult(error=_MOUNT_DELETE)
        try:
            parent, host_path, is_link = _unfollowed_host_path(backend, stripped)
        except (ValueError, OSError):
            return DeleteResult(error=_PATH_ESCAPE)
        if self._full_access():
            if self._touches_hidden(parent, write=True):
                return DeleteResult(error=CONFIG_DENIED)
            if self._touches_install(parent):
                return DeleteResult(error=INSTALL_READ_ONLY)
            if not is_link and (prot := self._protection_error(file_path, write=True)) is not None:
                return DeleteResult(error=prot)
        route = self._route_point(file_path)
        owner = self._more_specific_mount(route, parent) if route is not None else None
        if owner is not None and owner.read_only:
            return DeleteResult(error=getattr(self._get_backend_and_key(owner.virtual)[0], "mutation_error", "Permission denied: mount is read-only"))
        if is_link:
            if getattr(backend, "denies_mutation", False):
                return DeleteResult(error=getattr(backend, "mutation_error", "Permission denied: mount is read-only"))
            try:
                parent_fd = os.open(host_path.parent, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
                try:
                    if not stat.S_ISLNK(os.lstat(host_path.name, dir_fd=parent_fd).st_mode):
                        return DeleteResult(error=f"Error deleting '{file_path}'")
                    os.unlink(host_path.name, dir_fd=parent_fd)
                finally:
                    os.close(parent_fd)
            except OSError:
                return DeleteResult(error=f"Error deleting '{file_path}'")
            return DeleteResult(path=file_path)
        if self._deletion_removes_mount_source(host_path):
            return DeleteResult(error=_MOUNT_DELETE)
        if getattr(backend, "denies_mutation", False):
            return DeleteResult(error=getattr(backend, "mutation_error", "Permission denied: mount is read-only"))
        try:
            res = backend.delete(stripped)
        except ValueError:
            return DeleteResult(error=_PATH_ESCAPE)
        if res.path is not None:
            res.path = file_path
        return res

    async def adelete(self, file_path: str) -> DeleteResult:
        return await asyncio.to_thread(self.delete, file_path)

    def upload_files(self, files: list[tuple[str, bytes]]) -> list[FileUploadResponse]:
        results: list[FileUploadResponse | None] = [None] * len(files)
        groups: dict[BackendProtocol, list[tuple[int, str, bytes, str]]] = {}
        for idx, (path, content) in enumerate(files):
            if isinstance(plan := self._mutation_plan(path), str):
                results[idx] = FileUploadResponse(path=path, error=plan)
            else:
                groups.setdefault(plan[0], []).append((idx, plan[1], content, path))
        for backend, batch in groups.items():
            try:
                resps = backend.upload_files([(s, c) for _, s, c, _ in batch])
            except ValueError:
                resps = [FileUploadResponse(path=s, error=_PATH_ESCAPE) for _, s, _, _ in batch]
            for (idx, _, _, orig), resp in zip(batch, resps, strict=True):
                results[idx] = FileUploadResponse(path=orig, error=resp.error)
        return [item or FileUploadResponse(path=files[i][0], error=self._denied) for i, item in enumerate(results)]

    def download_files(self, paths: list[str]) -> list[FileDownloadResponse]:
        responses: list[FileDownloadResponse | None] = [None] * len(paths)
        allowed: list[str] = []
        for idx, path in enumerate(paths):
            if (prot := self._protection_error(path, write=False)) is not None:
                responses[idx] = FileDownloadResponse(path=path, error=prot)
            else:
                allowed.append(path)
        if allowed:
            try:
                downloaded = super().download_files(allowed)
            except ValueError:
                downloaded = [FileDownloadResponse(path=p, error=_PATH_ESCAPE) for p in allowed]
            it = iter(downloaded)
            for idx in range(len(paths)):
                if responses[idx] is None:
                    responses[idx] = next(it)
        return [item or FileDownloadResponse(path=paths[i], error=self._denied) for i, item in enumerate(responses)]

    @property
    def id(self) -> str:
        return self.executor.id

    def _interactive_executor(self) -> InteractiveExecutionBackend | None:
        return interactive_backend(self.executor)

    @property
    def supports_interactive_execution(self) -> bool:
        return self._interactive_executor() is not None

    def _execute_kwargs(
        self, *, timeout: int | None, yield_time: float | None, stdin_mode: str, secret_refs: Sequence[str] | None,
    ) -> tuple[InteractiveExecutionBackend | None, dict[str, Any]]:
        if (ex := self._interactive_executor()) is not None:
            kwargs: dict[str, Any] = {"timeout": timeout, "yield_time": yield_time, "stdin_mode": stdin_mode}
            if secret_refs is not None:
                kwargs["secret_refs"] = secret_refs
            return ex, kwargs
        if yield_time is not None or stdin_mode != "none":
            raise NotImplementedError("Executor does not support interactive execution")
        if secret_refs:
            raise NotImplementedError("Executor does not support sandbox secret_refs injection")
        return None, {"timeout": timeout}

    def execute(
        self,
        command: str,
        *,
        timeout: int | None = None,
        yield_time: float | None = None,
        stdin_mode: str = "none",
        secret_refs: Sequence[str] | None = None,
    ) -> ExecuteResponse:
        ex, kwargs = self._execute_kwargs(timeout=timeout, yield_time=yield_time, stdin_mode=stdin_mode, secret_refs=secret_refs)
        return ex.execute(command, **kwargs) if ex is not None else self.executor.execute(command, **kwargs)

    async def aexecute(
        self,
        command: str,
        *,
        timeout: int | None = None,
        yield_time: float | None = None,
        stdin_mode: str = "none",
        secret_refs: Sequence[str] | None = None,
    ) -> ExecuteResponse:
        ex, kwargs = self._execute_kwargs(timeout=timeout, yield_time=yield_time, stdin_mode=stdin_mode, secret_refs=secret_refs)
        return await ex.aexecute(command, **kwargs) if ex is not None else await self.executor.aexecute(command, **kwargs)

    def write_stdin(self, execution_id: str, *, chars: str = "", yield_time: float = 1.0, action: str = "write", write_timeout: float = 15.0, thread_id: str | None = None) -> ExecuteResponse:
        if (ex := self._interactive_executor()) is None:
            raise NotImplementedError("Executor does not support write_stdin")
        return ex.write_stdin(execution_id, chars=chars, yield_time=yield_time, action=action, write_timeout=write_timeout, thread_id=thread_id)

    def execution_info(self, execution_id: str, *, thread_id: str | None = None) -> dict[str, object] | None:
        return ex.execution_info(execution_id, thread_id=thread_id) if (ex := self._interactive_executor()) is not None else None

    def execution_metadata(self, execution_id: str, *, thread_id: str | None = None) -> dict[str, object] | None:
        return ex.execution_metadata(execution_id, thread_id=thread_id) if (ex := self._interactive_executor()) is not None else None

    def execution_snapshots(self, thread_id: str) -> dict[str, dict[str, object]]:
        return ex.execution_snapshots(thread_id) if (ex := self._interactive_executor()) is not None else {}

    def cleanup_executions(self, thread_id: str, *, join_timeout: float = 2.0) -> int:
        return ex.cleanup_executions(thread_id, join_timeout=join_timeout) if (ex := self._interactive_executor()) is not None else 0

    def list_active_executions(self, thread_id: str) -> list[dict[str, object]]:
        return ex.list_active_executions(thread_id) if (ex := self._interactive_executor()) is not None else []

    def send_execution_input(self, execution_id: str, *, chars: str = "", action: str = "write", write_timeout: float = 15.0, thread_id: str | None = None) -> None:
        if (ex := self._interactive_executor()) is None:
            raise NotImplementedError("Executor does not support direct process input")
        ex.send_execution_input(execution_id, chars=chars, action=action, write_timeout=write_timeout, thread_id=thread_id)

    def resize_execution(self, execution_id: str, rows: int, cols: int, *, thread_id: str | None = None) -> None:
        if (ex := self._interactive_executor()) is not None:
            ex.resize_execution(execution_id, rows, cols, thread_id=thread_id)

    def set_secret_provider(self, sandbox_env_provider=None, redaction_provider=None, redaction_hold_hooks=None) -> None:
        if callable(fn := getattr(self.executor, "set_secret_provider", None)):
            fn(sandbox_env_provider, redaction_provider, redaction_hold_hooks)
