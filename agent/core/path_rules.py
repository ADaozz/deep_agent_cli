"""Pure path containment, env-name validation, and dir_fd traversal primitives (stdlib-only)."""

from __future__ import annotations

from collections.abc import Sequence
import errno
import os
from pathlib import Path
import re
import secrets
import stat

from agent.core.io_atomic import fsync_dir_fd

ENV_NAME = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")


def valid_env_name(value: object) -> bool:
    """Return True iff ``value`` is a valid POSIX shell/environment variable name."""
    return isinstance(value, str) and ENV_NAME.fullmatch(value) is not None


def is_within(root: Path, path: Path) -> bool:
    """Return True iff ``path`` equals ``root`` or lies beneath ``root``."""
    return path == root or path.is_relative_to(root)


def component_within(path: str, root: str) -> bool:
    """Match POSIX ``path`` to ``root`` on a path-component boundary.

    ``/workspace2`` is not inside ``/workspace``; every absolute path is inside ``/``.
    """
    normalized = path.rstrip("/") or "/"
    base = root.rstrip("/") or "/"
    if base == "/":
        return normalized.startswith("/")
    return normalized == base or normalized.startswith(base + "/")


def open_dir_beneath(
    root: Path,
    rel_parts: Sequence[str],
    *,
    create: bool = False,
    dir_mode: int = 0o755,
) -> int:
    """Traverse ``rel_parts`` beneath ``root`` stepwise using O_DIRECTORY | O_NOFOLLOW.

    Eliminates parent-directory symlink TOCTOU races between path validation and file access.
    Caller owns and must close the returned FD.
    """
    dir_flags = os.O_RDONLY | os.O_DIRECTORY | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_CLOEXEC", 0)
    fd = os.open(os.fspath(root), dir_flags)
    try:
        for part in rel_parts:
            if not part or part in (".", "..") or "/" in part or "\x00" in part:
                raise OSError(errno.EINVAL, f"Invalid path component: {part!r}")
            try:
                nxt = os.open(part, dir_flags, dir_fd=fd)
            except FileNotFoundError:
                if not create:
                    raise
                try:
                    os.mkdir(part, dir_mode, dir_fd=fd)
                except FileExistsError:
                    pass
                nxt = os.open(part, dir_flags, dir_fd=fd)
            os.close(fd)
            fd = nxt
        return fd
    except Exception:
        os.close(fd)
        raise


def open_file_beneath(
    root: Path,
    rel_parts: Sequence[str],
    *,
    flags: int,
    mode: int = 0o644,
    create_parents: bool = False,
) -> int:
    """Open a final file component beneath ``root`` without following symlinks in any segment."""
    if not rel_parts:
        raise OSError(errno.EISDIR, "Empty relative file path")
    leaf = rel_parts[-1]
    if not leaf or leaf in (".", "..") or "/" in leaf or "\x00" in leaf:
        raise OSError(errno.EINVAL, f"Invalid file component: {leaf!r}")
    parent_fd = open_dir_beneath(root, rel_parts[:-1], create=create_parents)
    try:
        open_flags = flags | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_CLOEXEC", 0)
        return os.open(leaf, open_flags, mode, dir_fd=parent_fd)
    finally:
        os.close(parent_fd)


def atomic_write_beneath(
    root: Path,
    rel_parts: Sequence[str],
    data: bytes,
    *,
    mode: int | None = None,
    create_parents: bool = False,
    allow_overwrite: bool = True,
) -> None:
    """Atomically write ``data`` beneath ``root`` via dir_fd temp-file + os.replace.

    Prevents both parent-directory symlink TOCTOU and 0-byte truncation on failure.
    Preserves existing file mode when overwriting and ``mode`` is None.
    """
    if not rel_parts:
        raise OSError(errno.EISDIR, "Empty relative file path")
    leaf = rel_parts[-1]
    if not leaf or leaf in (".", "..") or "/" in leaf or "\x00" in leaf:
        raise OSError(errno.EINVAL, f"Invalid file component: {leaf!r}")

    parent_fd = open_dir_beneath(root, rel_parts[:-1], create=create_parents)
    tmp_name: str | None = None
    try:
        existing_mode: int | None = None
        try:
            st = os.lstat(leaf, dir_fd=parent_fd)
            if stat.S_ISLNK(st.st_mode):
                raise OSError(errno.ELOOP, f"Refusing symlink target: {leaf}")
            if stat.S_ISDIR(st.st_mode):
                raise IsADirectoryError(errno.EISDIR, f"Target is a directory: {leaf}")
            if not allow_overwrite:
                raise FileExistsError(errno.EEXIST, f"File already exists: {leaf}")
            existing_mode = stat.S_IMODE(st.st_mode)
        except FileNotFoundError:
            pass

        effective_mode = existing_mode if mode is None and existing_mode is not None else (0o644 if mode is None else mode)
        tmp_flags = (
            os.O_WRONLY
            | os.O_CREAT
            | os.O_EXCL
            | getattr(os, "O_NOFOLLOW", 0)
            | getattr(os, "O_CLOEXEC", 0)
        )
        fd = -1
        for _ in range(16):
            candidate = f".{leaf}.{secrets.token_hex(6)}.tmp"
            try:
                fd = os.open(candidate, tmp_flags, effective_mode, dir_fd=parent_fd)
                tmp_name = candidate
                break
            except FileExistsError:
                continue
        if fd < 0 or tmp_name is None:
            raise OSError(errno.EEXIST, f"Could not create temp file beneath {root}")

        try:
            if existing_mode is not None or mode is not None:
                os.fchmod(fd, effective_mode)
            view = memoryview(data)
            written = 0
            while written < len(view):
                written += os.write(fd, view[written:])
            os.fsync(fd)
        finally:
            os.close(fd)

        if not allow_overwrite:
            try:
                os.link(tmp_name, leaf, src_dir_fd=parent_fd, dst_dir_fd=parent_fd)
                os.unlink(tmp_name, dir_fd=parent_fd)
                tmp_name = None
            except OSError as exc:
                if exc.errno in (errno.EPERM, errno.EXDEV, errno.EOPNOTSUPP):
                    # Fallback on filesystems without hardlink support (e.g. some WSL/9p mounts).
                    if os.path.lexists(os.path.join(os.fspath(root), *rel_parts)):
                        raise FileExistsError(errno.EEXIST, f"File already exists: {leaf}") from None
                    os.replace(tmp_name, leaf, src_dir_fd=parent_fd, dst_dir_fd=parent_fd)
                    tmp_name = None
                else:
                    raise
        else:
            os.replace(tmp_name, leaf, src_dir_fd=parent_fd, dst_dir_fd=parent_fd)
            tmp_name = None
        fsync_dir_fd(parent_fd)
    finally:
        if tmp_name is not None:
            try:
                os.unlink(tmp_name, dir_fd=parent_fd)
            except OSError:
                pass
        os.close(parent_fd)
