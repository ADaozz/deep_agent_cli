"""Safe, symlink-resistant atomic filesystem I/O primitives (stdlib-only)."""

from __future__ import annotations

import errno
import hashlib
import os
from pathlib import Path
import secrets
import stat

_MAX_RUNTIME_DIR_BYTES = 60


def fsync_dir_fd(dir_fd: int) -> None:
    """Best-effort fsync of an open directory FD (ignores filesystems that return EINVAL)."""
    try:
        os.fsync(dir_fd)
    except OSError as exc:
        if exc.errno not in (errno.EINVAL, errno.EBADF, errno.EROFS):
            raise


def open_private_dir(path: Path, *, mode: int = 0o700, create: bool = True) -> int:
    """Open (and optionally create) a non-symlink directory FD and tighten permissions via fchmod."""
    target = path.expanduser()
    if create:
        # Ensure parent chain exists without following a symlink at target itself.
        if target.is_symlink():
            raise OSError(errno.ELOOP, f"Refusing symlink directory: {target}")
        if not target.exists():
            # Create missing parents with private mode for leaf (and newly created parents if private).
            missing: list[Path] = []
            cur = target
            while not cur.exists():
                if cur.is_symlink():
                    raise OSError(errno.ELOOP, f"Refusing symlink in directory path: {cur}")
                missing.append(cur)
                parent = cur.parent
                if parent == cur:
                    break
                cur = parent
            for item in reversed(missing):
                try:
                    os.mkdir(item, mode)
                except FileExistsError:
                    pass
    flags = os.O_RDONLY | os.O_DIRECTORY | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_CLOEXEC", 0)
    fd = os.open(os.fspath(target), flags)
    try:
        st = os.fstat(fd)
        if not stat.S_ISDIR(st.st_mode):
            raise NotADirectoryError(errno.ENOTDIR, f"Not a directory: {target}")
        if st.st_uid != os.getuid():
            raise PermissionError(errno.EACCES, f"Refusing directory not owned by current user: {target}")
        os.fchmod(fd, mode)
    except Exception:
        os.close(fd)
        raise
    return fd


def private_runtime_dir(config_dir: Path | None = None) -> Path:
    """Return the deterministic host-private runtime directory for Unix sockets.

    Prefers ``<config_dir>/run`` (already hidden inside the protected agent
    config directory) when its encoded byte length leaves safe headroom for
    ``AF_UNIX`` ``sun_path`` and OpenSSH ControlMaster temporary bind suffixes.
    Otherwise falls back to an owner-only subdirectory under ``$XDG_RUNTIME_DIR``
    (if valid and owned by the current UID) or ``/tmp/.da-rt-<uid>-<digest>``.
    All callers (sandbox layout, file-tool routing, SSH transport, AskPass) use
    this single authority so every sandbox mode masks the exact same directory.
    """
    base = (config_dir or (Path.home() / ".deep-agent")).expanduser().resolve()
    primary = base / "run"
    if len(os.fsencode(primary)) <= _MAX_RUNTIME_DIR_BYTES:
        return primary
    tag = hashlib.sha256(os.fsencode(base)).hexdigest()[:10]
    xdg_raw = os.environ.get("XDG_RUNTIME_DIR", "").strip()
    if xdg_raw and os.path.isabs(xdg_raw):
        try:
            st = os.lstat(xdg_raw)
        except OSError:
            st = None
        if st is not None and stat.S_ISDIR(st.st_mode) and st.st_uid == os.getuid() and (st.st_mode & 0o077) == 0:
            candidate = Path(xdg_raw) / f"da-{tag}"
            if len(os.fsencode(candidate)) <= _MAX_RUNTIME_DIR_BYTES:
                return candidate
    return Path(f"/tmp/.da-rt-{os.getuid()}-{tag}")


def ensure_private_runtime_dir(config_dir: Path | None = None) -> Path:
    """Create (if needed) and strictly validate the 0700 host-private runtime directory."""
    target = private_runtime_dir(config_dir)
    fd = open_private_dir(target, mode=0o700, create=True)
    os.close(fd)
    return target


def make_private_runtime_subdir(runtime_dir: Path, prefix: str) -> Path:
    """Create a unique 0700 non-symlink subdirectory inside an owned private runtime dir."""
    dir_fd = open_private_dir(runtime_dir, mode=0o700, create=True)
    try:
        for _ in range(32):
            name = f"{prefix}{secrets.token_hex(5)}"
            try:
                os.mkdir(name, 0o700, dir_fd=dir_fd)
            except FileExistsError:
                continue
            sub_fd = os.open(
                name,
                os.O_RDONLY | os.O_DIRECTORY | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_CLOEXEC", 0),
                dir_fd=dir_fd,
            )
            try:
                st = os.fstat(sub_fd)
                if st.st_uid != os.getuid():
                    raise PermissionError(errno.EACCES, f"Refusing runtime subdir not owned by current user: {name}")
                os.fchmod(sub_fd, 0o700)
            finally:
                os.close(sub_fd)
            return runtime_dir / name
        raise OSError(errno.EEXIST, f"Could not allocate unique runtime subdirectory in {runtime_dir}")
    finally:
        os.close(dir_fd)


def atomic_write_bytes(
    path: Path,
    data: bytes,
    *,
    mode: int = 0o600,
    dir_mode: int = 0o700,
) -> None:
    """Atomically write ``data`` to ``path`` using dir_fd, O_NOFOLLOW, fchmod, fsync, and dir fsync."""
    target = path.expanduser()
    name = target.name
    if not name or name in (".", ".."):
        raise ValueError(f"Invalid target file path: {path}")
    dir_fd = open_private_dir(target.parent, mode=dir_mode, create=True)
    tmp_name: str | None = None
    try:
        try:
            st = os.lstat(name, dir_fd=dir_fd)
            if stat.S_ISLNK(st.st_mode):
                raise OSError(errno.ELOOP, f"Refusing to overwrite symlink: {target}")
            if stat.S_ISDIR(st.st_mode):
                raise IsADirectoryError(errno.EISDIR, f"Target is a directory: {target}")
        except FileNotFoundError:
            pass

        flags = (
            os.O_WRONLY
            | os.O_CREAT
            | os.O_EXCL
            | getattr(os, "O_NOFOLLOW", 0)
            | getattr(os, "O_CLOEXEC", 0)
        )
        fd = -1
        for _ in range(16):
            candidate = f".{name}.{secrets.token_hex(6)}.tmp"
            try:
                fd = os.open(candidate, flags, mode, dir_fd=dir_fd)
                tmp_name = candidate
                break
            except FileExistsError:
                continue
        if fd < 0 or tmp_name is None:
            raise OSError(errno.EEXIST, f"Could not create temp file in {target.parent}")

        try:
            os.fchmod(fd, mode)
            view = memoryview(data)
            written = 0
            while written < len(view):
                n = os.write(fd, view[written:])
                if n <= 0:
                    raise OSError(errno.EIO, f"Short write while writing {target}")
                written += n
            os.fsync(fd)
        finally:
            os.close(fd)

        os.replace(tmp_name, name, src_dir_fd=dir_fd, dst_dir_fd=dir_fd)
        tmp_name = None
        fsync_dir_fd(dir_fd)
    finally:
        if tmp_name is not None:
            try:
                os.unlink(tmp_name, dir_fd=dir_fd)
            except OSError:
                pass
        os.close(dir_fd)


def atomic_write_text(
    path: Path,
    text: str,
    *,
    encoding: str = "utf-8",
    mode: int = 0o600,
    dir_mode: int = 0o700,
) -> None:
    """Atomically write UTF-8 text to ``path`` with strict permissions and crash durability."""
    atomic_write_bytes(path, text.encode(encoding), mode=mode, dir_mode=dir_mode)


def read_private_bytes(path: Path, *, max_bytes: int | None = None) -> bytes:
    """Read a regular non-symlink file safely (O_NOFOLLOW | O_NONBLOCK + S_ISREG check)."""
    target = path.expanduser()
    flags = (
        os.O_RDONLY
        | getattr(os, "O_NOFOLLOW", 0)
        | getattr(os, "O_NONBLOCK", 0)
        | getattr(os, "O_CLOEXEC", 0)
    )
    fd = os.open(os.fspath(target), flags)
    try:
        st = os.fstat(fd)
        if not stat.S_ISREG(st.st_mode):
            raise OSError(errno.EINVAL, f"Not a regular file: {target}")
        if max_bytes is not None and st.st_size > max_bytes:
            raise ValueError(f"File exceeds {max_bytes}-byte limit: {target}")
        chunks: list[bytes] = []
        total = 0
        while True:
            chunk = os.read(fd, 65536)
            if not chunk:
                break
            total += len(chunk)
            if max_bytes is not None and total > max_bytes:
                raise ValueError(f"File exceeds {max_bytes}-byte limit: {target}")
            chunks.append(chunk)
        return b"".join(chunks)
    finally:
        os.close(fd)


def read_private_text(path: Path, *, encoding: str = "utf-8", max_bytes: int | None = None) -> str:
    """Read a regular non-symlink UTF-8 text file safely."""
    return read_private_bytes(path, max_bytes=max_bytes).decode(encoding)
