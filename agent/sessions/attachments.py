"""Workspace-scoped image attachments stored outside LangGraph checkpoints."""

from __future__ import annotations

import base64
from collections import OrderedDict
from collections.abc import Callable
from contextlib import contextmanager
import fcntl
import hashlib
import os
from pathlib import Path
import stat
import tempfile
import threading
from typing import Any, Iterable, Iterator
from uuid import uuid4

from agent.core.io_atomic import atomic_write_bytes, open_private_dir, read_private_bytes

from agent.sessions.images import (
    MAX_IMAGE_BYTES,
    _STORAGE_KEY,
    _MIME_TO_EXTENSION,
    ImageAttachment,
    ImageAttachmentRef,
    AttachmentCleanupResult,
    detect_image_mime,
    image_attachment_from_bytes,
)


def image_attachment_from_path(path: Path) -> ImageAttachment:
    try:
        data = read_private_bytes(path, max_bytes=MAX_IMAGE_BYTES)
    except FileNotFoundError as exc:
        raise ValueError(f"Image path does not exist: {path}") from exc
    except OSError as exc:
        raise ValueError(f"Image path is not a readable regular file: {path}") from exc
    return image_attachment_from_bytes(data, filename=path.name)


class AttachmentStore:
    """Content-addressed attachment files shared by all workspace sessions."""

    def __init__(self, root: Path) -> None:
        self.root = root
        dir_fd = open_private_dir(self.root, mode=0o700, create=True)
        os.close(dir_fd)
        self._lock_path = self.root / ".workspace.lock"
        self._runtime_lock: Any | None = None
        self._mutex = threading.RLock()
        self._b64_cache: OrderedDict[str, tuple[tuple[int, int, int], str, str]] = OrderedDict()

    @classmethod
    def beside_database(cls, database: Path) -> "AttachmentStore":
        return cls(database.with_suffix(".attachments"))

    def acquire_runtime_lease(self) -> None:
        with self._mutex:
            if self._runtime_lock is not None:
                return
            lock_path = self._lock_path
        fd = os.open(lock_path, os.O_CREAT | os.O_RDWR | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_CLOEXEC", 0), 0o600)
        try:
            handle = os.fdopen(fd, "a+b")
        except BaseException:
            os.close(fd)
            raise
        try:
            fcntl.flock(handle.fileno(), fcntl.LOCK_SH)
        except BaseException:
            handle.close()
            raise
        with self._mutex:
            if self._runtime_lock is not None:
                fcntl.flock(handle.fileno(), fcntl.LOCK_UN)
                handle.close()
                return
            self._runtime_lock = handle

    def close(self) -> None:
        with self._mutex:
            handle = self._runtime_lock
            self._runtime_lock = None
        if handle is not None:
            try:
                fcntl.flock(handle.fileno(), fcntl.LOCK_UN)
            finally:
                handle.close()

    def put(self, attachment: ImageAttachment) -> ImageAttachmentRef:
        if attachment.size != len(attachment.data):
            raise ValueError("Image size does not match its byte content")
        if attachment.size <= 0 or attachment.size > MAX_IMAGE_BYTES:
            raise ValueError("Image size is outside the supported range")
        detected = detect_image_mime(attachment.data)
        if attachment.mime_type != detected:
            raise ValueError(f"Image MIME mismatch: declared {attachment.mime_type}, detected {detected}")
        digest = hashlib.sha256(attachment.data).hexdigest()
        storage_key = f"{digest}.{_MIME_TO_EXTENSION[detected]}"
        target = self._path_for_key(storage_key)
        with self._mutex:
            if not target.exists():
                atomic_write_bytes(target, attachment.data, mode=0o600)
        return ImageAttachmentRef(
            id=f"img_{uuid4().hex}",
            filename=Path(attachment.filename).name or f"image.{_MIME_TO_EXTENSION[detected]}",
            mime_type=detected,
            size=attachment.size,
            storage_key=storage_key,
        )

    def _verify_attachment(self, data: bytes, ref: ImageAttachmentRef) -> ImageAttachment:
        attachment = image_attachment_from_bytes(data, filename=ref.filename)
        if attachment.mime_type != ref.mime_type or attachment.size != ref.size:
            raise ValueError(f"Attachment is corrupt or changed: {ref.filename}")
        if hashlib.sha256(data).hexdigest() != ref.storage_key.split(".", 1)[0]:
            raise ValueError(f"Attachment checksum mismatch: {ref.filename}")
        return attachment

    def read(self, ref: ImageAttachmentRef) -> ImageAttachment:
        path = self._path_for_key(ref.storage_key)
        try:
            data = read_private_bytes(path, max_bytes=MAX_IMAGE_BYTES)
        except FileNotFoundError as exc:
            raise FileNotFoundError(f"Attachment is missing: {ref.filename} ({ref.storage_key})") from exc
        return self._verify_attachment(data, ref)

    def read_base64(self, ref: ImageAttachmentRef) -> tuple[str, str]:
        """Read and base64-encode an attachment with fd-consistent stat-validated LRU caching."""
        path = self._path_for_key(ref.storage_key)
        flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_NONBLOCK", 0) | getattr(os, "O_CLOEXEC", 0)
        try:
            fd = os.open(path, flags)
        except FileNotFoundError as exc:
            raise FileNotFoundError(f"Attachment is missing: {ref.filename} ({ref.storage_key})") from exc
        try:
            st = os.fstat(fd)
            if not stat.S_ISREG(st.st_mode):
                raise ValueError(f"Attachment is not a regular file: {ref.filename}")
            if st.st_size > MAX_IMAGE_BYTES:
                raise ValueError(f"Image exceeds the {MAX_IMAGE_BYTES // (1024 * 1024)} MiB limit")
            sig = (st.st_ino, st.st_mtime_ns, st.st_size)
            with self._mutex:
                cached = self._b64_cache.get(ref.storage_key)
                if cached is not None and cached[0] == sig and cached[2] == ref.mime_type and st.st_size == ref.size:
                    self._b64_cache.move_to_end(ref.storage_key)
                    return cached[1], cached[2]
            chunks: list[bytes] = []
            total = 0
            while chunk := os.read(fd, 65536):
                total += len(chunk)
                if total > MAX_IMAGE_BYTES:
                    raise ValueError(f"Image exceeds the {MAX_IMAGE_BYTES // (1024 * 1024)} MiB limit")
                chunks.append(chunk)
            data = b"".join(chunks)
        finally:
            os.close(fd)
        attachment = self._verify_attachment(data, ref)
        encoded = base64.b64encode(attachment.data).decode("ascii")
        with self._mutex:
            self._b64_cache[ref.storage_key] = (sig, encoded, attachment.mime_type)
            self._b64_cache.move_to_end(ref.storage_key)
            while len(self._b64_cache) > 16:
                self._b64_cache.popitem(last=False)
        return encoded, attachment.mime_type

    def cleanup(
        self,
        live_storage_keys: set[str] | Callable[[], set[str]],
        *,
        protected_storage_keys: Iterable[str] = (),
        release_runtime_lease: bool = False,
    ) -> AttachmentCleanupResult:
        """Delete unreferenced files atomically while holding the exclusive workspace lock.

        Accepts a callable provider so ``live_storage_keys`` is computed ONLY after
        verifying attachment files exist on disk AND after acquiring the exclusive
        maintenance lock (preventing both startup full-DB deserialization and TOCTOU loss).
        """
        protected = set(protected_storage_keys)
        with self._mutex:
            # Fast-path O(1) short-circuit when no attachment files exist on disk.
            try:
                has_any = any(
                    entry.is_file(follow_symlinks=False) and _STORAGE_KEY.fullmatch(entry.name)
                    for entry in os.scandir(self.root)
                )
            except FileNotFoundError:
                has_any = False
            if not has_any and callable(live_storage_keys):
                return AttachmentCleanupResult(0, 0, 0, 0)
            had_runtime = release_runtime_lease and self._runtime_lock is not None
            if had_runtime:
                self.close()
            try:
                with self._maintenance_lock() as locked:
                    if not locked:
                        return AttachmentCleanupResult(0, 0, 0, 0, skipped_busy=True)
                    files = [
                        path for path in self.root.iterdir()
                        if not path.is_symlink() and path.is_file() and _STORAGE_KEY.fullmatch(path.name)
                    ]
                    if not files:
                        return AttachmentCleanupResult(0, 0, 0, 0)
                    resolved_live = live_storage_keys() if callable(live_storage_keys) else live_storage_keys
                    live = resolved_live | protected
                    deleted = 0
                    freed = 0
                    kept = 0
                    for path in files:
                        if path.name in live:
                            kept += 1
                            continue
                        try:
                            st = os.lstat(path)
                            if stat.S_ISLNK(st.st_mode) or not stat.S_ISREG(st.st_mode):
                                continue
                            path.unlink()
                            deleted += 1
                            freed += st.st_size
                        except FileNotFoundError:
                            continue
                    return AttachmentCleanupResult(len(files), kept, deleted, freed)
            finally:
                if had_runtime:
                    self.acquire_runtime_lease()

    @contextmanager
    def _maintenance_lock(self) -> Iterator[bool]:
        fd = os.open(self._lock_path, os.O_CREAT | os.O_RDWR | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_CLOEXEC", 0), 0o600)
        try:
            handle = os.fdopen(fd, "a+b")
        except BaseException:
            os.close(fd)
            raise
        locked = False
        try:
            try:
                fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
                locked = True
            except BlockingIOError:
                pass
            yield locked
        finally:
            if locked:
                fcntl.flock(handle.fileno(), fcntl.LOCK_UN)
            handle.close()

    def _path_for_key(self, storage_key: str) -> Path:
        if not _STORAGE_KEY.fullmatch(storage_key):
            raise ValueError("Invalid attachment storage key")
        path = self.root / storage_key
        if path.parent != self.root:
            raise ValueError("Attachment path escapes its store")
        return path
