"""Phase 5 fault-injection tests for SecretStore, io_atomic, and SessionStore persistence consistency."""

from __future__ import annotations

import errno
import os
from pathlib import Path

import pytest

from agent.core import io_atomic
from agent.secrets.store import SecretAccessError, SecretRollbackError, SecretStore
from agent.sessions.locks import SessionLockManager
from agent.sessions.store import SessionStore


def test_atomic_write_mid_write_replace_and_fsync_failures_leave_no_temp_and_preserve_prior(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    target = tmp_path / "data.bin"
    io_atomic.atomic_write_bytes(target, b"original-bytes", mode=0o600)

    # 1. Mid-write failure (ENOSPC)
    orig_write = os.write
    calls = {"n": 0}

    def _fail_write(fd: int, data: bytes) -> int:
        calls["n"] += 1
        raise OSError(errno.ENOSPC, "No space left on device")

    monkeypatch.setattr(io_atomic.os, "write", _fail_write)
    with pytest.raises(OSError, match="No space left"):
        io_atomic.atomic_write_bytes(target, b"new-bytes", mode=0o600)
    monkeypatch.setattr(io_atomic.os, "write", orig_write)
    assert target.read_bytes() == b"original-bytes"
    assert list(tmp_path.glob(".*.tmp")) == []

    # 2. os.fsync failure (EIO)
    orig_fsync = os.fsync

    def _fail_fsync(_fd: int) -> None:
        raise OSError(errno.EIO, "I/O error during fsync")

    monkeypatch.setattr(io_atomic.os, "fsync", _fail_fsync)
    with pytest.raises(OSError, match="I/O error"):
        io_atomic.atomic_write_bytes(target, b"fsync-fail", mode=0o600)
    monkeypatch.setattr(io_atomic.os, "fsync", orig_fsync)
    assert target.read_bytes() == b"original-bytes"
    assert list(tmp_path.glob(".*.tmp")) == []

    # 3. os.replace failure (PermissionError)
    orig_replace = os.replace

    def _fail_replace(*_a, **_kw) -> None:
        raise PermissionError(errno.EACCES, "replace denied")

    monkeypatch.setattr(io_atomic.os, "replace", _fail_replace)
    with pytest.raises(PermissionError, match="replace denied"):
        io_atomic.atomic_write_bytes(target, b"replace-fail", mode=0o600)
    monkeypatch.setattr(io_atomic.os, "replace", orig_replace)
    assert target.read_bytes() == b"original-bytes"
    assert list(tmp_path.glob(".*.tmp")) == []


def test_secret_batch_rollback_on_second_write_failure_keeps_disk_session_and_cache_consistent(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    store = SecretStore(tmp_path / "cfg", environ={})
    store.set_secret("KEY_ONE", "old-one", scope="sandbox", storage="persistent")

    orig_atomic = io_atomic.atomic_write_bytes
    write_count = {"n": 0}

    def _fail_on_second(path: Path, data: bytes, **kw) -> None:
        write_count["n"] += 1
        if write_count["n"] == 2:
            raise OSError(errno.EIO, "simulated disk failure on second entry")
        orig_atomic(path, data, **kw)

    monkeypatch.setattr("agent.secrets.store.atomic_write_bytes", _fail_on_second)
    with pytest.raises(OSError, match="simulated disk failure"):
        store.set_secrets_atomic(
            [
                ("KEY_ONE", "new-one", "sandbox", "persistent", ()),
                ("KEY_TWO", "new-two", "sandbox", "persistent", ()),
                ("SESS_THREE", "new-three", "sandbox", "session", ()),
            ],
            session_id="s1",
            overwrite=True,
        )

    # Restore atomic_write_bytes and verify disk, session, cache, and retired refs are all clean!
    monkeypatch.setattr("agent.secrets.store.atomic_write_bytes", orig_atomic)
    assert store.resolve_sandbox_secrets(["KEY_ONE"], session_id="s1") == {"KEY_ONE": "old-one"}
    with pytest.raises(SecretAccessError):
        store.resolve_sandbox_secrets(["KEY_TWO"], session_id="s1")
    with pytest.raises(SecretAccessError):
        store.resolve_sandbox_secrets(["SESS_THREE"], session_id="s1")
    assert store.retired_count == 0
    # Fresh store instance sees identical disk state.
    fresh = SecretStore(tmp_path / "cfg", environ={})
    assert [m.name for m in fresh.list_secrets()] == ["KEY_ONE"]
    assert fresh.resolve_sandbox_secrets(["KEY_ONE"]) == {"KEY_ONE": "old-one"}


def test_secret_batch_rollback_failure_raises_explicit_rollback_error_and_invalidates_cache(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Rollback failure must NEVER be silently swallowed; must raise SecretRollbackError and invalidate cache."""
    store = SecretStore(tmp_path / "cfg", environ={})
    store.set_secret("KEY_A", "orig-a", scope="sandbox", storage="persistent")

    orig_atomic = io_atomic.atomic_write_bytes
    calls = {"n": 0}

    def _fail_second_and_rollback(path: Path, data: bytes, **kw) -> None:
        calls["n"] += 1
        if calls["n"] == 1:
            orig_atomic(path, data, **kw)  # KEY_A overwritten with new-a
            return
        if calls["n"] == 2:
            raise OSError(errno.ENOSPC, "disk full on KEY_B")
        # Call #3 is rollback restoring KEY_A -> ALSO fail!
        raise PermissionError(errno.EACCES, "rollback write denied")

    monkeypatch.setattr("agent.secrets.store.atomic_write_bytes", _fail_second_and_rollback)
    with pytest.raises(SecretRollbackError) as exc_info:
        store.set_secrets_atomic(
            [
                ("KEY_A", "new-a", "sandbox", "persistent", ()),
                ("KEY_B", "new-b", "sandbox", "persistent", ()),
            ],
            overwrite=True,
        )

    err = exc_info.value
    assert err.unrestored_names == ("KEY_A",)
    assert "rollback write denied" in err.rollback_errors["KEY_A"]
    assert store._persistent_loaded is False
    assert "KEY_A" not in store._persistent_cache

    # Subsequent reads reflect the ACTUAL disk state (new-a, since rollback failed) instead of stale cache!
    monkeypatch.setattr("agent.secrets.store.atomic_write_bytes", orig_atomic)
    assert store.resolve_sandbox_secrets(["KEY_A"]) == {"KEY_A": "new-a"}


def test_corrupted_encrypted_record_and_symlink_and_fd_hygiene(tmp_path: Path) -> None:
    cfg = tmp_path / "cfg"
    store = SecretStore(cfg, environ={})
    store.set_secret("CORRUPT_ME", "good-val", scope="sandbox", storage="persistent")

    enc_path = cfg / "secrets" / "entries" / "CORRUPT_ME.enc"
    enc_path.write_bytes(b"not-valid-fernet-token")

    # Corrupted record fails closed on resolve and non-overwrite set.
    with pytest.raises(OSError, match="Corrupted encrypted credential"):
        store.resolve_secret("CORRUPT_ME", scope="sandbox")
    with pytest.raises(SecretAccessError, match="could not be verified"):
        store.resolve_sandbox_secrets(["CORRUPT_ME"])
    with pytest.raises(OSError, match="Corrupted encrypted credential"):
        store.set_secret("CORRUPT_ME", "replacement", scope="sandbox", storage="persistent", overwrite=False)

    # Explicit overwrite cleanly recovers corrupted entry.
    store.set_secret("CORRUPT_ME", "recovered-val", scope="sandbox", storage="persistent", overwrite=True)
    assert store.resolve_sandbox_secrets(["CORRUPT_ME"]) == {"CORRUPT_ME": "recovered-val"}

    # Repeated overwrites must not leak file descriptors.
    fd_dir = Path("/proc/self/fd")
    if fd_dir.is_dir():
        before = len(list(fd_dir.iterdir()))
        for i in range(25):
            store.set_secret("CORRUPT_ME", f"val-{i}", scope="sandbox", storage="persistent", overwrite=True)
        after = len(list(fd_dir.iterdir()))
        assert after - before <= 2

    # SessionStore & SessionLockManager refuse symlinks fail-closed.
    real_db = tmp_path / "real.sqlite3"
    real_db.touch()
    link_db = tmp_path / "link.sqlite3"
    link_db.symlink_to(real_db)
    with pytest.raises(OSError):
        SessionStore(link_db)

    lock_db = tmp_path / "locktest.sqlite3"
    mgr = SessionLockManager(lock_db)
    target = tmp_path / "victim.txt"
    target.write_text("do-not-touch", encoding="utf-8")
    mgr.lock_path("t-symlink").symlink_to(target)
    with pytest.raises(OSError):
        mgr.try_acquire("t-symlink")
    mgr.close()
