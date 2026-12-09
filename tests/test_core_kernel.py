"""Unit tests for Layer 0 shared kernel (agent/core/* and agent/redaction.py)."""

from __future__ import annotations

import errno
import os
from pathlib import Path
import stat

import pytest

from agent.core.edit_ops import EditOp, apply_edit_batch, match_start_lines, perform_string_replacement
from agent.core.error_taxonomy import classify_error_category
from agent.core.http_env import apply_http_environment
from agent.core.io_atomic import atomic_write_bytes, atomic_write_text, read_private_text
from agent.core.path_rules import atomic_write_beneath, component_within, is_within, open_file_beneath, valid_env_name
from agent.core.proc_sampler import format_bytes, format_rate, sparkline
from agent.core.repo_search import SourceRepository
from agent.redaction import (
    SecretRef,
    StreamingSecretRedactor,
    replace_known_secrets,
    sanitize_display_text,
)


def test_secret_ref_hides_value_in_repr():
    ref = SecretRef("API_KEY", "super-secret-plaintext-123")
    assert "super-secret-plaintext-123" not in repr(ref)
    assert "API_KEY" in repr(ref)


def test_streaming_redactor_does_not_leak_longer_secret_suffix():
    refs = (
        SecretRef("SHORT", "sk-1234"),
        SecretRef("LONG", "sk-12345678"),
    )
    redactor = StreamingSecretRedactor(lambda: refs)
    first = redactor.feed("tok=sk-1234")
    second = redactor.feed("5678 done")
    tail = redactor.flush()
    assert first + second + tail == "tok=$LONG done"

    # Also verify exact match when chunk 2 does NOT extend to LONG.
    redactor2 = StreamingSecretRedactor(lambda: refs)
    out = redactor2.feed("tok=sk-1234") + redactor2.feed(" end") + redactor2.flush()
    assert out == "tok=$SHORT end"


def test_replace_known_secrets_single_pass_does_not_corrupt_placeholders():
    refs = (
        SecretRef("SECRET_B_LABEL", "secret-alpha-1234", raw=True),
        SecretRef("OTHER", "SECRET_B", raw=True),
    )
    # Single pass must NOT re-scan emitted placeholder "SECRET_B_LABEL".
    assert replace_known_secrets("val=secret-alpha-1234", refs) == "val=SECRET_B_LABEL"


def test_sanitize_display_text_fast_ascii_and_unicode():
    assert sanitize_display_text("hi\x1b[31m\x00world\n\tok") == "hiworld\n\tok"
    assert sanitize_display_text("hi\nworld", keep_newlines=False) == "hiworld"
    assert sanitize_display_text("中文\x07测试\n") == "中文测试\n"


def test_atomic_write_permissions_and_symlink_rejection(tmp_path: Path):
    target = tmp_path / "private" / "secret.txt"
    atomic_write_text(target, "hello", mode=0o600, dir_mode=0o700)
    assert read_private_text(target) == "hello"
    assert stat.S_IMODE(target.stat().st_mode) == 0o600
    assert stat.S_IMODE(target.parent.stat().st_mode) == 0o700

    # Refuse writing through a symlink target.
    real = tmp_path / "real.txt"
    real.write_text("orig", encoding="utf-8")
    link = tmp_path / "private" / "link.txt"
    link.symlink_to(real)
    with pytest.raises(OSError) as exc:
        atomic_write_bytes(link, b"evil")
    assert exc.value.errno in (errno.ELOOP, errno.ENOTDIR)
    assert real.read_text(encoding="utf-8") == "orig"


def test_path_rules_component_within_root_and_dir_fd_toctou(tmp_path: Path):
    assert component_within("/foo", "/") is True
    assert component_within("/", "/") is True
    assert component_within("/workspace2", "/workspace") is False
    assert component_within("/workspace/sub", "/workspace") is True
    assert valid_env_name("FOO_1") is True
    assert valid_env_name("1FOO") is False
    assert is_within(tmp_path, tmp_path / "a" / "b") is True

    outside = tmp_path / "outside"
    outside.mkdir()
    ws = tmp_path / "ws"
    ws.mkdir()
    (ws / "escape").symlink_to(outside)

    with pytest.raises(OSError) as exc:
        atomic_write_beneath(ws, ("escape", "pwn.txt"), b"x")
    assert exc.value.errno in (errno.ELOOP, errno.ENOTDIR)
    assert not (outside / "pwn.txt").exists()

    atomic_write_beneath(ws, ("sub", "ok.txt"), b"good", create_parents=True)
    fd = open_file_beneath(ws, ("sub", "ok.txt"), flags=os.O_RDONLY)
    try:
        assert os.read(fd, 16) == b"good"
    finally:
        os.close(fd)


def test_edit_ops_pure_stdlib():
    content = "a = 1\nb = 2\na = 1\n"
    assert match_start_lines(content, "a = 1") == [1, 3]
    err = perform_string_replacement(content, "a = 1", "a = 9", replace_all=False)
    assert isinstance(err, str) and "appears 2 times" in err
    res = apply_edit_batch(
        content,
        (EditOp("b = 2", "b = 20"), EditOp("a = 1", "a = 9", replace_all=True)),
    )
    assert isinstance(res[0], str)
    new_text, outcomes = res
    assert new_text == "a = 9\nb = 20\na = 9\n"
    assert outcomes[0].start_lines == (2,)
    assert outcomes[1].start_lines == (1, 3)


def test_http_env_error_taxonomy_and_repo_hardlinks(tmp_path: Path):
    env = apply_http_environment({"A": "1"}, {"HTTPS_PROXY": "http://p:1"}, trust_env=True)
    assert env["HTTPS_PROXY"] == "http://p:1" and env["NODE_USE_ENV_PROXY"] == "1"
    stripped = apply_http_environment(env, {}, trust_env=False)
    assert "HTTPS_PROXY" not in stripped and "NODE_USE_ENV_PROXY" not in stripped

    assert classify_error_category("ModuleNotFoundError: foo", 1) == "dependency"
    assert classify_error_category("Permission denied", 1) == "permission"
    assert classify_error_category("plain fail", None) == "tool_error"
    assert format_bytes(1536 * 1024) == "1.5M"
    assert format_rate(0.0) == "0B/s"
    assert len(sparkline([0, 50, 100], width=4)) == 4

    # Hardlinks are rejected (prevents outside-workspace hardlink escape), regular files work.
    src = tmp_path / "a.py"
    src.write_text("def hello():\n    return 42\n", encoding="utf-8")
    os.link(src, tmp_path / "b.py")
    (tmp_path / "c.py").write_text("def world():\n    return 7\n", encoding="utf-8")
    repo = SourceRepository(tmp_path)
    assert repo.read("b.py") == "File unavailable."
    assert "def world()" in repo.read("c.py")
    assert "c.py" in repo.search("c", paths_only=True)
    assert "b.py" not in repo.search("b", paths_only=True)
