"""Bounded, symlink-safe read-only source inspection (stdlib-only, shared by Companion & SSH remote)."""

from __future__ import annotations

from collections.abc import Callable, Iterable
from contextlib import contextmanager
from dataclasses import dataclass
import os
from pathlib import Path
import re
import stat
from time import monotonic
from typing import Any

try:
    from agent.redaction import PRIVATE_KEY_HEADER, replace_known_secrets, secret_values
except ImportError:  # standalone remote SSH worker bundle
    PRIVATE_KEY_HEADER = r"-----BEGIN (?:[A-Z0-9]+ )?PRIVATE KEY-----"

    def replace_known_secrets(text: str, secrets: Iterable[Any] = ()) -> str:
        return text

    def secret_values(secrets: Iterable[Any] = ()) -> tuple[str, ...]:
        return ()

SOURCE_EXTENSIONS = frozenset({
    ".py", ".js", ".jsx", ".ts", ".tsx", ".rs", ".go", ".c", ".h", ".cpp",
    ".java", ".kt", ".rb", ".sh", ".md", ".txt", ".toml", ".yaml", ".yml",
    ".json", ".lock", ".ini", ".cfg", ".swift", ".sql", ".vue", ".html", ".css",
})
SKIP_DIRS = frozenset({"node_modules", "__pycache__", "venv", "vendor", "target", "dist", "build"})
PRIVATE_NAMES = frozenset({
    "credentials", "credential", "secrets", "secret", "passwords", "api_keys", "api-key",
    "kubeconfig", "id_rsa", "id_ed25519", "companion.key",
})
PRIVATE_CONFIG_NAMES = PRIVATE_NAMES | {"auth", "token", "tokens", "password", "api_key"}
PRIVATE_CONFIG_SUFFIXES = frozenset({".json", ".yml", ".yaml", ".toml", ".ini", ".cfg", ".txt", ".xml"})
MAX_FILE = 256 * 1024
SEARCH_SECONDS = 1.5
OUTPUT_CHARS = 5000
DEFAULT_READ_MAX_LINES = 80
_PRIVATE_KEY_RE = re.compile(PRIVATE_KEY_HEADER + r"[ \t]*(?:\r?\n|(?:\\r)?\\n)")


def is_private_name(part: str) -> bool:
    name = Path(part.casefold())
    return (
        name.name in PRIVATE_NAMES
        or (name.stem in PRIVATE_CONFIG_NAMES and name.suffix in PRIVATE_CONFIG_SUFFIXES)
        or name.suffix in {".pem", ".key", ".p12", ".pfx"}
    )


def is_source_name(path: str) -> bool:
    name = Path(path)
    return name.suffix.lower() in SOURCE_EXTENSIONS or name.name in {"Dockerfile", "Makefile", "Gemfile"}


def _mount_id(fd: int) -> int:
    for line in Path(f"/proc/self/fdinfo/{fd}").read_text().splitlines():
        if line.startswith("mnt_id:"):
            return int(line.split()[1])
    raise OSError("mount identity unavailable")


class SourceRepository:
    """Bounded, mount-verified, read-only source reader and literal searcher."""

    def __init__(
        self,
        root: Path | str,
        protected: Iterable[Path | str] = (),
        secrets: Iterable[Any] | Callable[[], Iterable[Any]] = (),
        *,
        max_read_lines: int = DEFAULT_READ_MAX_LINES,
        redact_fn: Callable[[str, tuple[Any, ...]], str] | None = None,
    ) -> None:
        if callable(secrets):
            self._secrets_provider: Callable[[], Iterable[Any]] | None = secrets
            self._static_secrets: tuple[Any, ...] = ()
            self._cached_raw: Any = None
            self._cached_secrets: tuple[Any, ...] = ()
            self._cached_secret_values: tuple[str, ...] = ()
        else:
            self._secrets_provider = None
            self._static_secrets = tuple(s for s in secrets if s)
            self._cached_raw = self._static_secrets
            self._cached_secrets = self._static_secrets
            self._cached_secret_values = secret_values(self._static_secrets)
        self.root = Path(root).resolve()
        self.protected = tuple(Path(path).resolve() for path in protected)
        self._max_read_lines = max_read_lines
        self._redact_fn = redact_fn or replace_known_secrets

    def _active_secrets(self) -> tuple[tuple[Any, ...], tuple[str, ...]]:
        if self._secrets_provider is None:
            return self._static_secrets, self._cached_secret_values
        raw = self._secrets_provider()
        if isinstance(raw, tuple) and raw is self._cached_raw:
            return self._cached_secrets, self._cached_secret_values
        items = tuple(s for s in (raw or ()) if s)
        if items != self._cached_secrets:
            self._cached_secrets = items
            self._cached_secret_values = secret_values(items)
        self._cached_raw = raw if isinstance(raw, tuple) else None
        return self._cached_secrets, self._cached_secret_values

    @property
    def secrets(self) -> tuple[Any, ...]:
        return self._active_secrets()[0]

    @property
    def _secret_values(self) -> tuple[str, ...]:
        return self._active_secrets()[1]

    @contextmanager
    def opened(self, path: str = "", *, directory: bool = False, budget: Any = None):
        if budget:
            budget.check()
        if len(path) > 512:
            raise ValueError("outside searchable source")
        parts = path.split("/") if path else []
        if any(
            not p
            or p.startswith(".")
            or p in SKIP_DIRS
            or is_private_name(p)
            or any(secret in p for secret in self._secret_values)
            or not p.isprintable()
            for p in parts
        ):
            raise ValueError("outside searchable source")
        if not directory and not is_source_name(path):
            raise ValueError("unsupported file type")

        if not hasattr(os, "O_PATH") or not os.path.isdir("/proc/self/fdinfo"):
            full = self.root.joinpath(*parts) if parts else self.root
            if full.is_symlink() or not full.resolve().is_relative_to(self.root):
                raise ValueError("outside searchable source")
            if any(full.resolve().is_relative_to(p) for p in self.protected):
                raise ValueError("outside searchable source")
            info = os.lstat(full)
            if not directory and (not stat.S_ISREG(info.st_mode) or info.st_nlink != 1 or info.st_size > MAX_FILE):
                raise ValueError("unsupported file")
            flags = os.O_RDONLY | getattr(os, "O_NONBLOCK", 0) | getattr(os, "O_NOFOLLOW", 0)
            if directory:
                flags |= getattr(os, "O_DIRECTORY", 0)
            readable = os.open(full, flags)
            try:
                yield readable
            finally:
                os.close(readable)
            return

        flags = os.O_PATH | os.O_NOFOLLOW
        fd = os.open(self.root, flags | os.O_DIRECTORY)
        try:
            mount = _mount_id(fd)
            for i, part in enumerate(parts):
                if budget:
                    budget.check()
                child = os.open(
                    part,
                    flags | (os.O_DIRECTORY if directory or i < len(parts) - 1 else 0),
                    dir_fd=fd,
                )
                os.close(fd)
                fd = child
                if _mount_id(fd) != mount:
                    raise ValueError("nested mount")
            actual = Path(os.readlink(f"/proc/self/fd/{fd}"))
            if actual != self.root.joinpath(*parts) or any(actual.is_relative_to(p) for p in self.protected):
                raise ValueError("outside searchable source")
            info = os.fstat(fd)
            if not directory and (not stat.S_ISREG(info.st_mode) or info.st_nlink != 1 or info.st_size > MAX_FILE):
                raise ValueError("unsupported file")
            readable = os.open(f"/proc/self/fd/{fd}", os.O_RDONLY | os.O_NONBLOCK)
            try:
                yield readable
            finally:
                os.close(readable)
        finally:
            os.close(fd)

    def lines(self, path: str, budget: Any = None) -> list[str]:
        with self.opened(path, budget=budget) as fd:
            with os.fdopen(fd, "rb", closefd=False) as stream:
                data = stream.read(MAX_FILE + 1)
            if budget:
                budget.check()
            if len(data) > MAX_FILE or b"\0" in data:
                raise ValueError("unsupported content")
            text = data.decode("utf-8")
            active_secrets, active_values = self._active_secrets()
            if _PRIVATE_KEY_RE.search(text) or any("\n" in s and s in text for s in active_values):
                raise ValueError("private key material")
            lines = self._redact_fn(text, active_secrets).splitlines()
            if budget:
                budget.check()
            return lines

    def read(self, path: str, start: int = 1, limit: int = 50, *, budget: Any = None) -> str:
        try:
            lines = self.lines(path, budget)
        except TimeoutError:
            raise
        except (OSError, ValueError):
            return "File unavailable."
        start = max(1, start)
        limit = min(self._max_read_lines, max(1, limit))
        output: list[str] = []
        used = 0
        for number, line in enumerate(lines[start - 1 : start - 1 + limit], start):
            text = f"{path}:{number} {line[:239]}…" if len(line) > 240 else f"{path}:{number} {line}"
            if used + len(text) + 1 > OUTPUT_CHARS - 100:
                output.append(f"[Character limit reached. Continue with start={number}.]")
                break
            output.append(text)
            used += len(text) + 1
        else:
            if start - 1 + limit < len(lines):
                output.append(f"[More lines available. Continue with start={start + limit}.]")
        return "\n".join(output) or "No lines."

    def search(
        self,
        term: str,
        *,
        directory: str = "",
        paths_only: bool = False,
        budget: Any = None,
        search_seconds: float | None = None,
    ) -> str:
        term = term.strip().casefold()
        if (not term and not paths_only) or len(term) > 160:
            return "Supply a short literal or filename."
        directories = [directory]
        hits: list[str] = []
        deadline = monotonic() + (SEARCH_SECONDS if search_seconds is None else search_seconds)
        incomplete: set[str] = set()

        def result() -> str:
            while hits and sum(len(hit) + 1 for hit in hits) > OUTPUT_CHARS - 160:
                incomplete.add("character limit")
                hits.pop()
            text = "\n".join(hits) or "No match in the inspected source."
            if incomplete:
                return text + "\n[Scan incomplete: " + ", ".join(sorted(incomplete)) + ".]"
            return text

        while directories:
            base = directories.pop()
            try:
                with self.opened(base, directory=True, budget=budget) as fd, os.scandir(fd) as entries:
                    for entry in entries:
                        if monotonic() >= deadline:
                            incomplete.add("time budget")
                            return result()
                        if budget:
                            budget.check()
                        name = entry.name
                        if name.startswith(".") or name in SKIP_DIRS or is_private_name(name):
                            continue
                        path = f"{base}/{name}" if base else name
                        if entry.is_dir(follow_symlinks=False):
                            directories.append(path)
                            continue
                        if not is_source_name(name) or not entry.is_file(follow_symlinks=False):
                            continue
                        if paths_only:
                            if term in path.casefold():
                                # Verify regular non-secret metadata without reading/decoding 256KB!
                                if any(secret in path for secret in self._secret_values):
                                    continue
                                try:
                                    st = entry.stat(follow_symlinks=False)
                                except OSError:
                                    continue
                                if not stat.S_ISREG(st.st_mode) or st.st_nlink != 1 or st.st_size > MAX_FILE:
                                    continue
                                hits.append(path)
                                if len(hits) == 12:
                                    incomplete.add("result limit")
                                    return result()
                            continue
                        try:
                            lines = self.lines(path, budget)
                        except TimeoutError:
                            raise
                        except (OSError, ValueError):
                            continue
                        for i, line in enumerate(lines, 1):
                            if i % 64 == 1:
                                if budget:
                                    budget.check()
                                if monotonic() >= deadline:
                                    incomplete.add("time budget")
                                    return result()
                            if term in line.casefold() or (i == 1 and term in path.casefold()):
                                hits.append(f"{path}:{i} {line[:180]}")
                                if len(hits) == 12:
                                    incomplete.add("result limit")
                                    return result()
            except TimeoutError:
                raise
            except (OSError, ValueError):
                if base == directory and directory:
                    return "Search directory unavailable."
        return result()


_NO_BRANCH_PREFIX = "No commits yet on "


@dataclass(frozen=True)
class GitSummary:
    """Branch name plus changed tracked-path count; empty when this is not a repository."""

    branch: str = ""
    changed: int = 0
    available: bool = False
    error: str = ""

    def label(self) -> str:
        if self.error:
            detail = f"{self.branch} · {self.error}" if self.available else self.error
            return f"⎇ {detail}"
        if not self.available:
            return ""
        state = f"{self.changed} changed" if self.changed else "clean"
        return f"⎇ {self.branch} · {state}"


def parse_git_status(output: str) -> GitSummary:
    """Parse ``git status --porcelain --branch`` output."""
    lines = output.splitlines()
    branch = ""
    if lines and lines[0].startswith("## "):
        head = lines[0][3:].strip()
        lines = lines[1:]
        if head.startswith(_NO_BRANCH_PREFIX):
            branch = head.removeprefix(_NO_BRANCH_PREFIX).strip()
        elif "no branch" in head or head.startswith("HEAD"):
            branch = "detached"
        else:
            branch = head.split("...", 1)[0].strip()
    return GitSummary(
        branch=branch or "unknown",
        changed=sum(1 for line in lines if line.strip() and not line.startswith("??")),
        available=True,
    )
