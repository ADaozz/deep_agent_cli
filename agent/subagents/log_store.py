"""Private, bounded JSONL event storage, separate from conversation checkpoints."""

from __future__ import annotations

from agent.core.io_atomic import open_private_dir
from agent.redaction import SecretRef, replace_known_secrets


from collections.abc import Callable
from datetime import datetime, timezone
import fcntl
import hashlib
import json
import os
from pathlib import Path
import re
import threading
from typing import Any


_ID = re.compile(r"^[0-9a-f]{32}$")
MAX_EVENT_BYTES = 24_000
MAX_PAGE_BYTES = 64_000


class SubAgentLogStore:
    def __init__(
        self,
        root: Path,
        secrets: tuple[SecretRef, ...] | Callable[[], tuple[SecretRef, ...]] = (),
    ) -> None:
        self.root = root
        if callable(secrets):
            self._secrets_provider: Callable[[], tuple[SecretRef, ...]] | None = secrets
            self.secrets: tuple[SecretRef, ...] = ()
        else:
            self._secrets_provider = None
            self.secrets = tuple(item for item in secrets if isinstance(item, SecretRef) and item.value)
        self._lock = threading.Lock()

    def _current_secrets(self) -> tuple[SecretRef, ...]:
        if self._secrets_provider is None:
            return self.secrets
        return tuple(item for item in self._secrets_provider() if isinstance(item, SecretRef) and item.value)

    def _directory(self, parent: str) -> Path:
        # Parent IDs are opaque, never paths, including legacy session IDs.
        return self.root / hashlib.sha256(parent.encode()).hexdigest()

    def _redact(self, text: str, secrets: tuple[SecretRef, ...] | None = None) -> str:
        return replace_known_secrets(text, self._current_secrets() if secrets is None else secrets)

    def _sanitize(self, value: Any, secrets: tuple[SecretRef, ...] | None = None) -> Any:
        active = self._current_secrets() if secrets is None else secrets
        if isinstance(value, str):
            return replace_known_secrets(value, active)
        if isinstance(value, dict):
            return {replace_known_secrets(str(key), active): self._sanitize(item, active) for key, item in value.items()}
        if isinstance(value, (list, tuple)):
            return [self._sanitize(item, active) for item in value]
        if value is None or isinstance(value, (int, float, bool)):
            return value
        if hasattr(value, "model_dump"):
            return self._sanitize(value.model_dump(), active)
        return replace_known_secrets(str(value), active)

    @staticmethod
    def _truncate_utf8(text: str, max_bytes: int) -> str:
        raw = text.encode("utf-8")
        if len(raw) <= max_bytes:
            return text
        return raw[:max_bytes].decode("utf-8", errors="ignore")

    def append(self, parent: str, run_id: str, event: str, **payload: Any) -> None:
        if not _ID.fullmatch(run_id):
            raise ValueError("Invalid subagent run ID")
        secrets = self._current_secrets()
        record = self._sanitize(dict(timestamp=datetime.now(timezone.utc).isoformat(), run_id=run_id, event=event, **payload), secrets)
        encoded = json.dumps(record, ensure_ascii=False)
        if len(encoded.encode("utf-8")) > MAX_EVENT_BYTES:
            kept: dict[str, Any] = {
                key: record[key]
                for key in (
                    "timestamp", "run_id", "event", "status", "mode", "parent_run_id",
                    "tool_call_id", "depth", "elapsed_seconds", "model",
                )
                if key in record
            }
            if isinstance(record.get("description"), str):
                kept["description"] = self._truncate_utf8(record["description"], 2000)
            kept["truncated"] = True
            if event == "finish":
                kept["summary_truncated"] = True
                source_summary = record.get("result_summary") or record.get("result") or record.get("summary") or ""
                if not isinstance(source_summary, str):
                    source_summary = str(source_summary)
                kept["result_summary"] = self._truncate_utf8(source_summary, 2000)
            encoded = json.dumps(kept, ensure_ascii=False)
            if len(encoded.encode("utf-8")) > MAX_EVENT_BYTES:
                kept.pop("description", None)
                if event == "finish":
                    kept["result_summary"] = self._truncate_utf8(kept["result_summary"], 512)
                encoded = json.dumps(kept, ensure_ascii=False)
        with self._lock:
            directory = self._directory(parent)
            dir_fd = open_private_dir(directory, mode=0o700, create=True)
            try:
                descriptor = os.open(
                    f"{run_id}.jsonl",
                    os.O_WRONLY | os.O_CREAT | os.O_APPEND | os.O_NOFOLLOW | os.O_CLOEXEC,
                    0o600,
                    dir_fd=dir_fd,
                )
            finally:
                os.close(dir_fd)
            try:
                output = os.fdopen(descriptor, "a", encoding="utf-8")
            except BaseException:
                os.close(descriptor)
                raise
            with output:
                fcntl.flock(output.fileno(), fcntl.LOCK_EX)
                try:
                    output.write(encoded + "\n")
                    output.flush()
                finally:
                    fcntl.flock(output.fileno(), fcntl.LOCK_UN)

    def read(self, parent: str, run_id: str | None = None, offset: int = 0, limit: int = 100) -> dict:
        if type(offset) is not int or offset < 0 or type(limit) is not int or not 1 <= limit <= 100:
            raise ValueError("offset must be non-negative and limit must be 1..100")
        directory = self._directory(parent)
        if run_id is None:
            runs = self.list_runs(parent)
            return {"runs": runs[offset:offset + limit]}
        if not _ID.fullmatch(run_id):
            raise ValueError("Invalid subagent run ID")
        secrets = self._current_secrets()
        records, size, next_offset = [], 1024, offset
        with self._lock:
            try:
                descriptor = os.open(directory / f"{run_id}.jsonl", os.O_RDONLY | os.O_NOFOLLOW | os.O_CLOEXEC)
            except FileNotFoundError:
                return {"error": "Subagent log not found in this parent session"}
            try:
                source = os.fdopen(descriptor, encoding="utf-8")
            except BaseException:
                os.close(descriptor)
                raise
            with source:
                fcntl.flock(source.fileno(), fcntl.LOCK_SH)
                try:
                    for index, line in enumerate(source):
                        if index < offset:
                            continue
                        if len(records) >= limit:
                            break
                        line_bytes = len(line.encode("utf-8"))
                        if size + line_bytes > MAX_PAGE_BYTES:
                            if not records:
                                records.append({"event": "oversized", "truncated": True, "bytes": line_bytes})
                                next_offset = index + 1
                            break
                        try:
                            records.append(self._sanitize(json.loads(line), secrets))
                        except json.JSONDecodeError:
                            if not line.endswith("\n"):
                                break  # A crash may leave a partial final line.
                            next_offset = index + 1
                            continue
                        size += line_bytes
                        next_offset = index + 1
                finally:
                    fcntl.flock(source.fileno(), fcntl.LOCK_UN)
        return {"run_id": run_id, "records": records, "next_offset": next_offset}

    def list_runs(self, parent: str) -> list[str]:
        """Every direct child run, newest first. Not limited to one page."""
        directory = self._directory(parent)
        with self._lock:
            if not directory.is_dir():
                return []
            stamped: list[tuple[int, str]] = []
            for path in directory.glob("*.jsonl"):
                if not _ID.fullmatch(path.stem):
                    continue
                try:
                    stamped.append((path.stat().st_mtime_ns, path.stem))
                except FileNotFoundError:
                    continue
            stamped.sort(key=lambda item: item[0], reverse=True)
            return [stem for _, stem in stamped]

    def task_metadata(self, parent: str, run_id: str) -> dict[str, Any] | None:
        """The start record and the last finish record, ignoring page limits.

        A start without a finish is ``unconfirmed``. It is not reported as running:
        the process that wrote the start may already be gone.
        """
        if not _ID.fullmatch(run_id):
            raise ValueError("Invalid subagent run ID")
        start: dict[str, Any] | None = None
        finish: dict[str, Any] | None = None
        with self._lock:
            try:
                descriptor = os.open(self._directory(parent) / f"{run_id}.jsonl", os.O_RDONLY | os.O_NOFOLLOW | os.O_CLOEXEC)
            except FileNotFoundError:
                return None
            try:
                source = os.fdopen(descriptor, encoding="utf-8")
            except BaseException:
                os.close(descriptor)
                raise
            with source:
                fcntl.flock(source.fileno(), fcntl.LOCK_SH)
                try:
                    for line in source:
                        if not line.strip():
                            continue
                        try:
                            record = json.loads(line)
                        except json.JSONDecodeError:
                            if not line.endswith("\n"):
                                break
                            continue
                        if not isinstance(record, dict):
                            continue
                        event = record.get("event")
                        if event == "start" and start is None:
                            start = record
                        elif event == "finish":
                            finish = record
                finally:
                    fcntl.flock(source.fileno(), fcntl.LOCK_UN)
        if start is None and finish is None:
            return None
        start = start or {}
        finish = finish or {}

        def text(*records: dict[str, Any], key: str) -> str:
            for record in records:
                value = record.get(key)
                if isinstance(value, str) and value:
                    return value
            return ""

        def depth_of(*records: dict[str, Any]) -> int:
            for record in records:
                value = record.get("depth")
                if type(value) is int and not isinstance(value, bool) and value > 0:
                    return value
            return 1

        recorded = str(finish.get("status") or "")
        status = recorded if recorded in {"completed", "failed", "cancelled"} else "unconfirmed"
        item: dict[str, Any] = {
            "run_id": run_id,
            "parent_run_id": text(start, finish, key="parent_run_id") or parent,
            "tool_call_id": text(start, finish, key="tool_call_id"),
            "depth": depth_of(start, finish),
            "description": text(start, finish, key="description"),
            "mode": text(start, finish, key="mode") or "sync",
            "status": status,
            "elapsed_seconds": finish.get("elapsed_seconds"),
            "started_at": str(start.get("timestamp") or ""),
        }
        if finish.get("summary_truncated") and isinstance(finish.get("result_summary"), str):
            item["result_summary"] = finish["result_summary"]
            item["summary_truncated"] = True
        elif isinstance(finish.get("result"), str):
            item["result"] = finish["result"]
        return self._sanitize(item, self._current_secrets())
