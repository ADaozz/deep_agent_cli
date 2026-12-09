"""Compaction quality, latency, and token-cost telemetry tracker (stdlib-only)."""

from __future__ import annotations

from collections import deque
from threading import Lock
from typing import Any

from agent.context.contracts import CompactionMetricsRecord


class CompactionMetricsTracker:
    """Thread-safe bounded ring buffer of compaction telemetry records."""

    def __init__(self, *, max_records: int = 64) -> None:
        self._lock = Lock()
        self._records: deque[CompactionMetricsRecord] = deque(maxlen=max(1, int(max_records)))
        self._prune_hits = 0
        self._prune_saved_tokens = 0
        self._overflow_recoveries = 0

    def record_compaction(self, record: CompactionMetricsRecord) -> None:
        with self._lock:
            self._records.append(record)

    def record_prune(self, saved_tokens: int) -> None:
        if saved_tokens <= 0:
            return
        with self._lock:
            self._prune_hits += 1
            self._prune_saved_tokens += int(saved_tokens)

    def record_overflow_recovery(self) -> None:
        with self._lock:
            self._overflow_recoveries += 1

    def records(self) -> tuple[CompactionMetricsRecord, ...]:
        with self._lock:
            return tuple(self._records)

    def summary(self) -> dict[str, Any]:
        with self._lock:
            items = list(self._records)
            prune_hits = self._prune_hits
            prune_saved = self._prune_saved_tokens
            overflows = self._overflow_recoveries
        total_saved = sum(r.saved_tokens for r in items)
        avg_ratio = (
            sum(r.compression_ratio for r in items) / len(items)
            if items
            else None
        )
        avg_ms = sum(r.duration_ms for r in items) / len(items) if items else None
        fallbacks = sum(1 for r in items if r.fallback_used)
        return {
            "compaction_count": len(items),
            "compaction_saved_tokens": total_saved,
            "avg_compression_ratio": avg_ratio,
            "avg_duration_ms": avg_ms,
            "fallback_count": fallbacks,
            "prune_hits": prune_hits,
            "prune_saved_tokens": prune_saved,
            "overflow_recoveries": overflows,
        }


__all__ = ["CompactionMetricsTracker"]
