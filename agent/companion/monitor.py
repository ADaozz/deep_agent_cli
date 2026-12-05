"""Local Linux host & process telemetry adapter delegating to `agent.core.proc_sampler`."""

from __future__ import annotations

from collections.abc import Callable, Collection, Sequence
from pathlib import Path
from time import monotonic

from agent.core.proc_sampler import (
    SPARK_CHARS,
    HostResourceSampler,
    ProcServiceSampler,
    Service,
    _GpuSnapshot,
    format_bytes,
    format_rate,
    sparkline,
)
from agent.execution.service_observation import OWNER, OWNER_VARIABLE, active_commands

__all__ = [
    "SPARK_CHARS",
    "Service",
    "ServiceMonitor",
    "Resources",
    "_GpuSnapshot",
    "format_bytes",
    "format_rate",
    "sparkline",
    "services",
]


class ServiceMonitor(ProcServiceSampler):
    """Local service monitor bound to this CLI process's `DEEP_AGENT_EXECUTION_OWNER`."""

    def __init__(
        self,
        proc: Path = Path("/proc"),
        *,
        owner_prefix: bytes | None = None,
        active_provider: Callable[[], Collection[str]] | None = None,
        gpu_sampler: Callable[[], _GpuSnapshot | None] | None = None,
        clock: Callable[[], float] = monotonic,
    ) -> None:
        super().__init__(
            proc,
            owner_prefix=owner_prefix if owner_prefix is not None else f"{OWNER_VARIABLE}={OWNER}:".encode(),
            active_provider=active_provider if active_provider is not None else active_commands,
            target="local",
            gpu_sampler=gpu_sampler,
            clock=clock,
        )


def services(proc: Path = Path("/proc"), *, watches: Sequence[str] = ()) -> tuple[Service, ...]:
    """One-shot local service snapshot (CPU/IO rates become populated on stateful ServiceMonitor)."""
    return ServiceMonitor(proc).sample(watches=watches)


Resources = HostResourceSampler
