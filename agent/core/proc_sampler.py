"""Pure stdlib Linux process-tree & host resource telemetry sampler (shared by local Companion and SSH remote worker)."""

from __future__ import annotations

from collections import deque
from collections.abc import Callable, Collection, Sequence
from dataclasses import dataclass
import os
from pathlib import Path
import shutil
import subprocess
from time import monotonic

_SHELL_NAMES = frozenset({"sh", "bash", "dash", "zsh"})
_MAX_EXTERNAL_WATCHES = 6
SPARK_CHARS = "▁▂▃▄▅▆▇█"

try:
    _CLK_TCK = int(os.sysconf("SC_CLK_TCK")) or 100
except (AttributeError, ValueError, OSError):
    _CLK_TCK = 100

try:
    _PAGE_SIZE = int(os.sysconf("SC_PAGE_SIZE")) or 4096
except (AttributeError, ValueError, OSError):
    _PAGE_SIZE = 4096


@dataclass(frozen=True)
class Service:
    host_pid: int
    started: str
    pid: int
    name: str
    sandbox: bool
    ports: tuple[int, ...] = ()
    target: str = "local"
    forwarded_ports: tuple[tuple[int, int], ...] = ()
    proc_count: int = 1
    cpu_pct: float | None = None
    ram_bytes: int | None = None
    ram_pct: float | None = None
    gpu_pct: int | None = None
    vram_bytes: int | None = None
    vram_total_bytes: int | None = None
    io_read_bps: float | None = None
    io_write_bps: float | None = None
    io_read_total: int | None = None
    io_write_total: int | None = None
    external: bool = False
    watch_key: str = ""
    root_pid: int = 0
    root_started: str = ""

    @property
    def key(self) -> str:
        """Stable identifier for pinning, sparklines, and lifecycle diffing."""
        return self.watch_key or f"{self.target}:{self.host_pid}:{self.started}"


def _format_si(value: float, *, suffix: str, large_mb_cutoff: float = 10.0) -> str:
    size = max(0.0, value)
    if size < 1024:
        return f"{int(size)}B{suffix}"
    if size < 1024**2:
        return f"{size / 1024:.0f}K{suffix}"
    if size < 1024**3:
        mb = size / (1024**2)
        return f"{mb:.1f}M{suffix}" if mb < large_mb_cutoff else f"{mb:.0f}M{suffix}"
    if size < 1024**4 or suffix:
        gb = size / (1024**3)
        return f"{gb:.1f}G{suffix}" if (suffix or gb < 100) else f"{gb:.0f}G{suffix}"
    return f"{size / (1024**4):.1f}T"


def format_bytes(value: int | float | None) -> str:
    """Compact human-readable byte string (e.g. 420M, 18.4G)."""
    return "N/A" if value is None else _format_si(float(value), suffix="", large_mb_cutoff=10.0)


def format_rate(bps: float | None) -> str:
    """Compact throughput string (e.g. 1.8G/s, 0.2M/s, 0B/s)."""
    if bps is None:
        return "…"
    rate = max(0.0, float(bps))
    if rate < 1:
        return "0B/s"
    return _format_si(rate, suffix="/s", large_mb_cutoff=100.0)


def sparkline(values: Sequence[float | None], width: int = 8, *, ceiling: float = 100.0) -> str:
    """Render up to ``width`` samples as Unicode block sparkline characters."""
    if width <= 0:
        return ""
    tail = list(values[-width:])
    scale = max(1.0, float(ceiling))
    last = len(SPARK_CHARS) - 1
    out: list[str] = [" "] * (width - len(tail))
    for item in tail:
        if item is None:
            out.append("·")
        else:
            ratio = min(1.0, max(0.0, float(item) / scale))
            out.append(SPARK_CHARS[min(last, int(round(ratio * last)))])
    return "".join(out)


def _listening(directory: Path) -> dict[str, int]:
    inodes: dict[str, int] = {}
    for proto in ("tcp", "tcp6"):
        try:
            lines = (directory / "net" / proto).read_text().splitlines()[1:]
        except OSError:
            continue
        for line in lines:
            fields = line.split()
            if len(fields) > 9 and fields[3] == "0A":
                try:
                    inodes[f"socket:[{fields[9]}]"] = int(fields[1].rsplit(":", 1)[-1], 16)
                except ValueError:
                    continue
    return inodes


def _read_mem_total_bytes(proc: Path) -> int:
    try:
        for line in (proc / "meminfo").read_text().splitlines():
            if line.startswith("MemTotal:"):
                parts = line.split()
                if len(parts) >= 2 and parts[1].isdigit():
                    return int(parts[1]) * 1024
    except OSError:
        pass
    return 0


def _read_proc_io(pdir: Path) -> tuple[int | None, int | None]:
    read_bytes: int | None = None
    write_bytes: int | None = None
    try:
        for line in (pdir / "io").read_text().splitlines():
            if line.startswith("read_bytes:"):
                read_bytes = int(line.split(":", 1)[1].strip())
            elif line.startswith("write_bytes:"):
                write_bytes = int(line.split(":", 1)[1].strip())
    except (OSError, ValueError):
        return None, None
    return read_bytes, write_bytes


def _read_proc_name(pdir: Path) -> tuple[str, str, str]:
    try:
        comm = (pdir / "comm").read_text(errors="replace").strip()
    except OSError:
        comm = ""
    try:
        raw_argv = (pdir / "cmdline").read_bytes().decode(errors="replace").split("\0")
    except OSError:
        raw_argv = []
    argv = [part for part in raw_argv if part]
    name = comm or "process"
    if comm.startswith(("python", "node")) and len(raw_argv) > 1:
        if raw_argv[1] == "-m" and len(raw_argv) > 2 and raw_argv[2]:
            name = raw_argv[2]
        elif raw_argv[1] and not raw_argv[1].startswith("-"):
            name = Path(raw_argv[1]).name
    return name, comm, " ".join(argv)


def _read_proc_ports(pdir: Path, listeners: dict[str, dict[str, int]]) -> tuple[int, ...]:
    try:
        ns = os.readlink(pdir / "ns/net")
    except OSError:
        return ()
    sockets = listeners.get(ns)
    if sockets is None:
        sockets = _listening(pdir)
        listeners[ns] = sockets
    if not sockets:
        return ()
    ports: set[int] = set()
    try:
        for fd in (pdir / "fd").iterdir():
            try:
                port = sockets.get(os.readlink(fd))
                if port is not None:
                    ports.add(port)
            except OSError:
                continue
    except OSError:
        pass
    return tuple(sorted(ports))


def _read_ns_pid(pdir: Path, host_pid: int) -> tuple[int, bool]:
    try:
        for line in (pdir / "status").read_text(errors="replace").splitlines():
            if line.startswith("NSpid:"):
                parts = line.split()[1:]
                if parts:
                    return int(parts[-1]), len(parts) > 1
    except (OSError, ValueError):
        pass
    return host_pid, False


@dataclass
class _GpuSnapshot:
    vram_by_pid: dict[int, tuple[int, set[str]]]
    sm_by_pid: dict[int, int]
    gpu_totals: dict[str, int]
    host_util: int | None = None


def _query_nvidia_gpu(
    exe: str | None,
    cached_totals: dict[str, int] | None,
    *,
    need_pmon_pids: Collection[int] | None = None,
) -> tuple[_GpuSnapshot | None, dict[str, int] | None]:
    """Query per-PID VRAM and SM% from nvidia-smi, avoiding redundant forks."""
    if not exe:
        return None, cached_totals
    vram_by_pid: dict[int, tuple[int, set[str]]] = {}
    sm_by_pid: dict[int, int] = {}
    try:
        res = subprocess.run(
            [exe, "--query-compute-apps=gpu_uuid,pid,used_gpu_memory", "--format=csv,noheader,nounits"],
            capture_output=True,
            text=True,
            timeout=0.8,
            check=True,
        )
        for line in res.stdout.splitlines():
            parts = [p.strip() for p in line.split(",")]
            if len(parts) < 3 or not parts[1].isdigit():
                continue
            uuid, pid = parts[0], int(parts[1])
            try:
                vram_mib = float(parts[2])
            except ValueError:
                vram_mib = 0.0
            vram_bytes = max(0, int(round(vram_mib * 1024 * 1024)))
            prev_bytes, uuids = vram_by_pid.get(pid, (0, set()))
            uuids.add(uuid)
            vram_by_pid[pid] = (prev_bytes + vram_bytes, uuids)
    except (OSError, ValueError, subprocess.SubprocessError):
        return None, cached_totals

    totals = cached_totals
    if totals is None and vram_by_pid:
        parsed: dict[str, int] = {}
        try:
            res = subprocess.run(
                [exe, "--query-gpu=uuid,memory.total", "--format=csv,noheader,nounits"],
                capture_output=True,
                text=True,
                timeout=0.8,
                check=True,
            )
            for line in res.stdout.splitlines():
                parts = [p.strip() for p in line.split(",")]
                if len(parts) >= 2:
                    try:
                        parsed[parts[0]] = max(0, int(round(float(parts[1]) * 1024 * 1024)))
                    except ValueError:
                        continue
            if parsed:
                totals = parsed  # Only cache on non-empty success; retry after transient failure.
        except (OSError, ValueError, subprocess.SubprocessError):
            pass

    # Only invoke blocking `nvidia-smi pmon` when tracked PIDs actually hold VRAM.
    run_pmon = bool(vram_by_pid) and (
        need_pmon_pids is None or any(pid in vram_by_pid for pid in need_pmon_pids)
    )
    if run_pmon:
        try:
            res = subprocess.run(
                [exe, "pmon", "-c", "1", "-s", "u"],
                capture_output=True,
                text=True,
                timeout=0.8,
                check=True,
            )
            for line in res.stdout.splitlines():
                stripped = line.strip()
                if not stripped or stripped.startswith("#"):
                    continue
                cols = stripped.split()
                if len(cols) >= 4 and cols[1].isdigit() and cols[3].isdigit():
                    pid, sm = int(cols[1]), int(cols[3])
                    sm_by_pid[pid] = max(sm_by_pid.get(pid, 0), sm)
        except (OSError, ValueError, subprocess.SubprocessError):
            pass

    return _GpuSnapshot(vram_by_pid=vram_by_pid, sm_by_pid=sm_by_pid, gpu_totals=totals or {}), totals


@dataclass(slots=True)
class _RawProc:
    pid: int
    ppid: int
    started: str
    cpu_ticks: int
    rss_bytes: int
    same_uid: bool
    owner_val: str | None
    pdir: Path


@dataclass(slots=True)
class _ProcDetail:
    name: str
    comm: str
    cmdline: str
    ns_pid: int
    sandbox: bool
    ports: tuple[int, ...]
    io_read: int | None
    io_write: int | None


class ProcServiceSampler:
    """Transport-agnostic Linux process-tree monitor computing CPU%, GPU/VRAM, RAM, and Disk I/O."""

    def __init__(
        self,
        proc: Path = Path("/proc"),
        *,
        owner_prefix: bytes = b"",
        active_provider: Callable[[], Collection[str]] = lambda: (),
        target: str = "local",
        gpu_sampler: Callable[[], _GpuSnapshot | None] | None = None,
        clock: Callable[[], float] = monotonic,
    ) -> None:
        self.proc = proc
        self._owner_prefix = owner_prefix
        self._active_provider = active_provider
        self._target = target
        self._gpu_sampler = gpu_sampler
        self._clock = clock
        self._prev_proc: dict[tuple[int, str], tuple[int, int | None, int | None, float]] = {}
        self._gpu_totals: dict[str, int] | None = None
        self._mem_total_cache: int | None = None
        self._nvidia_smi_checked = False
        self._nvidia_smi_exe: str | None = None

    def _nvidia_exe(self) -> str | None:
        if not self._nvidia_smi_checked:
            self._nvidia_smi_exe = shutil.which("nvidia-smi")
            self._nvidia_smi_checked = True
        return self._nvidia_smi_exe

    def _mem_total(self) -> int:
        if self._mem_total_cache is None or self.proc != Path("/proc"):
            val = _read_mem_total_bytes(self.proc)
            if self.proc == Path("/proc") and val > 0:
                self._mem_total_cache = val
            return val
        return self._mem_total_cache

    def _sample_gpu(self, candidate_pids: Collection[int]) -> _GpuSnapshot | None:
        if self._gpu_sampler is not None:
            return self._gpu_sampler()
        if self.proc != Path("/proc"):
            return None
        snap, self._gpu_totals = _query_nvidia_gpu(
            self._nvidia_exe(), self._gpu_totals, need_pmon_pids=candidate_pids,
        )
        return snap

    def sample(self, watches: Collection[str] = ()) -> tuple[Service, ...]:
        now = self._clock()
        mem_total = self._mem_total()
        prefix = self._owner_prefix
        active = set(self._active_provider())
        my_uid = os.getuid()
        my_pid = os.getpid() if self.proc == Path("/proc") else -1

        watch_pids: set[int] = set()
        watch_terms: list[str] = []
        for raw in watches:
            spec = str(raw or "").strip()
            if not spec:
                continue
            if spec.isdigit():
                watch_pids.add(int(spec))
            else:
                watch_terms.append(spec.lower())
        has_watches = bool(watch_pids or watch_terms)

        nodes: dict[int, _RawProc] = {}
        children: dict[int, list[int]] = {}
        try:
            entries = list(self.proc.iterdir())
        except OSError:
            return ()

        for path in entries:
            if not path.name.isdigit():
                continue
            pid = int(path.name)
            if pid == my_pid:
                continue
            try:
                st = path.stat()
                same_uid = st.st_uid == my_uid
                if not same_uid and not has_watches:
                    continue
                owner_val: str | None = None
                if same_uid and prefix:
                    try:
                        env_bytes = (path / "environ").read_bytes()
                        if prefix in env_bytes:
                            marker = next((v for v in env_bytes.split(b"\0") if v.startswith(prefix)), None)
                            if marker is not None:
                                owner_val = marker.split(b"=", 1)[1].decode(errors="replace")
                    except OSError:
                        pass
                stat_text = (path / "stat").read_text(errors="replace")
                parts = stat_text.rsplit(")", 1)[1].split()
                if parts[0] == "Z":
                    continue
                ppid = int(parts[1])
                cpu_ticks = int(parts[11]) + int(parts[12])
                started = parts[19]
                rss_bytes = max(0, int(parts[21])) * _PAGE_SIZE
            except (OSError, ValueError, IndexError):
                continue
            nodes[pid] = _RawProc(pid, ppid, started, cpu_ticks, rss_bytes, same_uid, owner_val, path)
            children.setdefault(ppid, []).append(pid)

        cli_pids = {pid for pid, n in nodes.items() if n.owner_val is not None}
        # Skip GPU subprocesses completely when there are zero CLI-owned processes and zero watches.
        if not cli_pids and not has_watches:
            self._prev_proc = {}
            return ()

        name_cache: dict[int, tuple[str, str, str]] = {}

        def proc_name(pid: int) -> tuple[str, str, str]:
            cached = name_cache.get(pid)
            if cached is None:
                cached = _read_proc_name(nodes[pid].pdir)
                name_cache[pid] = cached
            return cached

        # Pre-match external watch PIDs so GPU pmon only runs if relevant PIDs exist.
        matched_ext: set[int] = set()
        if has_watches:
            for pid, raw in nodes.items():
                if pid in cli_pids:
                    continue
                if pid in watch_pids:
                    matched_ext.add(pid)
                elif watch_terms:
                    name, comm, cmdline = proc_name(pid)
                    if not cmdline and raw.rss_bytes == 0:
                        continue
                    haystack = f"{comm} {name} {cmdline}".lower()
                    if any(term in haystack for term in watch_terms):
                        matched_ext.add(pid)

        def collect_subtree(root_pid: int, *, excluded: set[int] = frozenset()) -> list[int]:
            seen: list[int] = []
            visited: set[int] = set()
            queue: deque[int] = deque([root_pid])
            while queue:
                cur = queue.popleft()
                if cur in visited or cur in excluded or cur not in nodes:
                    continue
                visited.add(cur)
                seen.append(cur)
                for child in children.get(cur, ()):
                    if child not in visited:
                        queue.append(child)
            return seen

        # Expand candidate PIDs for GPU sampling.
        gpu_candidates: set[int] = set(cli_pids)
        for pid in matched_ext:
            gpu_candidates.update(collect_subtree(pid))
        gpu_snap = self._sample_gpu(gpu_candidates) if gpu_candidates else None

        listeners: dict[str, dict[str, int]] = {}
        details_cache: dict[int, _ProcDetail] = {}

        def detail_of(pid: int) -> _ProcDetail:
            cached = details_cache.get(pid)
            if cached is not None:
                return cached
            raw = nodes[pid]
            name, comm, cmdline = proc_name(pid)
            ns_pid, sandbox = _read_ns_pid(raw.pdir, pid) if raw.same_uid else (pid, False)
            ports = _read_proc_ports(raw.pdir, listeners) if raw.same_uid else ()
            io_read, io_write = _read_proc_io(raw.pdir)
            info = _ProcDetail(name, comm, cmdline, ns_pid, sandbox, ports, io_read, io_write)
            details_cache[pid] = info
            return info

        next_prev: dict[tuple[int, str], tuple[int, int | None, int | None, float]] = {}

        def build_service(root_pid: int, tree_pids: list[int], *, external: bool) -> Service:
            root_node = nodes[root_pid]
            root_detail = detail_of(root_pid)
            ports_set: set[int] = set()
            total_ram = 0
            cpu_sum = 0.0
            has_cpu = False
            io_r_total = io_w_total = 0
            has_io_total = False
            io_r_bps = io_w_bps = 0.0
            has_io_rate = False
            vram_sum = 0
            vram_uuids: set[str] = set()
            has_vram = False
            gpu_sm_max: int | None = None

            for pid in tree_pids:
                raw = nodes[pid]
                det = detail_of(pid)
                ports_set.update(det.ports)
                total_ram += raw.rss_bytes

                key = (pid, raw.started)
                prev = self._prev_proc.get(key)
                if prev is not None:
                    dt = now - prev[3]
                    if dt > 0.05:
                        cpu_sum += (max(0, raw.cpu_ticks - prev[0]) / _CLK_TCK / dt) * 100.0
                        has_cpu = True
                        if det.io_read is not None and prev[1] is not None:
                            io_r_bps += max(0, det.io_read - prev[1]) / dt
                            has_io_rate = True
                        if det.io_write is not None and prev[2] is not None:
                            io_w_bps += max(0, det.io_write - prev[2]) / dt
                            has_io_rate = True
                next_prev[key] = (raw.cpu_ticks, det.io_read, det.io_write, now)

                if det.io_read is not None:
                    io_r_total += det.io_read
                    has_io_total = True
                if det.io_write is not None:
                    io_w_total += det.io_write
                    has_io_total = True
                if gpu_snap is not None:
                    vram_entry = gpu_snap.vram_by_pid.get(pid)
                    if vram_entry is not None:
                        vram_sum += vram_entry[0]
                        vram_uuids.update(vram_entry[1])
                        has_vram = True
                    sm = gpu_snap.sm_by_pid.get(pid)
                    if sm is not None:
                        gpu_sm_max = sm if gpu_sm_max is None else max(gpu_sm_max, sm)

            rep_pid = root_pid
            if len(tree_pids) > 1 and root_detail.comm in _SHELL_NAMES and not root_detail.ports:
                cands = [p for p in tree_pids if p != root_pid and detail_of(p).comm not in _SHELL_NAMES]
                if cands:
                    rep_pid = max(
                        cands,
                        key=lambda p: (
                            1 if detail_of(p).ports else 0,
                            gpu_snap.vram_by_pid.get(p, (0, set()))[0] if gpu_snap else 0,
                            nodes[p].rss_bytes,
                            -p,
                        ),
                    )
            rep_node = nodes[rep_pid]
            rep_det = detail_of(rep_pid)
            vram_total: int | None = None
            if has_vram and gpu_snap is not None and vram_uuids:
                total_sum = sum(gpu_snap.gpu_totals.get(u, 0) for u in vram_uuids)
                vram_total = total_sum if total_sum > 0 else None

            prefix_tag = f"{self._target}:ext" if external else self._target
            return Service(
                host_pid=rep_node.pid,
                started=rep_node.started,
                pid=rep_det.ns_pid,
                name=rep_det.name,
                sandbox=rep_det.sandbox,
                ports=tuple(sorted(ports_set)),
                target=self._target,
                proc_count=len(tree_pids),
                cpu_pct=round(cpu_sum, 1) if has_cpu else None,
                ram_bytes=total_ram,
                ram_pct=round(100.0 * total_ram / mem_total, 1) if mem_total > 0 else None,
                gpu_pct=gpu_sm_max,
                vram_bytes=vram_sum if has_vram else None,
                vram_total_bytes=vram_total,
                io_read_bps=round(io_r_bps, 1) if has_io_rate else None,
                io_write_bps=round(io_w_bps, 1) if has_io_rate else None,
                io_read_total=io_r_total if has_io_total else None,
                io_write_total=io_w_total if has_io_total else None,
                external=external,
                watch_key=f"{prefix_tag}:{root_node.pid}:{root_node.started}",
                root_pid=root_node.pid,
                root_started=root_node.started,
            )

        effective_cli: set[int] = set()
        for pid in cli_pids:
            raw = nodes[pid]
            # Avoid reading /proc/<pid>/fd for non-active shells unless needed.
            if raw.owner_val in active and any(c in cli_pids for c in children.get(pid, ())):
                _, comm, _ = proc_name(pid)
                if comm in _SHELL_NAMES and not detail_of(pid).ports:
                    continue
            effective_cli.add(pid)

        cli_roots = sorted(p for p in effective_cli if nodes[p].ppid not in effective_cli)
        cli_services: list[Service] = []
        used_pids: set[int] = set()
        for root_pid in cli_roots:
            tree = collect_subtree(root_pid, excluded=used_pids)
            if not tree:
                continue
            has_finished = any(nodes[p].owner_val not in active for p in tree if nodes[p].owner_val is not None)
            has_gpu = bool(gpu_snap and any(p in gpu_snap.vram_by_pid for p in tree))
            has_port = has_finished or has_gpu or any(detail_of(p).ports for p in tree)
            if not (has_finished or has_port or has_gpu):
                continue
            used_pids.update(tree)
            cli_services.append(build_service(root_pid, tree, external=False))

        ext_services: list[Service] = []
        if matched_ext:
            matched_ext -= used_pids
            ext_roots: list[int] = []
            for pid in sorted(matched_ext):
                cur = nodes[pid].ppid
                depth = 0
                has_anc = False
                while cur in nodes and depth < 32:
                    if cur in matched_ext:
                        has_anc = True
                        break
                    nxt = nodes[cur].ppid
                    if nxt == cur:
                        break
                    cur = nxt
                    depth += 1
                if not has_anc:
                    ext_roots.append(pid)

            ext_used = set(used_pids)
            for root_pid in ext_roots:
                tree = collect_subtree(root_pid, excluded=ext_used)
                if not tree:
                    continue
                ext_used.update(tree)
                ext_services.append(build_service(root_pid, tree, external=True))
            ext_services.sort(
                key=lambda row: (row.vram_bytes or 0, row.ram_bytes or 0, row.cpu_pct or 0.0, -row.host_pid),
                reverse=True,
            )
            ext_services = ext_services[:_MAX_EXTERNAL_WATCHES]

        self._prev_proc = next_prev
        cli_services.sort(key=lambda row: row.host_pid)
        return tuple(cli_services + ext_services)


class HostResourceSampler:
    """Host CPU / GPU / RAM / Disk sampler with cached DRM / nvidia-smi probes."""

    def __init__(self, workspace: Path | str) -> None:
        self.workspace = workspace
        self.disk_bytes: dict[str, int] | None = None
        self.previous: tuple[int, int] | None = None
        self._gpu_probe_done = False
        self._drm_path: Path | None = None
        self._nvidia_smi: str | None = None

    def _resolve_gpu_source(self) -> None:
        if self._gpu_probe_done:
            return
        self._gpu_probe_done = True
        try:
            self._drm_path = next(Path("/sys/class/drm").glob("card*/device/gpu_busy_percent"), None)
        except OSError:
            self._drm_path = None
        if self._drm_path is None:
            self._nvidia_smi = shutil.which("nvidia-smi")

    def sample(self) -> tuple[int | None, int | None, int | None, int | None]:
        cpu = ram = gpu = None
        try:
            ticks = list(map(int, Path("/proc/stat").read_text().splitlines()[0].split()[1:9]))
            total, idle = sum(ticks), ticks[3] + ticks[4]
            if self.previous and total > self.previous[0]:
                cpu = round(100 * (1 - (idle - self.previous[1]) / (total - self.previous[0])))
            self.previous = (total, idle)
            mem_total = mem_avail = None
            for line in Path("/proc/meminfo").read_text().splitlines():
                if line.startswith("MemTotal:"):
                    mem_total = int(line.split()[1])
                elif line.startswith("MemAvailable:"):
                    mem_avail = int(line.split()[1])
                if mem_total is not None and mem_avail is not None:
                    break
            if mem_total and mem_avail is not None:
                ram = round(100 * (1 - mem_avail / mem_total))
        except (OSError, KeyError, ValueError, IndexError, ZeroDivisionError):
            pass

        self._resolve_gpu_source()
        try:
            if self._drm_path is not None:
                gpu = int(self._drm_path.read_text())
            elif self._nvidia_smi:
                result = subprocess.run(
                    [self._nvidia_smi, "--query-gpu=utilization.gpu", "--format=csv,noheader,nounits"],
                    capture_output=True,
                    text=True,
                    timeout=0.8,
                    check=True,
                )
                gpu = int(result.stdout.splitlines()[0])
        except (OSError, ValueError, IndexError, subprocess.SubprocessError):
            pass

        try:
            usage = shutil.disk_usage(self.workspace)
            self.disk_bytes = {"capacity": usage.total, "used": usage.used}
            disk: int | None = round(100 * usage.used / usage.total)
        except (OSError, ZeroDivisionError):
            disk = None
            self.disk_bytes = None
        return cpu, gpu, ram, disk
