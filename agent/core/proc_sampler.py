"""Pure stdlib Linux process-tree & host resource telemetry sampler (shared by local Companion and SSH worker)."""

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


def _sysconf(name: str, default: int) -> int:
    try:
        return int(os.sysconf(name)) or default
    except (AttributeError, ValueError, OSError):
        return default


_CLK_TCK = _sysconf("SC_CLK_TCK", 100)
_PAGE_SIZE = _sysconf("SC_PAGE_SIZE", 4096)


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
    return "N/A" if value is None else _format_si(float(value), suffix="", large_mb_cutoff=10.0)


def format_rate(bps: float | None) -> str:
    if bps is None:
        return "…"
    rate = max(0.0, float(bps))
    return "0B/s" if rate < 1 else _format_si(rate, suffix="/s", large_mb_cutoff=100.0)


def sparkline(values: Sequence[float | None], width: int = 8, *, ceiling: float = 100.0) -> str:
    if width <= 0:
        return ""
    tail, scale, last = list(values[-width:]), max(1.0, float(ceiling)), len(SPARK_CHARS) - 1
    out = [" "] * (width - len(tail))
    for item in tail:
        out.append("·" if item is None else SPARK_CHARS[min(last, int(round(min(1.0, max(0.0, float(item) / scale)) * last)))])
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
            if line.startswith("MemTotal:") and len(parts := line.split()) >= 2 and parts[1].isdigit():
                return int(parts[1]) * 1024
    except OSError:
        pass
    return 0


def _read_proc_io(pdir: Path) -> tuple[int | None, int | None]:
    read_b = write_b = None
    try:
        for line in (pdir / "io").read_text().splitlines():
            if line.startswith("read_bytes:"):
                read_b = int(line.split(":", 1)[1].strip())
            elif line.startswith("write_bytes:"):
                write_b = int(line.split(":", 1)[1].strip())
    except (OSError, ValueError):
        return None, None
    return read_b, write_b


def _read_proc_name(pdir: Path) -> tuple[str, str, str]:
    try:
        comm = (pdir / "comm").read_text(errors="replace").strip()
    except OSError:
        comm = ""
    try:
        raw_argv = (pdir / "cmdline").read_bytes().decode(errors="replace").split("\0")
    except OSError:
        raw_argv = []
    name = comm or "process"
    if comm.startswith(("python", "node")) and len(raw_argv) > 1:
        if raw_argv[1] == "-m" and len(raw_argv) > 2 and raw_argv[2]:
            name = raw_argv[2]
        elif raw_argv[1] and not raw_argv[1].startswith("-"):
            name = Path(raw_argv[1]).name
    return name, comm, " ".join(p for p in raw_argv if p)


def _read_proc_ports(pdir: Path, listeners: dict[str, dict[str, int]]) -> tuple[int, ...]:
    try:
        ns = os.readlink(pdir / "ns/net")
    except OSError:
        return ()
    if (sockets := listeners.get(ns)) is None:
        sockets = listeners[ns] = _listening(pdir)
    if not sockets:
        return ()
    ports: set[int] = set()
    try:
        for fd in (pdir / "fd").iterdir():
            try:
                if (port := sockets.get(os.readlink(fd))) is not None:
                    ports.add(port)
            except OSError:
                continue
    except OSError:
        pass
    return tuple(sorted(ports))


def _read_ns_pid(pdir: Path, host_pid: int) -> tuple[int, bool]:
    try:
        for line in (pdir / "status").read_text(errors="replace").splitlines():
            if line.startswith("NSpid:") and (parts := line.split()[1:]):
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


def _run_smi(exe: str, *args: str) -> str | None:
    try:
        return subprocess.run([exe, *args], capture_output=True, text=True, timeout=0.8, check=True).stdout
    except (OSError, ValueError, subprocess.SubprocessError):
        return None


def _query_nvidia_gpu(
    exe: str | None, cached_totals: dict[str, int] | None, *, need_pmon_pids: Collection[int] | None = None,
) -> tuple[_GpuSnapshot | None, dict[str, int] | None]:
    if not exe or (apps_out := _run_smi(exe, "--query-compute-apps=gpu_uuid,pid,used_gpu_memory", "--format=csv,noheader,nounits")) is None:
        return None, cached_totals
    vram_by_pid: dict[int, tuple[int, set[str]]] = {}
    sm_by_pid: dict[int, int] = {}
    for line in apps_out.splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) < 3 or not parts[1].isdigit():
            continue
        uuid, pid = parts[0], int(parts[1])
        try:
            vram_mib = float(parts[2])
        except ValueError:
            vram_mib = 0.0
        prev_b, uuids = vram_by_pid.get(pid, (0, set()))
        uuids.add(uuid)
        vram_by_pid[pid] = (prev_b + max(0, int(round(vram_mib * 1024 * 1024))), uuids)
    totals = cached_totals
    if totals is None and vram_by_pid and (tot_out := _run_smi(exe, "--query-gpu=uuid,memory.total", "--format=csv,noheader,nounits")) is not None:
        parsed: dict[str, int] = {}
        for line in tot_out.splitlines():
            parts = [p.strip() for p in line.split(",")]
            if len(parts) >= 2:
                try:
                    parsed[parts[0]] = max(0, int(round(float(parts[1]) * 1024 * 1024)))
                except ValueError:
                    continue
        if parsed:
            totals = parsed
    if vram_by_pid and (need_pmon_pids is None or any(pid in vram_by_pid for pid in need_pmon_pids)):
        if (pmon_out := _run_smi(exe, "pmon", "-c", "1", "-s", "u")) is not None:
            for line in pmon_out.splitlines():
                if (s := line.strip()) and not s.startswith("#") and len(cols := s.split()) >= 4 and cols[1].isdigit() and cols[3].isdigit():
                    pid, sm = int(cols[1]), int(cols[3])
                    sm_by_pid[pid] = max(sm_by_pid.get(pid, 0), sm)
    return _GpuSnapshot(vram_by_pid, sm_by_pid, totals or {}), totals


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
        self, proc: Path = Path("/proc"), *, owner_prefix: bytes = b"",
        active_provider: Callable[[], Collection[str]] = lambda: (), target: str = "local",
        gpu_sampler: Callable[[], _GpuSnapshot | None] | None = None, clock: Callable[[], float] = monotonic,
    ) -> None:
        self.proc, self._owner_prefix, self._active_provider = proc, owner_prefix, active_provider
        self._target, self._gpu_sampler, self._clock = target, gpu_sampler, clock
        self._prev_proc: dict[tuple[int, str], tuple[int, int | None, int | None, float]] = {}
        self._gpu_totals: dict[str, int] | None = None
        self._mem_total_cache: int | None = None
        self._nvidia_smi_checked = False
        self._nvidia_smi_exe: str | None = None

    def _nvidia_exe(self) -> str | None:
        if not self._nvidia_smi_checked:
            self._nvidia_smi_exe, self._nvidia_smi_checked = shutil.which("nvidia-smi"), True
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
        snap, self._gpu_totals = _query_nvidia_gpu(self._nvidia_exe(), self._gpu_totals, need_pmon_pids=candidate_pids)
        return snap

    def sample(self, watches: Collection[str] = ()) -> tuple[Service, ...]:
        now, mem_total, prefix = self._clock(), self._mem_total(), self._owner_prefix
        active, my_uid = set(self._active_provider()), os.getuid()
        my_pid = os.getpid() if self.proc == Path("/proc") else -1
        watch_pids, watch_terms = set(), []
        for raw in watches:
            if (spec := str(raw or "").strip()):
                (watch_pids.add(int(spec)) if spec.isdigit() else watch_terms.append(spec.lower()))
        has_watches = bool(watch_pids or watch_terms)
        try:
            entries = list(self.proc.iterdir())
        except OSError:
            return ()
        nodes: dict[int, _RawProc] = {}
        children: dict[int, list[int]] = {}
        for path in entries:
            if not path.name.isdigit() or (pid := int(path.name)) == my_pid:
                continue
            try:
                same_uid = path.stat().st_uid == my_uid
                if not same_uid and not has_watches:
                    continue
                owner_val: str | None = None
                if same_uid and prefix:
                    try:
                        env_b = (path / "environ").read_bytes()
                        if prefix in env_b and (m := next((v for v in env_b.split(b"\0") if v.startswith(prefix)), None)) is not None:
                            owner_val = m.split(b"=", 1)[1].decode(errors="replace")
                    except OSError:
                        pass
                parts = (path / "stat").read_text(errors="replace").rsplit(")", 1)[1].split()
                if parts[0] == "Z":
                    continue
                ppid = int(parts[1])
                nodes[pid] = _RawProc(pid, ppid, parts[19], int(parts[11]) + int(parts[12]), max(0, int(parts[21])) * _PAGE_SIZE, same_uid, owner_val, path)
                children.setdefault(ppid, []).append(pid)
            except (OSError, ValueError, IndexError):
                continue

        cli_pids = {pid for pid, n in nodes.items() if n.owner_val is not None}
        if not cli_pids and not has_watches:
            self._prev_proc = {}
            return ()

        name_cache: dict[int, tuple[str, str, str]] = {}

        def proc_name(pid: int) -> tuple[str, str, str]:
            if (cached := name_cache.get(pid)) is None:
                cached = name_cache[pid] = _read_proc_name(nodes[pid].pdir)
            return cached

        matched_ext: set[int] = set()
        if has_watches:
            for pid, raw in nodes.items():
                if pid in cli_pids:
                    continue
                if pid in watch_pids:
                    matched_ext.add(pid)
                elif watch_terms:
                    name, comm, cmdline = proc_name(pid)
                    if (cmdline or raw.rss_bytes) and any(t in f"{comm} {name} {cmdline}".lower() for t in watch_terms):
                        matched_ext.add(pid)

        def collect_subtree(root_pid: int, *, excluded: set[int] = frozenset()) -> list[int]:
            seen, visited, q = [], set(), deque([root_pid])
            while q:
                if (cur := q.popleft()) in visited or cur in excluded or cur not in nodes:
                    continue
                visited.add(cur)
                seen.append(cur)
                q.extend(c for c in children.get(cur, ()) if c not in visited)
            return seen

        gpu_candidates = set(cli_pids)
        for pid in matched_ext:
            gpu_candidates.update(collect_subtree(pid))
        gpu_snap = self._sample_gpu(gpu_candidates) if gpu_candidates else None

        listeners: dict[str, dict[str, int]] = {}
        details_cache: dict[int, _ProcDetail] = {}

        def detail_of(pid: int) -> _ProcDetail:
            if (cached := details_cache.get(pid)) is not None:
                return cached
            raw, (name, comm, cmdline) = nodes[pid], proc_name(pid)
            ns_pid, sandbox = _read_ns_pid(raw.pdir, pid) if raw.same_uid else (pid, False)
            ports = _read_proc_ports(raw.pdir, listeners) if raw.same_uid else ()
            io_r, io_w = _read_proc_io(raw.pdir)
            details_cache[pid] = info = _ProcDetail(name, comm, cmdline, ns_pid, sandbox, ports, io_r, io_w)
            return info

        next_prev: dict[tuple[int, str], tuple[int, int | None, int | None, float]] = {}

        def build_service(root_pid: int, tree_pids: list[int], *, external: bool) -> Service:
            root_node, root_detail = nodes[root_pid], detail_of(root_pid)
            ports_set: set[int] = set()
            total_ram = io_r_total = io_w_total = vram_sum = 0
            cpu_sum = io_r_bps = io_w_bps = 0.0
            has_cpu = has_io_total = has_io_rate = has_vram = False
            vram_uuids: set[str] = set()
            gpu_sm_max: int | None = None
            for pid in tree_pids:
                raw, det = nodes[pid], detail_of(pid)
                ports_set.update(det.ports)
                total_ram += raw.rss_bytes
                key = (pid, raw.started)
                if (prev := self._prev_proc.get(key)) is not None and (dt := now - prev[3]) > 0.05:
                    cpu_sum += (max(0, raw.cpu_ticks - prev[0]) / _CLK_TCK / dt) * 100.0
                    has_cpu = True
                    if det.io_read is not None and prev[1] is not None:
                        io_r_bps, has_io_rate = io_r_bps + max(0, det.io_read - prev[1]) / dt, True
                    if det.io_write is not None and prev[2] is not None:
                        io_w_bps, has_io_rate = io_w_bps + max(0, det.io_write - prev[2]) / dt, True
                next_prev[key] = (raw.cpu_ticks, det.io_read, det.io_write, now)
                if det.io_read is not None:
                    io_r_total, has_io_total = io_r_total + det.io_read, True
                if det.io_write is not None:
                    io_w_total, has_io_total = io_w_total + det.io_write, True
                if gpu_snap is not None:
                    if (ve := gpu_snap.vram_by_pid.get(pid)) is not None:
                        vram_sum, has_vram = vram_sum + ve[0], True
                        vram_uuids.update(ve[1])
                    if (sm := gpu_snap.sm_by_pid.get(pid)) is not None:
                        gpu_sm_max = sm if gpu_sm_max is None else max(gpu_sm_max, sm)
            rep_pid = root_pid
            if len(tree_pids) > 1 and root_detail.comm in _SHELL_NAMES and not root_detail.ports:
                if (cands := [p for p in tree_pids if p != root_pid and detail_of(p).comm not in _SHELL_NAMES]):
                    rep_pid = max(cands, key=lambda p: (1 if detail_of(p).ports else 0, gpu_snap.vram_by_pid.get(p, (0, set()))[0] if gpu_snap else 0, nodes[p].rss_bytes, -p))
            rep_node, rep_det = nodes[rep_pid], detail_of(rep_pid)
            vram_total = (sum(gpu_snap.gpu_totals.get(u, 0) for u in vram_uuids) or None) if (has_vram and gpu_snap is not None and vram_uuids) else None
            return Service(
                host_pid=rep_node.pid, started=rep_node.started, pid=rep_det.ns_pid, name=rep_det.name,
                sandbox=rep_det.sandbox, ports=tuple(sorted(ports_set)), target=self._target, proc_count=len(tree_pids),
                cpu_pct=round(cpu_sum, 1) if has_cpu else None, ram_bytes=total_ram,
                ram_pct=round(100.0 * total_ram / mem_total, 1) if mem_total > 0 else None,
                gpu_pct=gpu_sm_max, vram_bytes=vram_sum if has_vram else None, vram_total_bytes=vram_total,
                io_read_bps=round(io_r_bps, 1) if has_io_rate else None, io_write_bps=round(io_w_bps, 1) if has_io_rate else None,
                io_read_total=io_r_total if has_io_total else None, io_write_total=io_w_total if has_io_total else None,
                external=external, watch_key=f"{f'{self._target}:ext' if external else self._target}:{root_node.pid}:{root_node.started}",
                root_pid=root_node.pid, root_started=root_node.started,
            )

        effective_cli = {
            pid for pid in cli_pids
            if not (nodes[pid].owner_val in active and any(c in cli_pids for c in children.get(pid, ())) and proc_name(pid)[1] in _SHELL_NAMES and not detail_of(pid).ports)
        }
        cli_services, used_pids = [], set()
        for root_pid in sorted(p for p in effective_cli if nodes[p].ppid not in effective_cli):
            if not (tree := collect_subtree(root_pid, excluded=used_pids)):
                continue
            has_finished = any(nodes[p].owner_val not in active for p in tree if nodes[p].owner_val is not None)
            has_gpu = bool(gpu_snap and any(p in gpu_snap.vram_by_pid for p in tree))
            if not (has_finished or has_gpu or any(detail_of(p).ports for p in tree)):
                continue
            used_pids.update(tree)
            cli_services.append(build_service(root_pid, tree, external=False))

        ext_services: list[Service] = []
        if (matched_ext := matched_ext - used_pids):
            ext_roots = []
            for pid in sorted(matched_ext):
                cur, has_anc = nodes[pid].ppid, False
                for _ in range(32):
                    if cur not in nodes:
                        break
                    if cur in matched_ext:
                        has_anc = True
                        break
                    if (nxt := nodes[cur].ppid) == cur:
                        break
                    cur = nxt
                if not has_anc:
                    ext_roots.append(pid)
            ext_used = set(used_pids)
            for root_pid in ext_roots:
                if (tree := collect_subtree(root_pid, excluded=ext_used)):
                    ext_used.update(tree)
                    ext_services.append(build_service(root_pid, tree, external=True))
            ext_services.sort(key=lambda r: (r.vram_bytes or 0, r.ram_bytes or 0, r.cpu_pct or 0.0, -r.host_pid), reverse=True)
            ext_services = ext_services[:_MAX_EXTERNAL_WATCHES]

        self._prev_proc = next_prev
        cli_services.sort(key=lambda r: r.host_pid)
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
            elif self._nvidia_smi and (out := _run_smi(self._nvidia_smi, "--query-gpu=utilization.gpu", "--format=csv,noheader,nounits")):
                gpu = int(out.splitlines()[0])
        except (OSError, ValueError, IndexError):
            pass
        try:
            usage = shutil.disk_usage(self.workspace)
            self.disk_bytes = {"capacity": usage.total, "used": usage.used}
            disk: int | None = round(100 * usage.used / usage.total)
        except (OSError, ZeroDivisionError):
            disk, self.disk_bytes = None, None
        return cpu, gpu, ram, disk
