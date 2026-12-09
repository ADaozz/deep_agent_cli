"""Sandbox path and mount layout construction."""

from __future__ import annotations

from dataclasses import dataclass, replace
import logging
import os
from pathlib import Path, PurePosixPath
import shutil
import stat
import sysconfig

from agent.core.http_env import apply_http_environment
from agent.core.io_atomic import ensure_private_runtime_dir, private_runtime_dir
from agent.core.path_rules import (
    ENV_NAME,
    component_within as _component_within,
    is_within as _is_within,
    valid_env_name,
)
from agent.execution.policy import (
    SAFE_INHERITED_ENV,
    BindMount,
    SandboxConfig,
    SandboxMode,
    default_skills_dir,
    effective_user_mounts,
    sandbox_workspace_root,
)
from agent.execution.types import SANDBOX_ROOT, SKILLS_ROOT

WORKER_SANDBOX_PATH = "/run/deep-agent/sandbox_worker.py"
LOG = logging.getLogger(__name__)
FIXED_PATH = "/run/deep-agent:/usr/local/bin:/usr/bin:/bin"
RUNTIME_PATHS = ("/usr", "/bin", "/lib", "/lib64")
RUNTIME_FILES = (
    "/etc/alternatives", "/etc/group", "/etc/ld.so.cache",
    "/etc/localtime", "/etc/nsswitch.conf", "/etc/os-release", "/etc/passwd",
)
NETWORK_FILES = ("/etc/hosts", "/etc/resolv.conf", "/etc/ssl")
SEARCH_BINARY_PATH = "/run/deep-agent/rg"
CONFIG_DENIED = "Permission denied: agent configuration is not accessible"
INSTALL_READ_ONLY = "Permission denied: agent installation is read-only"


def sandbox_config_dir(config: SandboxConfig) -> Path:
    return (config.protected_config_dir or (Path.home() / ".deep-agent")).expanduser().resolve()


def sandbox_runtime_dir(config: SandboxConfig) -> Path:
    return private_runtime_dir(sandbox_config_dir(config))


def sandbox_state_dirs(config: SandboxConfig) -> tuple[Path, Path]:
    root = sandbox_config_dir(config) / "sandbox"
    return root / "home", root / "tmp"


def ensure_sandbox_state_dirs(config: SandboxConfig) -> tuple[Path, Path]:
    home, tmp = sandbox_state_dirs(config)
    for path in (home, tmp):
        path.mkdir(parents=True, exist_ok=True, mode=0o700)
    return home, tmp


def agent_install_paths() -> tuple[Path, ...]:
    package = Path(__file__).resolve().parents[1]
    paths = [package] if package.is_dir() else []
    entry = Path(sysconfig.get_path("scripts")) / "deep-agent"
    if entry.exists() and not entry.is_dir():
        resolved = entry.resolve()
        if not any(resolved == p or _is_within(p, resolved) for p in paths):
            paths.append(resolved)
        if entry.is_symlink() and not any(entry.expanduser().absolute() == p.expanduser().absolute() for p in paths):
            paths.append(entry)
    return tuple(paths)


def _path_inside_config(path: Path, config_dir: Path, skills: Path | None) -> bool:
    return _is_within(config_dir, path) and (skills is None or not _is_within(skills, path))


def _path_overlaps_config(source: Path, config_dir: Path, skills: Path | None) -> bool:
    return _path_inside_config(source, config_dir, skills) or (source != config_dir and _is_within(source, config_dir))


def _resolved_protected_files(config: SandboxConfig) -> tuple[Path, ...]:
    out = []
    for raw in config.protected_files:
        exp = raw.expanduser()
        out.append(exp.resolve() if exp.exists() else (exp.parent.resolve() / exp.name if exp.parent.exists() else exp.absolute()))
    return tuple(dict.fromkeys(out))


@dataclass(frozen=True)
class _MountPoint:
    destination: PurePosixPath
    source: Path
    read_only: bool
    is_file: bool

    @property
    def virtual(self) -> str:
        return self.destination.as_posix()


def _mount_points(config: SandboxConfig, skills_dir: Path | None) -> tuple[_MountPoint, ...]:
    ro_mounts, rw_mounts = effective_user_mounts(config)
    ordered: list[tuple[Path, str, bool]] = [
        (config.workspace, sandbox_workspace_root(config.workspace), False),
        *((m.source, m.destination, True) for m in ro_mounts),
        *((m.source, m.destination, False) for m in rw_mounts),
        *(([(skills_dir, SKILLS_ROOT, False)]) if skills_dir is not None else []),
    ]
    effective: list[_MountPoint] = []
    for raw_source, raw_dest, read_only in ordered:
        source = raw_source.expanduser().resolve()
        dest = PurePosixPath(PurePosixPath(raw_dest).as_posix())
        if not dest.is_absolute() or ".." in dest.parts:
            raise ValueError(f"mount destination must be an absolute sandbox path: {raw_dest!r}")
        if not source.exists():
            raise ValueError(f"mount source does not exist: {source}")
        is_file = source.is_file() or _is_device_node(source)
        if not is_file and not source.is_dir():
            raise ValueError(f"mount source must be a file, directory, or device node: {dest}")
        for ex in effective:
            if ex.destination == dest:
                raise ValueError(f"duplicate mount destination: {dest}")
            if ex.destination.is_relative_to(dest):
                raise ValueError(f"mount {ex.destination} is hidden by later mount {dest}; file tools cannot preserve the declared permissions")
        if parents := [it for it in effective if dest.is_relative_to(it.destination) and dest != it.destination]:
            parent = max(parents, key=lambda it: len(it.destination.parts))
            if parent.is_file:
                raise ValueError(f"cannot mount {dest} inside file mount {parent.destination}")
            if source != (parent.source / dest.relative_to(parent.destination)).resolve():
                raise ValueError(f"nested mount {dest} does not match the contents of {parent.destination}; refusing a file-tool route that would disagree with the sandbox mount")
        effective.append(_MountPoint(dest, source, read_only, is_file))
    return tuple(effective)


def sandbox_environment(config: SandboxConfig, environ: dict[str, str] | None = None) -> dict[str, str]:
    src = os.environ if environ is None else environ
    result = {
        "PATH": FIXED_PATH,
        "HOME": str(Path.home()) if config.mode == "full-access" else "/home/agent",
        "PWD": sandbox_workspace_root(config.workspace),
        "TMPDIR": "/tmp",
        **{k: src[k] for k in SAFE_INHERITED_ENV if k in src},
        **{k: v for k, v in src.items() if k.startswith("LC_")},
        **{k: src[k] for k in config.env_allowlist if k in src},
        **config.env_set,
    }
    result = apply_http_environment(result, src, trust_env=config.trust_env)
    tools_path = str(PurePosixPath(SEARCH_BINARY_PATH).parent)
    result["PATH"] = ":".join([tools_path, *(p for p in result["PATH"].split(":") if p != tools_path)])
    return result


def _validated_skills_dir(workspace: Path) -> Path | None:
    source = default_skills_dir()
    if source.is_symlink():
        raise ValueError(f"skills directory must not be a symlink: {source}")
    if source.exists() and not source.is_dir():
        raise ValueError(f"skills directory must be a directory: {source}")
    parent = source.parent
    resolved = (parent.expanduser().resolve() if parent.exists() else parent.expanduser()) / source.name
    if resolved == workspace or _is_within(workspace, resolved):
        raise ValueError(f"skills directory must be outside workspace: {source}")
    if not source.exists():
        source.mkdir(parents=True, exist_ok=True, mode=0o700)
    if source.is_symlink() or not source.is_dir():
        raise ValueError(f"skills directory must be a real directory: {source}")
    return source.resolve()


def _mark_missing_mount(path: str, created: set[str]) -> None:
    current = PurePosixPath(path)
    if current.as_posix() in {"", "/"}:
        return
    built = PurePosixPath("/")
    for part in current.parts[1:]:
        built = built / part
        text = built.as_posix()
        if text not in created and not Path(text).exists():
            created.add(text)


def _full_access_created_dirs(config: SandboxConfig, workspace_root: str, skills_dir: Path | None) -> set[str]:
    created: set[str] = {"/run/deep-agent"}
    _mark_missing_mount(workspace_root, created)
    if skills_dir is not None:
        _mark_missing_mount(SKILLS_ROOT, created)
    ro, rw = effective_user_mounts(config)
    for mount in (*ro, *rw):
        dest = str(PurePosixPath(mount.destination))
        if Path(dest).exists():
            continue
        if mount.source.expanduser().is_dir():
            _mark_missing_mount(dest, created)
        elif (parent := str(PurePosixPath(dest).parent)) != "/":
            created.add(parent)
            _mark_missing_mount(parent, created)
    return created


def _contains_created(dest: str, created: set[str]) -> bool:
    prefix = dest.rstrip("/") or "/"
    return any(p == prefix or p.startswith(prefix + "/") for p in created)


def _host_root_mirror_args(workspace_root: str, created: set[str]) -> list[str]:
    del workspace_root
    try:
        return _mirror_host_directory(Path("/"), "/", created)
    except OSError:
        return [tok for p in sorted(created) if p.count("/") == 1 for tok in ("--dir", p)]


def _mirror_host_directory(host: Path, dest: str, created: set[str]) -> list[str]:
    dest = dest.rstrip("/") or "/"
    if dest != "/" and not _contains_created(dest, created):
        return ["--symlink", os.readlink(host), dest] if host.is_symlink() else ["--bind", str(host), dest]
    args = ["--dir", dest] if dest != "/" else []
    target = host.resolve() if host.is_symlink() else host
    if not target.is_dir():
        return args
    names: set[str] = set()
    try:
        entries = sorted(os.scandir(target), key=lambda it: it.name)
    except OSError:
        entries = []
    for entry in entries:
        if dest == "/" and entry.name in {"proc", "dev"}:
            continue
        names.add(entry.name)
        child_dest = f"/{entry.name}" if dest == "/" else f"{dest}/{entry.name}"
        try:
            args += _mirror_host_directory(Path(entry.path), child_dest, created)
        except OSError:
            continue
    for p in sorted(created):
        pp = PurePosixPath(p)
        if str(pp.parent) == dest and pp.name not in names:
            args += ["--dir", p]
    if dest == "/":
        for p in sorted(created):
            if p.strip("/").split("/", 1)[0] not in names:
                args += ["--dir", p]
    return args


def _full_access_protection_args(config: SandboxConfig, skills_dir: Path | None) -> list[str]:
    del skills_dir
    state_parent = ensure_sandbox_state_dirs(config)[0].parent
    args: list[str] = []
    for p in agent_install_paths():
        if p.is_symlink():
            args += ["--ro-bind", str(p.resolve()), str(p)]
        elif p.exists():
            args += ["--ro-bind", str(p), str(p)]
    config_dir = sandbox_config_dir(config)
    runtime_dir = ensure_private_runtime_dir(config_dir)
    masked: list[Path] = []
    if config_dir.is_dir():
        masked.append(config_dir)
        if (real := config_dir.resolve()) != config_dir and real.is_dir():
            masked.append(real)
    if runtime_dir.is_dir() and not any(_is_within(root, runtime_dir) for root in masked):
        masked.append(runtime_dir)
        if (real_rt := runtime_dir.resolve()) != runtime_dir and real_rt.is_dir() and not any(_is_within(root, real_rt) for root in masked):
            masked.append(real_rt)
    for p in masked:
        args += ["--perms", "000", "--tmpfs", str(p)]
    for p in config.protected_files:
        if not p.exists() or any(_is_within(root, p) for root in masked):
            continue
        if p.is_dir():
            args += ["--perms", "000", "--tmpfs", str(p)]
            continue
        mask = state_parent / "protected-file"
        mask.touch(mode=0o000) if not mask.exists() else mask.chmod(0o000)
        args += ["--ro-bind", str(mask), str(p)]
    return args


def _validate_extra_mount_protections(config: SandboxConfig, config_dir: Path, skills: Path | None, *, full_access: bool) -> None:
    protected_files = _resolved_protected_files(config)
    runtime_dir = private_runtime_dir(config_dir)
    protected_paths = tuple(dict.fromkeys((config_dir, runtime_dir, *protected_files)))
    extra_protected = tuple(dict.fromkeys((runtime_dir, *protected_files)))
    installs = agent_install_paths() if full_access else ()
    ro, rw = effective_user_mounts(config)
    for mount in (*ro, *rw):
        source, dest, writable = mount.source.expanduser().resolve(), PurePosixPath(mount.destination), mount in rw
        if _path_overlaps_config(source, config_dir, skills):
            raise ValueError(f"extra mount cannot expose the agent configuration directory: {source}")
        if any(source == pf or _is_within(pf, source) or _is_within(source, pf) for pf in extra_protected):
            raise ValueError(f"extra mount cannot expose a protected path: {source}")
        if not full_access:
            continue
        for pp in protected_paths:
            pd = PurePosixPath(pp.as_posix())
            if dest == pd or dest.is_relative_to(pd) or (pd.is_relative_to(dest) and dest != PurePosixPath("/")):
                raise ValueError(f"extra mount cannot uncover a protected path: {dest}")
        if writable:
            for inst in installs:
                ip = PurePosixPath(inst.as_posix())
                if source == inst or _is_within(inst, source) or _is_within(source, inst) or dest == ip or ip.is_relative_to(dest) or dest.is_relative_to(ip):
                    raise ValueError(f"extra mount cannot make the agent installation writable: {dest}")


def _validate_full_access(config: SandboxConfig, workspace: Path, skills: Path | None) -> None:
    config_dir = sandbox_config_dir(config)
    runtime_dir = private_runtime_dir(config_dir)
    if config_dir in {Path("/"), workspace} or _is_within(config_dir, workspace):
        raise ValueError("full-access cannot hide a configuration directory that contains the workspace")
    if runtime_dir in {Path("/"), workspace} or _is_within(runtime_dir, workspace):
        raise ValueError("full-access cannot hide a runtime directory that contains the workspace")
    for p in agent_install_paths():
        if p in {Path("/"), workspace} or _is_within(p, workspace):
            raise ValueError("full-access cannot protect an install path that contains the workspace")
    _validate_extra_mount_protections(config, config_dir, skills, full_access=True)


def _validated_workspace(workspace: Path) -> Path:
    resolved = workspace.expanduser().resolve()
    if not resolved.is_dir():
        raise ValueError(f"sandbox workspace must be an existing directory: {resolved}")
    return resolved


def _validate_config(config: SandboxConfig) -> Path:
    workspace = _validated_workspace(config.workspace)
    if config.timeout_seconds is not None and config.timeout_seconds <= 0:
        raise ValueError(f"timeout_seconds must be positive, got {config.timeout_seconds}")
    if config.max_output_bytes <= 0:
        raise ValueError(f"max_output_bytes must be positive, got {config.max_output_bytes}")
    skills, config_dir = _validated_skills_dir(workspace), sandbox_config_dir(config)
    home, tmp = sandbox_state_dirs(config)
    runtime_dir = private_runtime_dir(config_dir)
    if any(p == workspace or _is_within(workspace, p) for p in (home, tmp, config_dir, runtime_dir)):
        raise ValueError("sandbox state directories must be outside the workspace")
    if config.mode == "full-access":
        _validate_full_access(config, workspace, skills)
    else:
        _validate_extra_mount_protections(config, config_dir, skills, full_access=False)
    ro, rw = effective_user_mounts(config)
    ws_root = sandbox_workspace_root(workspace)
    for flag, mounts in (("--ro-bind", ro), ("--bind", rw)):
        for m in mounts:
            _mount_args(flag, m, workspace_root=ws_root)
    _mount_points(replace(config, workspace=workspace), skills)
    for name in (*config.env_allowlist, *config.env_set):
        if not valid_env_name(name):
            raise ValueError(f"invalid environment variable name: {name!r}")
    return workspace


def _sandbox_python() -> str | None:
    for directory in FIXED_PATH.split(":"):
        cand = Path(directory) / "python3"
        if cand.is_file() and os.access(cand, os.X_OK) and any(cand.resolve().is_relative_to(r) for r in RUNTIME_PATHS):
            return str(cand)
    return None


def _resolve_executable(value: str) -> str | None:
    if not value.strip():
        raise ValueError("bwrap_path cannot be empty")
    if "/" in value:
        cand = Path(value).expanduser().resolve()
        return str(cand) if cand.is_file() and os.access(cand, os.X_OK) else None
    return shutil.which(value)


def _mount_args(flag: str, mount: BindMount, *, workspace_root: str = SANDBOX_ROOT) -> list[str]:
    source, dest = mount.source.expanduser().resolve(), PurePosixPath(mount.destination)
    if not source.exists():
        raise ValueError(f"mount source does not exist: {source}")
    if not dest.is_absolute() or ".." in dest.parts:
        raise ValueError(f"mount destination must be an absolute sandbox path: {mount.destination!r}")
    if dest in {PurePosixPath(workspace_root), PurePosixPath("/tmp"), PurePosixPath("/home/agent")}:
        raise ValueError(f"extra mount cannot replace protected destination: {dest}")
    for reserved, label in ((PurePosixPath(WORKER_SANDBOX_PATH).parent, "the sandbox worker"), (PurePosixPath(SKILLS_ROOT), "skills destination")):
        if dest == reserved or reserved in dest.parents or dest in reserved.parents:
            raise ValueError(f"extra mount conflicts with {label}: {dest}")
    if mount.dev_bind:
        if flag == "--ro-bind":
            raise ValueError("dev_bind cannot be used on extra_read_only_mounts")
        flag = "--dev-bind"
    elif _is_device_node(source):
        raise ValueError(f"device node {source} requires extra_read_write_mounts with dev_bind: true")
    return [flag, str(source), str(dest)]


def _is_device_node(path: Path) -> bool:
    try:
        mode = path.stat().st_mode
    except OSError:
        return False
    return stat.S_ISCHR(mode) or stat.S_ISBLK(mode)


def render_launch_manifest(
    config: SandboxConfig, *, skills_dir: Path | None, pending_mode: SandboxMode | None = None, rg_path: str | None = None,
) -> str:
    from agent.execution.ripgrep import resolve_rg

    ro, rw = effective_user_mounts(config)
    ws, host_ws = sandbox_workspace_root(config.workspace), str(config.workspace.expanduser().resolve())
    lines = [
        f"Sandbox filesystem: {config.mode}",
        f"Pending mode: {pending_mode or 'none'}",
        "Manifest: effective launch policy (not a live kernel mount table)",
        "", "Execution mounts:", f"  RW  {ws}  <- {host_ws} [workspace]",
    ]
    if skills_dir is not None:
        lines.append(f"  RW  {SKILLS_ROOT}  <- {skills_dir} [skills]")
    if config.mode == "restricted":
        home, tmp = sandbox_state_dirs(config)
        lines.extend((f"  RW  /home  <- {home} [state]", f"  RW  /tmp  <- {tmp} [state]"))
        lines.extend(f"  RO  {p}  <- {p} [runtime]" for p in (*RUNTIME_PATHS, *RUNTIME_FILES) if Path(p).exists())
        lines.extend(f"  RO  {p}  <- {p} [runtime, online-only]" for p in NETWORK_FILES if Path(p).exists())
    else:
        cfg_dir = sandbox_config_dir(config)
        rt_dir = private_runtime_dir(cfg_dir)
        lines.extend(("  RW  /  <- / [host filesystem, then protections below]", f"  --  {cfg_dir} [config hidden]"))
        if not _is_within(cfg_dir, rt_dir):
            lines.append(f"  --  {rt_dir} [runtime hidden]")
        lines.append("  RO  agent install paths [install]")
    lines.extend(f"  RO  {m.destination}  <- {m.source} [user]" for m in ro)
    host_dev = any(m.dev_bind and m.destination.rstrip("/") == "/dev" for m in rw)
    lines.extend(f"  RW  {m.destination}  <- {m.source} [{'host dev-bind' if m.dev_bind else 'user'}]" for m in rw)
    if (rg := rg_path if rg_path is not None else resolve_rg()):
        lines.append(f"  RO  {SEARCH_BINARY_PATH}  <- {rg} [internal]")
    lines.append("  --  /proc  [private]")
    if not host_dev:
        lines.append("  --  /dev  [private]")
    lines.extend(["", "User mounts:"])
    user = [*ro, *rw]
    lines.extend(
        (f"  {'RW' if m in rw else 'RO'}  {m.destination}  <- {m.source} [{'both modes' if m.modes is None else ','.join(m.modes)}]" for m in user)
        if user else ("  None",)
    )
    lines.extend(["", "File-tool access:", f"  RW  {ws}"])
    if skills_dir is not None:
        lines.append(f"  RW  {SKILLS_ROOT}")
    lines.extend(f"  RO  {m.destination}" for m in ro)
    lines.extend(f"  RW  {m.destination}" for m in rw)
    lines.append(
        "  RW  other host paths, except the hidden config directory and read-only install paths"
        if config.mode == "full-access" else "  --  runtime directories such as /usr and /etc are execute-only"
    )
    lines.extend(["", "Network:", "  Offline instance: network namespace", "  Online instance: host network"])
    return "\n".join(lines)
