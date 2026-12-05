# Remote SSH Worker extension (pure stdlib; concatenated after worker.py + core modules).
# Executes in the same module globals as worker.py and registers extra ops on _EXTRA_OPS.

import datetime as _dt
import fnmatch as _fnmatch
import getpass as _getpass
import pathlib as _pathlib
import platform as _platform
import shutil as _shutil
import tempfile as _tempfile

_REMOTE_SCOPE = "restricted"
_REMOTE_OWNER_PREFIX = b""
_REMOTE_MAX_FILE_BYTES = 10 * 1024 * 1024
_TELEMETRY_LOCK = threading.Lock()
_PROC_SAMPLER = None
_RESOURCE_SAMPLER = None
_REPO_INSPECTOR = None
_MEDIA_EXTS = frozenset({".png", ".jpg", ".jpeg", ".gif", ".webp", ".pdf", ".mp3", ".wav", ".mp4"})

# Probe initial umask once during single-threaded startup as fallback when /proc/self/status is unavailable.
_INITIAL_UMASK = os.umask(0o022)
os.umask(_INITIAL_UMASK)


def _current_umask():
    try:
        with open("/proc/self/status", "r", encoding="utf-8", errors="replace") as handle:
            for line in handle:
                if line.startswith("Umask:"):
                    return int(line.split(":", 1)[1].strip(), 8)
    except (OSError, ValueError):
        pass
    return _INITIAL_UMASK


def _rpc_reply(request_id, *, ok=True, result=None, error=""):
    _send({
        "op": "rpc_result",
        "id": request_id,
        "ok": bool(ok),
        "result": result,
        "error": str(error or ""),
    })


def _is_within_dir(target, root):
    root_norm = os.path.normpath(root).rstrip("/") or "/"
    target_norm = os.path.normpath(target).rstrip("/") or "/"
    if root_norm == "/":
        return target_norm.startswith("/")
    return target_norm == root_norm or target_norm.startswith(root_norm + "/")


def _within_remote_scope(path):
    if _REMOTE_SCOPE != "restricted":
        return True
    try:
        return _is_within_dir(os.path.realpath(path), WORKDIR)
    except OSError:
        return False


def _resolve_remote_path(raw_path, *, follow_final=True, allow_missing=False):
    text = str(raw_path or "").strip()
    if "\x00" in text:
        raise ValueError("Permission denied: invalid path")
    if not text:
        text = WORKDIR
    elif text == "~" or text.startswith("~/"):
        text = os.path.expanduser(text)
    elif not text.startswith("/"):
        text = os.path.join(WORKDIR, text)
    if follow_final:
        resolved = os.path.realpath(text)
    else:
        stripped = text.rstrip("/")
        if not stripped:
            resolved = "/"
        else:
            parent, name = os.path.split(stripped)
            resolved = (
                os.path.realpath(stripped)
                if name in ("", ".", "..")
                else os.path.join(os.path.realpath(parent or "/"), name)
            )
    if _REMOTE_SCOPE == "restricted" and not _is_within_dir(resolved, WORKDIR):
        raise PermissionError(
            "Permission denied: paths must be under " + WORKDIR +
            " (switch scope to full-access to access paths outside remote_dir)"
        )
    if not allow_missing and not os.path.lexists(resolved):
        raise FileNotFoundError(text)
    return resolved


def _read_os_release():
    info = {}
    try:
        with open("/etc/os-release", "r", encoding="utf-8", errors="replace") as handle:
            for line in handle:
                line = line.strip()
                if "=" in line and not line.startswith("#"):
                    k, v = line.split("=", 1)
                    info[k] = v.strip().strip('"')
    except OSError:
        pass
    name, version = info.get("NAME", ""), info.get("VERSION_ID", "")
    distro = f"{name} {version}".strip() if name and version else (info.get("PRETTY_NAME") or name)
    pretty = info.get("PRETTY_NAME") or distro or _platform.system() or "unknown"
    return pretty, " ".join(distro.split())


def _active_owner_set():
    with _running_lock:
        return set(_active_owners.values())


def _op_init_remote(request_id, message):
    global WORKDIR, _REMOTE_SCOPE, _REMOTE_OWNER_PREFIX
    global _PROC_SAMPLER, _RESOURCE_SAMPLER, _REPO_INSPECTOR
    try:
        raw_dir = str(message.get("remote_dir") or "~").strip() or "~"
        resolved = os.path.realpath(os.path.expanduser(raw_dir))
        if not os.path.isdir(resolved):
            _rpc_reply(request_id, ok=False, error=f"Remote directory does not exist: {raw_dir}")
            return
        os.chdir(resolved)
        WORKDIR = resolved
        scope = str(message.get("scope") or "restricted").strip().lower()
        _REMOTE_SCOPE = "full-access" if scope == "full-access" else "restricted"
        owner_prefix = str(message.get("owner_prefix") or "")
        _REMOTE_OWNER_PREFIX = owner_prefix.encode("utf-8") if owner_prefix else b""
        _PROC_SAMPLER = _core_proc_sampler.ProcServiceSampler(
            owner_prefix=_REMOTE_OWNER_PREFIX,
            active_provider=_active_owner_set,
            target="ssh",
        )
        _RESOURCE_SAMPLER = _core_proc_sampler.HostResourceSampler(WORKDIR)
        _REPO_INSPECTOR = _core_repo_search.SourceRepository(WORKDIR, max_read_lines=200)
        os_name, distro = _read_os_release()
        try:
            user = _getpass.getuser()
        except Exception:  # noqa: BLE001
            user = os.environ.get("USER") or str(os.getuid())
        uid, gid = os.getuid(), os.getgid()
        _rpc_reply(
            request_id,
            ok=True,
            result={
                "workspace": WORKDIR,
                "scope": _REMOTE_SCOPE,
                "os_name": os_name,
                "distribution": distro,
                "kernel": _platform.release() or "unknown",
                "arch": _platform.machine() or "unknown",
                "platform": sys.platform,
                "user": user,
                "uid": str(uid),
                "gid": str(gid),
                "root": "true" if uid == 0 else "false",
                "home": os.path.expanduser("~"),
                "tmp": os.environ.get("TMPDIR") or "/tmp",
                "shell": "/bin/sh" if os.access("/bin/sh", os.X_OK) else "unknown",
                "git_repository": "true" if os.path.exists(os.path.join(WORKDIR, ".git")) else "false",
                "has_rg": _shutil.which("rg") is not None,
            },
        )
    except Exception as exc:  # noqa: BLE001
        _rpc_reply(request_id, ok=False, error=str(exc))


def _op_set_scope(request_id, message):
    global _REMOTE_SCOPE
    scope = str(message.get("scope") or "").strip().lower()
    if scope not in ("restricted", "full-access"):
        _rpc_reply(request_id, ok=False, error="scope must be restricted or full-access")
        return
    _REMOTE_SCOPE = scope
    _rpc_reply(request_id, ok=True, result={"scope": _REMOTE_SCOPE})


def _entry_info(full_path):
    info = {"path": full_path, "is_dir": False}
    try:
        st = os.stat(full_path)
        info["is_dir"] = stat.S_ISDIR(st.st_mode)
        info["size"] = int(st.st_size)
        info["modified_at"] = _dt.datetime.fromtimestamp(st.st_mtime).isoformat()
    except OSError:
        try:
            lst = os.lstat(full_path)
            info["is_dir"] = stat.S_ISDIR(lst.st_mode)
            info["size"] = int(lst.st_size)
        except OSError:
            pass
    return info


def _read_regular_file_bytes(resolved, raw):
    """Open with O_NONBLOCK and verify S_ISREG so FIFOs/devices cannot hang the remote worker."""
    flags = os.O_RDONLY | getattr(os, "O_NONBLOCK", 0) | getattr(os, "O_CLOEXEC", 0)
    fd = os.open(resolved, flags)
    try:
        st = os.fstat(fd)
        if stat.S_ISDIR(st.st_mode):
            return None, None, f"Error: '{raw}' is a directory"
        if not stat.S_ISREG(st.st_mode):
            return None, None, f"Error: '{raw}' is not a regular file"
        if st.st_size > _REMOTE_MAX_FILE_BYTES:
            return None, None, f"Error: File '{raw}' exceeds maximum size ({_REMOTE_MAX_FILE_BYTES} bytes)"
        handle = os.fdopen(fd, "rb")
    except BaseException:
        os.close(fd)
        raise
    with handle:
        data = handle.read(_REMOTE_MAX_FILE_BYTES + 1)
    if len(data) > _REMOTE_MAX_FILE_BYTES:
        return None, None, f"Error: File '{raw}' exceeds maximum size"
    return data, st, None


def _fs_ls(message):
    raw = str(message.get("path") or "/")
    if _REMOTE_SCOPE == "restricted" and raw.rstrip("/") in ("", "/"):
        return {"entries": [_entry_info(WORKDIR)]}
    try:
        resolved = _resolve_remote_path(raw)
    except FileNotFoundError:
        return {"error": f"Path '{raw}': path_not_found"}
    if not os.path.isdir(resolved):
        return {"error": f"Path '{raw}': not_a_directory"}
    entries = []
    with os.scandir(resolved) as it:
        for item in it:
            full = os.path.join(resolved, item.name)
            if _within_remote_scope(full):
                entries.append(_entry_info(full))
    entries.sort(key=lambda row: row["path"])
    return {"entries": entries}


def _fs_read_bytes(message):
    raw = str(message.get("path") or "")
    resolved = _resolve_remote_path(raw)
    data, st, err = _read_regular_file_bytes(resolved, raw)
    if err is not None:
        return {"error": err}
    return {
        "content_b64": base64.b64encode(data).decode("ascii"),
        "size": len(data),
        "modified_at": _dt.datetime.fromtimestamp(st.st_mtime).isoformat(),
    }


def _fs_read(message):
    raw = str(message.get("path") or "")
    offset = int(message.get("offset") or 0)
    limit = int(message.get("limit") if message.get("limit") is not None else 2000)
    if limit <= 0:
        return {"file_data": {"content": "", "encoding": "utf-8"}, "no_lines_requested": True}
    resolved = _resolve_remote_path(raw)
    data, st, err = _read_regular_file_bytes(resolved, raw)
    if err is not None:
        return {"error": err}
    ext = _pathlib.Path(resolved).suffix.lower()
    modified_at = _dt.datetime.fromtimestamp(st.st_mtime).isoformat()
    if ext in _MEDIA_EXTS:
        return {"file_data": {"content": base64.b64encode(data).decode("ascii"), "encoding": "base64", "modified_at": modified_at}}
    if b"\x00" in data[:8192]:
        return {"error": f"Error: File '{raw}' appears to be binary"}
    all_lines = data.decode("utf-8", errors="replace").splitlines()
    total = len(all_lines)
    start_idx = max(0, offset)
    if total == 0 or start_idx >= total:
        return {"file_data": {"content": "", "encoding": "utf-8", "modified_at": modified_at}}
    selected = all_lines[start_idx : start_idx + limit]
    end_line = start_idx + len(selected)
    result = {
        "file_data": {"content": "\n".join(selected), "encoding": "utf-8", "modified_at": modified_at},
        "total_lines": total,
        "start_line": start_idx + 1,
        "end_line": end_line,
    }
    if end_line < total:
        result["next_offset"] = end_line
    return result


def _fs_write(message):
    raw = str(message.get("path") or "")
    content = str(message.get("content") if message.get("content") is not None else "")
    resolved = _resolve_remote_path(raw, follow_final=False, allow_missing=True)
    parent = os.path.dirname(resolved) or "/"
    if _REMOTE_SCOPE == "restricted" and not _is_within_dir(os.path.realpath(parent), WORKDIR):
        raise PermissionError(f"Permission denied: paths must be under {WORKDIR}")
    with _core_edit_ops.path_mutation_lock(resolved):
        os.makedirs(parent, exist_ok=True)
        if _REMOTE_SCOPE == "restricted" and not _is_within_dir(os.path.realpath(parent), WORKDIR):
            raise PermissionError(f"Permission denied: paths must be under {WORKDIR}")
        if os.path.islink(resolved):
            raise PermissionError(f"Refusing to write through symlink: {raw}")
        flags = os.O_WRONLY | os.O_CREAT | os.O_TRUNC | getattr(os, "O_NOFOLLOW", 0)
        with os.fdopen(os.open(resolved, flags, 0o644), "w", encoding="utf-8", newline="") as handle:
            handle.write(content)
    return {"path": resolved}


def _apply_remote_edits(raw, ops):
    resolved = _resolve_remote_path(raw)
    edit_ops = [
        _core_edit_ops.EditOp(
            old_string=str(op.get("old_string") or ""),
            new_string=str(op.get("new_string") if op.get("new_string") is not None else ""),
            replace_all=bool(op.get("replace_all")),
        )
        for op in ops
    ]
    with _core_edit_ops.path_mutation_lock(resolved):
        if not os.path.isfile(resolved):
            return None, {"error": f"Error: File '{raw}' not found"}
        with os.fdopen(os.open(resolved, os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0)), "r", encoding="utf-8") as handle:
            content = handle.read()
        result = _core_edit_ops.apply_edit_batch(content, edit_ops)
        if isinstance(result[0], int):
            return None, {"error": result[1], "failed_index": result[0]}
        updated, outcomes = result
        flags = os.O_WRONLY | os.O_TRUNC | getattr(os, "O_NOFOLLOW", 0)
        with os.fdopen(os.open(resolved, flags), "w", encoding="utf-8", newline="") as handle:
            handle.write(updated)
    return resolved, outcomes


def _fs_edit(message):
    resolved, outcomes = _apply_remote_edits(str(message.get("path") or ""), [message])
    if resolved is None:
        return {"error": outcomes["error"]}
    first = outcomes[0]
    return {"path": resolved, "occurrences": first.occurrences, "start_lines": list(first.start_lines)}


def _fs_edit_batch(message):
    resolved, outcomes = _apply_remote_edits(str(message.get("path") or ""), message.get("ops") or [])
    if resolved is None:
        return outcomes
    return {
        "path": resolved,
        "outcomes": [{"occurrences": o.occurrences, "start_lines": list(o.start_lines)} for o in outcomes],
    }


def _fs_delete(message):
    raw = str(message.get("path") or "")
    resolved = _resolve_remote_path(raw, follow_final=False)
    if resolved.rstrip("/") in ("", "/", WORKDIR.rstrip("/")):
        return {"error": "Permission denied: cannot delete root or remote workspace directory"}
    with _core_edit_ops.path_mutation_lock(resolved):
        if os.path.islink(resolved) or os.path.isfile(resolved):
            os.unlink(resolved)
        elif os.path.isdir(resolved):
            _shutil.rmtree(resolved)
        else:
            return {"error": f"Error: Path '{raw}' not found"}
    return {"path": resolved}


def _resolve_search_base(raw_base):
    if raw_base in (None, "", "/") and _REMOTE_SCOPE == "restricted":
        return WORKDIR
    return _resolve_remote_path(raw_base or WORKDIR)


def _fs_glob(message):
    pat_clean = str(message.get("pattern") or "").lstrip("/")
    base = _resolve_search_base(message.get("path"))
    if not os.path.isdir(base):
        return {"matches": []}
    deadline = time.monotonic() + 8.0
    matches, truncated = [], False
    for root, dirs, files in os.walk(base):
        dirs[:] = sorted(
            d for d in dirs
            if d not in (".git", "node_modules", "__pycache__") and _within_remote_scope(os.path.join(root, d))
        )
        if time.monotonic() >= deadline:
            truncated = True
            break
        for name in sorted(files):
            full = os.path.join(root, name)
            if not _within_remote_scope(full):
                continue
            rel = os.path.relpath(full, base).replace(os.sep, "/")
            if _fnmatch.fnmatch(rel, pat_clean) or _fnmatch.fnmatch(name, pat_clean):
                matches.append(_entry_info(full))
                if len(matches) >= 500:
                    truncated = True
                    break
        if truncated:
            break
    matches.sort(key=lambda row: row["path"])
    return {"matches": matches, "truncated": truncated, "truncation_reason": "budget" if truncated else None}


def _fs_grep(message):
    needle = str(message.get("pattern") or "")
    if not needle:
        return {"error": "pattern must not be empty"}
    include_glob = message.get("glob")
    max_count = message.get("max_count")
    cap = min(int(max_count), 1000) if max_count is not None else 500
    base = _resolve_search_base(message.get("path"))
    rg = _shutil.which("rg")
    if rg:
        argv = [rg, "--json", "--fixed-strings", "--no-heading", "--color", "never"]
        if include_glob:
            argv += ["--glob", str(include_glob)]
        argv += ["--", needle, base]
        try:
            proc = subprocess.run(argv, capture_output=True, text=True, timeout=12.0, check=False)
            matches, truncated = [], False
            for line in proc.stdout.splitlines():
                try:
                    ev = json.loads(line)
                except ValueError:
                    continue
                if ev.get("type") != "match":
                    continue
                data = ev.get("data") or {}
                mpath = (data.get("path") or {}).get("text") or ""
                if not _within_remote_scope(mpath):
                    continue
                matches.append({
                    "path": mpath,
                    "line": int(data.get("line_number") or 0),
                    "text": str((data.get("lines") or {}).get("text") or "").rstrip("\r\n"),
                })
                if len(matches) >= cap:
                    truncated = True
                    break
            return {"matches": matches, "truncated": truncated}
        except (OSError, subprocess.SubprocessError):
            pass
    deadline = time.monotonic() + 8.0
    matches, truncated = [], False
    targets = [base] if os.path.isfile(base) else []
    if not targets and os.path.isdir(base):
        for root, dirs, files in os.walk(base):
            dirs[:] = sorted(
                d for d in dirs
                if d not in (".git", "node_modules", "__pycache__") and _within_remote_scope(os.path.join(root, d))
            )
            for name in sorted(files):
                if include_glob and not _fnmatch.fnmatch(name, str(include_glob)):
                    continue
                full = os.path.join(root, name)
                if _within_remote_scope(full):
                    targets.append(full)
    for fpath in targets:
        if time.monotonic() >= deadline:
            truncated = True
            break
        try:
            real_fpath = os.path.realpath(fpath)
            if (_REMOTE_SCOPE == "restricted" and not _is_within_dir(real_fpath, WORKDIR)) or os.path.getsize(real_fpath) > 2 * 1024 * 1024:
                continue
            with os.fdopen(os.open(real_fpath, os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0)), "rb") as handle:
                raw_bytes = handle.read()
            if b"\x00" in raw_bytes[:4096]:
                continue
            for lineno, line in enumerate(raw_bytes.decode("utf-8", errors="replace").splitlines(), 1):
                if needle in line:
                    matches.append({"path": fpath, "line": lineno, "text": line})
                    if len(matches) >= cap:
                        truncated = True
                        break
        except OSError:
            continue
        if truncated:
            break
    return {"matches": matches, "truncated": truncated}


def _fs_prepare_upload(message):
    raw = str(message.get("path") or "")
    resolved = _resolve_remote_path(raw, follow_final=False, allow_missing=True)
    parent = os.path.dirname(resolved) or "/"
    if _REMOTE_SCOPE == "restricted" and not _is_within_dir(os.path.realpath(parent), WORKDIR):
        raise PermissionError(f"Permission denied: paths must be under {WORKDIR}")
    with _core_edit_ops.path_mutation_lock(resolved):
        os.makedirs(parent, exist_ok=True)
        real_parent = os.path.realpath(parent)
        if _REMOTE_SCOPE == "restricted" and not _is_within_dir(real_parent, WORKDIR):
            raise PermissionError(f"Permission denied: paths must be under {WORKDIR}")
        target = os.path.join(real_parent, os.path.basename(resolved))
        if os.path.islink(target):
            raise PermissionError(f"Refusing to upload through symlink: {raw}")
        if os.path.isdir(target):
            raise IsADirectoryError(f"Remote path is a directory: {raw}")
        fd, temp_path = _tempfile.mkstemp(dir=real_parent, prefix=".da-ssh-ul-", suffix=".tmp")
        os.close(fd)
    return {"path": target, "temp_path": temp_path}


def _fs_commit_upload(message):
    raw = str(message.get("path") or "")
    temp_path = str(message.get("temp_path") or "")
    if not temp_path or not os.path.basename(temp_path).startswith(".da-ssh-ul-"):
        raise ValueError("Invalid staged upload path")
    resolved = _resolve_remote_path(raw, follow_final=False, allow_missing=True)
    real_parent = os.path.realpath(os.path.dirname(resolved) or "/")
    if _REMOTE_SCOPE == "restricted" and not _is_within_dir(real_parent, WORKDIR):
        raise PermissionError(f"Permission denied: paths must be under {WORKDIR}")
    target = os.path.join(real_parent, os.path.basename(resolved))
    with _core_edit_ops.path_mutation_lock(resolved):
        if os.path.realpath(os.path.dirname(temp_path)) != real_parent:
            raise PermissionError("Staged upload path escaped target directory")
        if not stat.S_ISREG(os.lstat(temp_path).st_mode):
            raise PermissionError("Staged upload target is not a regular file")
        try:
            existing_st = os.lstat(target)
        except FileNotFoundError:
            existing_st = None
        if existing_st is not None:
            if stat.S_ISLNK(existing_st.st_mode):
                raise PermissionError(f"Refusing to upload through symlink: {raw}")
            if stat.S_ISDIR(existing_st.st_mode):
                raise IsADirectoryError(f"Remote path is a directory: {raw}")
            if not stat.S_ISREG(existing_st.st_mode):
                raise PermissionError(f"Refusing to overwrite non-regular file: {raw}")
            target_mode = stat.S_IMODE(existing_st.st_mode) & 0o777
        else:
            target_mode = 0o644 & ~_current_umask()
        os.chmod(temp_path, target_mode)
        os.replace(temp_path, target)
    return {"path": target}


def _fs_abort_upload(message):
    temp_path = str(message.get("temp_path") or "")
    if not temp_path or not os.path.basename(temp_path).startswith(".da-ssh-ul-"):
        return {"removed": False}
    real_parent = os.path.realpath(os.path.dirname(temp_path) or "/")
    if _REMOTE_SCOPE == "restricted" and not _is_within_dir(real_parent, WORKDIR):
        return {"removed": False}
    try:
        if stat.S_ISREG(os.lstat(temp_path).st_mode):
            os.unlink(temp_path)
            return {"removed": True}
    except OSError:
        pass
    return {"removed": False}


_FS_DISPATCH = {
    "ls": _fs_ls,
    "read": _fs_read,
    "read_bytes": _fs_read_bytes,
    "write": _fs_write,
    "edit": _fs_edit,
    "edit_batch": _fs_edit_batch,
    "delete": _fs_delete,
    "glob": _fs_glob,
    "grep": _fs_grep,
    "stat": lambda msg: _entry_info(_resolve_remote_path(msg.get("path"))),
    "prepare_upload": _fs_prepare_upload,
    "commit_upload": _fs_commit_upload,
    "abort_upload": _fs_abort_upload,
}


def _op_fs(request_id, message):
    action = str(message.get("action") or "")
    handler = _FS_DISPATCH.get(action)
    if handler is None:
        _rpc_reply(request_id, ok=False, error=f"unknown fs action: {action}")
        return
    try:
        _rpc_reply(request_id, ok=True, result=handler(message))
    except FileNotFoundError as exc:
        _rpc_reply(request_id, ok=True, result={"error": f"Error: File '{exc}' not found"})
    except (PermissionError, IsADirectoryError) as exc:
        _rpc_reply(request_id, ok=True, result={"error": str(exc)})
    except Exception as exc:  # noqa: BLE001
        _rpc_reply(request_id, ok=True, result={"error": f"Error: {exc}"})


def _op_repo_query(request_id, message):
    kind = str(message.get("kind") or "")
    try:
        repo = _REPO_INSPECTOR or _core_repo_search.SourceRepository(WORKDIR, max_read_lines=200)
        if kind == "read":
            rel = str(message.get("path") or "").strip().lstrip("/")
            text = repo.read(rel, int(message.get("start") or 1), int(message.get("limit") or 50))
        else:
            text = repo.search(
                str(message.get("term") or ""),
                directory=str(message.get("directory") or "").strip().lstrip("/"),
                paths_only=bool(message.get("paths_only")),
            )
        _rpc_reply(request_id, ok=True, result={"text": text})
    except Exception as exc:  # noqa: BLE001
        _rpc_reply(request_id, ok=False, error=str(exc))


def _scan_remote_services(watches=()):
    if not os.path.isdir("/proc") or not _REMOTE_OWNER_PREFIX or _PROC_SAMPLER is None:
        rows = []
        with _running_lock:
            for req_id, process in _running.items():
                if process.poll() is None:
                    cmd = _running_commands.get(req_id, "command").strip().split()
                    rows.append({
                        "host_pid": int(process.pid),
                        "started": str(req_id),
                        "pid": int(process.pid),
                        "name": (os.path.basename(cmd[0]) if cmd else "command")[:64],
                        "sandbox": False,
                        "ports": [],
                        "proc_count": 1,
                        "external": False,
                        "root_pid": int(process.pid),
                        "root_started": str(req_id),
                    })
        return rows
    return [
        {
            "host_pid": svc.host_pid,
            "started": svc.started,
            "pid": svc.host_pid,
            "name": svc.name,
            "sandbox": False,
            "ports": list(svc.ports),
            "proc_count": svc.proc_count,
            "cpu_pct": svc.cpu_pct,
            "ram_bytes": svc.ram_bytes,
            "ram_pct": svc.ram_pct,
            "gpu_pct": svc.gpu_pct,
            "vram_bytes": svc.vram_bytes,
            "vram_total_bytes": svc.vram_total_bytes,
            "io_read_bps": svc.io_read_bps,
            "io_write_bps": svc.io_write_bps,
            "io_read_total": svc.io_read_total,
            "io_write_total": svc.io_write_total,
            "external": svc.external,
            "root_pid": svc.root_pid or svc.host_pid,
            "root_started": svc.root_started or svc.started,
        }
        for svc in _PROC_SAMPLER.sample(watches=watches)
    ]


def _op_telemetry(request_id, message):
    if not _TELEMETRY_LOCK.acquire(blocking=False):
        _rpc_reply(request_id, ok=True, result={"busy": True})
        return
    try:
        watches = list(message.get("watches") or ()) if isinstance(message, dict) else []
        res_sampler = _RESOURCE_SAMPLER or _core_proc_sampler.HostResourceSampler(WORKDIR)
        metrics = list(res_sampler.sample())
        _rpc_reply(
            request_id,
            ok=True,
            result={
                "busy": False,
                "metrics": metrics,
                "disk_bytes": res_sampler.disk_bytes,
                "services": _scan_remote_services(watches=watches),
                "platform": sys.platform,
            },
        )
    except Exception as exc:  # noqa: BLE001
        _rpc_reply(request_id, ok=False, error=str(exc))
    finally:
        _TELEMETRY_LOCK.release()


def _op_git_status(request_id, _message):
    git_bin = _shutil.which("git")
    if not git_bin:
        _rpc_reply(request_id, ok=True, result={"returncode": 127, "stdout": "", "stderr": "git unavailable"})
        return
    env = {**os.environ, "GIT_OPTIONAL_LOCKS": "0", "LC_ALL": "C"}
    try:
        proc = subprocess.run(
            [git_bin, "status", "--porcelain", "--branch", "--untracked-files=no"],
            cwd=WORKDIR, capture_output=True, text=True, timeout=5.0, env=env, check=False,
        )
        _rpc_reply(
            request_id, ok=True,
            result={"returncode": int(proc.returncode), "stdout": proc.stdout, "stderr": proc.stderr},
        )
    except subprocess.TimeoutExpired:
        _rpc_reply(request_id, ok=True, result={"returncode": 124, "stdout": "", "stderr": "git timeout"})
    except OSError as exc:
        _rpc_reply(request_id, ok=True, result={"returncode": 1, "stdout": "", "stderr": str(exc)})


def _pid_is_alive_non_zombie(pid):
    try:
        os.kill(pid, 0)
        with open(f"/proc/{pid}/stat", "r", encoding="utf-8", errors="replace") as handle:
            raw = handle.read()
        end = raw.rfind(")")
        if end >= 0:
            fields = raw[end + 2 :].split()
            if fields and fields[0] in ("Z", "X"):
                return False
    except OSError:
        return False
    return True


def _op_stop_services(request_id, _message):
    """Stop all remote processes carrying this CLI's DEEP_AGENT_EXECUTION_OWNER prefix."""
    if not os.path.isdir("/proc") or not _REMOTE_OWNER_PREFIX:
        _rpc_reply(request_id, ok=True, result={"stopped": [], "remaining": []})
        return
    my_uid, my_pid, pids = os.getuid(), os.getpid(), []
    try:
        entries = os.listdir("/proc")
    except OSError:
        entries = []
    for entry in entries:
        if not entry.isdigit():
            continue
        pid = int(entry)
        if pid == my_pid:
            continue
        pdir = os.path.join("/proc", entry)
        try:
            if os.stat(pdir).st_uid != my_uid or not _pid_is_alive_non_zombie(pid):
                continue
            with open(os.path.join(pdir, "environ"), "rb") as handle:
                if any(item.startswith(_REMOTE_OWNER_PREFIX) for item in handle.read().split(b"\x00")):
                    pids.append(pid)
        except OSError:
            continue
    for pid in pids:
        try:
            os.kill(pid, signal.SIGTERM)
        except OSError:
            pass
    deadline, alive = time.monotonic() + 1.0, list(pids)
    while alive and time.monotonic() < deadline:
        alive = [pid for pid in alive if _pid_is_alive_non_zombie(pid)]
        if alive:
            time.sleep(0.05)
    for pid in alive:
        try:
            os.kill(pid, signal.SIGKILL)
        except OSError:
            pass
    remaining = [pid for pid in alive if _pid_is_alive_non_zombie(pid)]
    _rpc_reply(request_id, ok=True, result={"stopped": [p for p in pids if p not in remaining], "remaining": remaining})


_EXTRA_OPS.update({
    "init_remote": _op_init_remote,
    "set_scope": _op_set_scope,
    "fs": _op_fs,
    "repo_query": _op_repo_query,
    "telemetry": _op_telemetry,
    "git_status": _op_git_status,
    "stop_services": _op_stop_services,
})
