# Remote SSH Worker extension (pure stdlib; concatenated after worker.py + core modules).
# Executes in the same module globals as worker.py and registers extra ops on _EXTRA_OPS.

import datetime as _dt
import fnmatch as _fnmatch
import getpass as _getpass
import pathlib as _pathlib
import platform as _platform
import shutil as _shutil
import stat as _stat
import tempfile as _tempfile

_REMOTE_SCOPE = "restricted"
_REMOTE_OWNER_PREFIX = b""
_REMOTE_MAX_FILE_BYTES = 10 * 1024 * 1024
_STATE_LOCK = threading.RLock()
_TELEMETRY_LOCK = threading.Lock()
_PROC_SAMPLER = None
_RESOURCE_SAMPLER = None
_REPO_INSPECTOR = None
_MEDIA_EXTS = frozenset({".png", ".jpg", ".jpeg", ".gif", ".webp", ".pdf", ".mp3", ".wav", ".mp4"})
_SKIP_DIRS = frozenset({".git", "node_modules", "__pycache__"})


def _current_umask():
    try:
        with open("/proc/self/status", "r", encoding="utf-8", errors="replace") as h:
            for line in h:
                if line.startswith("Umask:"):
                    return int(line.split(":", 1)[1].strip(), 8)
    except (OSError, ValueError):
        pass
    return 0o022


def _atomic_write_text_remote(resolved, content, *, raw_label="", mode=None):
    parent = os.path.dirname(resolved) or "/"
    name = os.path.basename(resolved)
    if not name or name in (".", ".."):
        raise ValueError(f"Invalid target file path: {raw_label or resolved}")
    dir_flags = os.O_RDONLY | getattr(os, "O_DIRECTORY", 0) | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_CLOEXEC", 0)
    dir_fd = os.open(parent, dir_flags)
    tmp_name = None
    try:
        try:
            existing = os.lstat(name, dir_fd=dir_fd)
            if _stat.S_ISLNK(existing.st_mode):
                raise PermissionError(f"Refusing to write through symlink: {raw_label or resolved}")
            if _stat.S_ISDIR(existing.st_mode):
                raise IsADirectoryError(f"Target is a directory: {raw_label or resolved}")
            if not _stat.S_ISREG(existing.st_mode):
                raise PermissionError(f"Refusing to overwrite non-regular file: {raw_label or resolved}")
            target_mode = (_stat.S_IMODE(existing.st_mode) & 0o777) if mode is None else mode
        except FileNotFoundError:
            target_mode = (0o644 & ~_current_umask()) if mode is None else mode
        flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_CLOEXEC", 0)
        for _ in range(16):
            cand = f".{name}.{os.urandom(6).hex()}.tmp"
            try:
                fd = os.open(cand, flags, target_mode, dir_fd=dir_fd)
                tmp_name = cand
                break
            except FileExistsError:
                continue
        if tmp_name is None:
            raise OSError(f"Could not create temp file in {parent}")
        try:
            os.fchmod(fd, target_mode)
            data = content.encode("utf-8")
            view = memoryview(data)
            written = 0
            while written < len(view):
                n = os.write(fd, view[written:])
                if n <= 0:
                    raise OSError("Short write")
                written += n
            os.fsync(fd)
        finally:
            os.close(fd)
        os.replace(tmp_name, name, src_dir_fd=dir_fd, dst_dir_fd=dir_fd)
        tmp_name = None
        try:
            os.fsync(dir_fd)
        except OSError:
            pass
    finally:
        if tmp_name is not None:
            try:
                os.unlink(tmp_name, dir_fd=dir_fd)
            except OSError:
                pass
        os.close(dir_fd)


def _match_glob_rel(rel, name, pat):
    if "/" not in pat:
        return _fnmatch.fnmatch(rel, pat) or _fnmatch.fnmatch(name, pat)
    regex_parts = []
    segs = pat.split("/")
    for i, seg in enumerate(segs):
        if seg == "**":
            if i == len(segs) - 1:
                regex_parts.append(".*")
            else:
                regex_parts.append("(?:[^/]+/)*")
        else:
            part = re.escape(seg).replace(r"\*", "[^/]*").replace(r"\?", "[^/]")
            regex_parts.append(part + ("/" if i < len(segs) - 1 else ""))
    return re.fullmatch("".join(regex_parts), rel) is not None


def _rpc_reply(request_id, *, ok=True, result=None, error=""):
    _send({"op": "rpc_result", "id": request_id, "ok": bool(ok), "result": result, "error": str(error or "")})


def _is_within_dir(target, root):
    r = os.path.normpath(root).rstrip("/") or "/"
    t = os.path.normpath(target).rstrip("/") or "/"
    return t.startswith("/") if r == "/" else (t == r or t.startswith(r + "/"))


def _within_remote_scope(path):
    with _STATE_LOCK:
        scope, workdir = _REMOTE_SCOPE, WORKDIR
    if scope != "restricted":
        return True
    try:
        return _is_within_dir(os.path.realpath(path), workdir)
    except OSError:
        return False


def _resolve_remote_path(raw_path, *, follow_final=True, allow_missing=False):
    with _STATE_LOCK:
        scope, workdir = _REMOTE_SCOPE, WORKDIR
    text = str(raw_path or "").strip()
    if "\x00" in text:
        raise ValueError("Permission denied: invalid path")
    if not text:
        text = workdir
    elif text == "~" or text.startswith("~/"):
        text = os.path.expanduser(text)
    elif not text.startswith("/"):
        text = os.path.join(workdir, text)
    if follow_final:
        resolved = os.path.realpath(text)
    elif not (stripped := text.rstrip("/")):
        resolved = "/"
    else:
        parent, name = os.path.split(stripped)
        resolved = os.path.realpath(stripped) if name in ("", ".", "..") else os.path.join(os.path.realpath(parent or "/"), name)
    if scope == "restricted" and not _is_within_dir(resolved, workdir):
        raise PermissionError(f"Permission denied: paths must be under {workdir} (switch scope to full-access to access paths outside remote_dir)")
    if not allow_missing and not os.path.lexists(resolved):
        raise FileNotFoundError(text)
    return resolved


def _read_os_release():
    info = {}
    try:
        with open("/etc/os-release", "r", encoding="utf-8", errors="replace") as h:
            for raw in h:
                line = raw.strip()
                if "=" in line and not line.startswith("#"):
                    k, v = line.split("=", 1)
                    info[k] = v.strip().strip('"')
    except OSError:
        pass
    name, ver = info.get("NAME", ""), info.get("VERSION_ID", "")
    distro = f"{name} {ver}".strip() if name and ver else (info.get("PRETTY_NAME") or name)
    return (info.get("PRETTY_NAME") or distro or _platform.system() or "unknown"), " ".join(distro.split())


def _active_owner_set():
    with _running_lock:
        return set(_active_owners.values())


def _op_init_remote(request_id, message):
    global WORKDIR, _REMOTE_SCOPE, _REMOTE_OWNER_PREFIX, _PROC_SAMPLER, _RESOURCE_SAMPLER, _REPO_INSPECTOR
    try:
        raw_dir = str(message.get("remote_dir") or "~").strip() or "~"
        resolved = os.path.realpath(os.path.expanduser(raw_dir))
        if not os.path.isdir(resolved):
            _rpc_reply(request_id, ok=False, error=f"Remote directory does not exist: {raw_dir}")
            return
        with _STATE_LOCK:
            os.chdir(resolved)
            WORKDIR = resolved
            _REMOTE_SCOPE = "full-access" if str(message.get("scope") or "restricted").strip().lower() == "full-access" else "restricted"
            owner_prefix = str(message.get("owner_prefix") or "")
            _REMOTE_OWNER_PREFIX = owner_prefix.encode("utf-8") if owner_prefix else b""
            _PROC_SAMPLER = _core_proc_sampler.ProcServiceSampler(owner_prefix=_REMOTE_OWNER_PREFIX, active_provider=_active_owner_set, target="ssh")
            _RESOURCE_SAMPLER = _core_proc_sampler.HostResourceSampler(WORKDIR)
            _REPO_INSPECTOR = _core_repo_search.SourceRepository(WORKDIR, max_read_lines=200)
            workdir, scope = WORKDIR, _REMOTE_SCOPE
        os_name, distro = _read_os_release()
        try:
            user = _getpass.getuser()
        except Exception:  # noqa: BLE001
            user = os.environ.get("USER") or str(os.getuid())
        uid, gid = os.getuid(), os.getgid()
        _rpc_reply(request_id, ok=True, result={
            "workspace": workdir, "scope": scope, "os_name": os_name, "distribution": distro,
            "kernel": _platform.release() or "unknown", "arch": _platform.machine() or "unknown",
            "platform": sys.platform, "user": user, "uid": str(uid), "gid": str(gid),
            "root": "true" if uid == 0 else "false", "home": os.path.expanduser("~"),
            "tmp": os.environ.get("TMPDIR") or "/tmp", "shell": "/bin/sh" if os.access("/bin/sh", os.X_OK) else "unknown",
            "git_repository": "true" if os.path.exists(os.path.join(workdir, ".git")) else "false",
            "has_rg": _shutil.which("rg") is not None,
        })
    except Exception as exc:  # noqa: BLE001
        _rpc_reply(request_id, ok=False, error=str(exc))


def _op_set_scope(request_id, message):
    global _REMOTE_SCOPE
    scope = str(message.get("scope") or "").strip().lower()
    if scope not in ("restricted", "full-access"):
        _rpc_reply(request_id, ok=False, error="scope must be restricted or full-access")
        return
    with _STATE_LOCK:
        _REMOTE_SCOPE = scope
    _rpc_reply(request_id, ok=True, result={"scope": scope})


def _entry_info(full_path):
    info = {"path": full_path, "is_dir": False}
    try:
        st = os.stat(full_path)
        info.update(is_dir=_stat.S_ISDIR(st.st_mode), size=int(st.st_size), modified_at=_dt.datetime.fromtimestamp(st.st_mtime).isoformat())
    except OSError:
        try:
            lst = os.lstat(full_path)
            info.update(is_dir=_stat.S_ISDIR(lst.st_mode), size=int(lst.st_size))
        except OSError:
            pass
    return info


def _read_regular_file_bytes(resolved, raw):
    fd = os.open(resolved, os.O_RDONLY | getattr(os, "O_NONBLOCK", 0) | getattr(os, "O_CLOEXEC", 0))
    try:
        st = os.fstat(fd)
        if _stat.S_ISDIR(st.st_mode):
            os.close(fd)
            return None, None, f"Error: '{raw}' is a directory"
        if not _stat.S_ISREG(st.st_mode):
            os.close(fd)
            return None, None, f"Error: '{raw}' is not a regular file"
        if st.st_size > _REMOTE_MAX_FILE_BYTES:
            os.close(fd)
            return None, None, f"Error: File '{raw}' exceeds maximum size ({_REMOTE_MAX_FILE_BYTES} bytes)"
        handle = os.fdopen(fd, "rb")
    except BaseException:
        try:
            os.close(fd)
        except OSError:
            pass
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
    with os.scandir(resolved) as it:
        entries = [_entry_info(full) for item in it if _within_remote_scope(full := os.path.join(resolved, item.name))]
    entries.sort(key=lambda row: row["path"])
    return {"entries": entries}


def _fs_read_bytes(message):
    raw = str(message.get("path") or "")
    data, st, err = _read_regular_file_bytes(_resolve_remote_path(raw), raw)
    if err is not None:
        return {"error": err}
    return {"content_b64": base64.b64encode(data).decode("ascii"), "size": len(data), "modified_at": _dt.datetime.fromtimestamp(st.st_mtime).isoformat()}


def _fs_read(message):
    raw, offset = str(message.get("path") or ""), int(message.get("offset") or 0)
    limit = int(message.get("limit") if message.get("limit") is not None else 2000)
    if limit <= 0:
        return {"file_data": {"content": "", "encoding": "utf-8"}, "no_lines_requested": True}
    resolved = _resolve_remote_path(raw)
    data, st, err = _read_regular_file_bytes(resolved, raw)
    if err is not None:
        return {"error": err}
    modified_at = _dt.datetime.fromtimestamp(st.st_mtime).isoformat()
    if _pathlib.Path(resolved).suffix.lower() in _MEDIA_EXTS:
        return {"file_data": {"content": base64.b64encode(data).decode("ascii"), "encoding": "base64", "modified_at": modified_at}}
    if b"\x00" in data[:8192]:
        return {"error": f"Error: File '{raw}' appears to be binary"}
    all_lines = data.decode("utf-8", errors="replace").splitlines()
    total, start_idx = len(all_lines), max(0, offset)
    if total == 0 or start_idx >= total:
        return {"file_data": {"content": "", "encoding": "utf-8", "modified_at": modified_at}}
    selected = all_lines[start_idx : start_idx + limit]
    end_line = start_idx + len(selected)
    res = {"file_data": {"content": "\n".join(selected), "encoding": "utf-8", "modified_at": modified_at}, "total_lines": total, "start_line": start_idx + 1, "end_line": end_line}
    if end_line < total:
        res["next_offset"] = end_line
    return res


def _fs_write(message):
    raw, content = str(message.get("path") or ""), str(message.get("content") if message.get("content") is not None else "")
    resolved = _resolve_remote_path(raw, follow_final=False, allow_missing=True)
    parent = os.path.dirname(resolved) or "/"
    with _STATE_LOCK:
        scope, workdir = _REMOTE_SCOPE, WORKDIR
    if scope == "restricted" and not _is_within_dir(os.path.realpath(parent), workdir):
        raise PermissionError(f"Permission denied: paths must be under {workdir}")
    with _core_edit_ops.path_mutation_lock(resolved):
        os.makedirs(parent, exist_ok=True)
        if scope == "restricted" and not _is_within_dir(os.path.realpath(parent), workdir):
            raise PermissionError(f"Permission denied: paths must be under {workdir}")
        _atomic_write_text_remote(resolved, content, raw_label=raw)
    return {"path": resolved}


def _apply_remote_edits(raw, ops):
    resolved = _resolve_remote_path(raw)
    edit_ops = [
        _core_edit_ops.EditOp(str(o.get("old_string") or ""), str(o.get("new_string") if o.get("new_string") is not None else ""), bool(o.get("replace_all")))
        for o in ops
    ]
    with _core_edit_ops.path_mutation_lock(resolved):
        raw_bytes, st, err = _read_regular_file_bytes(resolved, raw)
        if err is not None:
            return None, {"error": err}
        content = raw_bytes.decode("utf-8")
        result = _core_edit_ops.apply_edit_batch(content, edit_ops)
        if isinstance(result[0], int):
            return None, {"error": result[1], "failed_index": result[0]}
        updated, outcomes = result
        _atomic_write_text_remote(resolved, updated, raw_label=raw, mode=_stat.S_IMODE(st.st_mode) & 0o777)
    return resolved, outcomes


def _fs_edit(message):
    resolved, outcomes = _apply_remote_edits(str(message.get("path") or ""), [message])
    if resolved is None:
        return {"error": outcomes["error"]}
    return {"path": resolved, "occurrences": outcomes[0].occurrences, "start_lines": list(outcomes[0].start_lines)}


def _fs_edit_batch(message):
    resolved, outcomes = _apply_remote_edits(str(message.get("path") or ""), message.get("ops") or [])
    if resolved is None:
        return outcomes
    return {"path": resolved, "outcomes": [{"occurrences": o.occurrences, "start_lines": list(o.start_lines)} for o in outcomes]}


def _fs_delete(message):
    raw = str(message.get("path") or "")
    resolved = _resolve_remote_path(raw, follow_final=False)
    with _STATE_LOCK:
        workdir = WORKDIR
    if resolved.rstrip("/") in ("", "/") or _is_within_dir(workdir, resolved):
        return {"error": "Permission denied: cannot delete root, remote workspace directory, or its ancestors"}
    with _core_edit_ops.path_mutation_lock(resolved):
        try:
            st = os.lstat(resolved)
        except FileNotFoundError:
            return {"error": f"Error: Path '{raw}' not found"}
        if _stat.S_ISLNK(st.st_mode) or not _stat.S_ISDIR(st.st_mode):
            os.unlink(resolved)
        else:
            _shutil.rmtree(resolved)
    return {"path": resolved}


def _resolve_search_base(raw_base):
    with _STATE_LOCK:
        scope, workdir = _REMOTE_SCOPE, WORKDIR
    return workdir if (raw_base in (None, "", "/") and scope == "restricted") else _resolve_remote_path(raw_base or workdir)


def _fs_glob(message):
    pat, base = str(message.get("pattern") or "").lstrip("/"), _resolve_search_base(message.get("path"))
    if not os.path.isdir(base):
        return {"matches": []}
    deadline, matches, truncated = time.monotonic() + 8.0, [], False
    for root, dirs, files in os.walk(base):
        dirs[:] = sorted(d for d in dirs if d not in _SKIP_DIRS and _within_remote_scope(os.path.join(root, d)))
        if time.monotonic() >= deadline:
            truncated = True
            break
        for name in sorted(files):
            full = os.path.join(root, name)
            if not _within_remote_scope(full):
                continue
            rel = os.path.relpath(full, base).replace(os.sep, "/")
            if _match_glob_rel(rel, name, pat):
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
    include_glob, max_count = message.get("glob"), message.get("max_count")
    if max_count is not None:
        raw_cap = int(max_count)
        if raw_cap <= 0:
            return {"matches": [], "truncated": False}
        cap = min(raw_cap, 1000)
    else:
        cap = 500
    base = _resolve_search_base(message.get("path"))
    if (rg := _shutil.which("rg")):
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
                matches.append({"path": mpath, "line": int(data.get("line_number") or 0), "text": str((data.get("lines") or {}).get("text") or "").rstrip("\r\n")})
                if len(matches) >= cap:
                    truncated = True
                    break
            return {"matches": matches, "truncated": truncated}
        except (OSError, subprocess.SubprocessError):
            pass
    deadline, matches, truncated = time.monotonic() + 8.0, [], False
    targets = [base] if os.path.isfile(base) else []
    if not targets and os.path.isdir(base):
        for root, dirs, files in os.walk(base):
            dirs[:] = sorted(d for d in dirs if d not in _SKIP_DIRS and _within_remote_scope(os.path.join(root, d)))
            for name in sorted(files):
                if include_glob and not _fnmatch.fnmatch(name, str(include_glob)):
                    continue
                if _within_remote_scope(full := os.path.join(root, name)):
                    targets.append(full)
    nofollow = getattr(os, "O_NOFOLLOW", 0)
    nonblock = getattr(os, "O_NONBLOCK", 0)
    with _STATE_LOCK:
        scope, workdir = _REMOTE_SCOPE, WORKDIR
    for fpath in targets:
        if time.monotonic() >= deadline:
            truncated = True
            break
        try:
            real_p = os.path.realpath(fpath)
            if scope == "restricted" and not _is_within_dir(real_p, workdir):
                continue
            fd = os.open(real_p, os.O_RDONLY | nofollow | nonblock)
            try:
                st = os.fstat(fd)
                if not _stat.S_ISREG(st.st_mode) or st.st_size > 2 * 1024 * 1024:
                    os.close(fd)
                    continue
                handle = os.fdopen(fd, "rb")
            except BaseException:
                os.close(fd)
                raise
            with handle:
                raw_bytes = handle.read(2 * 1024 * 1024 + 1)
            if len(raw_bytes) > 2 * 1024 * 1024 or b"\x00" in raw_bytes[:4096]:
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
    raw, temp_path = str(message.get("path") or ""), str(message.get("temp_path") or "")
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
        if not _stat.S_ISREG(os.lstat(temp_path).st_mode):
            raise PermissionError("Staged upload target is not a regular file")
        try:
            existing_st = os.lstat(target)
        except FileNotFoundError:
            existing_st = None
        if existing_st is not None:
            if _stat.S_ISLNK(existing_st.st_mode):
                raise PermissionError(f"Refusing to upload through symlink: {raw}")
            if _stat.S_ISDIR(existing_st.st_mode):
                raise IsADirectoryError(f"Remote path is a directory: {raw}")
            if not _stat.S_ISREG(existing_st.st_mode):
                raise PermissionError(f"Refusing to overwrite non-regular file: {raw}")
            mode = _stat.S_IMODE(existing_st.st_mode) & 0o777
        else:
            mode = 0o644 & ~_current_umask()
        os.chmod(temp_path, mode)
        os.replace(temp_path, target)
    return {"path": target}


def _fs_abort_upload(message):
    temp_path = str(message.get("temp_path") or "")
    if not temp_path or not os.path.basename(temp_path).startswith(".da-ssh-ul-"):
        return {"removed": False}
    if _REMOTE_SCOPE == "restricted" and not _is_within_dir(os.path.realpath(os.path.dirname(temp_path) or "/"), WORKDIR):
        return {"removed": False}
    try:
        if _stat.S_ISREG(os.lstat(temp_path).st_mode):
            os.unlink(temp_path)
            return {"removed": True}
    except OSError:
        pass
    return {"removed": False}


_FS_DISPATCH = {
    "ls": _fs_ls, "read": _fs_read, "read_bytes": _fs_read_bytes, "write": _fs_write,
    "edit": _fs_edit, "edit_batch": _fs_edit_batch, "delete": _fs_delete,
    "glob": _fs_glob, "grep": _fs_grep, "stat": lambda m: _entry_info(_resolve_remote_path(m.get("path"))),
    "prepare_upload": _fs_prepare_upload, "commit_upload": _fs_commit_upload, "abort_upload": _fs_abort_upload,
}


def _op_fs(request_id, message):
    action = str(message.get("action") or "")
    if (handler := _FS_DISPATCH.get(action)) is None:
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
    try:
        with _STATE_LOCK:
            repo = _REPO_INSPECTOR or _core_repo_search.SourceRepository(WORKDIR, max_read_lines=200)
        if str(message.get("kind") or "") == "read":
            text = repo.read(str(message.get("path") or "").strip().lstrip("/"), int(message.get("start") or 1), int(message.get("limit") or 50))
        else:
            text = repo.search(str(message.get("term") or ""), directory=str(message.get("directory") or "").strip().lstrip("/"), paths_only=bool(message.get("paths_only")))
        _rpc_reply(request_id, ok=True, result={"text": text})
    except Exception as exc:  # noqa: BLE001
        _rpc_reply(request_id, ok=False, error=str(exc))


def _scan_remote_services(watches=()):
    with _STATE_LOCK:
        owner_prefix, sampler = _REMOTE_OWNER_PREFIX, _PROC_SAMPLER
    if not os.path.isdir("/proc") or not owner_prefix or sampler is None:
        rows = []
        with _running_lock:
            for req_id, proc in _running.items():
                if proc.poll() is None:
                    cmd = _running_commands.get(req_id, "command").strip().split()
                    pid = int(proc.pid)
                    rows.append({
                        "host_pid": pid, "started": str(req_id), "pid": pid,
                        "name": (os.path.basename(cmd[0]) if cmd else "command")[:64],
                        "sandbox": False, "ports": [], "proc_count": 1, "external": False,
                        "root_pid": pid, "root_started": str(req_id),
                    })
        return rows
    return [{
        "host_pid": s.host_pid, "started": s.started, "pid": s.host_pid, "name": s.name, "sandbox": False,
        "ports": list(s.ports), "proc_count": s.proc_count, "cpu_pct": s.cpu_pct, "ram_bytes": s.ram_bytes,
        "ram_pct": s.ram_pct, "gpu_pct": s.gpu_pct, "vram_bytes": s.vram_bytes, "vram_total_bytes": s.vram_total_bytes,
        "io_read_bps": s.io_read_bps, "io_write_bps": s.io_write_bps, "io_read_total": s.io_read_total,
        "io_write_total": s.io_write_total, "external": s.external,
        "root_pid": s.root_pid or s.host_pid, "root_started": s.root_started or s.started,
    } for s in sampler.sample(watches=watches)]


def _op_telemetry(request_id, message):
    if not _TELEMETRY_LOCK.acquire(blocking=False):
        _rpc_reply(request_id, ok=True, result={"busy": True})
        return
    try:
        watches = list(message.get("watches") or ()) if isinstance(message, dict) else []
        with _STATE_LOCK:
            res = _RESOURCE_SAMPLER or _core_proc_sampler.HostResourceSampler(WORKDIR)
        _rpc_reply(request_id, ok=True, result={
            "busy": False, "metrics": list(res.sample()), "disk_bytes": res.disk_bytes,
            "services": _scan_remote_services(watches=watches), "platform": sys.platform,
        })
    except Exception as exc:  # noqa: BLE001
        _rpc_reply(request_id, ok=False, error=str(exc))
    finally:
        _TELEMETRY_LOCK.release()


def _op_git_status(request_id, _message):
    if not (git_bin := _shutil.which("git")):
        _rpc_reply(request_id, ok=True, result={"returncode": 127, "stdout": "", "stderr": "git unavailable"})
        return
    try:
        proc = subprocess.run(
            [git_bin, "status", "--porcelain", "--branch", "--untracked-files=no"], cwd=WORKDIR,
            capture_output=True, text=True, timeout=5.0, env={**os.environ, "GIT_OPTIONAL_LOCKS": "0", "LC_ALL": "C"}, check=False,
        )
        _rpc_reply(request_id, ok=True, result={"returncode": int(proc.returncode), "stdout": proc.stdout, "stderr": proc.stderr})
    except subprocess.TimeoutExpired:
        _rpc_reply(request_id, ok=True, result={"returncode": 124, "stdout": "", "stderr": "git timeout"})
    except OSError as exc:
        _rpc_reply(request_id, ok=True, result={"returncode": 1, "stdout": "", "stderr": str(exc)})


def _pid_is_alive_non_zombie(pid):
    try:
        os.kill(pid, 0)
        with open(f"/proc/{pid}/stat", "r", encoding="utf-8", errors="replace") as h:
            raw = h.read()
        if (end := raw.rfind(")")) >= 0 and (fields := raw[end + 2 :].split()) and fields[0] in ("Z", "X"):
            return False
    except OSError:
        return False
    return True


def _op_stop_services(request_id, _message):
    if not os.path.isdir("/proc") or not _REMOTE_OWNER_PREFIX:
        _rpc_reply(request_id, ok=True, result={"stopped": [], "remaining": []})
        return
    my_uid, my_pid, pids = os.getuid(), os.getpid(), []
    try:
        entries = os.listdir("/proc")
    except OSError:
        entries = []
    for entry in entries:
        if not entry.isdigit() or (pid := int(entry)) == my_pid:
            continue
        pdir = os.path.join("/proc", entry)
        try:
            if os.stat(pdir).st_uid != my_uid or not _pid_is_alive_non_zombie(pid):
                continue
            with open(os.path.join(pdir, "environ"), "rb") as h:
                if any(item.startswith(_REMOTE_OWNER_PREFIX) for item in h.read().split(b"\x00")):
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
        alive = [p for p in alive if _pid_is_alive_non_zombie(p)]
        if alive:
            time.sleep(0.05)
    for pid in alive:
        try:
            os.kill(pid, signal.SIGKILL)
        except OSError:
            pass
    remaining = [p for p in alive if _pid_is_alive_non_zombie(p)]
    _rpc_reply(request_id, ok=True, result={"stopped": [p for p in pids if p not in remaining], "remaining": remaining})


_EXTRA_OPS.update({
    "init_remote": _op_init_remote, "set_scope": _op_set_scope, "fs": _op_fs,
    "repo_query": _op_repo_query, "telemetry": _op_telemetry,
    "git_status": _op_git_status, "stop_services": _op_stop_services,
})
