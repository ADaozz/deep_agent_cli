# Remote SSH Worker extension (pure stdlib; concatenated after agent/execution/worker.py).
# Executes in the same module globals as worker.py and registers extra ops on _EXTRA_OPS.

import datetime as _dt
import fnmatch as _fnmatch
import getpass as _getpass
import pathlib as _pathlib
import platform as _platform
import re as _re
import shutil as _shutil
import tempfile as _tempfile
import weakref as _weakref

_REMOTE_SCOPE = "restricted"
_REMOTE_OWNER_PREFIX = b""
_REMOTE_MAX_FILE_BYTES = 10 * 1024 * 1024
_REMOTE_PATH_LOCKS_GUARD = threading.Lock()
_REMOTE_PATH_LOCKS = _weakref.WeakValueDictionary()
_TELEMETRY_LOCK = threading.Lock()
_TELEMETRY_PREV_CPU = None
_TELEMETRY_PREV_PROC = {}
_TELEMETRY_GPU_TOTALS = None
_REMOTE_SHELL_NAMES = frozenset({"sh", "bash", "dash", "zsh"})
_REMOTE_MAX_EXTERNAL_WATCHES = 6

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

_REPO_SOURCE_EXTS = frozenset({
    ".py", ".js", ".jsx", ".ts", ".tsx", ".rs", ".go", ".c", ".h", ".cpp",
    ".java", ".kt", ".rb", ".sh", ".md", ".txt", ".toml", ".yaml", ".yml",
    ".json", ".lock", ".ini", ".cfg", ".swift", ".sql", ".vue", ".html", ".css",
})
_REPO_SKIP_DIRS = frozenset({"node_modules", "__pycache__", "venv", "vendor", "target", "dist", "build"})
_REPO_PRIVATE_NAMES = frozenset({
    "credentials", "credential", "secrets", "secret", "passwords", "api_keys", "api-key",
    "kubeconfig", "id_rsa", "id_ed25519", "companion.key",
})
_REPO_PRIVATE_CONFIG_NAMES = _REPO_PRIVATE_NAMES | {"auth", "token", "tokens", "password", "api_key"}
_REPO_PRIVATE_CONFIG_SUFFIXES = frozenset({".json", ".yml", ".yaml", ".toml", ".ini", ".cfg", ".txt", ".xml"})
_REPO_PRIVATE_KEY_RE = _re.compile(r"-----BEGIN [A-Z0-9 ]*PRIVATE KEY-----")
_REPO_MAX_FILE = 256 * 1024
_REPO_OUTPUT_CHARS = 5000
_REPO_SEARCH_SECONDS = 1.5
_MEDIA_EXTS = frozenset({".png", ".jpg", ".jpeg", ".gif", ".webp", ".pdf", ".mp3", ".wav", ".mp4"})


def _rpc_reply(request_id, *, ok=True, result=None, error=""):
    _send({
        "op": "rpc_result",
        "id": request_id,
        "ok": bool(ok),
        "result": result,
        "error": str(error or ""),
    })


def _remote_path_lock(resolved):
    with _REMOTE_PATH_LOCKS_GUARD:
        lock = _REMOTE_PATH_LOCKS.get(resolved)
        if lock is None:
            lock = threading.Lock()
            _REMOTE_PATH_LOCKS[resolved] = lock
        return lock


def _is_within_dir(target, root):
    root_norm = os.path.normpath(root).rstrip("/") or "/"
    target_norm = os.path.normpath(target).rstrip("/") or "/"
    if root_norm == "/":
        return target_norm.startswith("/")
    return target_norm == root_norm or target_norm.startswith(root_norm + "/")


def _within_remote_scope(path):
    """Return True when `path` (following symlinks) is allowed under the active SSH scope."""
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
            if name in ("", ".", ".."):
                resolved = os.path.realpath(stripped)
            else:
                real_parent = os.path.realpath(parent or "/")
                resolved = os.path.join(real_parent, name)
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
    name = info.get("NAME", "")
    version = info.get("VERSION_ID", "")
    distro = (name + " " + version).strip() if name and version else (info.get("PRETTY_NAME") or name)
    pretty = info.get("PRETTY_NAME") or distro or _platform.system() or "unknown"
    return pretty, " ".join(distro.split())


def _op_init_remote(request_id, message):
    global WORKDIR, _REMOTE_SCOPE, _REMOTE_OWNER_PREFIX
    try:
        raw_dir = str(message.get("remote_dir") or "~").strip() or "~"
        expanded = os.path.expanduser(raw_dir)
        resolved = os.path.realpath(expanded)
        if not os.path.isdir(resolved):
            _rpc_reply(request_id, ok=False, error=f"Remote directory does not exist: {raw_dir}")
            return
        os.chdir(resolved)
        WORKDIR = resolved
        scope = str(message.get("scope") or "restricted").strip().lower()
        _REMOTE_SCOPE = "full-access" if scope == "full-access" else "restricted"
        owner_prefix = str(message.get("owner_prefix") or "")
        _REMOTE_OWNER_PREFIX = owner_prefix.encode("utf-8") if owner_prefix else b""
        os_name, distro = _read_os_release()
        try:
            user = _getpass.getuser()
        except Exception:  # noqa: BLE001
            user = os.environ.get("USER") or str(os.getuid())
        uid = os.getuid()
        gid = os.getgid()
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


def _match_start_lines(content, needle):
    if not needle:
        return []
    starts = []
    pos = 0
    while True:
        idx = content.find(needle, pos)
        if idx < 0:
            break
        starts.append(content.count("\n", 0, idx) + 1)
        pos = idx + len(needle)
    return starts


def _replace_once(content, old_string, new_string, replace_all):
    old_norm = old_string.replace("\r\n", "\n").replace("\r", "\n")
    new_norm = new_string.replace("\r\n", "\n").replace("\r", "\n")
    if old_norm == "":
        return "Error: old_string must not be empty"
    count = content.count(old_norm)
    if count == 0:
        return f"String not found in file: '{old_norm}'"
    if count > 1 and not replace_all:
        return f"Error: String '{old_norm}' appears {count} times in file. Use replace_all=True to replace all instances, or provide a more specific string with surrounding context."
    starts = _match_start_lines(content, old_norm)
    updated = content.replace(old_norm, new_norm) if replace_all else content.replace(old_norm, new_norm, 1)
    return updated, (count if replace_all else 1), (starts if replace_all else starts[:1])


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
            if not _within_remote_scope(full):
                continue
            entries.append(_entry_info(full))
    entries.sort(key=lambda row: row["path"])
    return {"entries": entries}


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
    if ext in _MEDIA_EXTS or b"\x00" in data[:8192]:
        if ext in _MEDIA_EXTS:
            return {
                "file_data": {
                    "content": base64.b64encode(data).decode("ascii"),
                    "encoding": "base64",
                    "modified_at": modified_at,
                }
            }
        return {"error": f"Error: File '{raw}' appears to be binary"}
    text = data.decode("utf-8", errors="replace")
    all_lines = text.splitlines()
    total = len(all_lines)
    if total == 0:
        return {"file_data": {"content": "", "encoding": "utf-8", "modified_at": modified_at}}
    start_idx = max(0, offset)
    if start_idx >= total:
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
    with _remote_path_lock(resolved):
        os.makedirs(parent, exist_ok=True)
        if _REMOTE_SCOPE == "restricted" and not _is_within_dir(os.path.realpath(parent), WORKDIR):
            raise PermissionError(f"Permission denied: paths must be under {WORKDIR}")
        if os.path.islink(resolved):
            raise PermissionError(f"Refusing to write through symlink: {raw}")
        flags = os.O_WRONLY | os.O_CREAT | os.O_TRUNC
        if hasattr(os, "O_NOFOLLOW"):
            flags |= os.O_NOFOLLOW
        fd = os.open(resolved, flags, 0o644)
        with os.fdopen(fd, "w", encoding="utf-8", newline="") as handle:
            handle.write(content)
    return {"path": resolved}


def _fs_edit(message):
    raw = str(message.get("path") or "")
    old_string = str(message.get("old_string") or "")
    new_string = str(message.get("new_string") if message.get("new_string") is not None else "")
    replace_all = bool(message.get("replace_all"))
    resolved = _resolve_remote_path(raw)
    with _remote_path_lock(resolved):
        if not os.path.isfile(resolved):
            return {"error": f"Error: File '{raw}' not found"}
        fd = os.open(resolved, os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0))
        with os.fdopen(fd, "r", encoding="utf-8") as handle:
            content = handle.read()
        outcome = _replace_once(content, old_string, new_string, replace_all)
        if isinstance(outcome, str):
            return {"error": outcome}
        updated, occurrences, start_lines = outcome
        flags = os.O_WRONLY | os.O_TRUNC | getattr(os, "O_NOFOLLOW", 0)
        fd = os.open(resolved, flags)
        with os.fdopen(fd, "w", encoding="utf-8", newline="") as handle:
            handle.write(updated)
    return {"path": resolved, "occurrences": occurrences, "start_lines": start_lines}


def _fs_edit_batch(message):
    raw = str(message.get("path") or "")
    ops = message.get("ops") or []
    resolved = _resolve_remote_path(raw)
    with _remote_path_lock(resolved):
        if not os.path.isfile(resolved):
            return {"error": f"Error: File '{raw}' not found"}
        fd = os.open(resolved, os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0))
        with os.fdopen(fd, "r", encoding="utf-8") as handle:
            content = handle.read()
        current = content
        outcomes = []
        for idx, op in enumerate(ops):
            res = _replace_once(
                current,
                str(op.get("old_string") or ""),
                str(op.get("new_string") if op.get("new_string") is not None else ""),
                bool(op.get("replace_all")),
            )
            if isinstance(res, str):
                return {"error": res, "failed_index": idx}
            current, occurrences, start_lines = res
            outcomes.append({"occurrences": occurrences, "start_lines": start_lines})
        flags = os.O_WRONLY | os.O_TRUNC | getattr(os, "O_NOFOLLOW", 0)
        fd = os.open(resolved, flags)
        with os.fdopen(fd, "w", encoding="utf-8", newline="") as handle:
            handle.write(current)
    return {"path": resolved, "outcomes": outcomes}


def _fs_delete(message):
    raw = str(message.get("path") or "")
    resolved = _resolve_remote_path(raw, follow_final=False)
    if resolved.rstrip("/") in ("", "/", WORKDIR.rstrip("/")):
        return {"error": "Permission denied: cannot delete root or remote workspace directory"}
    with _remote_path_lock(resolved):
        if os.path.islink(resolved) or os.path.isfile(resolved):
            os.unlink(resolved)
        elif os.path.isdir(resolved):
            _shutil.rmtree(resolved)
        else:
            return {"error": f"Error: Path '{raw}' not found"}
    return {"path": resolved}


def _fs_glob(message):
    pattern = str(message.get("pattern") or "")
    raw_base = message.get("path")
    if raw_base in (None, "", "/") and _REMOTE_SCOPE == "restricted":
        base = WORKDIR
    else:
        base = _resolve_remote_path(raw_base or WORKDIR)
    if not os.path.isdir(base):
        return {"matches": []}
    deadline = time.monotonic() + 8.0
    matches = []
    truncated = False
    pat_clean = pattern.lstrip("/")
    for root, dirs, files in os.walk(base):
        dirs[:] = sorted(
            d for d in dirs
            if d not in (".git", "node_modules", "__pycache__")
            and _within_remote_scope(os.path.join(root, d))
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
    raw_base = message.get("path")
    include_glob = message.get("glob")
    max_count = message.get("max_count")
    cap = min(int(max_count), 1000) if max_count is not None else 500
    if raw_base in (None, "", "/") and _REMOTE_SCOPE == "restricted":
        base = WORKDIR
    else:
        base = _resolve_remote_path(raw_base or WORKDIR)
    rg = _shutil.which("rg")
    if rg:
        argv = [rg, "--json", "--fixed-strings", "--no-heading", "--color", "never"]
        if include_glob:
            argv += ["--glob", str(include_glob)]
        argv += ["--", needle, base]
        try:
            proc = subprocess.run(argv, capture_output=True, text=True, timeout=12.0, check=False)
            matches = []
            truncated = False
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
    # Pure Python literal fallback
    deadline = time.monotonic() + 8.0
    matches = []
    truncated = False
    targets = [base] if os.path.isfile(base) else []
    if not targets and os.path.isdir(base):
        for root, dirs, files in os.walk(base):
            dirs[:] = sorted(
                d for d in dirs
                if d not in (".git", "node_modules", "__pycache__")
                and _within_remote_scope(os.path.join(root, d))
            )
            for name in sorted(files):
                if include_glob and not _fnmatch.fnmatch(name, str(include_glob)):
                    continue
                full = os.path.join(root, name)
                if not _within_remote_scope(full):
                    continue
                targets.append(full)
    for fpath in targets:
        if time.monotonic() >= deadline:
            truncated = True
            break
        if not _within_remote_scope(fpath):
            continue
        try:
            real_fpath = os.path.realpath(fpath)
            if _REMOTE_SCOPE == "restricted" and not _is_within_dir(real_fpath, WORKDIR):
                continue
            if os.path.getsize(real_fpath) > 2 * 1024 * 1024:
                continue
            fd = os.open(real_fpath, os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0))
            with os.fdopen(fd, "rb") as handle:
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
    with _remote_path_lock(resolved):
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
    parent = os.path.dirname(resolved) or "/"
    real_parent = os.path.realpath(parent)
    if _REMOTE_SCOPE == "restricted" and not _is_within_dir(real_parent, WORKDIR):
        raise PermissionError(f"Permission denied: paths must be under {WORKDIR}")
    target = os.path.join(real_parent, os.path.basename(resolved))
    with _remote_path_lock(resolved):
        if os.path.realpath(os.path.dirname(temp_path)) != real_parent:
            raise PermissionError("Staged upload path escaped target directory")
        lst = os.lstat(temp_path)
        if not stat.S_ISREG(lst.st_mode):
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
        lst = os.lstat(temp_path)
        if stat.S_ISREG(lst.st_mode):
            os.unlink(temp_path)
            return {"removed": True}
    except OSError:
        pass
    return {"removed": False}


def _op_fs(request_id, message):
    action = str(message.get("action") or "")
    try:
        if action == "ls":
            res = _fs_ls(message)
        elif action == "read":
            res = _fs_read(message)
        elif action == "read_bytes":
            res = _fs_read_bytes(message)
        elif action == "write":
            res = _fs_write(message)
        elif action == "edit":
            res = _fs_edit(message)
        elif action == "edit_batch":
            res = _fs_edit_batch(message)
        elif action == "delete":
            res = _fs_delete(message)
        elif action == "glob":
            res = _fs_glob(message)
        elif action == "grep":
            res = _fs_grep(message)
        elif action == "stat":
            resolved = _resolve_remote_path(message.get("path"))
            res = _entry_info(resolved)
        elif action == "prepare_upload":
            res = _fs_prepare_upload(message)
        elif action == "commit_upload":
            res = _fs_commit_upload(message)
        elif action == "abort_upload":
            res = _fs_abort_upload(message)
        else:
            _rpc_reply(request_id, ok=False, error=f"unknown fs action: {action}")
            return
        _rpc_reply(request_id, ok=True, result=res)
    except FileNotFoundError as exc:
        _rpc_reply(request_id, ok=True, result={"error": f"Error: File '{exc}' not found"})
    except PermissionError as exc:
        _rpc_reply(request_id, ok=True, result={"error": str(exc)})
    except IsADirectoryError as exc:
        _rpc_reply(request_id, ok=True, result={"error": str(exc)})
    except Exception as exc:  # noqa: BLE001
        _rpc_reply(request_id, ok=True, result={"error": f"Error: {exc}"})


def _repo_private_name(part):
    p = _pathlib.Path(part.lower())
    return (
        p.name in _REPO_PRIVATE_NAMES
        or (p.stem in _REPO_PRIVATE_CONFIG_NAMES and p.suffix in _REPO_PRIVATE_CONFIG_SUFFIXES)
        or p.suffix in (".pem", ".key", ".p12", ".pfx")
    )


def _repo_source_name(path):
    p = _pathlib.Path(path)
    return p.suffix.lower() in _REPO_SOURCE_EXTS or p.name in ("Dockerfile", "Makefile", "Gemfile")


def _repo_validate_rel(rel_path, *, directory=False):
    if len(rel_path) > 512:
        raise ValueError("outside searchable source")
    parts = [p for p in rel_path.split("/") if p] if rel_path else []
    if any(
        p in (".", "..") or p.startswith(".") or p in _REPO_SKIP_DIRS or _repo_private_name(p) or not p.isprintable()
        for p in parts
    ):
        raise ValueError("outside searchable source")
    if not directory and not _repo_source_name(rel_path):
        raise ValueError("unsupported file type")
    full = os.path.join(WORKDIR, *parts) if parts else WORKDIR
    real = os.path.realpath(full)
    if not _is_within_dir(real, WORKDIR):
        raise ValueError("outside searchable source")
    if os.path.islink(full):
        raise ValueError("outside searchable source")
    return full, parts


def _repo_read_lines(rel_path):
    full, _ = _repo_validate_rel(rel_path, directory=False)
    st = os.lstat(full)
    if not stat.S_ISREG(st.st_mode) or st.st_nlink != 1 or st.st_size > _REPO_MAX_FILE:
        raise ValueError("unsupported file")
    fd = os.open(full, os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0))
    with os.fdopen(fd, "rb") as handle:
        data = handle.read(_REPO_MAX_FILE + 1)
    if len(data) > _REPO_MAX_FILE or b"\x00" in data:
        raise ValueError("unsupported content")
    text = data.decode("utf-8")
    if _REPO_PRIVATE_KEY_RE.search(text):
        raise ValueError("private key material")
    return text.splitlines()


def _op_repo_query(request_id, message):
    kind = str(message.get("kind") or "")
    try:
        if kind == "read":
            rel = str(message.get("path") or "").strip().lstrip("/")
            start = max(1, int(message.get("start") or 1))
            limit = min(200, max(1, int(message.get("limit") or 50)))
            try:
                lines = _repo_read_lines(rel)
            except (OSError, ValueError):
                _rpc_reply(request_id, ok=True, result={"text": "File unavailable."})
                return
            out, used = [], 0
            for number, line in enumerate(lines[start - 1 : start - 1 + limit], start):
                row = f"{rel}:{number} {line[:239]}…" if len(line) > 240 else f"{rel}:{number} {line}"
                if used + len(row) + 1 > _REPO_OUTPUT_CHARS - 100:
                    out.append(f"[Character limit reached. Continue with start={number}.]")
                    break
                out.append(row)
                used += len(row) + 1
            else:
                if start - 1 + limit < len(lines):
                    out.append(f"[More lines available. Continue with start={start + limit}.]")
            _rpc_reply(request_id, ok=True, result={"text": "\n".join(out) or "No lines."})
            return

        term = str(message.get("term") or "").strip().lower()
        directory = str(message.get("directory") or "").strip().lstrip("/")
        paths_only = bool(message.get("paths_only"))
        if (not term and not paths_only) or len(term) > 160:
            _rpc_reply(request_id, ok=True, result={"text": "Supply a short literal or filename."})
            return
        try:
            _repo_validate_rel(directory, directory=True)
        except ValueError:
            _rpc_reply(request_id, ok=True, result={"text": "Search directory unavailable."})
            return
        deadline = time.monotonic() + _REPO_SEARCH_SECONDS
        directories = [directory]
        hits = []
        incomplete = set()
        while directories:
            base = directories.pop()
            try:
                full_dir, _ = _repo_validate_rel(base, directory=True)
                with os.scandir(full_dir) as entries:
                    for entry in entries:
                        if time.monotonic() >= deadline:
                            incomplete.add("time budget")
                            break
                        name = entry.name
                        if name.startswith(".") or name in _REPO_SKIP_DIRS or _repo_private_name(name):
                            continue
                        rel = f"{base}/{name}" if base else name
                        if entry.is_dir(follow_symlinks=False):
                            directories.append(rel)
                            continue
                        if not _repo_source_name(name) or not entry.is_file(follow_symlinks=False):
                            continue
                        if paths_only and term not in rel.lower():
                            continue
                        try:
                            lines = _repo_read_lines(rel)
                        except (OSError, ValueError):
                            continue
                        if paths_only:
                            hits.append(rel)
                            if len(hits) >= 12:
                                incomplete.add("result limit")
                                break
                            continue
                        for i, line in enumerate(lines, 1):
                            if i % 64 == 1 and time.monotonic() >= deadline:
                                incomplete.add("time budget")
                                break
                            if term in line.lower() or (i == 1 and term in rel.lower()):
                                hits.append(f"{rel}:{i} {line[:180]}")
                            if len(hits) >= 12:
                                incomplete.add("result limit")
                                break
                        if "time budget" in incomplete or "result limit" in incomplete:
                            break
            except (OSError, ValueError):
                if base == directory and directory:
                    _rpc_reply(request_id, ok=True, result={"text": "Search directory unavailable."})
                    return
            if "time budget" in incomplete or "result limit" in incomplete:
                break
        while hits and sum(len(h) + 1 for h in hits) > _REPO_OUTPUT_CHARS - 160:
            incomplete.add("character limit")
            hits.pop()
        text = "\n".join(hits) or "No match in the inspected source."
        if incomplete:
            text += "\n[Scan incomplete: " + ", ".join(sorted(incomplete)) + ".]"
        _rpc_reply(request_id, ok=True, result={"text": text})
    except Exception as exc:  # noqa: BLE001
        _rpc_reply(request_id, ok=False, error=str(exc))


def _proc_listening_inodes(proc_pid_dir):
    inodes = {}
    for proto in ("tcp", "tcp6"):
        try:
            with open(os.path.join(proc_pid_dir, "net", proto), "r", encoding="utf-8", errors="replace") as handle:
                lines = handle.read().splitlines()[1:]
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


def _read_remote_mem_total():
    try:
        with open("/proc/meminfo", "r", encoding="utf-8", errors="replace") as handle:
            for line in handle:
                if line.startswith("MemTotal:"):
                    parts = line.split()
                    if len(parts) >= 2 and parts[1].isdigit():
                        return int(parts[1]) * 1024
    except OSError:
        pass
    return 0


def _read_remote_proc_io(pdir):
    read_bytes = None
    write_bytes = None
    try:
        with open(os.path.join(pdir, "io"), "r", encoding="utf-8", errors="replace") as handle:
            for line in handle:
                if line.startswith("read_bytes:"):
                    read_bytes = int(line.split(":", 1)[1].strip())
                elif line.startswith("write_bytes:"):
                    write_bytes = int(line.split(":", 1)[1].strip())
    except (OSError, ValueError):
        return None, None
    return read_bytes, write_bytes


def _read_remote_proc_name(pdir):
    try:
        with open(os.path.join(pdir, "comm"), "r", encoding="utf-8", errors="replace") as handle:
            comm = handle.read().strip()
    except OSError:
        comm = ""
    try:
        with open(os.path.join(pdir, "cmdline"), "rb") as handle:
            raw_argv = handle.read().decode("utf-8", errors="replace").split("\x00")
    except OSError:
        raw_argv = []
    argv = [part for part in raw_argv if part]
    name = comm or "process"
    if comm.startswith(("python", "node")) and len(raw_argv) > 1:
        if raw_argv[1] == "-m" and len(raw_argv) > 2 and raw_argv[2]:
            name = raw_argv[2]
        elif raw_argv[1] and not raw_argv[1].startswith("-"):
            name = os.path.basename(raw_argv[1])
    return name, comm, " ".join(argv)


def _query_remote_nvidia_gpu():
    global _TELEMETRY_GPU_TOTALS
    exe = _shutil.which("nvidia-smi")
    if not exe:
        return None
    vram_by_pid = {}
    sm_by_pid = {}
    try:
        res = subprocess.run(
            [exe, "--query-compute-apps=gpu_uuid,pid,used_gpu_memory", "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=0.8, check=True,
        )
        for line in res.stdout.splitlines():
            parts = [p.strip() for p in line.split(",")]
            if len(parts) < 3 or not parts[1].isdigit():
                continue
            uuid = parts[0]
            pid = int(parts[1])
            try:
                vram_mib = float(parts[2])
            except ValueError:
                vram_mib = 0.0
            vram_bytes = max(0, int(round(vram_mib * 1024 * 1024)))
            prev_bytes, uuids = vram_by_pid.get(pid, (0, set()))
            uuids.add(uuid)
            vram_by_pid[pid] = (prev_bytes + vram_bytes, uuids)
    except (OSError, ValueError, subprocess.SubprocessError):
        return None

    if _TELEMETRY_GPU_TOTALS is None and vram_by_pid:
        totals = {}
        try:
            res = subprocess.run(
                [exe, "--query-gpu=uuid,memory.total", "--format=csv,noheader,nounits"],
                capture_output=True, text=True, timeout=0.8, check=True,
            )
            for line in res.stdout.splitlines():
                parts = [p.strip() for p in line.split(",")]
                if len(parts) >= 2:
                    try:
                        totals[parts[0]] = max(0, int(round(float(parts[1]) * 1024 * 1024)))
                    except ValueError:
                        continue
        except (OSError, ValueError, subprocess.SubprocessError):
            totals = {}
        _TELEMETRY_GPU_TOTALS = totals

    if vram_by_pid:
        try:
            res = subprocess.run(
                [exe, "pmon", "-c", "1", "-s", "u"],
                capture_output=True, text=True, timeout=0.8, check=True,
            )
            for line in res.stdout.splitlines():
                stripped = line.strip()
                if not stripped or stripped.startswith("#"):
                    continue
                cols = stripped.split()
                if len(cols) >= 4 and cols[1].isdigit() and cols[3].isdigit():
                    pid = int(cols[1])
                    sm = int(cols[3])
                    sm_by_pid[pid] = max(sm_by_pid.get(pid, 0), sm)
        except (OSError, ValueError, subprocess.SubprocessError):
            pass

    return (vram_by_pid, sm_by_pid, _TELEMETRY_GPU_TOTALS or {})


def _scan_remote_services(watches=()):
    global _TELEMETRY_PREV_PROC
    proc_root = "/proc"
    if not os.path.isdir(proc_root) or not _REMOTE_OWNER_PREFIX:
        # Non-Linux fallback: report currently running commands tracked by Worker.
        rows = []
        with _running_lock:
            for req_id, process in _running.items():
                if process.poll() is None:
                    cmd = _running_commands.get(req_id, "command").strip().split()
                    name = os.path.basename(cmd[0]) if cmd else "command"
                    rows.append({
                        "host_pid": int(process.pid),
                        "started": str(req_id),
                        "pid": int(process.pid),
                        "name": name[:64],
                        "sandbox": False,
                        "ports": [],
                        "proc_count": 1,
                        "external": False,
                        "root_pid": int(process.pid),
                        "root_started": str(req_id),
                    })
        return rows

    now = time.monotonic()
    try:
        clk_tck = int(os.sysconf("SC_CLK_TCK")) or 100
    except (AttributeError, ValueError, OSError):
        clk_tck = 100
    try:
        page_size = int(os.sysconf("SC_PAGE_SIZE")) or 4096
    except (AttributeError, ValueError, OSError):
        page_size = 4096
    mem_total = _read_remote_mem_total()

    with _running_lock:
        active = set(_active_owners.values())
    my_uid = os.getuid()
    my_pid = os.getpid()

    watch_pids = set()
    watch_terms = []
    for raw in (watches or ()):
        spec = str(raw or "").strip()
        if not spec:
            continue
        if spec.isdigit():
            watch_pids.add(int(spec))
        else:
            watch_terms.append(spec.lower())
    has_watches = bool(watch_pids or watch_terms)

    try:
        entries = os.listdir(proc_root)
    except OSError:
        return []

    nodes = {}
    children = {}
    for entry in entries:
        if not entry.isdigit():
            continue
        pid = int(entry)
        if pid == my_pid:
            continue
        pdir = os.path.join(proc_root, entry)
        try:
            same_uid = os.stat(pdir).st_uid == my_uid
            if not same_uid and not has_watches:
                continue
            owner_val = None
            if same_uid:
                try:
                    with open(os.path.join(pdir, "environ"), "rb") as handle:
                        env_bytes = handle.read()
                    for item in env_bytes.split(b"\x00"):
                        if item.startswith(_REMOTE_OWNER_PREFIX):
                            owner_val = item.split(b"=", 1)[1].decode("utf-8", errors="replace")
                            break
                except OSError:
                    pass
            with open(os.path.join(pdir, "stat"), "r", encoding="utf-8", errors="replace") as handle:
                stat_fields = handle.read().rsplit(")", 1)[1].split()
            if stat_fields[0] == "Z":
                continue
            ppid = int(stat_fields[1])
            cpu_ticks = int(stat_fields[11]) + int(stat_fields[12])
            started = stat_fields[19]
            rss_bytes = max(0, int(stat_fields[21])) * page_size
        except (OSError, ValueError, IndexError):
            continue
        nodes[pid] = (ppid, started, cpu_ticks, rss_bytes, same_uid, owner_val, pdir)
        children.setdefault(ppid, []).append(pid)

    gpu_info = _query_remote_nvidia_gpu()
    listeners = {}
    details_cache = {}

    def detail_of(pid):
        cached = details_cache.get(pid)
        if cached is not None:
            return cached
        _, _, _, _, same_uid, _, pdir = nodes[pid]
        name, comm, cmdline = _read_remote_proc_name(pdir)
        ports = []
        if same_uid:
            try:
                ns = os.readlink(os.path.join(pdir, "ns", "net"))
                if ns not in listeners:
                    listeners[ns] = _proc_listening_inodes(pdir)
                sockets = listeners[ns]
                pset = set()
                for fd_name in os.listdir(os.path.join(pdir, "fd")):
                    try:
                        port = sockets.get(os.readlink(os.path.join(pdir, "fd", fd_name)))
                        if port is not None:
                            pset.add(port)
                    except OSError:
                        continue
                ports = sorted(pset)
            except OSError:
                ports = []
        io_read, io_write = _read_remote_proc_io(pdir)
        info = (name, comm, cmdline, ports, io_read, io_write)
        details_cache[pid] = info
        return info

    def collect_subtree(root_pid, excluded):
        seen = []
        visited = set()
        queue = [root_pid]
        idx = 0
        while idx < len(queue):
            cur = queue[idx]
            idx += 1
            if cur in visited or cur in excluded or cur not in nodes:
                continue
            visited.add(cur)
            seen.append(cur)
            for child in children.get(cur, ()):
                if child not in visited:
                    queue.append(child)
        return seen

    next_prev = {}

    def build_row(root_pid, tree_pids, external):
        root_started = nodes[root_pid][1]
        root_det = detail_of(root_pid)

        ports_set = set()
        total_ram = 0
        cpu_sum = 0.0
        has_cpu = False
        io_r_total = 0
        io_w_total = 0
        has_io_total = False
        io_r_bps = 0.0
        io_w_bps = 0.0
        has_io_rate = False
        vram_sum = 0
        vram_uuids = set()
        has_vram = False
        gpu_sm_max = None

        vram_by_pid = gpu_info[0] if gpu_info else {}
        sm_by_pid = gpu_info[1] if gpu_info else {}
        gpu_totals = gpu_info[2] if gpu_info else {}

        for pid in tree_pids:
            _, started, cpu_ticks, rss_bytes, _, _, _ = nodes[pid]
            _, _, _, ports, io_read, io_write = detail_of(pid)
            ports_set.update(ports)
            total_ram += rss_bytes

            key = (pid, started)
            prev = _TELEMETRY_PREV_PROC.get(key)
            if prev is not None:
                dt = now - prev[3]
                if dt > 0.05:
                    d_ticks = max(0, cpu_ticks - prev[0])
                    cpu_sum += (d_ticks / clk_tck / dt) * 100.0
                    has_cpu = True
                    if io_read is not None and prev[1] is not None:
                        io_r_bps += max(0, io_read - prev[1]) / dt
                        has_io_rate = True
                    if io_write is not None and prev[2] is not None:
                        io_w_bps += max(0, io_write - prev[2]) / dt
                        has_io_rate = True
            next_prev[key] = (cpu_ticks, io_read, io_write, now)

            if io_read is not None:
                io_r_total += io_read
                has_io_total = True
            if io_write is not None:
                io_w_total += io_write
                has_io_total = True

            v_entry = vram_by_pid.get(pid)
            if v_entry is not None:
                vram_sum += v_entry[0]
                vram_uuids.update(v_entry[1])
                has_vram = True
            sm = sm_by_pid.get(pid)
            if sm is not None:
                gpu_sm_max = sm if gpu_sm_max is None else max(gpu_sm_max, sm)

        rep_pid = root_pid
        if len(tree_pids) > 1 and root_det[1] in _REMOTE_SHELL_NAMES and not root_det[3]:
            candidates = [p for p in tree_pids if p != root_pid and detail_of(p)[1] not in _REMOTE_SHELL_NAMES]
            if candidates:
                rep_pid = max(
                    candidates,
                    key=lambda p: (
                        1 if detail_of(p)[3] else 0,
                        vram_by_pid.get(p, (0, set()))[0],
                        nodes[p][3],
                        -p,
                    ),
                )

        rep_started = nodes[rep_pid][1]
        rep_name = detail_of(rep_pid)[0]
        vram_total = None
        if has_vram and vram_uuids:
            total_sum = sum(gpu_totals.get(u, 0) for u in vram_uuids)
            vram_total = total_sum if total_sum > 0 else None
        ram_pct = round(100.0 * total_ram / mem_total, 1) if mem_total > 0 else None

        return {
            "host_pid": rep_pid,
            "started": rep_started,
            "pid": rep_pid,
            "name": rep_name,
            "sandbox": False,
            "ports": sorted(ports_set),
            "proc_count": len(tree_pids),
            "cpu_pct": round(cpu_sum, 1) if has_cpu else None,
            "ram_bytes": total_ram,
            "ram_pct": ram_pct,
            "gpu_pct": gpu_sm_max,
            "vram_bytes": vram_sum if has_vram else None,
            "vram_total_bytes": vram_total,
            "io_read_bps": round(io_r_bps, 1) if has_io_rate else None,
            "io_write_bps": round(io_w_bps, 1) if has_io_rate else None,
            "io_read_total": io_r_total if has_io_total else None,
            "io_write_total": io_w_total if has_io_total else None,
            "external": bool(external),
            "root_pid": root_pid,
            "root_started": root_started,
        }

    # 1) CLI-owned process trees.
    cli_pids = {pid for pid, rec in nodes.items() if rec[5] is not None}
    effective_cli = set()
    for pid in cli_pids:
        owner_val = nodes[pid][5]
        det = detail_of(pid)
        is_active_shell = (
            owner_val in active
            and not det[3]
            and det[1] in _REMOTE_SHELL_NAMES
            and any(c in cli_pids for c in children.get(pid, ()))
        )
        if not is_active_shell:
            effective_cli.add(pid)

    vram_map = gpu_info[0] if gpu_info else {}
    cli_roots = sorted(p for p in effective_cli if nodes[p][0] not in effective_cli)
    cli_rows = []
    used_pids = set()
    for root_pid in cli_roots:
        tree = collect_subtree(root_pid, used_pids)
        if not tree:
            continue
        has_finished = any(nodes[p][5] not in active for p in tree if nodes[p][5] is not None)
        has_port = any(detail_of(p)[3] for p in tree)
        has_gpu = any(p in vram_map for p in tree)
        if not (has_finished or has_port or has_gpu):
            continue
        used_pids.update(tree)
        cli_rows.append(build_row(root_pid, tree, False))

    # 2) Explicitly watched external (non-CLI) process trees.
    ext_rows = []
    if has_watches:
        matched_ext = set()
        for pid, rec in nodes.items():
            if pid in used_pids or pid in cli_pids:
                continue
            if pid in watch_pids:
                matched_ext.add(pid)
                continue
            if watch_terms:
                name, comm, cmdline = _read_remote_proc_name(rec[6])
                if not cmdline and rec[3] == 0:
                    continue
                haystack = f"{comm} {name} {cmdline}".lower()
                if any(term in haystack for term in watch_terms):
                    matched_ext.add(pid)

        ext_roots = []
        for pid in sorted(matched_ext):
            cur = nodes[pid][0]
            depth = 0
            has_matched_ancestor = False
            while cur in nodes and depth < 32:
                if cur in matched_ext:
                    has_matched_ancestor = True
                    break
                nxt = nodes[cur][0]
                if nxt == cur:
                    break
                cur = nxt
                depth += 1
            if not has_matched_ancestor:
                ext_roots.append(pid)

        ext_used = set(used_pids)
        for root_pid in ext_roots:
            tree = collect_subtree(root_pid, ext_used)
            if not tree:
                continue
            ext_used.update(tree)
            ext_rows.append(build_row(root_pid, tree, True))

        ext_rows.sort(
            key=lambda row: (
                row.get("vram_bytes") or 0,
                row.get("ram_bytes") or 0,
                row.get("cpu_pct") or 0.0,
                -int(row.get("host_pid") or 0),
            ),
            reverse=True,
        )
        ext_rows = ext_rows[:_REMOTE_MAX_EXTERNAL_WATCHES]

    _TELEMETRY_PREV_PROC = next_prev
    cli_rows.sort(key=lambda row: row["host_pid"])
    return cli_rows + ext_rows


def _sample_remote_resources():
    global _TELEMETRY_PREV_CPU
    cpu = gpu = ram = disk = None
    disk_bytes = None
    try:
        with open("/proc/stat", "r", encoding="utf-8") as handle:
            ticks = [int(x) for x in handle.readline().split()[1:9]]
        total, idle = sum(ticks), ticks[3] + ticks[4]
        if _TELEMETRY_PREV_CPU is not None and total > _TELEMETRY_PREV_CPU[0]:
            cpu = round(100 * (1 - (idle - _TELEMETRY_PREV_CPU[1]) / (total - _TELEMETRY_PREV_CPU[0])))
        _TELEMETRY_PREV_CPU = (total, idle)
        memory = {}
        with open("/proc/meminfo", "r", encoding="utf-8") as handle:
            for line in handle:
                if ":" in line:
                    k, rest = line.split(":", 1)
                    parts = rest.split()
                    if parts and parts[0].isdigit():
                        memory[k] = int(parts[0])
        if "MemTotal" in memory and "MemAvailable" in memory and memory["MemTotal"] > 0:
            ram = round(100 * (1 - memory["MemAvailable"] / memory["MemTotal"]))
    except (OSError, KeyError, ValueError, IndexError, ZeroDivisionError):
        pass
    try:
        drm = _pathlib.Path("/sys/class/drm")
        gpu_file = next(drm.glob("card*/device/gpu_busy_percent"), None) if drm.is_dir() else None
        if gpu_file is not None:
            gpu = int(gpu_file.read_text().strip())
        else:
            exe = _shutil.which("nvidia-smi")
            if exe:
                proc = subprocess.run(
                    [exe, "--query-gpu=utilization.gpu", "--format=csv,noheader,nounits"],
                    capture_output=True, text=True, timeout=0.8, check=True,
                )
                gpu = int(proc.stdout.splitlines()[0].strip())
    except (OSError, ValueError, IndexError, subprocess.SubprocessError):
        pass
    try:
        usage = _shutil.disk_usage(WORKDIR)
        disk_bytes = {"capacity": int(usage.total), "used": int(usage.used)}
        if usage.total > 0:
            disk = round(100 * usage.used / usage.total)
    except (OSError, ZeroDivisionError):
        pass
    return [cpu, gpu, ram, disk], disk_bytes


def _op_telemetry(request_id, message):
    if not _TELEMETRY_LOCK.acquire(blocking=False):
        _rpc_reply(request_id, ok=True, result={"busy": True})
        return
    try:
        watches = list(message.get("watches") or ()) if isinstance(message, dict) else []
        metrics, disk_bytes = _sample_remote_resources()
        services = _scan_remote_services(watches=watches)
        _rpc_reply(
            request_id,
            ok=True,
            result={
                "busy": False,
                "metrics": metrics,
                "disk_bytes": disk_bytes,
                "services": services,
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
    env = dict(os.environ)
    env["GIT_OPTIONAL_LOCKS"] = "0"
    env["LC_ALL"] = "C"
    try:
        proc = subprocess.run(
            [git_bin, "status", "--porcelain", "--branch", "--untracked-files=no"],
            cwd=WORKDIR,
            capture_output=True,
            text=True,
            timeout=5.0,
            env=env,
            check=False,
        )
        _rpc_reply(
            request_id,
            ok=True,
            result={
                "returncode": int(proc.returncode),
                "stdout": proc.stdout,
                "stderr": proc.stderr,
            },
        )
    except subprocess.TimeoutExpired:
        _rpc_reply(request_id, ok=True, result={"returncode": 124, "stdout": "", "stderr": "git timeout"})
    except OSError as exc:
        _rpc_reply(request_id, ok=True, result={"returncode": 1, "stdout": "", "stderr": str(exc)})


def _pid_is_alive_non_zombie(pid):
    try:
        os.kill(pid, 0)
    except OSError:
        return False
    try:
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
    my_uid = os.getuid()
    my_pid = os.getpid()
    pids = []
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
            if os.stat(pdir).st_uid != my_uid:
                continue
            if not _pid_is_alive_non_zombie(pid):
                continue
            with open(os.path.join(pdir, "environ"), "rb") as handle:
                env_bytes = handle.read()
            if any(item.startswith(_REMOTE_OWNER_PREFIX) for item in env_bytes.split(b"\x00")):
                pids.append(pid)
        except OSError:
            continue
    for pid in pids:
        try:
            os.kill(pid, signal.SIGTERM)
        except OSError:
            pass
    deadline = time.monotonic() + 1.0
    alive = list(pids)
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
    stopped = [pid for pid in pids if pid not in remaining]
    _rpc_reply(request_id, ok=True, result={"stopped": stopped, "remaining": remaining})


_EXTRA_OPS["init_remote"] = _op_init_remote
_EXTRA_OPS["set_scope"] = _op_set_scope
_EXTRA_OPS["fs"] = _op_fs
_EXTRA_OPS["repo_query"] = _op_repo_query
_EXTRA_OPS["telemetry"] = _op_telemetry
_EXTRA_OPS["git_status"] = _op_git_status
_EXTRA_OPS["stop_services"] = _op_stop_services
