# Remote SSH Worker extension (pure stdlib; concatenated after agent/execution/worker.py).
# Executes in the same module globals as worker.py and registers extra ops on _EXTRA_OPS.

import datetime as _dt
import fnmatch as _fnmatch
import getpass as _getpass
import pathlib as _pathlib
import platform as _platform
import re as _re
import shutil as _shutil

_REMOTE_SCOPE = "restricted"
_REMOTE_OWNER_PREFIX = b""
_REMOTE_MAX_FILE_BYTES = 10 * 1024 * 1024
_REMOTE_PATH_LOCKS_GUARD = threading.Lock()
_REMOTE_PATH_LOCKS = {}
_TELEMETRY_LOCK = threading.Lock()
_TELEMETRY_PREV_CPU = None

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
    root_norm = root.rstrip("/") or "/"
    target_norm = target.rstrip("/") or "/"
    if root_norm == "/":
        return True
    return target_norm == root_norm or target_norm.startswith(root_norm + "/")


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
        parent = os.path.dirname(text.rstrip("/")) or "/"
        name = os.path.basename(text.rstrip("/"))
        real_parent = os.path.realpath(parent)
        resolved = os.path.join(real_parent, name) if name else real_parent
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
            if _REMOTE_SCOPE == "restricted":
                try:
                    if not _is_within_dir(os.path.realpath(full), WORKDIR):
                        continue
                except OSError:
                    continue
            entries.append(_entry_info(full))
    entries.sort(key=lambda row: row["path"])
    return {"entries": entries}


def _fs_read(message):
    raw = str(message.get("path") or "")
    offset = int(message.get("offset") or 0)
    limit = int(message.get("limit") if message.get("limit") is not None else 2000)
    if limit <= 0:
        return {"file_data": {"content": "", "encoding": "utf-8"}, "no_lines_requested": True}
    resolved = _resolve_remote_path(raw)
    if os.path.isdir(resolved):
        return {"error": f"Error: '{raw}' is a directory"}
    st = os.stat(resolved)
    if st.st_size > _REMOTE_MAX_FILE_BYTES:
        return {"error": f"Error: File '{raw}' exceeds maximum size ({_REMOTE_MAX_FILE_BYTES} bytes)"}
    ext = _pathlib.Path(resolved).suffix.lower()
    with open(resolved, "rb") as handle:
        data = handle.read(_REMOTE_MAX_FILE_BYTES + 1)
    if len(data) > _REMOTE_MAX_FILE_BYTES:
        return {"error": f"Error: File '{raw}' exceeds maximum size"}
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
        dirs[:] = sorted(d for d in dirs if d not in (".git", "node_modules", "__pycache__"))
        if time.monotonic() >= deadline:
            truncated = True
            break
        for name in sorted(files):
            full = os.path.join(root, name)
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
                if _REMOTE_SCOPE == "restricted" and not _is_within_dir(os.path.realpath(mpath), WORKDIR):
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
            dirs[:] = sorted(d for d in dirs if d not in (".git", "node_modules", "__pycache__"))
            for name in sorted(files):
                if include_glob and not _fnmatch.fnmatch(name, str(include_glob)):
                    continue
                targets.append(os.path.join(root, name))
    for fpath in targets:
        if time.monotonic() >= deadline:
            truncated = True
            break
        try:
            if os.path.getsize(fpath) > 2 * 1024 * 1024:
                continue
            with open(fpath, "rb") as handle:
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


def _op_fs(request_id, message):
    action = str(message.get("action") or "")
    try:
        if action == "ls":
            res = _fs_ls(message)
        elif action == "read":
            res = _fs_read(message)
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
        else:
            _rpc_reply(request_id, ok=False, error=f"unknown fs action: {action}")
            return
        _rpc_reply(request_id, ok=True, result=res)
    except FileNotFoundError as exc:
        _rpc_reply(request_id, ok=True, result={"error": f"Error: File '{exc}' not found"})
    except PermissionError as exc:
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


def _scan_remote_services():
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
                    })
        return rows

    with _running_lock:
        active = set(_active_owners.values())
    my_uid = os.getuid()
    my_pid = os.getpid()
    owned = {}
    listeners = {}
    try:
        entries = os.listdir(proc_root)
    except OSError:
        return []
    for entry in entries:
        if not entry.isdigit():
            continue
        pid = int(entry)
        if pid == my_pid:
            continue
        pdir = os.path.join(proc_root, entry)
        try:
            if os.stat(pdir).st_uid != my_uid:
                continue
            with open(os.path.join(pdir, "environ"), "rb") as handle:
                env_bytes = handle.read()
            marker = None
            for item in env_bytes.split(b"\x00"):
                if item.startswith(_REMOTE_OWNER_PREFIX):
                    marker = item
                    break
            if marker is None:
                continue
            with open(os.path.join(pdir, "stat"), "r", encoding="utf-8", errors="replace") as handle:
                stat_fields = handle.read().rsplit(")", 1)[1].split()
            if stat_fields[0] == "Z":
                continue
            ns = os.readlink(os.path.join(pdir, "ns", "net"))
            if ns not in listeners:
                listeners[ns] = _proc_listening_inodes(pdir)
            sockets = listeners[ns]
            ports = set()
            for fd_name in os.listdir(os.path.join(pdir, "fd")):
                try:
                    port = sockets.get(os.readlink(os.path.join(pdir, "fd", fd_name)))
                    if port is not None:
                        ports.add(port)
                except OSError:
                    continue
            with open(os.path.join(pdir, "comm"), "r", encoding="utf-8", errors="replace") as handle:
                name = handle.read().strip()
            with open(os.path.join(pdir, "cmdline"), "rb") as handle:
                argv = handle.read().decode("utf-8", errors="replace").split("\x00")
            if name.startswith(("python", "node")) and len(argv) > 1:
                if argv[1] == "-m" and len(argv) > 2:
                    name = argv[2]
                elif argv[1] and not argv[1].startswith("-"):
                    name = os.path.basename(argv[1])
            owner_val = marker.split(b"=", 1)[1].decode("utf-8", errors="replace")
            record = {
                "host_pid": pid,
                "started": stat_fields[19],
                "pid": pid,
                "name": name,
                "sandbox": False,
                "ports": sorted(ports),
            }
            owned[pid] = (int(stat_fields[1]), owner_val not in active, bool(ports), record)
        except (OSError, ValueError, IndexError):
            continue
    parents = {parent for parent, _, _, _ in owned.values()}
    selected = [
        record for pid, (_, finished, listening, record) in owned.items()
        if listening or (finished and pid not in parents)
    ]
    selected.sort(key=lambda row: row["host_pid"])
    return selected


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


def _op_telemetry(request_id, _message):
    if not _TELEMETRY_LOCK.acquire(blocking=False):
        _rpc_reply(request_id, ok=True, result={"busy": True})
        return
    try:
        metrics, disk_bytes = _sample_remote_resources()
        services = _scan_remote_services()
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
        still = []
        for pid in alive:
            try:
                os.kill(pid, 0)
                still.append(pid)
            except OSError:
                pass
        alive = still
        if alive:
            time.sleep(0.05)
    for pid in alive:
        try:
            os.kill(pid, signal.SIGKILL)
        except OSError:
            pass
    remaining = []
    for pid in alive:
        try:
            os.kill(pid, 0)
            remaining.append(pid)
        except OSError:
            pass
    stopped = [pid for pid in pids if pid not in remaining]
    _rpc_reply(request_id, ok=True, result={"stopped": stopped, "remaining": remaining})


_EXTRA_OPS["init_remote"] = _op_init_remote
_EXTRA_OPS["set_scope"] = _op_set_scope
_EXTRA_OPS["fs"] = _op_fs
_EXTRA_OPS["repo_query"] = _op_repo_query
_EXTRA_OPS["telemetry"] = _op_telemetry
_EXTRA_OPS["git_status"] = _op_git_status
_EXTRA_OPS["stop_services"] = _op_stop_services
