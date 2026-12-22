"""Load required prompt files and resolve active AGENTS.md instructions."""

from __future__ import annotations

from pathlib import Path
from typing import Literal

from agent.core.io_atomic import read_private_text

AgentsSource = Literal["local", "global"]
_MAX_AGENTS_MD_BYTES = 512 * 1024


def read_prompt(path: Path) -> str:
    """Load one required prompt file. Missing or empty files are errors."""
    if not path.is_file():
        raise FileNotFoundError(f"Required prompt file is missing: {path}")
    text = path.read_text(encoding="utf-8").strip()
    if not text:
        raise FileNotFoundError(f"Required prompt file is empty: {path}")
    return text


def _read_agents_doc(path: Path) -> str:
    try:
        return read_private_text(path, max_bytes=_MAX_AGENTS_MD_BYTES)
    except (OSError, ValueError, UnicodeError):
        return ""


def resolve_agents_md(
    workspace: Path,
    *,
    config_dir: Path | None = None,
) -> tuple[AgentsSource, Path, str] | None:
    """Resolve active AGENTS.md with override precedence: workspace (local) -> global -> None."""
    local_doc = workspace.expanduser().resolve() / "AGENTS.md"
    if (text := _read_agents_doc(local_doc)).strip():
        return ("local", local_doc, text)
    global_root = (config_dir or (Path.home() / ".deep-agent")).expanduser().resolve()
    global_doc = global_root / "AGENTS.md"
    if (text := _read_agents_doc(global_doc)).strip():
        return ("global", global_doc, text)
    return None
