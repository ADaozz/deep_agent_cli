"""Load required prompt files and resolve active AGENTS.md instructions."""

from __future__ import annotations

from pathlib import Path
from typing import Literal

AgentsSource = Literal["local", "global"]


def read_prompt(path: Path) -> str:
    """Load one required prompt file. Missing or empty files are errors."""
    if not path.is_file():
        raise FileNotFoundError(f"Required prompt file is missing: {path}")
    text = path.read_text(encoding="utf-8").strip()
    if not text:
        raise FileNotFoundError(f"Required prompt file is empty: {path}")
    return text


def resolve_agents_md(
    workspace: Path,
    *,
    config_dir: Path | None = None,
) -> tuple[AgentsSource, Path, str] | None:
    """Resolve active AGENTS.md with override precedence: workspace (local) -> global -> None."""
    local_doc = workspace.expanduser().resolve() / "AGENTS.md"
    if local_doc.is_file():
        try:
            text = local_doc.read_text(encoding="utf-8")
        except OSError:
            text = ""
        if text.strip():
            return ("local", local_doc, text)
    global_root = (config_dir or (Path.home() / ".deep-agent")).expanduser().resolve()
    global_doc = global_root / "AGENTS.md"
    if global_doc.is_file() and not global_doc.is_symlink():
        try:
            text = global_doc.read_text(encoding="utf-8")
        except OSError:
            text = ""
        if text.strip():
            return ("global", global_doc, text)
    return None
