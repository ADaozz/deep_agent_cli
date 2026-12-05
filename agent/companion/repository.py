"""Read-only workspace repository adapter delegating to `agent.core.repo_search`."""

from __future__ import annotations

from agent.companion.config import SOURCE_READ_MAX_LINES
from agent.companion.redaction import redact_diagnostic_text
from agent.core.repo_search import (
    MAX_FILE,
    OUTPUT_CHARS,
    PRIVATE_CONFIG_NAMES,
    PRIVATE_CONFIG_SUFFIXES,
    PRIVATE_NAMES,
    SEARCH_SECONDS,
    SKIP_DIRS as SKIP,
    SOURCE_EXTENSIONS as SOURCE,
    SourceRepository,
    is_private_name as _private_name,
    is_source_name as _source_name,
)


class Repository(SourceRepository):
    """Companion-configured read-only source repository with diagnostic redaction."""

    def __init__(self, root, protected=(), secrets=()):
        super().__init__(
            root,
            protected,
            secrets,
            max_read_lines=SOURCE_READ_MAX_LINES,
            redact_fn=redact_diagnostic_text,
        )

    def search(self, term: str, *, directory: str = "", paths_only: bool = False, budget=None, search_seconds=None) -> str:
        return super().search(
            term,
            directory=directory,
            paths_only=paths_only,
            budget=budget,
            search_seconds=SEARCH_SECONDS if search_seconds is None else search_seconds,
        )
