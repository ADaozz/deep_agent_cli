"""Companion config, palette defaults, diagnostic I/O budgets, and text helpers."""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
import re
import sqlite3
from threading import Event
from time import monotonic

from agent.redaction import PRIVATE_KEY_HEADER, SecretRef, replace_known_secrets, strip_control_sequences

SOURCE_READ_MAX_LINES = 200
MAX_PENDING_RECORDS = 4096

# Default terminal colors shared by the Companion panel and portrait.
BACKGROUND = "#0B090D"
BORDER = "#503A49"
ACCENT = "#F18AB6"
MUTED = "#927F8B"
TEXT = "#E8DBE3"
LAIN_BUBBLE = "#151017"
USER_BUBBLE = "#442738"

PRIVATE_KEY_MARKER = "PRIVATE KEY-----"
_SOURCE_PRIVATE_KEY = re.compile(PRIVATE_KEY_HEADER + r"[ \t]*(?:\r?\n|(?:\\r)?\\n)")
Secrets = Iterable[SecretRef] | Mapping[str, str]


@dataclass(frozen=True)
class CompanionConfig:
    persona_prompt: Path = Path(__file__).with_name("persona.md")
    chat_prompt: Path = Path(__file__).with_name("chat.md")
    rpc_timeout_seconds: float = 3.0
    question_timeout_seconds: float = 60.0
    source_read_lines: int = 50
    follow_theme: bool = True

    def __post_init__(self) -> None:
        if not isinstance(self.follow_theme, bool):
            raise ValueError("companion.follow_theme must be a boolean")
        for name, minimum, maximum in (
            ("rpc_timeout_seconds", 0.05, 10),
            ("question_timeout_seconds", 0.05, 180),
            ("source_read_lines", 1, SOURCE_READ_MAX_LINES),
        ):
            value = getattr(self, name)
            expected = (int,) if name == "source_read_lines" else (int, float)
            if type(value) not in expected or not minimum <= value <= maximum:
                raise ValueError(f"companion.{name} must be between {minimum} and {maximum}")


def reply_text(value: object) -> str:
    """Strip non-printable controls and cap reply length for the chat log."""
    text = "".join(c for c in str(value or "") if c.isprintable() or c == "\n").strip()
    return text if len(text) <= 1600 else text[:1599].rstrip() + "…"


def redact_diagnostic_text(text: str, secrets: Secrets = ()) -> str:
    return replace_known_secrets(strip_control_sequences(text), secrets)


def source_contains_private_key(text: str) -> bool:
    return _SOURCE_PRIVATE_KEY.search(strip_control_sequences(text)) is not None


class QueryBudget:
    def __init__(self, seconds: float) -> None:
        self.deadline = monotonic() + seconds
        self.cancelled = Event()

    def expired(self) -> bool:
        return self.cancelled.is_set() or monotonic() >= self.deadline

    def check(self) -> None:
        if self.expired():
            raise TimeoutError("Diagnostic query expired")


@contextmanager
def readonly_database(path: Path, budget: QueryBudget | None = None):
    if budget:
        budget.check()
    db = sqlite3.connect(path.absolute().as_uri() + "?mode=ro", uri=True, timeout=0.25)
    try:
        if budget:
            db.set_progress_handler(budget.expired, 1000)
        yield db
    except sqlite3.Error:
        if budget:
            budget.check()
        raise
    finally:
        db.close()
