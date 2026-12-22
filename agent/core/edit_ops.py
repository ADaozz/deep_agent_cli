"""Pure stdlib file-edit engine, O(N) line matcher, and bounded WeakValueDictionary path locks."""

from __future__ import annotations

from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
import threading
from weakref import WeakValueDictionary

EMPTY_OLD_STRING_ERROR = "Error: old_string cannot be empty. Provide the exact text to replace."


@dataclass(frozen=True)
class EditOp:
    """One string-replacement operation inside an atomic same-file edit batch."""

    old_string: str
    new_string: str
    replace_all: bool = False


@dataclass(frozen=True)
class EditOpOutcome:
    """Actual match positions captured for one operation in a merged edit batch."""

    start_lines: tuple[int, ...] = ()
    occurrences: int = 0


@dataclass(frozen=True)
class BatchEditResult:
    """Result of applying a same-file edit batch atomically (all-or-nothing)."""

    path: str | None = None
    outcomes: tuple[EditOpOutcome, ...] = ()
    error: str | None = None
    failed_index: int | None = None


def match_start_lines(content: str, old_string: str) -> list[int]:
    """Start line (1-based) of every non-overlapping match in O(len(content)) time."""
    if not old_string:
        return []
    lines: list[int] = []
    step = len(old_string)
    cursor = 0
    line_number = 1
    index = content.find(old_string)
    while index != -1:
        line_number += content.count("\n", cursor, index)
        lines.append(line_number)
        cursor = index
        index = content.find(old_string, index + step)
    return lines


def perform_string_replacement(
    content: str,
    old_string: str,
    new_string: str,
    replace_all: bool = False,
) -> tuple[str, int] | str:
    """Exact pure-stdlib equivalent of DeepAgents ``perform_string_replacement``."""
    if not old_string:
        return EMPTY_OLD_STRING_ERROR

    occurrences = content.count(old_string)
    if occurrences == 0:
        if old_string.endswith("\n") and len(old_string) > 1 and content.endswith(old_string[:-1]):
            stripped = old_string[:-1]
            stripped_count = content.count(stripped)
            if stripped_count == 1:
                return (
                    "Error: old_string ends with a newline, but the file does "
                    "not end with a newline. Retry with the trailing newline "
                    "removed from old_string (and from new_string if it also "
                    "ends with a newline)."
                )
            return (
                "Error: old_string ends with a newline, but the file does "
                f"not end with a newline. With the trailing newline removed, "
                f"old_string would appear {stripped_count} times in the file. "
                "Retry with the trailing newline removed and add surrounding "
                "context so the match is unique."
            )
        return f"Error: String not found in file: '{old_string}'"

    if occurrences > 1 and not replace_all:
        return (
            f"Error: String '{old_string}' appears {occurrences} times in file. "
            "Use replace_all=True to replace all instances, or provide a more specific string with surrounding context."
        )

    return content.replace(old_string, new_string), occurrences


def apply_edit_batch(
    content: str,
    ops: Sequence[EditOp],
) -> tuple[str, tuple[EditOpOutcome, ...]] | tuple[int, str]:
    """Apply ``ops`` sequentially in memory; return ``(new_content, outcomes)`` or ``(failed_index, error)``."""
    crlf_count = content.count("\r\n")
    lf_only_count = content.count("\n") - crlf_count
    use_crlf = crlf_count > 0 and crlf_count >= lf_only_count
    current = content.replace("\r\n", "\n").replace("\r", "\n")
    outcomes: list[EditOpOutcome] = []
    for index, op in enumerate(ops):
        old_s = op.old_string.replace("\r\n", "\n").replace("\r", "\n")
        new_s = op.new_string.replace("\r\n", "\n").replace("\r", "\n")
        if not old_s:
            return index, EMPTY_OLD_STRING_ERROR
        # Compute match line positions in a single pass; reuse len(lines) as occurrences.
        lines = match_start_lines(current, old_s)
        occurrences = len(lines)
        if occurrences == 0 or (occurrences > 1 and not op.replace_all):
            err = perform_string_replacement(current, old_s, new_s, op.replace_all)
            assert isinstance(err, str)
            return index, err
        next_content = current.replace(old_s, new_s)
        outcomes.append(EditOpOutcome(start_lines=tuple(lines), occurrences=occurrences))
        current = next_content
    if use_crlf:
        current = current.replace("\n", "\r\n")
    return current, tuple(outcomes)


_PATH_LOCKS_GUARD = threading.Lock()
_PATH_LOCKS: WeakValueDictionary[str, threading.Lock] = WeakValueDictionary()


@contextmanager
def path_mutation_lock(path_key: str) -> Iterator[None]:
    """Serialize in-process read-modify-write mutations targeting the same canonical file."""
    with _PATH_LOCKS_GUARD:
        lock = _PATH_LOCKS.get(path_key)
        if lock is None:
            lock = threading.Lock()
            _PATH_LOCKS[path_key] = lock
    with lock:
        yield
