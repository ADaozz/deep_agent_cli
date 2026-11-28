"""Shared file mutation operation vocabulary, atomic edit-batch engine, and path locks."""

from __future__ import annotations

from collections.abc import Iterator, Mapping, Sequence
from contextlib import contextmanager
from contextvars import ContextVar, Token
from dataclasses import dataclass, field
import threading
from typing import Any, Literal
from weakref import WeakValueDictionary

from deepagents.backends.utils import perform_string_replacement, validate_path
from deepagents.middleware.filesystem import EditFileSchema
from pydantic import ValidationError

from agent.tools.catalog import FILE_MUTATION_TOOLS


FileMutationOperation = Literal["create", "modify", "overwrite", "delete"]
WriteOperation = Literal["create", "overwrite"]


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


def parse_edit_op(args: Any) -> EditOp | None:
    """Validate `edit` tool arguments against upstream `EditFileSchema` (single source of truth)."""
    if not isinstance(args, Mapping):
        return None
    try:
        validated = EditFileSchema.model_validate(dict(args))
    except ValidationError:
        return None
    return EditOp(
        old_string=validated.old_string,
        new_string=validated.new_string,
        replace_all=bool(validated.replace_all),
    )


def normalize_edit_path(path: object) -> str | None:
    """Normalize a virtual file path using upstream's canonical `validate_path` contract."""
    if not isinstance(path, str) or not path:
        return None
    try:
        return validate_path(path)
    except ValueError:
        return None


def group_same_file_edit_calls(
    calls: Sequence[Mapping[str, Any]],
) -> tuple[dict[str, list[Mapping[str, Any]]], set[str]]:
    """Classify file-mutation calls by normalized virtual path.

    Returns ``(edits_by_path, conflicting_paths)`` where ``conflicting_paths``
    contains any path touched by a non-``edit`` mutation (``write`` / ``delete``)
    in the same batch. Single source of truth shared by execution batch merging
    and approval UI grouping.
    """
    edits_by_path: dict[str, list[Mapping[str, Any]]] = {}
    conflicting_paths: set[str] = set()
    for call in calls:
        name = str(call.get("name") or "")
        if name not in FILE_MUTATION_TOOLS:
            continue
        args = call.get("args")
        if not isinstance(args, Mapping):
            continue
        norm = normalize_edit_path(args.get("file_path"))
        if norm is None:
            continue
        if name == "edit":
            edits_by_path.setdefault(norm, []).append(call)
        else:
            conflicting_paths.add(norm)
    return edits_by_path, conflicting_paths


def match_start_lines(content: str, old_string: str) -> list[int]:
    """Start line of every non-overlapping match, in `str.replace` order."""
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


def apply_edit_batch(
    content: str,
    ops: Sequence[EditOp],
) -> tuple[str, tuple[EditOpOutcome, ...]] | tuple[int, str]:
    """Apply ``ops`` sequentially in memory; return ``(new_content, outcomes)`` or ``(failed_index, error)``.

    Pure and all-or-nothing: callers write the file once only if every operation succeeds.
    """
    current = content
    outcomes: list[EditOpOutcome] = []
    for index, op in enumerate(ops):
        old_s = op.old_string.replace("\r\n", "\n").replace("\r", "\n")
        new_s = op.new_string.replace("\r\n", "\n").replace("\r", "\n")
        replaced = perform_string_replacement(current, old_s, new_s, op.replace_all)
        if isinstance(replaced, str):
            return index, replaced
        next_content, occurrences = replaced
        start_lines = tuple(match_start_lines(current, old_s))
        outcomes.append(EditOpOutcome(start_lines=start_lines, occurrences=int(occurrences)))
        current = next_content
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


@dataclass
class EditPositionCapture:
    """Actual match positions recorded while one edit tool call executes.

    The backend reads the file exactly once; this mutable holder is shared with
    the tool wrapper through a ContextVar so the success ToolMessage can carry
    every match's start line as structured artifact metadata. It is not session
    state.
    """

    start_lines: list[int] = field(default_factory=list)
    occurrences: int | None = None


_EDIT_CAPTURE: ContextVar[EditPositionCapture | None] = ContextVar(
    "deep_agent_edit_position_capture", default=None,
)


def set_edit_capture(capture: EditPositionCapture) -> Token[EditPositionCapture | None]:
    return _EDIT_CAPTURE.set(capture)


def reset_edit_capture(token: Token[EditPositionCapture | None]) -> None:
    _EDIT_CAPTURE.reset(token)


def record_edit_position(*, start_lines: Sequence[int], occurrences: int | None) -> None:
    """Attach every real match start line to the active edit call, if any."""
    capture = _EDIT_CAPTURE.get()
    if capture is None:
        return
    capture.start_lines = list(start_lines)
    capture.occurrences = occurrences
