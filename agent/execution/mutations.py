"""Shared file mutation vocabulary, LangChain schema validation, and edit position capture."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from contextvars import ContextVar, Token
from dataclasses import dataclass, field
from typing import Any, Literal

from agent.core.edit_ops import (
    BatchEditResult,
    EditOp,
    EditOpOutcome,
    apply_edit_batch,
    match_start_lines,
    path_mutation_lock,
)
from agent.tools.catalog import FILE_MUTATION_TOOLS


FileMutationOperation = Literal["create", "modify", "overwrite", "delete"]
WriteOperation = Literal["create", "overwrite"]

_EDIT_SCHEMA_DEPS: tuple[Any, Any] | None = None
_VALIDATE_PATH: Callable[[str], str] | None = None


def _edit_schema_deps() -> tuple[Any, Any]:
    global _EDIT_SCHEMA_DEPS
    if _EDIT_SCHEMA_DEPS is None:
        from deepagents.middleware.filesystem import EditFileSchema
        from pydantic import ValidationError

        _EDIT_SCHEMA_DEPS = (EditFileSchema, ValidationError)
    return _EDIT_SCHEMA_DEPS


def _validate_virtual_path(path: str) -> str:
    global _VALIDATE_PATH
    if _VALIDATE_PATH is None:
        from deepagents.backends.utils import validate_path

        _VALIDATE_PATH = validate_path
    return _VALIDATE_PATH(path)


def parse_edit_op(args: Any) -> EditOp | None:
    """Validate `edit` tool arguments against upstream `EditFileSchema` (single source of truth)."""
    if not isinstance(args, Mapping):
        return None
    schema_cls, validation_error = _edit_schema_deps()
    try:
        validated = schema_cls.model_validate(dict(args))
    except validation_error:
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
        return _validate_virtual_path(path)
    except ValueError:
        return None


def group_same_file_edit_calls(
    calls: Sequence[Mapping[str, Any]],
) -> tuple[dict[str, list[Mapping[str, Any]]], set[str]]:
    """Classify file-mutation calls by normalized virtual path."""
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


@dataclass
class EditPositionCapture:
    """Actual match positions recorded while one edit tool call executes."""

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


__all__ = [
    "BatchEditResult",
    "EditOp",
    "EditOpOutcome",
    "EditPositionCapture",
    "FileMutationOperation",
    "WriteOperation",
    "apply_edit_batch",
    "group_same_file_edit_calls",
    "match_start_lines",
    "normalize_edit_path",
    "parse_edit_op",
    "path_mutation_lock",
    "record_edit_position",
    "reset_edit_capture",
    "set_edit_capture",
]
