"""Session metadata and transcript values, independent of SQLite."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from enum import StrEnum
from typing import Any, Callable, Literal, Protocol

from agent.sessions.images import ImageAttachment, ImageAttachmentRef


SessionStatus = Literal[
    "running", "completed", "waiting", "cancelled", "failed",
]


class StopReason(StrEnum):
    PENDING = "pending"
    STOP = "stop"
    ERROR = "error"
    ABORTED = "aborted"
    DEFERRED = "deferred"


@dataclass(frozen=True)
class SessionInfo:
    id: str
    title: str
    created_at: datetime
    updated_at: datetime
    status: SessionStatus
    model_id: str | None = None
    permission_mode: str | None = None
    pending_model_id: str | None = None
    pending_permission_mode: str | None = None
    reasoning_effort: str = "default"
    pending_reasoning_effort: str | None = None
    last_run_status: StopReason = StopReason.PENDING
    summary: str | None = None


@dataclass
class TranscriptBlock:
    kind: str
    content: str = ""
    thinking: str = ""
    tool_call_id: str = ""
    name: str = ""
    arguments: dict[str, Any] | None = None
    is_error: bool = False
    status: str = ""
    attachments: tuple[ImageAttachmentRef, ...] = ()
    exit_code: int | None = None
    # Raw ToolMessage.artifact restored from the checkpoint; UI previews are
    # re-derived from it instead of being persisted.
    artifact: Any = None
    elapsed_seconds: float = 0.0
    finished_at: datetime | None = None
    message_id: str = ""


class SessionLease(Protocol):
    @property
    def thread_id(self) -> str: ...
    def release(self) -> None: ...


class SessionRepository(Protocol):
    def set_summary_if_empty(self, session_id: str, summary: str) -> bool: ...
    def get(self, session_id: str) -> SessionInfo | None: ...
    def resolve_prefix(self, prefix: str) -> SessionInfo | None: ...
    def list_sessions(self, *, limit: int = 50) -> list[SessionInfo]: ...
    def create_session(
        self, *, session_id: str | None = None, title: str = "",
        model_id: str | None = None, permission_mode: str | None = None,
        reasoning_effort: str = "default",
    ) -> SessionInfo: ...
    def try_acquire_session(self, thread_id: str) -> SessionLease | None: ...
    def wait_acquire_session(
        self, thread_id: str, *, cancelled: Callable[[], bool] | None = None,
    ) -> SessionLease | None: ...
    def has_checkpoint(self, thread_id: str) -> bool: ...
    def turn_timings(self, session_id: str) -> dict[str, tuple[float, datetime]]: ...
    def model_metrics_history(self, session_id: str) -> list[dict[str, Any]]: ...


class ImageReader(Protocol):
    def read(self, ref: ImageAttachmentRef) -> ImageAttachment: ...


@dataclass
class RecoveryContext:
    text: str | None
    armed: bool = False

    @classmethod
    def for_stop_reason(cls, reason: StopReason) -> "RecoveryContext | None":
        descriptions = {
            StopReason.PENDING: "The previous run may have ended before completion.",
            StopReason.ABORTED: "The previous run was stopped by the user.",
            StopReason.ERROR: "The previous run ended because of an execution error.",
        }
        description = descriptions.get(reason)
        if description is None:
            return None
        return cls(
            text=(
                "## Recovery\n"
                f"{description}\n"
                "Some operations may already have produced side effects.\n"
                "Inspect the relevant checkpoint and workspace state before continuing.\n"
                "Do not assume that unfinished operations succeeded or failed.\n"
                "Follow the user's current instructions."
            )
        )
