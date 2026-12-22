"""Read a session snapshot without acquiring or changing its live lease."""

from __future__ import annotations

from typing import Any

from agent.sessions.contracts import SessionInfo, SessionRepository
from agent.sessions.snapshots import SessionSnapshot
from agent.sessions.transcript import messages_to_transcript, settle_restored_tools
from agent.runtime.contracts import InterruptKind
from agent.runtime.events import classify_interrupt


def read_snapshot(
    graph: Any, info: SessionInfo, repository: SessionRepository | None,
) -> SessionSnapshot:
    transcript, interrupt, _ = read_transcript(graph, info.id, repository=repository)
    return SessionSnapshot(
        info=info,
        transcript=transcript,
        model_metrics_history=repository.model_metrics_history(info.id) if repository is not None else [],
        interrupt_kind=interrupt.kind if interrupt is not None else None,
        human_input=interrupt.payload if interrupt is not None and interrupt.kind is InterruptKind.WAITING_HUMAN else {},
        pending_tool_calls=list(interrupt.pending_tools) if interrupt is not None else [],
    )


def _slice_tail_preserving_turns(messages: list[Any], max_messages: int) -> list[Any]:
    """Slice at most the trailing window while keeping complete Turn / ToolCall pairs."""
    if max_messages <= 0 or len(messages) <= max_messages:
        return messages
    start = len(messages) - max_messages
    # Prefer advancing to a HumanMessage boundary inside the window so we never
    # sever an AIMessage/ToolMessage or execute/write_stdin pair.
    for idx in range(start, len(messages)):
        if getattr(messages[idx], "type", None) == "human":
            return messages[idx:]
    # Single huge turn longer than max_messages: walk back past orphaned ToolMessages
    # to include the invoking AIMessage so tool cards remain matched.
    while start > 0 and getattr(messages[start], "type", None) == "tool":
        start -= 1
    return messages[start:]


def read_transcript(
    graph, thread_id, *, repository=None, max_messages=None, include_thinking=True,
):
    config = {"configurable": {"thread_id": thread_id}}
    try:
        state = graph.get_state(config)
    except Exception as exc:  # noqa: BLE001
        raise RuntimeError(f"Failed to load session {thread_id}: {exc}") from exc
    messages = list((state.values or {}).get("messages", []) or [])
    interrupts = getattr(state, "interrupts", ()) or ()
    interrupt = classify_interrupt(interrupts, graph, config, state=state) if interrupts else None
    truncated = max_messages is not None and len(messages) > max_messages
    if truncated:
        messages = _slice_tail_preserving_turns(messages, max_messages)
    transcript = messages_to_transcript(
        messages, include_thinking=include_thinking,
        turn_timings=repository.turn_timings(thread_id) if repository is not None else None,
    )
    settle_restored_tools(
        transcript,
        waiting_ids={
            str(call.get("toolCallId") or "")
            for call in interrupt.pending_tools
        } if interrupt is not None else set(),
        waiting_human=interrupt is not None and interrupt.kind is InterruptKind.WAITING_HUMAN,
    )
    return transcript, interrupt, truncated


def read_readonly_transcript(
    db_path: Any,
    serde: Any,
    graph: Any,
    thread_id: str,
    *,
    budget: Any = None,
    max_messages: int = 400,
    include_thinking: bool = False,
) -> tuple[list[Any], bool]:
    """Read a session transcript via a private read-only SQLite connection without locking the live saver."""
    import sqlite3
    from pathlib import Path
    from langgraph.checkpoint.sqlite import SqliteSaver

    if budget is not None:
        budget.check()
    path = Path(db_path)
    if not path.is_file():
        return [], False
    uri = path.absolute().as_uri() + "?mode=ro"
    wal_path = Path(f"{path}-wal")
    def _open(target_uri: str) -> sqlite3.Connection:
        c = sqlite3.connect(target_uri, uri=True, timeout=0.25)
        if budget is not None:
            c.set_progress_handler(budget.expired, 1000)
        return c

    conn = _open(uri)
    try:
        try:
            columns = {row[1] for row in conn.execute("PRAGMA table_info(writes)")}
        except sqlite3.OperationalError as exc:
            if "readonly" not in str(exc).lower() and "unable to open" not in str(exc).lower():
                raise
            has_live_wal = False
            try:
                has_live_wal = wal_path.exists() and wal_path.stat().st_size > 0
            except OSError:
                has_live_wal = True
            if has_live_wal:
                raise
            conn.close()
            conn = _open(uri + "&immutable=1")
            columns = {row[1] for row in conn.execute("PRAGMA table_info(writes)")}
        if not columns:
            return [], False
        saver = SqliteSaver(conn, serde=serde)
        saver.is_setup = True
        saver._has_task_path = "task_path" in columns
        blocks, _, truncated = read_transcript(
            graph.copy({"checkpointer": saver}),
            thread_id,
            max_messages=max_messages,
            include_thinking=include_thinking,
        )
        return blocks, truncated
    except sqlite3.Error:
        if budget is not None:
            budget.check()
        raise
    finally:
        conn.close()
