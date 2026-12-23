from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from typing import Any, Callable
from uuid import uuid4

from agent.runtime.contracts import RunEvent, TurnTiming
from agent.runtime.metrics import normalize_usage
from agent.sessions.contracts import TranscriptBlock
from agent.sessions.images import ImageAttachmentRef
from agent.sessions.transcript import (
    _execution_output,
    is_execution_terminal,
    project_execution_update,
    subagent_card_status,
    task_result_text,
)
from agent.subagents.notifications import is_background_launch, is_task_tool


@dataclass
class MessageBlock:
    kind: str
    content: str = ""
    thinking: str = ""
    id: str = field(default_factory=lambda: str(uuid4()))
    is_error: bool = False
    pending: bool = False
    attachments: tuple[ImageAttachmentRef, ...] = ()
    revision: int = 0
    styled_spans: tuple[tuple[int, int, str], ...] = ()
    left_padding: int = 1
    status_marker: str | None = None
    command_title: str | None = None


@dataclass(frozen=True)
class SubtaskView:
    run_id: str
    description: str
    status: str
    elapsed_seconds: float | None = None
    reason: str = ""
    result: str = ""
    children: tuple[SubtaskView, ...] = ()


@dataclass
class SubagentNode:
    run_id: str
    parent_run_id: str
    depth: int
    description: str
    status: str = "running"
    tool_call_id: str = ""
    elapsed_seconds: float | None = None
    reason: str = ""
    result: str = ""


@dataclass
class ToolBlock:
    tool_call_id: str
    name: str
    arguments: dict[str, Any]
    output: str = ""
    artifact: Any = None
    status: str = "running"
    is_error: bool = False
    revision: int = 0
    exit_code: int | None = None
    subtasks: tuple[SubtaskView, ...] = ()


@dataclass(frozen=True)
class TurnSummaryBlock:
    elapsed_seconds: float
    finished_at: datetime


Block = MessageBlock | ToolBlock | TurnSummaryBlock


def touch(block: MessageBlock | ToolBlock) -> MessageBlock | ToolBlock:
    block.revision += 1
    return block


def _is_background_execution(block: ToolBlock) -> bool:
    return (
        block.name == "execute"
        and block.status == "running"
        and isinstance(block.artifact, dict)
        and block.artifact.get("running") is True
        and bool(block.artifact.get("execution_id"))
    )


def _apply_execution_projection(
    tool: ToolBlock, projected: tuple[str, dict[str, Any], str, bool, int | None] | None,
) -> bool:
    if projected is None:
        return False
    tool.output, tool.artifact, tool.status, tool.is_error, tool.exit_code = projected
    return True


@dataclass
class CliState:
    blocks: list[Block] = field(default_factory=list)
    running: bool = False
    compacting: bool = False
    status: str = "Ready"
    thinking_collapsed: bool = True
    tools_expanded: bool = False
    tasks_expanded: bool = False
    diffs_expanded: bool = False
    messages_expanded: bool = False
    collapsed_cards: set[str] = field(default_factory=set)
    view_revision: int = 0
    active_block: MessageBlock | None = None
    pending_user_ids: dict[str, str] = field(default_factory=dict)
    attachments: list[ImageAttachmentRef] = field(default_factory=list)
    usage: dict[str, int] = field(default_factory=dict)
    model_metrics_history: list[dict[str, Any]] = field(default_factory=list)
    context_pristine: bool = True
    subagent_nodes: dict[str, SubagentNode] = field(default_factory=dict)
    session_id: str = ""
    _tool_index: dict[str, ToolBlock] = field(default_factory=dict, repr=False, compare=False)
    _exec_index: dict[str, ToolBlock] = field(default_factory=dict, repr=False, compare=False)
    _index_sig: tuple[int, int, int] = field(default=(0, 0, 0), repr=False, compare=False)

    def _sync_tool_index(self) -> None:
        sig = (id(self.blocks), len(self.blocks), id(self.blocks[-1]) if self.blocks else 0)
        if self._index_sig == sig:
            return
        self._tool_index.clear()
        self._exec_index.clear()
        for block in self.blocks:
            if isinstance(block, ToolBlock):
                self._register_tool(block)
        self._index_sig = sig

    def _register_tool(self, block: ToolBlock) -> None:
        if block.tool_call_id:
            self._tool_index[block.tool_call_id] = block
        if block.name == "execute" and isinstance(block.artifact, dict):
            if eid := str(block.artifact.get("execution_id") or ""):
                self._exec_index[eid] = block

    def _index_tool(self, block: ToolBlock) -> None:
        self._register_tool(block)
        self._index_sig = (id(self.blocks), len(self.blocks), id(self.blocks[-1]) if self.blocks else 0)

    @property
    def subagent_count(self) -> int:
        cards = sum(
            1 for b in self.blocks if isinstance(b, ToolBlock) and b.status == "running" and is_task_tool(b.name)
        )
        return cards + sum(n.depth >= 2 and n.status == "running" for n in self.subagent_nodes.values())

    def add_user(
        self, text: str, *, pending: bool = False, message_id: str = "",
        attachments: tuple[ImageAttachmentRef, ...] = (),
    ) -> None:
        block = MessageBlock(kind="user", content=text, pending=pending, id=message_id or str(uuid4()), attachments=attachments)
        self.blocks.append(block)
        self.active_block = None
        if pending and message_id:
            self.pending_user_ids[message_id] = block.id

    def add_system(
        self, text: str, *, error: bool = False, styled_spans: tuple[tuple[int, int, str], ...] = (),
        left_padding: int = 1, status_marker: str | None = None,
    ) -> None:
        self.blocks.append(MessageBlock(
            kind="error" if error else "system", content=text, is_error=error,
            styled_spans=styled_spans, left_padding=left_padding, status_marker=status_marker,
        ))

    def add_command_panel(
        self, title: str, body: str, *, styled_spans: tuple[tuple[int, int, str], ...] = (),
    ) -> None:
        self.blocks.append(MessageBlock(kind="system", content=body, styled_spans=styled_spans, command_title=title))

    def clear(self, *, preserve_model_metrics: bool = False) -> None:
        self.blocks.clear()
        self._tool_index.clear()
        self._exec_index.clear()
        self._index_sig = (id(self.blocks), 0, 0)
        self.active_block = None
        self.pending_user_ids.clear()
        self.usage.clear()
        self.subagent_nodes.clear()
        self.collapsed_cards.clear()
        self.view_revision += 1
        if not preserve_model_metrics:
            self.model_metrics_history.clear()

    def toggle_card(self, card_id: str) -> bool:
        if not card_id:
            return False
        self.collapsed_cards.symmetric_difference_update((card_id,))
        self.view_revision += 1
        return True

    def load_model_metrics(self, history: list[dict[str, Any]]) -> None:
        self.model_metrics_history = [dict(m) for m in history]

    def load_transcript(self, blocks: list[TranscriptBlock]) -> None:
        self.clear()
        self.context_pristine = not bool(blocks)
        for item in blocks:
            if item.kind == "turn_summary" and item.finished_at is not None:
                self.blocks.append(TurnSummaryBlock(item.elapsed_seconds, item.finished_at))
            elif item.kind == "user":
                self.blocks.append(MessageBlock(kind="user", content=item.content, attachments=item.attachments))
            elif item.kind == "assistant":
                self.blocks.append(MessageBlock(kind="assistant", content=item.content, thinking=item.thinking))
            elif item.kind == "tool":
                tool = ToolBlock(
                    tool_call_id=item.tool_call_id, name=item.name or "tool", arguments=item.arguments or {},
                    output=(task_result_text(artifact=item.artifact, content=item.content, status=item.status or "") if item.name == "start_task" else item.content),
                    artifact=item.artifact, status=item.status or ("error" if item.is_error else "completed"),
                    is_error=item.is_error, exit_code=item.exit_code,
                )
                self.blocks.append(tool)
                self._index_tool(tool)

    def _active_foreground_tools(self, statuses: set[str], *, keep_bg_task: bool = True) -> list[ToolBlock]:
        return [
            b for b in self.blocks
            if isinstance(b, ToolBlock) and b.status in statuses
            and not _is_background_execution(b)
            and not (keep_bg_task and is_background_launch(b.name, b.arguments))
        ]

    def apply(self, event: RunEvent) -> None:
        etype = event.type
        if etype == "subagents_changed":
            return
        if etype == "subagent_update" and isinstance(event.result, dict):
            if (node := self._upsert_task_node(event.result)) is not None:
                self._refresh_owner(node)
            return
        if etype in {"run_started", "run_completed", "run_failed", "run_cancelled", "interaction_requested"}:
            self.compacting = False
        if etype == "run_started":
            self.context_pristine = False
            self.running, self.status, self.active_block = True, "Working…  Esc to cancel", None
        elif etype == "compaction_started":
            self.compacting = True
        elif etype == "compaction_finished":
            self.compacting = False
        elif etype in {"assistant_started", "assistant_completed"}:
            self.active_block = None
        elif etype == "model_metrics" and isinstance(event.result, dict):
            self.model_metrics_history.append(dict(event.result))
        elif etype == "usage" and isinstance(event.result, dict):
            if "input_tokens" in (usage := normalize_usage(event.result)):
                self.usage = usage
        elif etype in {"thinking_delta", "assistant_delta"}:
            block = touch(self._assistant_block())
            if etype == "thinking_delta":
                block.thinking = event.content
            else:
                block.content = event.content
        elif etype == "tool_started":
            self._apply_tool_started(event)
        elif etype == "tool_output_delta":
            self._apply_tool_output_delta(event)
        elif etype == "tool_completed":
            self._apply_tool_completed(event)
        elif etype == "subagent_finished" and isinstance(event.result, dict):
            tool = self._tool_by_id(str(event.result.get("tool_call_id") or ""))
            if tool is not None and is_background_launch(tool.name, tool.arguments):
                touch(tool)
                recorded = event.result.get("status")
                rec_str = recorded if isinstance(recorded, str) else ""
                tool.output = task_result_text(content=event.content, status=rec_str)
                tool.status = subagent_card_status(status=rec_str or None)
                tool.is_error = tool.status in {"error", "cancelled"}
                self._paint_task_card(tool)
        elif etype == "steering_applied":
            msg_id = str(event.result.get("id") or "") if isinstance(event.result, dict) else ""
            if block_id := self.pending_user_ids.pop(msg_id, None):
                for b in self.blocks:
                    if isinstance(b, MessageBlock) and b.id == block_id:
                        touch(b).pending = False
                        break
            elif event.content:
                self.add_user(event.content, message_id=msg_id)
        elif etype == "run_cancelling":
            self.status = "Cancelling…"
        elif etype == "interaction_requested":
            self.running, self.status, self.active_block = False, "Waiting for input", None
            settle = _interaction_settlement(event.result)
            for b in self._active_foreground_tools({"running"}):
                touch(b).status = settle(b)
        elif etype == "run_completed":
            self.running, self.status = False, "Ready"
            for b in self._active_foreground_tools({"running", "waiting"}):
                touch(b).status = "interrupted"
                if is_task_tool(b.name):
                    self._paint_task_card(b)
            if event.content and not self._has_assistant_text(event.content):
                self.blocks.append(MessageBlock(kind="assistant", content=event.content))
            self.active_block = None
        elif etype == "turn_completed" and isinstance(event.result, TurnTiming):
            if event.content and not self._has_assistant_text(event.content):
                self.blocks.append(MessageBlock(kind="assistant", content=event.content))
            self.blocks.append(TurnSummaryBlock(event.result.elapsed_seconds, event.result.finished_at))
            self.active_block = None
        elif etype == "run_cancelled":
            self.running, self.status = False, "Cancelled"
            for b in self._active_foreground_tools({"running"}, keep_bg_task=False):
                touch(b)
                b.is_error = True
                if is_task_tool(b.name):
                    b.status = "cancelled"
                    self._paint_task_card(b)
                else:
                    b.status = "error"
                    if b.name == "execute":
                        b.artifact = {**(b.artifact if isinstance(b.artifact, dict) else {}), "termination_reason": "cancelled"}
        elif etype == "run_failed":
            self.running, self.status = False, "Failed"
            for b in self._active_foreground_tools({"running", "waiting"}):
                touch(b).status = "error"
                b.is_error = True
                if b.name == "start_task":
                    self._paint_task_card(b)
            self.add_system(event.content or "Unknown error", error=True)

    def _apply_tool_started(self, event: RunEvent) -> None:
        if event.name == "write_stdin":
            self.active_block = None
            return
        tool = self._tool_by_id(event.tool_call_id)
        if tool is None:
            tool = ToolBlock(tool_call_id=event.tool_call_id, name=event.name, arguments=event.arguments)
            self.blocks.append(tool)
            self._index_tool(tool)
        elif tool.status not in {"completed", "error"}:
            touch(tool)
            tool.name = event.name or tool.name
            tool.arguments = event.arguments or tool.arguments
            tool.status = "running"
        if is_task_tool(tool.name):
            self._paint_task_card(tool)
        self.active_block = None

    def _apply_tool_output_delta(self, event: RunEvent) -> None:
        if event.name == "write_stdin":
            return
        payload = event.result if isinstance(event.result, dict) else {}
        event_thread = str(payload.get("thread_id") or "")
        if self.session_id and event_thread and event_thread != self.session_id:
            return
        tool = self._find_execution_tool(event.tool_call_id, str(payload.get("execution_id") or ""))
        if tool is None:
            return
        touch(tool)
        if event.stream == "execution_finished" and tool.name == "execute":
            _apply_execution_projection(tool, project_execution_update(
                current_output=tool.output, current_artifact=tool.artifact, current_status=tool.status,
                update_artifact={**payload, "running": False}, output_delta=event.content, output_mode="append",
            ))
        elif event.stream == "tail_snapshot" and tool.name == "execute":
            tool.output = event.content
            tool.artifact = {**(tool.artifact if isinstance(tool.artifact, dict) else {}), "truncated": True}
        else:
            tool.output += event.content

    def _apply_tool_completed(self, event: RunEvent) -> None:
        if event.name == "write_stdin":
            return
        tool = self._tool(event.tool_call_id)
        if tool is None:
            tool = ToolBlock(event.tool_call_id, event.name, {})
            self.blocks.append(tool)
            self._index_tool(tool)
        touch(tool)
        if is_background_launch(tool.name, tool.arguments):
            if tool.status not in {"running", "waiting"}:
                return
            card = subagent_card_status(is_error=event.is_error, artifact=event.artifact)
            if event.artifact is not None:
                tool.artifact = event.artifact
            if card == "running" and not event.is_error:
                tool.status, tool.is_error = "running", False
                return
            tool.output = task_result_text(artifact=event.artifact, content=event.content)
            tool.status, tool.is_error = card, card in {"error", "cancelled"}
            self._paint_task_card(tool)
            return
        completed_artifact = event.artifact if isinstance(event.artifact, dict) else None
        if event.name == "execute" and completed_artifact is not None:
            had_tail = isinstance(tool.artifact, dict) and tool.artifact.get("truncated") is True
            mode = "replace" if (completed_artifact.get("running") is not True and completed_artifact.get("truncated") and not had_tail) else "replace_if_empty"
            _apply_execution_projection(tool, project_execution_update(
                current_output=tool.output, current_artifact=tool.artifact, current_status=tool.status,
                update_artifact=completed_artifact, output_delta=_execution_output(completed_artifact),
                fallback_output=event.content, output_mode=mode, event_is_error=event.is_error,
            ))
            self._index_tool(tool)
            return
        if completed_artifact is not None:
            tool.artifact = completed_artifact
        if event.content and (not tool.output or event.content.startswith(tool.output)):
            tool.output = event.content
        tool.is_error = event.is_error
        tool.status = "error" if event.is_error else "completed"
        if is_task_tool(tool.name):
            tool.output = task_result_text(artifact=event.artifact, content=event.content, status="")
            tool.status = subagent_card_status(is_error=event.is_error, artifact=event.artifact)
            tool.is_error = tool.status in {"error", "cancelled"}
            self._paint_task_card(tool)

    def _upsert_task_node(self, fields: dict[str, Any]) -> SubagentNode | None:
        run_id = str(fields.get("run_id") or "")
        status = str(fields.get("status") or "")
        if not run_id or status not in {"running", "completed", "failed", "cancelled", "unconfirmed"}:
            return None
        node = self.subagent_nodes.get(run_id)
        if node is not None and node.status in {"completed", "failed", "cancelled"} and status in {"running", "unconfirmed"}:
            return None
        raw_depth, raw_elapsed = fields.get("depth"), fields.get("elapsed_seconds")
        depth = raw_depth if type(raw_depth) is int and not isinstance(raw_depth, bool) and raw_depth > 0 else 1
        elapsed = float(raw_elapsed) if type(raw_elapsed) in {int, float} and not isinstance(raw_elapsed, bool) and raw_elapsed >= 0 else None
        desc = str(fields.get("description") or "")
        if node is None:
            node = SubagentNode(run_id=run_id, parent_run_id=str(fields.get("parent_run_id") or ""), depth=depth, description=desc)
            self.subagent_nodes[run_id] = node
        node.parent_run_id = str(fields.get("parent_run_id") or node.parent_run_id)
        node.depth = depth
        if desc:
            node.description = desc
        node.status = status
        if tid := str(fields.get("tool_call_id") or ""):
            node.tool_call_id = tid
        node.elapsed_seconds = elapsed
        node.reason = str(fields.get("reason") or "") if status in {"failed", "cancelled"} else ""
        if fields.get("summary_truncated") and isinstance(fields.get("result_summary"), str):
            if not node.result:
                node.result = fields["result_summary"]
        elif isinstance(result_text := fields.get("result"), str) and status in {"completed", "failed", "cancelled", "unconfirmed"}:
            node.result = result_text
        return node

    def restore_task_tree(self, store: Any, root_id: str) -> None:
        self.subagent_nodes.clear()
        summaries: set[str] = set()

        def _absorb(parent_id: str) -> None:
            records = [
                meta for rid in store.list_runs(parent_id)
                if rid not in self.subagent_nodes and (meta := store.task_metadata(parent_id, rid)) is not None
            ]
            records.sort(key=lambda item: (str(item.get("started_at") or ""), str(item.get("run_id") or "")))
            for meta in records:
                status = str(meta.get("status") or "unconfirmed")
                if status not in {"completed", "failed", "cancelled", "unconfirmed"}:
                    status = "unconfirmed"
                rid = str(meta.get("run_id") or "")
                if meta.get("summary_truncated"):
                    summaries.add(rid)
                self._upsert_task_node({**meta, "status": status})
                _absorb(rid)

        _absorb(root_id)
        confirmed = {"completed": "completed", "error": "failed", "cancelled": "cancelled"}
        for b in self.blocks:
            if not isinstance(b, ToolBlock) or not is_task_tool(b.name):
                continue
            if (node := self._node_for_tool(b.tool_call_id)) is not None:
                if node.status == "unconfirmed" and b.status in confirmed:
                    node.status = confirmed[b.status]
                else:
                    b.status = subagent_card_status(status=node.status)
                    b.is_error = b.status in {"error", "cancelled"}
                if node.run_id in summaries and b.output:
                    node.result = b.output
                elif node.result:
                    b.output = node.result
            self._paint_task_card(b)

    def _refresh_owner(self, node: SubagentNode) -> None:
        seen, cur = {node.run_id}, node
        while cur.parent_run_id and cur.parent_run_id not in seen:
            if (parent := self.subagent_nodes.get(cur.parent_run_id)) is None:
                break
            seen.add(parent.run_id)
            cur = parent
        if (tool := self._tool_by_id(cur.tool_call_id)) is not None and is_task_tool(tool.name):
            self._paint_task_card(tool)

    def _node_for_tool(self, tool_call_id: str) -> SubagentNode | None:
        if not tool_call_id:
            return None
        return next((n for n in self.subagent_nodes.values() if n.depth <= 1 and n.tool_call_id == tool_call_id), None)

    def _views_under(self, parent_run_id: str, _seen: frozenset[str] = frozenset()) -> tuple[SubtaskView, ...]:
        if parent_run_id in _seen:
            return ()
        visited = _seen | {parent_run_id}
        return tuple(
            SubtaskView(
                run_id=n.run_id, description=n.description or "Delegated task", status=n.status,
                elapsed_seconds=n.elapsed_seconds, reason=n.reason, result=n.result,
                children=self._views_under(n.run_id, visited),
            )
            for n in self.subagent_nodes.values() if n.parent_run_id == parent_run_id and n.run_id not in visited
        )

    def _paint_task_card(self, tool: ToolBlock) -> None:
        node = self._node_for_tool(tool.tool_call_id)
        if node is None:
            if tool.subtasks:
                tool.subtasks = ()
                touch(tool)
            return
        tool.subtasks = self._views_under(node.run_id)
        if node.result and node.status in {"completed", "failed", "cancelled", "unconfirmed"}:
            tool.output = node.result
        touch(tool)

    def _assistant_block(self) -> MessageBlock:
        if self.active_block is not None and any(b is self.active_block for b in self.blocks):
            return self.active_block
        block = MessageBlock(kind="assistant")
        self.blocks.append(block)
        self.active_block = block
        return block

    def restore_executions(self, snapshots: dict[str, dict[str, Any]] | None, thread_id: str) -> None:
        self.session_id = thread_id
        for b in self.blocks:
            if not isinstance(b, ToolBlock) or b.name != "execute" or not isinstance(b.artifact, dict):
                continue
            if not (eid := str(b.artifact.get("execution_id") or "")):
                continue
            snap = snapshots.get(eid) if isinstance(snapshots, dict) else None
            if snap is not None:
                _apply_execution_projection(b, project_execution_update(
                    current_output=b.output, current_artifact=b.artifact, current_status=b.status,
                    update_artifact={**snap["artifact"], "running": bool(snap["running"])},
                    output_delta=snap["output"], output_mode="replace",
                ))
                touch(b)
            elif not is_execution_terminal(b.artifact, b.status) and (b.status == "running" or b.artifact.get("running") is True):
                b.artifact = {**b.artifact, "running": False}
                b.status, b.is_error = "interrupted", False
                touch(b)

    def _find_execution_tool(self, tool_call_id: str, execution_id: str = "") -> ToolBlock | None:
        if tool_call_id and (found := self._tool_by_id(tool_call_id)) is not None:
            existing_id = str(found.artifact.get("execution_id") or "") if isinstance(found.artifact, dict) else ""
            if not execution_id or not existing_id or existing_id == execution_id:
                return found
        if execution_id:
            self._sync_tool_index()
            idx_hit = self._exec_index.get(execution_id)
            if idx_hit is not None and isinstance(idx_hit.artifact, dict) and str(idx_hit.artifact.get("execution_id") or "") == execution_id:
                return idx_hit
            for b in reversed(self.blocks):
                if isinstance(b, ToolBlock) and b.name == "execute" and isinstance(b.artifact, dict) and str(b.artifact.get("execution_id") or "") == execution_id:
                    self._exec_index[execution_id] = b
                    return b
        return self._running_tool() if not tool_call_id and not execution_id else None

    def _tool(self, tool_call_id: str) -> ToolBlock | None:
        return self._tool_by_id(tool_call_id) if tool_call_id else self._running_tool()

    def _tool_by_id(self, tool_call_id: str) -> ToolBlock | None:
        if not tool_call_id:
            return None
        self._sync_tool_index()
        if (hit := self._tool_index.get(tool_call_id)) is not None and hit.tool_call_id == tool_call_id:
            return hit
        for b in reversed(self.blocks):
            if isinstance(b, ToolBlock) and b.tool_call_id == tool_call_id:
                self._tool_index[tool_call_id] = b
                return b
        return None

    def _running_tool(self) -> ToolBlock | None:
        return next((b for b in reversed(self.blocks) if isinstance(b, ToolBlock) and b.status == "running"), None)

    def _has_assistant_text(self, text: str) -> bool:
        for b in reversed(self.blocks):
            if isinstance(b, TurnSummaryBlock) or (isinstance(b, MessageBlock) and b.kind == "user"):
                break
            if isinstance(b, MessageBlock) and b.kind == "assistant" and b.content == text:
                return True
        return False


def _interaction_settlement(result: Any) -> Callable[[ToolBlock], str]:
    status = str(getattr(result, "status", "") or "")
    if status == "waiting_confirmation":
        pending = {
            str(c.get("toolCallId") or "")
            for c in getattr(result, "pending_tool_calls", None) or [] if isinstance(c, dict)
        }
        return lambda b: "waiting" if b.tool_call_id in pending else "interrupted"
    if status == "waiting_human":
        return lambda b: "waiting" if b.name == "request_human_input" else "interrupted"
    return lambda _b: "interrupted"
