"""Filesystem middleware capability check and atomic same-file edit-batch execution."""

from __future__ import annotations

import asyncio
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
import threading
from typing import Any

from deepagents.backends import CompositeBackend, FilesystemBackend, StateBackend
from deepagents.backends.protocol import BackendProtocol
from deepagents.backends.utils import file_data_to_string, update_file_data, validate_path
from deepagents.middleware.filesystem import FilesystemMiddleware, _permission_error
from langchain.agents.middleware import AgentMiddleware
from langchain_core.messages import AIMessage, BaseMessage, ToolMessage
from langchain_core.tools import BaseTool

from agent.execution.filesystem import WorkspaceCompositeBackend, filesystem_edit_batch
from agent.execution.mutations import (
    BatchEditResult,
    EditOp,
    EditPositionCapture,
    apply_edit_batch,
    group_same_file_edit_calls,
    normalize_edit_path,
    parse_edit_op,
    reset_edit_capture,
    set_edit_capture,
)
from agent.tools.catalog import FILE_MUTATION_TOOLS

EligibilityCheck = Callable[[AIMessage, Mapping[str, Any]], bool]


@dataclass
class MergedEditPlan:
    """One atomic same-file edit transaction shared across >=2 calls in one AI turn."""

    file_path: str
    call_ids: tuple[str, ...]
    ops: tuple[EditOp, ...]
    lock: threading.Lock = field(default_factory=threading.Lock, repr=False)
    outcome: dict[str, ToolMessage] | None = None
    committed: bool = False
    delivered_ids: set[str] = field(default_factory=set)


class EditBatchCoordinator:
    """Register and serve atomic same-file edit plans across middleware hooks."""

    def __init__(self, *, is_eligible: EligibilityCheck | None = None, is_cancelled: Callable[[], bool] | None = None) -> None:
        self._is_eligible, self._is_cancelled = is_eligible, is_cancelled
        self._lock = threading.Lock()
        self._plans_by_call_id: dict[str, MergedEditPlan] = {}

    def is_cancelled(self) -> bool:
        return bool(self._is_cancelled and self._is_cancelled())

    def is_call_eligible(self, message: AIMessage, call: Mapping[str, Any]) -> bool:
        return True if self._is_eligible is None else bool(self._is_eligible(message, call))

    def _drop_plan_locked(self, plan: MergedEditPlan) -> None:
        for cid in plan.call_ids:
            if self._plans_by_call_id.get(cid) is plan:
                self._plans_by_call_id.pop(cid, None)

    def invalidate_plan(self, plan: MergedEditPlan) -> None:
        with plan.lock:
            if not plan.committed:
                with self._lock:
                    self._drop_plan_locked(plan)

    def register_from_messages(self, messages: Sequence[BaseMessage]) -> None:
        ai_message, answered_ids = None, set()
        for message in reversed(messages):
            if isinstance(message, ToolMessage):
                if message.tool_call_id:
                    answered_ids.add(str(message.tool_call_id))
            elif isinstance(message, AIMessage):
                ai_message = message
                break
        if ai_message is None or not ai_message.tool_calls:
            return
        pending = [c for c in ai_message.tool_calls if isinstance(c, Mapping) and str(c.get("id") or "") not in answered_ids]
        pending_ids = {str(c.get("id") or "") for c in pending if c.get("id")}
        with self._lock:
            for stale in [cid for cid in self._plans_by_call_id if cid not in pending_ids]:
                self._plans_by_call_id.pop(stale, None)
        if len(pending) < 2:
            return
        edits_by_path, conflicting = group_same_file_edit_calls(pending)
        new_plans: list[MergedEditPlan] = []
        for norm_path, path_calls in edits_by_path.items():
            if norm_path in conflicting or len(path_calls) < 2:
                continue
            call_ids, ops, invalid = [], [], False
            for call in path_calls:
                if not (cid := str(call.get("id") or "")):
                    invalid = True
                    break
                if self._is_eligible is not None and not self._is_eligible(ai_message, call):
                    invalid = True
                    break
                if (op := parse_edit_op(call.get("args"))) is None:
                    invalid = True
                    break
                call_ids.append(cid)
                ops.append(op)
            if not invalid and len(call_ids) >= 2:
                new_plans.append(MergedEditPlan(norm_path, tuple(call_ids), tuple(ops)))
        if new_plans:
            with self._lock:
                for plan in new_plans:
                    for cid in plan.call_ids:
                        self._plans_by_call_id[cid] = plan

    def plan_for(self, call_id: str) -> MergedEditPlan | None:
        if not call_id:
            return None
        with self._lock:
            return self._plans_by_call_id.get(call_id)

    def has_committed(self, call_id: str) -> bool:
        return bool((plan := self.plan_for(call_id)) is not None and plan.committed)

    def mark_delivered(self, plan: MergedEditPlan, call_id: str) -> None:
        with self._lock:
            plan.delivered_ids.add(call_id)
            if len(plan.delivered_ids) >= len(plan.call_ids):
                self._drop_plan_locked(plan)


class EditBatchPlanMiddleware(AgentMiddleware):
    """Outermost middleware: registers post-HITL / post-AutoApproval merged edit plans."""

    def __init__(self, coordinator: EditBatchCoordinator) -> None:
        super().__init__()
        self._coordinator = coordinator

    def after_model(self, state: Any, runtime: Any) -> None:
        del runtime
        if isinstance(state, Mapping):
            self._coordinator.register_from_messages(state.get("messages") or ())

    async def aafter_model(self, state: Any, runtime: Any) -> None:
        self.after_model(state, runtime)


LS_DESCRIPTION = (
    "List files and directories at the specified absolute path.\n"
    "If the file path is already known, use read directly.\n"
    "Use rg --files to locate files by name when available."
)
READ_FILE_DESCRIPTION = (
    "Read the file at the specified absolute path.\n"
    "By default, read the first 100 lines.\n"
    "Use an appropriately larger limit when more context is needed.\n"
    "Read independent files concurrently when practical.\n"
    "Read an existing file before editing it.\n"
    "Do not include the read-result status header in edit arguments.\n"
    "Large tool results saved to a file are read from the path given in the message.\n"
    "Images, PDFs, and audio or video return multimodal content; pass only file_path. "
    "For video, offset and limit are in seconds."
)
WRITE_FILE_DESCRIPTION = (
    "Create a new file or replace the entire contents of an existing file.\n"
    "Confirm that existing content can be replaced before overwriting a file.\n"
    "Prefer edit for targeted modifications.\n"
    "Do not issue concurrent write, edit, or delete calls for the same file_path. "
    "Independent files may be modified concurrently."
)
EDIT_FILE_DESCRIPTION = (
    "Modify a file through exact string replacement.\n"
    "Read the file before editing it.\n"
    "Preserve the original indentation and whitespace.\n"
    "Apply related changes together when appropriate.\n"
    "Multiple edit calls to the same file_path in one response are merged into a single atomic modification in call order (all succeed or none are written).\n"
    "Do not combine edit with write or delete for the same file_path in one response.\n"
    "Independent files may be modified concurrently.\n"
    "Do not include the read-result status header in edit arguments."
)
DELETE_FILE_DESCRIPTION = (
    "Delete the specified file or directory.\n"
    "Deleting a directory recursively removes its contents.\n"
    "Only delete paths within the authorized task scope that are no longer needed.\n"
    "Do not issue concurrent write, edit, or delete calls for the same file_path. "
    "Independent files may be modified concurrently."
)
TOOL_DESCRIPTIONS = {
    "ls": LS_DESCRIPTION, "read": READ_FILE_DESCRIPTION, "write": WRITE_FILE_DESCRIPTION,
    "edit": EDIT_FILE_DESCRIPTION, "delete": DELETE_FILE_DESCRIPTION,
}
_NATIVE_FILE_NAMES = {"read": "read_file", "write": "write_file", "edit": "edit_file"}
_FILE_TOOL_NAMES = {v: k for k, v in _NATIVE_FILE_NAMES.items()}


def _resolve_state_backend_leaf(backend: BackendProtocol, validated_path: str) -> tuple[StateBackend, str] | None:
    if isinstance(backend, StateBackend):
        return backend, validated_path
    if isinstance(backend, CompositeBackend):
        try:
            leaf, stripped = backend._get_backend_and_key(validated_path)
            if isinstance(leaf, StateBackend):
                return leaf, stripped
        except ValueError:
            pass
    return None


def _state_backend_edit_batch(backend: StateBackend, key: str, virtual_path: str, ops: tuple[Any, ...]) -> BatchEditResult:
    if (file_data := backend._read_files().get(key)) is None:
        return BatchEditResult(error=f"Error: File '{virtual_path}' not found")
    if file_data.get("encoding") == "base64":
        return BatchEditResult(error="Error: Cannot edit binary files with text replacements.")
    merged = apply_edit_batch(file_data_to_string(file_data), ops)
    if isinstance(merged[0], int):
        return BatchEditResult(error=merged[1], failed_index=merged[0])
    new_content, outcomes = merged
    backend._send_files_update({key: backend._prepare_for_storage(update_file_data(file_data, new_content))})
    return BatchEditResult(path=virtual_path, outcomes=outcomes)


class WorkspaceFilesystemMiddleware(FilesystemMiddleware):
    """Keep the separately registered execute tool visible and support atomic merged edits."""

    def __init__(
        self, *, custom_tool_descriptions: Mapping[str, str] | None = None,
        edit_coordinator: EditBatchCoordinator | None = None, **kwargs: Any,
    ) -> None:
        if (tools := kwargs.get("tools")) is not None:
            kwargs["tools"] = [_NATIVE_FILE_NAMES.get(n, n) for n in tools]
        descriptions = {**TOOL_DESCRIPTIONS, **(custom_tool_descriptions or {})}
        super().__init__(custom_tool_descriptions={_NATIVE_FILE_NAMES.get(n, n): t for n, t in descriptions.items()}, **kwargs)
        self._edit_coordinator = edit_coordinator or EditBatchCoordinator()

    def _create_tools(self) -> list[BaseTool]:
        tools = super()._create_tools()
        for tool in tools:
            tool.name = _FILE_TOOL_NAMES.get(tool.name, tool.name)
            for native, name in _FILE_TOOL_NAMES.items():
                tool.description = tool.description.replace(native, name)
        return tools

    def _filesystem_request(self, request: Any) -> Any:
        name = request.tool_call["name"]
        if name not in _NATIVE_FILE_NAMES and name != "delete":
            return request
        call, state = {**request.tool_call, "name": _NATIVE_FILE_NAMES.get(name, name)}, request.state
        if name in FILE_MUTATION_TOOLS and isinstance(state, Mapping):
            cur_id = str(request.tool_call.get("id") or "")
            cur_path = normalize_edit_path((request.tool_call.get("args") or {}).get("file_path"))
            messages, answered_ids = list(state.get("messages", ())), set()
            for idx in range(len(messages) - 1, -1, -1):
                msg = messages[idx]
                if isinstance(msg, ToolMessage):
                    if msg.tool_call_id:
                        answered_ids.add(str(msg.tool_call_id))
                    continue
                if isinstance(msg, AIMessage):
                    omit_ids: set[str] = set()
                    if name == "edit" and cur_path is not None:
                        conflict, earlier = False, []
                        for item in msg.tool_calls:
                            if str(item.get("id") or "") == cur_id:
                                break
                            iname = str(item.get("name") or "")
                            if iname not in FILE_MUTATION_TOOLS or normalize_edit_path((item.get("args") or {}).get("file_path")) != cur_path:
                                continue
                            if iname != "edit":
                                conflict = True
                                break
                            earlier.append(item)
                        if not conflict:
                            in_plan = bool(cur_id and self._edit_coordinator.plan_for(cur_id) is not None)
                            cur_inelig = not self._edit_coordinator.is_call_eligible(msg, request.tool_call)
                            for item in earlier:
                                iid = str(item.get("id") or "")
                                if in_plan or cur_inelig or iid in answered_ids or not self._edit_coordinator.is_call_eligible(msg, item):
                                    omit_ids.add(iid)
                    calls = [
                        {**it, "name": _NATIVE_FILE_NAMES.get(it["name"], it["name"])}
                        for it in msg.tool_calls if not ((iid := str(it.get("id") or "")) and iid in omit_ids)
                    ]
                    messages[idx] = msg.model_copy(update={"tool_calls": calls})
                    state = {**state, "messages": messages}
                    break
        return request.override(tool_call=call, state=state)

    @staticmethod
    def _postprocess_result(result: Any, name: str, capture: EditPositionCapture) -> Any:
        if isinstance(result, ToolMessage) and result.status != "error" and capture.start_lines:
            art = {**(dict(result.artifact) if isinstance(result.artifact, Mapping) else {}), "edit_start_lines": list(capture.start_lines)}
            if capture.occurrences is not None:
                art["edit_occurrences"] = capture.occurrences
            result = result.model_copy(update={"artifact": art})
        if isinstance(result, ToolMessage) and result.name in _FILE_TOOL_NAMES:
            return result.model_copy(update={"name": name})
        return result

    @staticmethod
    def _build_batch_messages(plan: MergedEditPlan, validated_path: str, result: BatchEditResult) -> dict[str, ToolMessage]:
        total = len(plan.call_ids)
        if result.error is not None:
            return {
                cid: ToolMessage(
                    content=result.error if (result.failed_index is None or idx == result.failed_index) else (
                        f"Error: Merged edit to '{validated_path}' was not applied (file unchanged) because edit #{result.failed_index + 1} in the same batch failed: {result.error}"
                    ),
                    name="edit", tool_call_id=cid, status="error",
                )
                for idx, cid in enumerate(plan.call_ids)
            }
        target = result.path or validated_path
        return {
            cid: ToolMessage(
                content=f"Successfully replaced {o.occurrences} instance(s) of the string in '{target}' (applied together in 1 merged edit of {total} changes)",
                name="edit", tool_call_id=cid, status="success",
                artifact={"edit_start_lines": list(o.start_lines), "edit_occurrences": o.occurrences, "edit_merged_batch_size": total},
            )
            for cid, o in zip(plan.call_ids, result.outcomes, strict=True)
        }

    def _run_merged_plan_sync(self, plan: MergedEditPlan) -> None:
        if plan.outcome is not None:
            return
        if self._edit_coordinator.is_cancelled():
            plan.outcome = {cid: ToolMessage(content="Cancelled by user.", name="edit", tool_call_id=cid, status="error") for cid in plan.call_ids}
            return
        try:
            validated_path = validate_path(plan.file_path)
        except ValueError as exc:
            plan.outcome = self._build_batch_messages(plan, plan.file_path, BatchEditResult(error=f"Error: {exc}"))
            return
        if (perm_error := _permission_error(self._permissions, "write", self.backend, validated_path)) is not None:
            plan.outcome = self._build_batch_messages(plan, validated_path, BatchEditResult(error=perm_error))
            return
        if (state_leaf := _resolve_state_backend_leaf(self.backend, validated_path)) is not None:
            result = _state_backend_edit_batch(state_leaf[0], state_leaf[1], validated_path, plan.ops)
        elif callable(batch_fn := getattr(self.backend, "edit_batch", None)):
            result = batch_fn(validated_path, plan.ops)
        elif isinstance(self.backend, FilesystemBackend):
            result = filesystem_edit_batch(self.backend, validated_path, plan.ops)
        else:
            result = BatchEditResult(error=f"Error editing file '{validated_path}': backend does not support atomic batch edits")
        plan.outcome = self._build_batch_messages(plan, validated_path, result)
        plan.committed = result.error is None

    def plan_for(self, call_id: str) -> MergedEditPlan | None:
        return self._edit_coordinator.plan_for(call_id)

    def execute_merged_edit(self, call_id: str, plan: MergedEditPlan) -> ToolMessage:
        with plan.lock:
            self._run_merged_plan_sync(plan)
            assert plan.outcome is not None
            message = plan.outcome[call_id]
        self._edit_coordinator.mark_delivered(plan, call_id)
        return message

    async def aexecute_merged_edit(self, call_id: str, plan: MergedEditPlan) -> ToolMessage:
        try:
            validated_path = validate_path(plan.file_path)
        except ValueError:
            return self.execute_merged_edit(call_id, plan)
        if _resolve_state_backend_leaf(self.backend, validated_path) is not None:
            return self.execute_merged_edit(call_id, plan)
        return await asyncio.to_thread(self.execute_merged_edit, call_id, plan)

    def wrap_tool_call(self, request: Any, handler: Any) -> Any:
        name, capture = request.tool_call.get("name"), EditPositionCapture()
        token = set_edit_capture(capture) if name in {"edit", "edit_file"} else None
        try:
            result = super().wrap_tool_call(self._filesystem_request(request), lambda _: handler(request))
        finally:
            if token is not None:
                reset_edit_capture(token)
        return self._postprocess_result(result, request.tool_call["name"], capture)

    async def awrap_tool_call(self, request: Any, handler: Any) -> Any:
        name, capture = request.tool_call.get("name"), EditPositionCapture()
        token = set_edit_capture(capture) if name in {"edit", "edit_file"} else None
        try:
            result = await super().awrap_tool_call(self._filesystem_request(request), lambda _: handler(request))
        finally:
            if token is not None:
                reset_edit_capture(token)
        return self._postprocess_result(result, request.tool_call["name"], capture)

    @property
    def name(self) -> str:
        return "FilesystemMiddleware"

    def _unsupported_tools_and_execution_state(self, tool_names: set[str | None]) -> tuple[set[str | None], bool, BackendProtocol | None]:
        unsupported, active, backend = super()._unsupported_tools_and_execution_state(tool_names)
        if "execute" in tool_names and isinstance(self.backend, WorkspaceCompositeBackend):
            unsupported.discard("execute")
            return unsupported, True, self.backend.executor
        return unsupported, active, backend


class EditBatchExecuteMiddleware(AgentMiddleware):
    """Innermost edit-batch executor placed AFTER AutoApproval and ToolCancel gates."""

    def __init__(self, filesystem: WorkspaceFilesystemMiddleware) -> None:
        super().__init__()
        self._filesystem = filesystem

    def wrap_tool_call(self, request: Any, handler: Any) -> Any:
        if request.tool_call.get("name") in {"edit", "edit_file"} and (cid := str(request.tool_call.get("id") or "")) and (plan := self._filesystem.plan_for(cid)) is not None:
            return self._filesystem.execute_merged_edit(cid, plan)
        return handler(request)

    async def awrap_tool_call(self, request: Any, handler: Any) -> Any:
        if request.tool_call.get("name") in {"edit", "edit_file"} and (cid := str(request.tool_call.get("id") or "")) and (plan := self._filesystem.plan_for(cid)) is not None:
            return await self._filesystem.aexecute_merged_edit(cid, plan)
        return await handler(request)
