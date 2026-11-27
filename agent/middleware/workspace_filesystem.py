"""Filesystem middleware capability check and atomic same-file edit-batch execution."""

from __future__ import annotations

import asyncio
from collections.abc import Mapping
from typing import Any

from deepagents.backends import CompositeBackend, FilesystemBackend, StateBackend
from deepagents.backends.protocol import BackendProtocol
from deepagents.backends.utils import file_data_to_string, update_file_data, validate_path
from deepagents.middleware.filesystem import FilesystemMiddleware, _permission_error
from langchain_core.messages import AIMessage, ToolMessage
from langchain_core.tools import BaseTool

from agent.execution.filesystem import WorkspaceCompositeBackend, filesystem_edit_batch
from agent.execution.mutations import (
    BatchEditResult,
    EditPositionCapture,
    apply_edit_batch,
    normalize_edit_path,
    reset_edit_capture,
    set_edit_capture,
)
from agent.middleware.edit_batch import EditBatchCoordinator, MergedEditPlan
from agent.tools.catalog import FILE_MUTATION_TOOLS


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
    "ls": LS_DESCRIPTION,
    "read": READ_FILE_DESCRIPTION,
    "write": WRITE_FILE_DESCRIPTION,
    "edit": EDIT_FILE_DESCRIPTION,
    "delete": DELETE_FILE_DESCRIPTION,
}

_NATIVE_FILE_NAMES = {"read": "read_file", "write": "write_file", "edit": "edit_file"}
_FILE_TOOL_NAMES = {native: name for name, native in _NATIVE_FILE_NAMES.items()}


def _resolve_state_backend_leaf(backend: BackendProtocol, validated_path: str) -> tuple[StateBackend, str] | None:
    """Return ``(state_backend, key)`` when ``validated_path`` routes directly to a `StateBackend`."""
    if isinstance(backend, StateBackend):
        return backend, validated_path
    if isinstance(backend, CompositeBackend):
        try:
            leaf, stripped = backend._get_backend_and_key(validated_path)
        except ValueError:
            return None
        if isinstance(leaf, StateBackend):
            return leaf, stripped
    return None


def _state_backend_edit_batch(
    backend: StateBackend,
    key: str,
    virtual_path: str,
    ops: tuple[Any, ...],
) -> BatchEditResult:
    """Apply an atomic same-file edit batch once against `StateBackend`."""
    files = backend._read_files()
    file_data = files.get(key)
    if file_data is None:
        return BatchEditResult(error=f"Error: File '{virtual_path}' not found")
    if file_data.get("encoding") == "base64":
        return BatchEditResult(error="Error: Cannot edit binary files with text replacements.")
    content = file_data_to_string(file_data)
    merged = apply_edit_batch(content, ops)
    if isinstance(merged[0], int):
        failed_index, error = merged
        return BatchEditResult(error=error, failed_index=failed_index)
    new_content, outcomes = merged
    new_file_data = update_file_data(file_data, new_content)
    backend._send_files_update({key: backend._prepare_for_storage(new_file_data)})
    return BatchEditResult(path=virtual_path, outcomes=outcomes)


class WorkspaceFilesystemMiddleware(FilesystemMiddleware):
    """Keep the separately registered execute tool visible to the model.

    Deep Agents checks only a CompositeBackend's default route for shell
    support. Our default route denies file access outside the project mount, while
    WorkspaceCompositeBackend.execute delegates to the sandbox executor.
    """

    def __init__(
        self,
        *,
        custom_tool_descriptions: Mapping[str, str] | None = None,
        edit_coordinator: EditBatchCoordinator | None = None,
        **kwargs: Any,
    ) -> None:
        if (tools := kwargs.get("tools")) is not None:
            kwargs["tools"] = [_NATIVE_FILE_NAMES.get(name, name) for name in tools]
        descriptions = {**TOOL_DESCRIPTIONS, **(custom_tool_descriptions or {})}
        super().__init__(
            custom_tool_descriptions={_NATIVE_FILE_NAMES.get(name, name): text for name, text in descriptions.items()},
            **kwargs,
        )
        self._edit_coordinator = edit_coordinator or EditBatchCoordinator()

    def _create_tools(self) -> list[BaseTool]:
        tools = super()._create_tools()
        for tool in tools:
            tool.name = _FILE_TOOL_NAMES.get(tool.name, tool.name)
            for native, name in _FILE_TOOL_NAMES.items():
                tool.description = tool.description.replace(native, name)
        return tools

    @staticmethod
    def _filesystem_request(request: Any) -> Any:
        """Adapt only the upstream filesystem hook's view of the current call.

        Pure same-path `edit` batches are allowed past upstream's duplicate-path
        guard so they execute via our single atomic merged transaction; any
        same-path batch involving `write` or `delete` stays visible to upstream
        so it is still rejected.
        """
        name = request.tool_call["name"]
        if name not in _NATIVE_FILE_NAMES and name != "delete":
            return request
        call = {**request.tool_call, "name": _NATIVE_FILE_NAMES.get(name, name)}
        state = request.state
        if name in FILE_MUTATION_TOOLS and isinstance(state, Mapping):
            current_id = request.tool_call.get("id")
            current_path = normalize_edit_path((request.tool_call.get("args") or {}).get("file_path"))
            messages = list(state.get("messages", ()))
            for index in range(len(messages) - 1, -1, -1):
                message = messages[index]
                if isinstance(message, AIMessage):
                    omit_earlier_same_path_edits = False
                    if name == "edit" and current_path is not None:
                        has_conflict = False
                        for item in message.tool_calls:
                            if item.get("id") == current_id:
                                break
                            item_name = str(item.get("name") or "")
                            if item_name not in FILE_MUTATION_TOOLS:
                                continue
                            item_path = normalize_edit_path((item.get("args") or {}).get("file_path"))
                            if item_path == current_path and item_name != "edit":
                                has_conflict = True
                                break
                        omit_earlier_same_path_edits = not has_conflict
                    calls = []
                    for item in message.tool_calls:
                        if (
                            omit_earlier_same_path_edits
                            and item.get("id") != current_id
                            and item.get("name") == "edit"
                            and normalize_edit_path((item.get("args") or {}).get("file_path")) == current_path
                        ):
                            continue
                        calls.append({**item, "name": _NATIVE_FILE_NAMES.get(item["name"], item["name"])})
                    messages[index] = message.model_copy(update={"tool_calls": calls})
                    state = {**state, "messages": messages}
                    break
        return request.override(tool_call=call, state=state)

    @staticmethod
    def _name_result(result: Any, name: str) -> Any:
        if isinstance(result, ToolMessage) and result.name in _FILE_TOOL_NAMES:
            return result.model_copy(update={"name": name})
        return result

    @staticmethod
    def _edit_artifact(result: Any, capture: EditPositionCapture) -> Any:
        """Pass the backend's real match positions through structured metadata."""
        if not isinstance(result, ToolMessage) or result.status == "error" or not capture.start_lines:
            return result
        artifact = dict(result.artifact) if isinstance(result.artifact, Mapping) else {}
        artifact["edit_start_lines"] = list(capture.start_lines)
        if capture.occurrences is not None:
            artifact["edit_occurrences"] = capture.occurrences
        return result.model_copy(update={"artifact": artifact})

    @staticmethod
    def _build_batch_messages(
        plan: MergedEditPlan,
        validated_path: str,
        result: BatchEditResult,
    ) -> dict[str, ToolMessage]:
        total = len(plan.call_ids)
        if result.error is not None:
            messages: dict[str, ToolMessage] = {}
            for idx, cid in enumerate(plan.call_ids):
                if result.failed_index is None or idx == result.failed_index:
                    content = result.error
                else:
                    content = (
                        f"Error: Merged edit to '{validated_path}' was not applied "
                        f"(file unchanged) because edit #{result.failed_index + 1} "
                        f"in the same batch failed: {result.error}"
                    )
                messages[cid] = ToolMessage(
                    content=content,
                    name="edit",
                    tool_call_id=cid,
                    status="error",
                )
            return messages

        target = result.path or validated_path
        messages = {}
        for cid, outcome in zip(plan.call_ids, result.outcomes, strict=True):
            messages[cid] = ToolMessage(
                content=(
                    f"Successfully replaced {outcome.occurrences} instance(s) of the string "
                    f"in '{target}' (applied together in 1 merged edit of {total} changes)"
                ),
                name="edit",
                tool_call_id=cid,
                status="success",
                artifact={
                    "edit_start_lines": list(outcome.start_lines),
                    "edit_occurrences": outcome.occurrences,
                    "edit_merged_batch_size": total,
                },
            )
        return messages

    def _run_merged_plan_sync(self, plan: MergedEditPlan) -> None:
        """Commit ``plan`` once atomically (caller holds ``plan.lock``)."""
        if plan.outcome is not None:
            return
        if self._edit_coordinator.is_cancelled():
            plan.outcome = {
                cid: ToolMessage(
                    content="Cancelled by user.",
                    name="edit",
                    tool_call_id=cid,
                    status="error",
                )
                for cid in plan.call_ids
            }
            return

        try:
            validated_path = validate_path(plan.file_path)
        except ValueError as exc:
            plan.outcome = self._build_batch_messages(
                plan, plan.file_path, BatchEditResult(error=f"Error: {exc}"),
            )
            return

        perm_error = _permission_error(self._permissions, "write", self.backend, validated_path)
        if perm_error is not None:
            plan.outcome = self._build_batch_messages(
                plan, validated_path, BatchEditResult(error=perm_error),
            )
            return

        state_leaf = _resolve_state_backend_leaf(self.backend, validated_path)
        if state_leaf is not None:
            leaf_backend, leaf_key = state_leaf
            result = _state_backend_edit_batch(leaf_backend, leaf_key, validated_path, plan.ops)
        else:
            batch_fn = getattr(self.backend, "edit_batch", None)
            if callable(batch_fn):
                result = batch_fn(validated_path, plan.ops)
            elif isinstance(self.backend, FilesystemBackend):
                result = filesystem_edit_batch(self.backend, validated_path, plan.ops)
            else:
                result = BatchEditResult(
                    error=f"Error editing file '{validated_path}': backend does not support atomic batch edits",
                )

        plan.outcome = self._build_batch_messages(plan, validated_path, result)
        plan.committed = result.error is None

    def _execute_merged_edit(self, call_id: str, plan: MergedEditPlan) -> ToolMessage:
        with plan.lock:
            self._run_merged_plan_sync(plan)
            assert plan.outcome is not None
            message = plan.outcome[call_id]
        self._edit_coordinator.mark_delivered(plan, call_id)
        return message

    async def _aexecute_merged_edit(self, call_id: str, plan: MergedEditPlan) -> ToolMessage:
        # StateBackend uses LangGraph's ContextVar config and runs purely in memory;
        # disk backends offload I/O via asyncio.to_thread without blocking the loop.
        is_state = _resolve_state_backend_leaf(self.backend, plan.file_path) is not None
        if is_state:
            return self._execute_merged_edit(call_id, plan)
        return await asyncio.to_thread(self._execute_merged_edit, call_id, plan)

    def wrap_tool_call(self, request: Any, handler: Any) -> Any:
        name = request.tool_call.get("name")
        call_id = str(request.tool_call.get("id") or "")
        if name in {"edit", "edit_file"} and call_id:
            plan = self._edit_coordinator.plan_for(call_id)
            if plan is not None:
                return self._execute_merged_edit(call_id, plan)
        capture = EditPositionCapture()
        token = set_edit_capture(capture) if name in {"edit", "edit_file"} else None
        try:
            result = super().wrap_tool_call(self._filesystem_request(request), lambda _: handler(request))
        finally:
            if token is not None:
                reset_edit_capture(token)
        result = self._edit_artifact(result, capture)
        return self._name_result(result, request.tool_call["name"])

    async def awrap_tool_call(self, request: Any, handler: Any) -> Any:
        name = request.tool_call.get("name")
        call_id = str(request.tool_call.get("id") or "")
        if name in {"edit", "edit_file"} and call_id:
            plan = self._edit_coordinator.plan_for(call_id)
            if plan is not None:
                return await self._aexecute_merged_edit(call_id, plan)
        capture = EditPositionCapture()
        token = set_edit_capture(capture) if name in {"edit", "edit_file"} else None
        try:
            result = await super().awrap_tool_call(self._filesystem_request(request), lambda _: handler(request))
        finally:
            if token is not None:
                reset_edit_capture(token)
        result = self._edit_artifact(result, capture)
        return self._name_result(result, request.tool_call["name"])

    @property
    def name(self) -> str:
        # Deep Agents replaces its built-in middleware by matching this name.
        return "FilesystemMiddleware"

    def _unsupported_tools_and_execution_state(
        self, tool_names: set[str | None],
    ) -> tuple[set[str | None], bool, BackendProtocol | None]:
        unsupported, execution_active, backend = super()._unsupported_tools_and_execution_state(tool_names)
        if "execute" in tool_names and isinstance(self.backend, WorkspaceCompositeBackend):
            unsupported.discard("execute")
            execution_active = True
            # Upstream builds its "virtual mounts vs. shell paths" prompt from
            # the returned backend, judging reachability by the composite's
            # default route. Our execute shell runs on the executor's
            # filesystem, where the project mount is the shell root, so returning the
            # composite would inject a bogus "workspace is not accessible
            # from the shell" notice. The executor is not a CompositeBackend,
            # which makes that prompt empty.
            backend = self.backend.executor
        return unsupported, execution_active, backend
