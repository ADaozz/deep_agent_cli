"""Coordinate same-batch same-file edit calls into one atomic modification."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
import threading
from typing import Any

from langchain.agents.middleware import AgentMiddleware
from langchain_core.messages import AIMessage, BaseMessage, ToolMessage

from agent.execution.mutations import EditOp, group_same_file_edit_calls, parse_edit_op


EligibilityCheck = Callable[[AIMessage, Mapping[str, Any]], bool]


_parse_edit_op = parse_edit_op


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

    def __init__(
        self,
        *,
        is_eligible: EligibilityCheck | None = None,
        is_cancelled: Callable[[], bool] | None = None,
    ) -> None:
        self._is_eligible = is_eligible
        self._is_cancelled = is_cancelled
        self._lock = threading.Lock()
        self._plans_by_call_id: dict[str, MergedEditPlan] = {}

    def is_cancelled(self) -> bool:
        return bool(self._is_cancelled and self._is_cancelled())

    def is_call_eligible(self, message: AIMessage, call: Mapping[str, Any]) -> bool:
        if self._is_eligible is None:
            return True
        return bool(self._is_eligible(message, call))

    def invalidate_plan(self, plan: MergedEditPlan) -> None:
        """Remove an uncommitted plan so calls fall back to individual execution/blocking."""
        with plan.lock:
            if plan.committed:
                return
            with self._lock:
                for cid in plan.call_ids:
                    if self._plans_by_call_id.get(cid) is plan:
                        self._plans_by_call_id.pop(cid, None)

    def register_from_messages(self, messages: Sequence[BaseMessage]) -> None:
        """Build atomic merged edit plans for the latest assistant turn."""
        ai_message: AIMessage | None = None
        answered_ids: set[str] = set()
        for message in reversed(messages):
            if isinstance(message, ToolMessage):
                if message.tool_call_id:
                    answered_ids.add(str(message.tool_call_id))
                continue
            if isinstance(message, AIMessage):
                ai_message = message
                break
        if ai_message is None or not ai_message.tool_calls:
            return

        pending = [
            call for call in ai_message.tool_calls
            if isinstance(call, Mapping) and str(call.get("id") or "") not in answered_ids
        ]
        pending_ids = {str(call.get("id") or "") for call in pending if call.get("id")}
        # Evict any orphaned plans from earlier turns that never completed delivery.
        with self._lock:
            for stale_cid in [cid for cid in self._plans_by_call_id if cid not in pending_ids]:
                self._plans_by_call_id.pop(stale_cid, None)
        if len(pending) < 2:
            return

        edits_by_path, conflicting_paths = group_same_file_edit_calls(pending)
        new_plans: list[MergedEditPlan] = []
        for norm_path, path_calls in edits_by_path.items():
            if norm_path in conflicting_paths or len(path_calls) < 2:
                continue
            call_ids: list[str] = []
            ops: list[EditOp] = []
            has_invalid_eligible = False
            for call in path_calls:
                cid = str(call.get("id") or "")
                if not cid:
                    has_invalid_eligible = True
                    break
                if self._is_eligible is not None and not self._is_eligible(ai_message, call):
                    continue
                op = _parse_edit_op(call.get("args"))
                if op is None:
                    has_invalid_eligible = True
                    break
                call_ids.append(cid)
                ops.append(op)
            if not has_invalid_eligible and len(call_ids) >= 2:
                new_plans.append(MergedEditPlan(
                    file_path=norm_path,
                    call_ids=tuple(call_ids),
                    ops=tuple(ops),
                ))

        if not new_plans:
            return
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
        plan = self.plan_for(call_id)
        return bool(plan is not None and plan.committed)

    def mark_delivered(self, plan: MergedEditPlan, call_id: str) -> None:
        with self._lock:
            plan.delivered_ids.add(call_id)
            if len(plan.delivered_ids) >= len(plan.call_ids):
                for cid in plan.call_ids:
                    if self._plans_by_call_id.get(cid) is plan:
                        self._plans_by_call_id.pop(cid, None)


class EditBatchPlanMiddleware(AgentMiddleware):
    """Outermost middleware: registers post-HITL / post-AutoApproval merged edit plans."""

    def __init__(self, coordinator: EditBatchCoordinator) -> None:
        super().__init__()
        self._coordinator = coordinator

    def after_model(self, state: Any, runtime: Any) -> None:
        del runtime
        if isinstance(state, Mapping):
            self._coordinator.register_from_messages(state.get("messages") or ())
        return None

    async def aafter_model(self, state: Any, runtime: Any) -> None:
        del runtime
        if isinstance(state, Mapping):
            self._coordinator.register_from_messages(state.get("messages") or ())
        return None
