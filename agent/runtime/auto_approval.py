"""Conditional LangChain HITL for auto mode and replay-safe tool decisions."""
from __future__ import annotations

import asyncio
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from contextvars import ContextVar, copy_context
from hashlib import sha256
import json
import sqlite3
from threading import Lock
from typing import Any

from langchain.agents.middleware import HumanInTheLoopMiddleware
from langchain_core.messages import AIMessage, ToolMessage
from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.config import get_config

from agent.models.stream_lifecycle import ModelStreamCancelled
from agent.redaction import known_secret_refs
from agent.runtime.approval_policy import (
    INSTRUCTIONS,
    MANUAL,
    REVOCABLE,
    Decision,
    build_evidence,
    build_policy,
    parse_verdict,
    static_rule,
    user_texts,
)

_MIN_SECRET_LEN = 8
_BATCH_TIMEOUT = 18
_MAX_CONCURRENT_REVIEWS = 4
_MAX_CONSECUTIVE_BLOCKS = 3
_MAX_SESSION_BLOCKS = 20
_SYNC_REVIEW_POOL = ThreadPoolExecutor(max_workers=2, thread_name_prefix="auto-approval")

delegating_user_request = ContextVar("delegating_user_request", default="")
_STALE = "审批环境已变化，请在当前权限下重新发起。"
_REPLAY = "此调用已处理或执行结果未知，已阻止重复执行。"
_REVOKED = "放行条件已改变（工具信任、文件路径或沙箱模式），请重新发起调用。"
_BLOCKED_HINT = "不要改写命令绕过此拦截；请换一种方式完成任务，或向用户说明需要其明确授权。"


async def classify(api_key, trust_env, evidence, cancelled, *, _client=None):
    import httpx

    async def _post(client):
        resp = await client.post("https://api.deepseek.com/v1/chat/completions", json={
            "model": "deepseek-flash", "stream": False, "reasoning_effort": "none", "max_tokens": 256,
            "response_format": {"type": "json_object"},
            "messages": [{"role": "system", "content": INSTRUCTIONS}, {"role": "user", "content": evidence}],
        })
        resp.raise_for_status()
        return parse_verdict(json.loads(resp.json()["choices"][0]["message"]["content"]))

    async def _review():
        if _client is not None:
            return await _post(_client)
        async with httpx.AsyncClient(trust_env=trust_env, timeout=8, headers={"Authorization": f"Bearer {api_key}"}) as client:
            return await _post(client)

    task = asyncio.create_task(_review())
    try:
        while not task.done():
            if cancelled():
                raise ModelStreamCancelled("Auto approval cancelled")
            await asyncio.wait({task}, timeout=0.1)
        return task.result()
    except ModelStreamCancelled:
        raise
    except Exception:
        return MANUAL
    finally:
        task.cancel()
        await asyncio.gather(task, return_exceptions=True)


async def _classify_batch(evidence_by_id, api_key, trust_env, cancelled):
    slots = asyncio.Semaphore(_MAX_CONCURRENT_REVIEWS)

    async def _review(ev):
        async with slots:
            if cancelled():
                raise ModelStreamCancelled("Auto approval cancelled")
            return await classify(api_key, trust_env, ev, cancelled)

    tasks = {cid: asyncio.create_task(_review(ev)) for cid, ev in evidence_by_id.items()}
    try:
        done, _ = await asyncio.wait(tasks.values(), timeout=_BATCH_TIMEOUT, return_when=asyncio.FIRST_EXCEPTION)
        if cancelled():
            raise ModelStreamCancelled("Auto approval cancelled")
        return {cid: t.result() if t in done else MANUAL for cid, t in tasks.items()}
    finally:
        for t in tasks.values():
            t.cancel()
        await asyncio.gather(*tasks.values(), return_exceptions=True)


class ApprovalJournal:
    @staticmethod
    def has_thread(saver, thread) -> bool:
        if (j := getattr(saver, "_auto_approval_journal", None)) is not None:
            conn, lock = j.conn, j.lock
        elif isinstance(saver, SqliteSaver):
            conn, lock = saver.conn, saver.lock
        else:
            return False
        prefix = f"{thread}:"
        with lock:
            if conn.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='auto_approval'").fetchone() is None:
                return False
            return conn.execute(
                "SELECT 1 FROM auto_approval WHERE call_key >= ? AND call_key < ? AND length(call_key) = ? LIMIT 1",
                (prefix, f"{thread};", len(prefix) + 64),
            ).fetchone() is not None

    def __init__(self, saver) -> None:
        if isinstance(saver, SqliteSaver):
            self.conn, self.lock = saver.conn, saver.lock
        else:
            self.conn, self.lock = sqlite3.connect(":memory:", check_same_thread=False), Lock()
        self._blocks: dict[str, tuple[int, int]] = {}
        with self.lock, self.conn:
            if not self.conn.in_transaction:
                self.conn.execute("BEGIN IMMEDIATE")
            self.conn.execute("""CREATE TABLE IF NOT EXISTS auto_approval (
                call_key TEXT PRIMARY KEY, decision TEXT NOT NULL, reason TEXT NOT NULL,
                execution TEXT NOT NULL DEFAULT 'pending', policy_fingerprint TEXT)""")

    def lookup(self, key):
        with self.lock:
            row = self.conn.execute("SELECT decision, reason FROM auto_approval WHERE call_key=?", (key,)).fetchone()
        return Decision(*row) if row else None

    def thread_summary(self, thread: str) -> str:
        """Read-only summary counts of recorded approval decisions for one thread."""
        if not thread:
            return ""
        prefix = f"{thread}:"
        with self.lock:
            rows = self.conn.execute(
                "SELECT decision, execution, COUNT(*) FROM auto_approval "
                "WHERE call_key >= ? AND call_key < ? GROUP BY decision, execution",
                (prefix, f"{thread};"),
            ).fetchall()
        if not rows:
            return ""
        counts: dict[str, int] = {}
        for decision, execution, n in rows:
            if execution == "approved":
                counts["user_approved"] = counts.get("user_approved", 0) + int(n)
            elif execution == "rejected":
                counts["user_rejected"] = counts.get("user_rejected", 0) + int(n)
            elif decision == "allow":
                counts["auto_allowed"] = counts.get("auto_allowed", 0) + int(n)
            elif decision == "deny":
                counts["auto_denied"] = counts.get("auto_denied", 0) + int(n)
        return ", ".join(f"{k}={v}" for k, v in sorted(counts.items()))

    def record(self, key, result, fingerprint):
        with self.lock, self.conn:
            self.conn.execute("INSERT OR IGNORE INTO auto_approval(call_key,decision,reason,policy_fingerprint) VALUES(?,?,?,?)", (key, result.decision, result.reason, fingerprint))
        return self.lookup(key)

    def count_review(self, thread, decision) -> bool:
        with self.lock:
            streak, total = self._blocks.get(thread, (0, 0))
            if decision.decision == "allow":
                streak = 0
            elif decision.decision == "deny":
                streak, total = streak + 1, total + 1
            reached = streak >= _MAX_CONSECUTIVE_BLOCKS or total >= _MAX_SESSION_BLOCKS
            self._blocks[thread] = (0, 0) if reached else (streak, total)
            return reached

    def transition(self, key, before, after) -> bool:
        with self.lock, self.conn:
            return self.conn.execute("UPDATE auto_approval SET execution=? WHERE call_key=? AND execution=?", (after, key, before)).rowcount == 1

    def can_claim(self, key, before, fingerprint) -> bool:
        with self.lock:
            row = self.conn.execute("SELECT execution, policy_fingerprint FROM auto_approval WHERE call_key=?", (key,)).fetchone()
        return bool(row and row[0] == before and row[1] == fingerprint)

    def claim(self, key, before, fingerprint, *, interactive: bool = False):
        after = before if interactive else "started"
        with self.lock, self.conn:
            if self.conn.execute("UPDATE auto_approval SET execution=? WHERE call_key=? AND execution=? AND policy_fingerprint IS ?", (after, key, before, fingerprint)).rowcount:
                return None
            row = self.conn.execute("SELECT execution FROM auto_approval WHERE call_key=?", (key,)).fetchone()
            return _STALE if (row and row[0] == before) else _REPLAY

    def claim_batch(self, items: list[tuple[str, str]], fingerprint: str | None) -> dict[str, str]:
        if not items:
            return {}
        with self.lock:
            if not self.conn.in_transaction:
                self.conn.execute("BEGIN IMMEDIATE")
            try:
                errors: dict[str, str] = {}
                for key, before in items:
                    row = self.conn.execute("SELECT execution, policy_fingerprint FROM auto_approval WHERE call_key=?", (key,)).fetchone()
                    if row and row[0] == before and row[1] == fingerprint:
                        continue
                    errors[key] = _STALE if (row and row[0] == before) else _REPLAY
                if errors:
                    self.conn.rollback()
                    return errors
                for key, before in items:
                    updated = self.conn.execute(
                        "UPDATE auto_approval SET execution='started' WHERE call_key=? AND execution=? AND policy_fingerprint IS ?",
                        (key, before, fingerprint),
                    ).rowcount
                    if updated != 1:
                        self.conn.rollback()
                        return {key: _STALE}
                self.conn.commit()
                return {}
            except Exception:
                if self.conn.in_transaction:
                    self.conn.rollback()
                raise


def _call_key(thread, role, message, call) -> str:
    payload = [thread, role, message.id, call["id"], call["name"], call["args"]]
    return f"{thread}:{sha256(json.dumps(payload, sort_keys=True, ensure_ascii=False, default=str).encode()).hexdigest()}"


class _BatchReview(HumanInTheLoopMiddleware):
    def _create_action_and_config(self, tool_call, config, state, runtime):
        action, review = super()._create_action_and_config(tool_call, config, state, runtime)
        action["tool_call_id"] = tool_call["id"]
        return action, review


class AutoApprovalMiddleware(HumanInTheLoopMiddleware):
    @property
    def name(self) -> str:
        return "HumanInTheLoopMiddleware"

    def __init__(self, *, spec, backend, controller, journal, gated, trusted=(), ask_only: bool = False) -> None:
        super().__init__(interrupt_on=gated if ask_only else {})
        self.gated, self.ask_only, self.spec, self.backend, self.controller, self.journal = frozenset(gated), ask_only, spec, backend, controller, journal
        self.trusted, self.custom = frozenset(trusted), {t.name for t in spec.tools}
        self._edit_coordinator = None
        self._batch_lock = Lock()
        self._preclaimed: dict[str, tuple[str | None, ToolMessage | None]] = {}

    def set_edit_coordinator(self, coordinator) -> None:
        self._edit_coordinator = coordinator

    def _sandbox_config(self):
        return getattr(getattr(self.backend, "executor", None), "config", None) or self.spec.sandbox

    def rule(self, call, *, thread_id: str | None = None):
        return static_rule(call, gated=self.gated, backend=self.backend, sandbox_mode=getattr(self._sandbox_config(), "mode", None), trusted=self.trusted, custom=self.custom, thread_id=thread_id)

    def _policy(self):
        return build_policy(backend=self.backend, sandbox_config=self._sandbox_config(), ask_only=self.ask_only, trust_env=bool(getattr(self.spec, "trust_env", False)))

    def evidence(self, state, call, environment):
        parent = (getattr(self.controller, "approval_user_request", None) or "") if self.spec.role == "subagent" else None
        refs = list(known_secret_refs(getattr(self.spec, "settings", None), self.spec.deepseek_api_key, min_length=_MIN_SECRET_LEN))
        if callable(provider := getattr(self.controller, "secret_refs_provider", None)):
            refs.extend(i for i in provider() if getattr(i, "value", "") and len(i.value) >= _MIN_SECRET_LEN)
        return build_evidence(state["messages"], call, environment, parent_request=parent, secrets=tuple(refs))

    async def aafter_model(self, state, runtime):
        msg = state["messages"][-1]
        if not isinstance(msg, AIMessage) or not msg.tool_calls:
            return None
        thread = get_config()["configurable"]["thread_id"]
        if self.ask_only and not any(self.journal.lookup(_call_key(thread, self.spec.role, msg, c)) for c in msg.tool_calls):
            return super().after_model(state, runtime)
        env, fingerprint = self._policy()
        decisions, keys, new_decisions, remote = {}, {}, {}, {}
        for call in msg.tool_calls:
            if self.controller.cancel_requested:
                raise ModelStreamCancelled("Auto approval cancelled")
            cid = call["id"]
            key = keys[cid] = _call_key(thread, self.spec.role, msg, call)
            if (cached := self.journal.lookup(key)) is not None:
                decisions[cid] = cached
                continue
            decision = MANUAL if self.ask_only else self.rule(call, thread_id=thread)
            if decision is None:
                if ev := self.evidence(state, call, env):
                    remote[cid] = ev
                    continue
                decision = MANUAL
            new_decisions[cid] = decision
        reviewed = await _classify_batch(remote, self.spec.deepseek_api_key, self.spec.trust_env, lambda: self.controller.cancel_requested) if remote else {}
        if self.controller.cancel_requested:
            raise ModelStreamCancelled("Auto approval cancelled")
        for cid, dec in reviewed.items():
            new_decisions[cid] = Decision("ask", dec.reason) if self.journal.count_review(thread, dec) else dec
        for cid, dec in new_decisions.items():
            decisions[cid] = self.journal.record(keys[cid], dec, fingerprint)
        if self.spec.role == "subagent":
            return None
        configs = {c["name"]: {"allowed_decisions": ["approve", "reject"], "when": lambda req: decisions[req.tool_call["id"]].decision == "ask"} for c in msg.tool_calls}
        update = _BatchReview(configs).after_model(state, runtime)
        if update:
            updated_ai = next((m for m in (update.get("messages") or ()) if isinstance(m, AIMessage)), None)
            surviving = {str(c.get("id") or "") for c in (updated_ai.tool_calls if updated_ai is not None else ())}
            for call in msg.tool_calls:
                cid = str(call["id"])
                if decisions[cid].decision == "ask":
                    self.journal.transition(keys[cid], "pending", "approved" if cid in surviving else "rejected")
        return update

    def after_model(self, state, runtime):
        try:
            asyncio.get_running_loop()
        except RuntimeError:
            return asyncio.run(self.aafter_model(state, runtime))
        return _SYNC_REVIEW_POOL.submit(copy_context().run, asyncio.run, self.aafter_model(state, runtime)).result()

    def _check_call_decision(self, thread, message, call):
        key = _call_key(thread, self.spec.role, message, call)
        dec = self.journal.lookup(key)
        if dec is None and self.ask_only:
            return None, None, None
        if dec is None:
            reason = "缺少审批记录，操作已阻止。"
        elif dec.decision == "deny":
            reason = f"{dec.reason}{_BLOCKED_HINT}"
        elif dec.decision == "ask" and self.spec.role == "subagent":
            return None, None, ToolMessage(content=f"此操作需要人工审批，请由父 Agent 重新发起。{dec.reason}", name=call["name"], tool_call_id=call["id"], status="error", artifact={"auto_approval": "requires_parent_approval"})
        elif self.ask_only and dec.decision == "allow":
            reason = "已退回 Ask；请在当前权限模式下重新发起操作。"
        elif dec in REVOCABLE and self.rule(call, thread_id=thread) != dec:
            reason = _REVOKED
        else:
            return key, ("approved" if dec.decision == "ask" else "pending"), None
        return None, None, ToolMessage(content=reason, name=call["name"], tool_call_id=call["id"], status="error")

    def is_call_approved_for_batch(self, message: AIMessage, call: dict[str, Any]) -> bool:
        if self.controller.cancel_requested:
            return False
        try:
            thread = get_config()["configurable"]["thread_id"]
        except (RuntimeError, KeyError, TypeError):
            return False
        key, before, blocked = self._check_call_decision(thread, message, call)
        if blocked is not None:
            return False
        return True if key is None else self.journal.can_claim(key, before, self._policy()[1])

    def _before_tool_single(self, request, thread, message):
        call = request.tool_call
        if self.controller.cancel_requested:
            return None, ToolMessage(content="Cancelled by user.", name=call["name"], tool_call_id=call["id"], status="error")
        key, before, blocked = self._check_call_decision(thread, message, call)
        if blocked is not None or key is None:
            return None, blocked
        interactive = call["name"] == "request_human_input" and call["name"] not in self.custom
        reason = self.journal.claim(key, before, self._policy()[1], interactive=interactive)
        return ((None if interactive else key), None) if reason is None else (None, ToolMessage(content=reason, name=call["name"], tool_call_id=call["id"], status="error"))

    def _before_tool(self, request):
        call, thread = request.tool_call, request.runtime.config["configurable"]["thread_id"]
        msg = next((m for m in reversed(request.state["messages"]) if isinstance(m, AIMessage)), None)
        if msg is None:
            return None, ToolMessage(content="缺少审批上下文，操作已阻止。", name=call["name"], tool_call_id=call["id"], status="error")
        cid = str(call.get("id") or "")
        if (coord := self._edit_coordinator) is not None and cid:
            with self._batch_lock:
                for stale in [k for k in self._preclaimed if coord.plan_for(k) is None]:
                    self._preclaimed.pop(stale, None)
                if cid in self._preclaimed:
                    return self._preclaimed.pop(cid)
                plan = coord.plan_for(cid)
                if plan is not None and len(plan.call_ids) >= 2:
                    if self.controller.cancel_requested and not coord.has_committed(cid):
                        coord.invalidate_plan(plan)
                        return None, ToolMessage(content="Cancelled by user.", name=call["name"], tool_call_id=cid, status="error")
                    by_id = {str(i.get("id") or ""): i for i in (msg.tool_calls or ()) if isinstance(i, dict) and i.get("id")}
                    checked: list[tuple[str, str | None, str | None]] = []
                    all_ok = True
                    for peer_id in plan.call_ids:
                        if (peer := by_id.get(peer_id)) is None:
                            all_ok = False
                            break
                        pk, pb, pblk = self._check_call_decision(thread, msg, peer)
                        if pblk is not None:
                            all_ok = False
                            break
                        checked.append((peer_id, pk, pb))
                    if all_ok and not self.journal.claim_batch([(pk, pb) for _, pk, pb in checked if pk and pb], self._policy()[1]):
                        caller_key: str | None = None
                        for peer_id, pk, _ in checked:
                            if peer_id == cid:
                                caller_key = pk
                            else:
                                self._preclaimed[peer_id] = (pk, None)
                        return caller_key, None
                    coord.invalidate_plan(plan)
        return self._before_tool_single(request, thread, msg)

    @contextmanager
    def delegation_context(self, request):
        if request.tool_call["name"] != "start_task":
            yield
            return
        if getattr(self.spec, "role", "main") == "subagent" or getattr(self.spec, "depth", 0) > 0:
            val = (getattr(self.controller, "approval_user_request", None) or "").strip()
        else:
            texts = user_texts(request.state["messages"])
            val = texts[-1] if texts else ""
        tok = delegating_user_request.set(val)
        try:
            yield
        finally:
            delegating_user_request.reset(tok)

    def wrap_tool_call(self, request, handler):
        key, blocked = self._before_tool(request)
        if blocked is not None:
            return blocked
        with self.delegation_context(request):
            result = super().wrap_tool_call(request, handler) if self.ask_only else handler(request)
        if key:
            self.journal.transition(key, "started", "finished")
        return result

    async def awrap_tool_call(self, request, handler):
        key, blocked = self._before_tool(request)
        if blocked is not None:
            return blocked
        with self.delegation_context(request):
            result = await super().awrap_tool_call(request, handler) if self.ask_only else await handler(request)
        if key:
            self.journal.transition(key, "started", "finished")
        return result
