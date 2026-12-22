"""Presentation state and lifecycle-owned work for the right-hand panel."""

from __future__ import annotations

import asyncio
from collections import Counter, OrderedDict, deque
from collections.abc import Callable
from dataclasses import asdict
from datetime import datetime
from hashlib import sha256
import json
import math
import os
from pathlib import Path
import re
import sqlite3
import sys
from time import monotonic, perf_counter, time
from uuid import uuid4

from agent.redaction import SecretRef, secret_values

from agent.companion import STATES  # noqa: F401
from agent.companion.config import (
    CompanionConfig,
    MAX_PENDING_RECORDS,
    QueryBudget,
    redact_diagnostic_text,
    reply_text,
)
from agent.companion.monitor import Resources, Service, ServiceMonitor, format_bytes, format_rate
from agent.companion.pixel_icon import icon_for_target
from agent.companion.repository import Repository
from agent.companion.session_inspector import (
    CALL_CACHE_LIMIT,
    CallDetails,
    call_arguments,
    call_result,
    diagnostic_error,
    format_inspect_response,
    observation_views,
    result_status,
)
from agent.companion.timeline import Timeline, ToolObservation, category, restore_session, timeline_window, transact
from agent.core.http_env import HTTP_ENV_VARS

REPLY_TICK_SECONDS = 0.25
QUESTION_LIMIT = 4000
CONVERSATION_LIMIT = 4000
MAX_EXPANDED_SERVICES = 2
SERVICE_HISTORY_LEN = 16
COMPANION_IPC_LIMIT = 4 * 1024 * 1024
_REPLY_ERRORS = {
    "request_timeout": "这次问答已超时，可以重新提问。",
    "model_timeout": "模型响应超时，可以重新提问。",
    "model_connection_error": "无法连接玲音的模型，可以重新提问。",
    "model_error": "玲音的模型请求出错，可以重新提问。",
    "recursion_limit": "玲音达到本轮工具调用上限，可以缩小问题范围再问。",
    "ipc_error": "玲音的进程通信出错，可以重新提问。",
}


def clean(value) -> str:
    return "".join(c for c in str(value)[:512] if c.isprintable())[:240]


async def start_worker(config_dir, config: CompanionConfig, api_key=None, *, trust_env: bool = False):
    root = str(Path(__file__).resolve().parents[2])
    bootstrap = "import runpy,sys;sys.path.insert(0,sys.argv.pop(1));runpy.run_module('agent.companion.worker',run_name='__main__')"
    allowed = ("HOME", "PATH", "LANG") + (HTTP_ENV_VARS if trust_env else ())
    env = {k: os.environ[k] for k in allowed if k in os.environ}
    if trust_env:
        env["DEEP_AGENT_TRUST_ENV"] = "1"
    if api_key:
        env["DEEPSEEK_API_KEY"] = api_key
    return await asyncio.create_subprocess_exec(
        sys.executable, "-I", "-B", "-c", bootstrap, root, str(config_dir),
        str(config.persona_prompt), str(config.chat_prompt),
        str(config.rpc_timeout_seconds), str(config.question_timeout_seconds),
        env=env, limit=COMPANION_IPC_LIMIT,
        stdin=asyncio.subprocess.PIPE, stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.DEVNULL,
    )


class Companion:
    def __init__(
        self, *, workspace, config_dir, session, geometry, invalidate, timezone,
        protected=(), secrets=(), api_key=None, profile=None, window=None,
        execute_environment=None, config: CompanionConfig | None = None,
        inspect_session=None, is_resizing=None, telemetry_provider=None,
        target_header_provider=None, remote_repository_provider=None, trust_env: bool = False,
    ) -> None:
        from agent.redaction import SecretRef, secret_values

        self.workspace = workspace.resolve()
        self.protected = (config_dir, *protected)
        self.api_key, self._trust_env = api_key, bool(trust_env)
        self._api_key_ref = SecretRef(name="llm.models.deepseek.api_key", value=str(api_key)) if api_key else None
        if callable(secrets):
            self._secrets_provider: Callable[[], Any] | None = secrets
            self._static_secrets: tuple[SecretRef, ...] = ()
            self._cached_provider_raw: Any = None
            self._cached_secrets: tuple[SecretRef, ...] = ()
            self._cached_secret_values: tuple[str, ...] = ()
        else:
            self._secrets_provider = None
            refs = [item if isinstance(item, SecretRef) else SecretRef(name="secret", value=str(item)) for item in secrets if (item.value if isinstance(item, SecretRef) else item)]
            if self._api_key_ref is not None:
                refs.append(self._api_key_ref)
            self._static_secrets = tuple(refs)
            self._cached_provider_raw = self._static_secrets
            self._cached_secrets = self._static_secrets
            self._cached_secret_values = secret_values(self._static_secrets)
        self.repository = Repository(self.workspace, self.protected, lambda: self.secrets)
        self.inspect_session = inspect_session
        self.worker_ready, self.question, self.question_deadline = False, None, 0.0
        self.active_request: asyncio.Task | None = None
        self.reply_stamp, self.reply_preview, self.reply_wait_started, self.reply_refresh = None, "", 0.0, None
        self.errors = deque(maxlen=10)
        self.session_generation = 0
        self.session, self.geometry, self.invalidate, self.timezone = session, geometry, invalidate, timezone
        self.execute_environment = execute_environment
        self._is_resizing = is_resizing or (lambda: False)
        self._telemetry_provider, self._target_header_provider, self._remote_repository_provider = telemetry_provider, target_header_provider, remote_repository_provider
        self.telemetry_target, self.telemetry_connected = "local", True
        self.config_dir, self.config = config_dir, config or CompanionConfig()
        self.database = config_dir / "companion" / (sha256(os.fsencode(self.workspace)).hexdigest()[:24] + ".sqlite3")
        self.thread, self.run = session(), uuid4().hex
        self.profile = profile or (lambda: ("fixed model", "default"))
        try:
            self.window = max(1, min(500, int(window or os.getenv("LAIN_FAILURE_WINDOW", "20"))))
        except ValueError:
            self.window = 20
        self.timeline = Timeline(self.thread, self.window)
        self.loaded, self.next_prune, self.starts = False, 0, {}
        self.turn, self.turn_query, self.turn_start = self.run, "", None
        self.turn_profile, self.last_profile = self.profile(), None
        self.turn_metrics, self.turn_git, self.last_git = [], [], None
        self.request_version, self.calls, self.call_cache, self.pending = 0, {}, OrderedDict(), []
        self.storage_lock, self.batches = asyncio.Lock(), {}
        self.behavior, self.until, self.behavior_queue = "idle", 0, deque()
        self.connection, self.metrics = "STARTING", (None, None, None, None)
        self.services: tuple[Service, ...] = ()
        self.watches: list[str] = []
        self.pinned_keys: list[str] = []
        self._pending_watch_pins: list[str] = []
        self.service_history: dict[str, deque[tuple[float | None, float | None, float | None]]] = {}
        self._service_monitor, self._monitor_wakeup = ServiceMonitor(), asyncio.Event()
        self.logs, self.log_sequence, self.anchor, self.changed = deque(maxlen=240), 0, None, asyncio.Event()
        if "COMPANION_DEEPSEEK_API_KEY" in os.environ or (config_dir / "companion.key").exists():
            import warnings
            warnings.warn("旧 Companion 凭据已停用，请配置 llm.models.deepseek.api_key", UserWarning, stacklevel=2)

    def _active_secrets(self) -> tuple[tuple[SecretRef, ...], tuple[str, ...]]:
        if self._secrets_provider is None:
            return self._static_secrets, self._cached_secret_values
        raw = self._secrets_provider()
        if isinstance(raw, tuple) and raw is self._cached_provider_raw:
            return self._cached_secrets, self._cached_secret_values
        refs = [
            item if isinstance(item, SecretRef) else SecretRef(name="secret", value=str(item))
            for item in (raw or ())
            if (item.value if isinstance(item, SecretRef) else item)
        ]
        if self._api_key_ref is not None:
            refs.append(self._api_key_ref)
        tup = tuple(refs)
        if tup != self._cached_secrets:
            self._cached_secrets = tup
            self._cached_secret_values = secret_values(tup)
        self._cached_provider_raw = raw if isinstance(raw, tuple) else None
        return self._cached_secrets, self._cached_secret_values

    @property
    def secrets(self) -> tuple[SecretRef, ...]:
        return self._active_secrets()[0]

    @property
    def _secret_values(self) -> tuple[str, ...]:
        return self._active_secrets()[1]

    def is_remote_ssh(self) -> bool:
        if self.telemetry_target.startswith("ssh:"):
            return True
        override = self.target_header()
        return bool(override and str(override[0]).startswith("SSH"))

    def persona_name(self) -> str:
        return "Muko Aoi" if self.is_remote_ssh() else "玲音"

    def _reply_error(self, key: str) -> str:
        return _REPLY_ERRORS.get(key, _REPLY_ERRORS["model_error"]).replace("玲音", self.persona_name())

    def ask(self, text: str) -> str:
        self.sync_session()
        name = self.persona_name()
        if self.question:
            return "上一问还在看。"
        if self.connection == "OFFLINE" and not self.worker_ready:
            return f"{name}离线。请检查 Companion 密钥和连接。"
        text = text.strip()
        if not text or len(text) > QUESTION_LIMIT:
            return f"请输入问题，最多 {QUESTION_LIMIT} 字。"
        self.question = text
        self.question_deadline = perf_counter() + self.config.question_timeout_seconds
        self.reply_wait_started = monotonic()
        self._schedule_reply_refresh()
        self.anchor = None
        self.log(text, speaker="You")
        self.changed.set()
        return f"已发给 {name}。" if self.is_remote_ssh() else "已发给玲音。"

    def _schedule_reply_refresh(self) -> None:
        try:
            self.reply_refresh = asyncio.get_running_loop().call_later(REPLY_TICK_SECONDS, self._refresh_waiting_reply)
        except RuntimeError:
            return

    def _refresh_waiting_reply(self) -> None:
        self.reply_refresh = None
        if self.question and self.reply_stamp is None:
            self.invalidate()
            self._schedule_reply_refresh()

    def _stop_reply_refresh(self) -> None:
        if self.reply_refresh is not None:
            self.reply_refresh.cancel()
            self.reply_refresh = None

    def chat_preview(self):
        if not self.question:
            return None
        if self.reply_stamp is None:
            return "·" * (1 + int((monotonic() - self.reply_wait_started) / REPLY_TICK_SECONDS) % 3), "Lain", None
        return self.reply_stamp, "Lain", self.reply_preview or None

    def _update_chat_preview(self, text: str) -> None:
        text = reply_text("".join(c for c in redact_diagnostic_text(text, self.secrets) if c.isprintable() or c == "\n"))
        if self.reply_stamp is None:
            if not text:
                return
            self.reply_stamp = datetime.now(self.timezone).strftime("%H:%M:%S")
            self._stop_reply_refresh()
        if text != self.reply_preview:
            self.reply_preview = text
            self.invalidate()

    def _clear_chat_reply(self):
        stamp = self.reply_stamp
        self.question = self.reply_stamp = None
        self.reply_preview = ""
        self._stop_reply_refresh()
        return stamp

    def log(self, message, speaker="Lain", *, stamp=None) -> None:
        self.log_sequence += 1
        limit = QUESTION_LIMIT if speaker == "You" else 1600
        if stamp is None:
            stamp = datetime.now(self.timezone).strftime("%Y-%m-%d %H:%M:%S" if speaker == "Status" else "%H:%M:%S")
        self.logs.append((stamp, speaker, "".join(c for c in str(message) if c.isprintable() or c in "\n\t")[:limit]))
        self.invalidate()

    def chat_history(self, question: str) -> list[tuple[str, str]]:
        remaining, history = CONVERSATION_LIMIT, []
        current = "".join(c for c in question if c.isprintable() or c in "\n\t")
        for _, role, msg in reversed(self.logs):
            if role not in ("You", "Lain"):
                continue
            if role == "You" and msg == current:
                current = None
                continue
            safe = redact_diagnostic_text(msg, self.secrets)
            remaining -= len(role) + 1
            if remaining <= 0:
                break
            if len(safe) > remaining:
                history.append((role, safe[: remaining - 1].rstrip() + "…"))
                break
            history.append((role, safe))
            remaining -= len(safe)
        return list(reversed(history))

    def sync_session(self) -> None:
        if (current := self.session()) == self.thread:
            return
        self.close_turn("unknown")
        self.pending.extend(self.timeline.pending)
        self.timeline, self.loaded, self.last_git, self.last_profile, self.thread = Timeline(current, self.window), False, None, None, current
        self.session_generation += 1
        if self.active_request is not None:
            self.active_request.cancel()
        for c in (self.call_cache, self.starts, self.errors, self.logs, self.behavior_queue, self.batches, self.service_history, self.pinned_keys):
            c.clear()
        self._clear_chat_reply()
        self.changed.clear()
        self.log_sequence += 1
        self.anchor, self.behavior, self.until, self.services = None, "idle", 0, ()
        self.run = self.turn = uuid4().hex
        self.turn_query = ""

    def close_call(self, obs, outcome, wall, tick, error="", exit_code=None) -> None:
        if obs.finished_at is not None:
            return
        obs.outcome, obs.finished_at, obs.error_category, obs.exit_code = outcome, wall, error, exit_code
        start = self.starts.pop((obs.run_id, obs.tool_call_id), None)
        obs.duration_ms = max(0, round((tick - start) * 1000)) if start is not None else None
        self.timeline.completed(obs)
        self.timeline.record("tool", asdict(obs), key=f"{obs.run_id}/{obs.tool_call_id}", stamp=wall, turn=obs.turn_id)
        if self.timeline.queue:
            self.changed.set()

    def close_turn(self, outcome, wall=None, tick=None) -> None:
        wall, tick = time() if wall is None else wall, monotonic() if tick is None else tick
        if self.turn_start is None and not self.calls:
            return
        tools = {}
        for obs in self.calls.values():
            if obs.outcome == "waiting" and outcome != "cancelled":
                continue
            self.close_call(obs, "cancelled" if outcome == "cancelled" else "unknown", wall, tick)
            row = tools.setdefault((obs.model_id, obs.reasoning_effort, obs.tool_name), dict(outcomes=Counter(), duration_ms=0))
            row["outcomes"][obs.outcome] += 1
            row["duration_ms"] += obs.duration_ms or 0
            known = row["outcomes"]["success"] + row["outcomes"]["failed"]
            row["success_pct"] = round(100 * row["outcomes"]["success"] / known, 2) if known else None
        summary = dict(
            turn=self.turn, run=self.run, query=self.turn_query, profile=self.turn_profile, outcome=outcome,
            duration_ms=max(0, round((tick - self.turn_start) * 1000)) if self.turn_start is not None else None,
            git=self.turn_git, resources=self.turn_metrics,
            tools=[dict(model=m, effort=e, tool=t, **d) for (m, e, t), d in tools.items()],
        )
        self.timeline.record("turn", summary, key=self.turn, stamp=wall, turn=self.turn)
        self.timeline.summaries.append(summary)
        self.calls.clear()
        self.turn_query, self.turn_start, self.turn_metrics, self.turn_git = "", None, [], []

    def target_header(self) -> tuple[str, str] | None:
        if self._target_header_provider is None:
            return None
        try:
            return self._target_header_provider()
        except Exception:  # noqa: BLE001
            return None

    def git_changed(self, summary) -> None:
        self.sync_session()
        value = {**asdict(summary), "target": self.telemetry_target} if self.telemetry_target != "local" else asdict(summary)
        if value != self.last_git:
            self.last_git = value
            self.timeline.sample("git", value, self.turn if self.turn_start is not None else "")
            if self.turn_start is not None:
                self.turn_git[:] = (self.turn_git[:1] + [value])[-2:]

    def event(self, event, model, effort="default", agent="main", wall=None, tick=None, turn_id=None) -> None:
        self.sync_session()
        wall, tick = time() if wall is None else wall, monotonic() if tick is None else tick
        kind, run = event.type, event.run_id or self.run
        identity = run, event.tool_call_id
        if kind in ("run_started", "turn_started"):
            if event.turn_id and (self.turn == event.turn_id or any(r["turn"] == event.turn_id for r in self.timeline.summaries)):
                return
            self.close_turn("unknown", wall, tick)
            self.run = event.run_id or uuid4().hex
            self.turn = event.turn_id or turn_id or self.run
            self.turn_query = redact_diagnostic_text(event.content or "", self.secrets)
            self.turn_start, self.turn_profile, self.last_profile = tick, (model, effort), (model, effort)
            self.turn_metrics, self.turn_git = [self.metrics], [self.last_git] if self.last_git else []
            self.timeline.record("run", dict(model=model, effort=effort, agent=agent, run=self.run, query=self.turn_query), key=self.turn, stamp=wall, turn=self.turn)
            self.batches.clear()
            self.queue_behavior("focused")
        elif kind in ("tool_started", "tool_resumed") and event.tool_call_id:
            if event.checkpoint_replay or identity in self.timeline.active or identity in self.timeline.finished:
                return
            if kind == "tool_resumed" and (resumed := self.resumable_call(event)) is not None:
                identity = resumed.run_id, resumed.tool_call_id
                resumed.outcome = "running"
                self.timeline.started(resumed)
                self.calls[identity], self.starts[identity] = resumed, tick
                self.cache_call(identity, call_arguments(event.arguments, self.secrets))
                self.invalidate()
                return
            name = clean(event.name)
            obs = ToolObservation(self.thread, self.turn, run, agent, model, effort, name, event.tool_call_id, wall, message_id=event.message_id, resumed_from_checkpoint=kind == "tool_resumed")
            series = self.timeline.series.get((model, effort, name))
            prev = series.last_failed if series else None
            details = call_arguments(event.arguments, self.secrets)
            if prev and prev.run_id == run and prev.turn_id == obs.turn_id and prev.agent_id == agent and 0 <= wall - prev.finished_at <= 60 and details.matches_arguments(self.call_cache.get((run, prev.tool_call_id), CallDetails())):
                obs.retry_of, obs.retry_basis = prev.tool_call_id, "matching_visible_arguments"
            self.calls[identity], self.starts[identity] = obs, tick
            self.cache_call(identity, details)
            self.timeline.started(obs)
            self.timeline.record("tool", asdict(obs), key=f"{run}/{obs.tool_call_id}", stamp=wall, turn=self.turn)
            if event.message_id:
                self.batches.setdefault(event.message_id, []).append(name)
            self.queue_behavior("observing")
        elif kind == "tool_completed" and event.tool_call_id:
            if identity in self.timeline.finished:
                return
            obs = self.timeline.active.get(identity) or self.resumable_call(event) or ToolObservation(
                self.thread, self.turn, run, agent, model, effort, clean(event.name) or "tool", event.tool_call_id, wall,
                message_id=event.message_id, resumed_from_checkpoint=bool(event.message_id),
            )
            if obs.finished_at is not None:
                return
            artifact = event.artifact if isinstance(event.artifact, dict) else {}
            code = artifact.get("exit_code")
            code = code if type(code) is int else None
            content = event.content or (event.result if isinstance(event.result, str) else "")
            outcome = result_status("completed", name=obs.tool_name, content=content, artifact=artifact, is_error=event.is_error or code not in (None, 0))
            identity = obs.run_id, obs.tool_call_id
            self.calls[identity] = obs
            details = call_result(self.call_cache.get(identity, CallDetails()), content, artifact, self.secrets, status=outcome)
            self.cache_call(identity, details)
            self.close_call(obs, outcome, wall, tick, category(content, code) if outcome == "failed" else "", code)
            if outcome == "failed":
                self.errors.append((obs.tool_name, clean(details.output_excerpt)))
        elif kind == "turn_completed":
            self.close_turn("completed", wall, tick)
        elif kind == "interaction_requested":
            pending = {c.get("toolCallId") for c in getattr(event.result, "pending_tool_calls", ())}
            for obs in self.timeline.active.values():
                if obs.run_id == run and (obs.tool_call_id in pending or (obs.tool_name == "request_human_input" and getattr(event.result, "status", None) == "waiting_human")):
                    obs.outcome = "waiting"
            self.queue_behavior("curious")
        elif kind in ("run_failed", "run_completed", "run_cancelled"):
            behavior = {"run_failed": "concerned", "run_completed": "relieved", "run_cancelled": "idle"}[kind]
            self.queue_behavior(behavior, temporary=behavior != "idle")
            self.close_turn(kind.removeprefix("run_"), wall, tick)
        self.invalidate()

    def resumable_call(self, event):
        pending = self.timeline.interrupted | {k: o for k, o in self.timeline.active.items() if o.outcome == "waiting" or (event.message_id and o.message_id == event.message_id)}
        matches = [o for o in pending.values() if o.tool_call_id == event.tool_call_id]
        if event.message_id:
            matches = [o for o in matches if o.message_id == event.message_id] or [o for o in matches if not o.message_id]
        return matches[0] if len(matches) == 1 else None

    def cache_call(self, identity, details) -> None:
        self.call_cache[identity] = details
        self.call_cache.move_to_end(identity)
        if len(self.call_cache) > CALL_CACHE_LIMIT:
            self.call_cache.popitem(last=False)

    def child_event(self, event, wall) -> None:
        session, run, turn = event["scope"]
        self.sync_session()
        if session != self.thread:
            return
        call, duration = event["tool_run_id"], event.get("elapsed_seconds", 0)
        if (run, call) in self.timeline.finished:
            return
        obs = ToolObservation(session, turn, run, event["agent"], event["model"], event["effort"], event["tool_name"], call, wall - duration)
        if event["phase"] == "tool_start":
            self.timeline.started(obs)
        else:
            obs.finished_at, obs.duration_ms, obs.exit_code = wall, round(duration * 1000), event.get("exit_code")
            obs.outcome = {"cancelled": "cancelled", "failed": "failed", "completed": "success"}.get(event["status"], "unknown")
            if obs.outcome == "failed":
                rec = event.get("error_category")
                obs.error_category = rec if isinstance(rec, str) and rec else category("", obs.exit_code)
            self.timeline.completed(obs)
            if turn == self.turn and self.turn_start is not None:
                self.calls[run, call] = obs
            else:
                for s in self.timeline.summaries:
                    if s["turn"] == turn:
                        s.setdefault("background_completions", []).append(asdict(obs))
                        self.timeline.record("turn", s.copy(), key=turn, turn=turn)
                        break
            if self.timeline.queue:
                self.changed.set()
        self.timeline.record("tool", asdict(obs), key=f"{run}/{call}", stamp=wall, turn=turn)
        self.invalidate()

    async def save_statistics(self, *, read=False) -> None:
        async with self.storage_lock:
            state = self.timeline
            if not self.loaded:
                if self.pending:
                    n = len(self.pending)
                    await asyncio.to_thread(transact, self.database, self.pending[:n])
                    del self.pending[:n]
                combined = await asyncio.to_thread(restore_session, self.database, state.session, self.window)
                if state is not self.timeline:
                    return
                combined.merge_live_events(state.pending)
                for obs in state.active.values():
                    combined.started(obs)
                self.timeline, state, self.loaded = combined, combined, True
                self.invalidate()
            self.pending.extend(state.pending)
            state.pending.clear()
            if len(self.pending) > MAX_PENDING_RECORDS:
                del self.pending[: len(self.pending) - MAX_PENDING_RECORDS]
            if not self.pending:
                return
            n, prune = len(self.pending), monotonic() >= self.next_prune
            await asyncio.to_thread(transact, self.database, self.pending[:n], None, prune)
            if prune:
                self.next_prune = monotonic() + 60
            del self.pending[:n]

    async def finish(self) -> None:
        self.close_turn("unknown")
        try:
            await self.save_statistics()
        except (OSError, sqlite3.Error):
            pass

    def active_icon_name(self) -> str:
        return icon_for_target(is_ssh=self.is_remote_ssh())

    def _service_matches_spec(self, row: Service, spec: str) -> bool:
        if not (s := spec.strip()):
            return False
        if s.isdigit():
            return row.pid == int(s) or row.host_pid == int(s)
        return s.lower() in row.name.lower() or s.lower() in row.key.lower()

    def _pin_key(self, service_key: str) -> None:
        if service_key in self.pinned_keys:
            self.pinned_keys.remove(service_key)
        self.pinned_keys.append(service_key)
        del self.pinned_keys[:-MAX_EXPANDED_SERVICES]
        self.invalidate()

    def toggle_expand(self, service_key: str) -> bool:
        if service_key in self.pinned_keys:
            self.pinned_keys.remove(service_key)
            self.invalidate()
            return False
        self._pin_key(service_key)
        return True

    def expanded_service_keys(self) -> tuple[str, ...]:
        present = {r.key for r in self.services}
        return tuple([k for k in self.pinned_keys if k in present][-MAX_EXPANDED_SERVICES:])

    def watch_target(self, spec: str) -> str:
        if not (clean_spec := spec.strip()):
            return "请指定 PID 或进程名，例如 /watch vllm 或 /watch 12345。"
        if matched := [r for r in self.services if self._service_matches_spec(r, clean_spec)]:
            t = matched[0]
            self._pin_key(t.key)
            return f"已展开 4 维监控：{t.name}（PID {t.pid}，当前已展开 {len(self.expanded_service_keys())}/{MAX_EXPANDED_SERVICES}）"
        for lst in (self.watches, self._pending_watch_pins):
            if clean_spec not in lst:
                lst.append(clean_spec)
        self._monitor_wakeup.set()
        self.invalidate()
        scope = self.telemetry_target.removeprefix("ssh:") if self.telemetry_target.startswith("ssh:") else "本机"
        return f"已添加外部进程监控 [{scope}]：{clean_spec}（命中后自动展开，最多同时展开 {MAX_EXPANDED_SERVICES} 个）"

    def unwatch_target(self, spec: str = "") -> str:
        clean_spec = spec.strip()
        if not clean_spec or clean_spec.lower() == "all":
            self.pinned_keys.clear()
            self.watches.clear()
            self._pending_watch_pins.clear()
            self._monitor_wakeup.set()
            self.invalidate()
            return "已清除所有展开卡片与外部进程监控规则。"
        low = clean_spec.lower()
        new_w = [w for w in self.watches if w.lower() != low]
        removed_watch = len(new_w) != len(self.watches)
        self.watches = new_w
        self._pending_watch_pins = [w for w in self._pending_watch_pins if w.lower() != low]
        unpinned = 0
        for row in self.services:
            if self._service_matches_spec(row, clean_spec) and row.key in self.pinned_keys:
                self.pinned_keys.remove(row.key)
                unpinned += 1
        if removed_watch or unpinned:
            self._monitor_wakeup.set()
            self.invalidate()
            parts = [*([f"折叠 {unpinned} 个服务"] if unpinned else []), *([f"移除外部规则 {clean_spec}"] if removed_watch else [])]
            return "已" + "并".join(parts) + "。"
        return f"未找到匹配的展开服务或监控规则：{clean_spec}"

    def watch_status_lines(self) -> list[str]:
        expanded = set(self.expanded_service_keys())
        scope = self.telemetry_target if self.telemetry_target.startswith("ssh:") else "local"
        lines = [f"Target: {scope} | Expanded: {len(expanded)}/{MAX_EXPANDED_SERVICES} | External watches: {', '.join(self.watches) if self.watches else 'none'}"]
        if not self.services:
            return [*lines, "No active or matched services."]
        for r in self.services:
            tag = "[PIN]" if r.key in expanded else "     "
            gpu = f"GPU:{r.gpu_pct if r.gpu_pct is not None else '…'}% VRAM:{format_bytes(r.vram_bytes)}" if (r.vram_bytes is not None or r.gpu_pct is not None) else "GPU:--"
            io = f"I/O:{format_rate(r.io_read_bps)}/{format_rate(r.io_write_bps)}" if (r.io_read_bps is not None or r.io_write_bps is not None) else "I/O:--"
            ports = (" " + " ".join(f":{p}" for p in r.ports)) if r.ports else ""
            lines.append(f"{tag} {r.name}{f'×{r.proc_count}' if r.proc_count > 1 else ''}{' [ext]' if r.external else ''} (PID {r.pid}{ports})  CPU:{f'{r.cpu_pct:.0f}%' if r.cpu_pct is not None else '…'}  {gpu}  RAM:{format_bytes(r.ram_bytes)}  {io}")
        return lines

    def _record_service_history(self, current: tuple[Service, ...]) -> None:
        present = {r.key for r in current}
        for stale in [k for k in self.service_history if k not in present]:
            del self.service_history[stale]
        for r in current:
            hist = self.service_history.setdefault(r.key, deque(maxlen=SERVICE_HISTORY_LEN))
            gpu = float(r.gpu_pct) if r.gpu_pct is not None else (min(100.0, 100.0 * r.vram_bytes / r.vram_total_bytes) if (r.vram_bytes is not None and r.vram_total_bytes) else None)
            io = ((r.io_read_bps or 0.0) + (r.io_write_bps or 0.0)) if (r.io_read_bps is not None or r.io_write_bps is not None) else None
            hist.append((r.cpu_pct, gpu, io))
        if self._pending_watch_pins and current:
            rem = []
            for spec in self._pending_watch_pins:
                if (m := next((r for r in current if self._service_matches_spec(r, spec)), None)) is not None:
                    self._pin_key(m.key)
                else:
                    rem.append(spec)
            self._pending_watch_pins = rem

    def _apply_services_update(self, current: tuple[Service, ...], *, target_key: str, prev_target: str, prev_connected: bool) -> None:
        old = self.services
        self.services = current
        self._record_service_history(current)
        is_remote, alias = target_key.startswith("ssh:"), target_key.removeprefix("ssh:")
        payload = dict(target=target_key, items=[(r.name, r.pid) for r in current]) if is_remote else [(r.name, r.pid) for r in current]
        if prev_target != target_key:
            self.pinned_keys = [k for k in self.pinned_keys if any(r.key == k for r in current)]
            self.timeline.sample("services", payload, self.turn if self.turn_start is not None else "")
            return
        if tuple((r.key, r.name, r.pid, r.ports) for r in current) == tuple((r.key, r.name, r.pid, r.ports) for r in old):
            return
        old_by_key = {r.key: r for r in old}
        tag = f" [{alias}]" if is_remote else ""
        for r in current:
            if old_by_key.pop(r.key, None) is None:
                self.log((f"开始监控外部进程{tag}" if r.external else f"远程服务已启动{tag}" if is_remote else "服务已启动") + f"：{r.name}（PID {r.pid}）", "Status")
        if prev_connected:
            for r in old_by_key.values():
                self.log((f"外部监控进程已退出{tag}" if r.external else f"远程服务已停止{tag}" if is_remote else "服务已停止") + f"：{r.name}（PID {r.pid}）", "Status")
        self.timeline.sample("services", payload, self.turn if self.turn_start is not None else "")

    async def _wait_monitor(self, seconds: float) -> None:
        if self._monitor_wakeup.is_set():
            self._monitor_wakeup.clear()
            return
        st, wt = asyncio.create_task(asyncio.sleep(seconds)), asyncio.create_task(self._monitor_wakeup.wait())
        try:
            done, pending = await asyncio.wait((st, wt), return_when=asyncio.FIRST_COMPLETED)
            self._monitor_wakeup.clear()
            for t in pending:
                t.cancel()
            await asyncio.gather(*pending, return_exceptions=True)
            if st in done and st.cancelled():
                raise asyncio.CancelledError
            for t in done:
                if not t.cancelled() and (exc := t.exception()) is not None:
                    raise exc
        finally:
            for t in (st, wt):
                if not t.done():
                    t.cancel()

    async def monitor(self) -> None:
        sampler = Resources(self.workspace)
        while True:
            self.sync_session()
            self._advance_behavior()
            try:
                await self.save_statistics()
            except (OSError, sqlite3.Error):
                pass
            if self.last_profile != (profile := self.profile()):
                self.timeline.sample("profile", profile, self.turn if self.turn_start is not None else "")
                self.last_profile = profile
            prev_target, prev_connected, watches = self.telemetry_target, self.telemetry_connected, tuple(self.watches)
            gen = self.session_generation
            remote_result = None
            if self._telemetry_provider is not None:
                try:
                    remote_result = await asyncio.to_thread(self._telemetry_provider, watches)
                except TypeError:
                    try:
                        remote_result = await asyncio.to_thread(self._telemetry_provider)
                    except Exception:  # noqa: BLE001
                        remote_result = None
                except Exception:  # noqa: BLE001
                    remote_result = None
            self.sync_session()
            if self.session_generation != gen:
                continue
            if remote_result is not None:
                target_key, snap = remote_result
                alias = target_key.removeprefix("ssh:")
                self.telemetry_target = target_key
                if getattr(snap, "busy", False):
                    self.invalidate()
                    await self._wait_monitor(2)
                    continue
                if not getattr(snap, "connected", True):
                    self.telemetry_connected = False
                    if prev_target != target_key:
                        self.services, self.metrics = (), (None, None, None, None)
                        self.service_history.clear()
                    if prev_connected or prev_target != target_key:
                        self.log(f"SSH 连接已断开（{alias}），远端监控暂停。", "Status")
                    self.invalidate()
                    await self._wait_monitor(3)
                    continue
                if prev_target == target_key and not prev_connected:
                    self.log(f"SSH 连接已恢复（{alias}）。", "Status")
                self.telemetry_connected, self.metrics = True, snap.metrics
                self.timeline.sample("resources", dict(percent=self.metrics, disk_bytes=snap.disk_bytes, target=target_key), self.turn if self.turn_start is not None else "")
                if self.turn_start is not None:
                    self.turn_metrics[:] = self.turn_metrics[:1] + [self.metrics]
                self._apply_services_update(snap.services, target_key=target_key, prev_target=prev_target, prev_connected=prev_connected)
                self.invalidate()
                await self._wait_monitor(2)
                continue
            metrics = await asyncio.to_thread(sampler.sample)
            self.sync_session()
            if self.session_generation != gen:
                continue
            self.telemetry_target, self.telemetry_connected = "local", True
            self.metrics = metrics
            self.timeline.sample("resources", dict(percent=self.metrics, disk_bytes=sampler.disk_bytes), self.turn if self.turn_start is not None else "")
            if self.turn_start is not None:
                self.turn_metrics[:] = self.turn_metrics[:1] + [self.metrics]
            try:
                current = await asyncio.to_thread(self._service_monitor.sample, watches)
            except OSError:
                current = self.services
            self.sync_session()
            if self.session_generation != gen:
                continue
            self._apply_services_update(current, target_key="local", prev_target=prev_target, prev_connected=prev_connected)
            self.invalidate()
            await self._wait_monitor(2)

    def queue_behavior(self, behavior: str, *, temporary: bool = False) -> None:
        self.behavior, self.until = behavior, monotonic() + 4.8 if temporary else 0
        self.behavior_queue.clear()

    def _advance_behavior(self) -> bool:
        if self.behavior_queue:
            self.behavior, tmp = self.behavior_queue.popleft()
            self.until = monotonic() + 4.8 if tmp else 0
            return True
        if self.until and monotonic() >= self.until:
            self.behavior, self.until = "idle", 0
            return True
        return False

    def session_evidence(self, kind: str, *, tool_name=None, turn_id=None):
        state = self.timeline
        sel = lambda name, turn: (not tool_name or name == tool_name) and (not turn_id or turn == turn_id)  # noqa: E731
        if kind == "statistics" and not turn_id:
            rows = [dict(model=m, effort=e, tool=t, **s.statistics()) for (m, e, t), s in state.series.items() if (m, e) == self.profile() and sel(t, None)]
            return dict(overall=state.overall.statistics() if not tool_name else None, current_profile=self.profile(), records=sorted(rows, key=lambda r: r["counts"].get("failed", 0), reverse=True))
        if kind == "turns":
            return [
                dict(turn_id=s["turn"], query=s.get("query", ""), outcome=s["outcome"], duration_ms=s["duration_ms"])
                for s in state.summaries
                if (not turn_id or turn_id == s["turn"]) and (not tool_name or any(r["tool"] == tool_name for r in s.get("tools") or ()))
            ]
        obs = observation_views(state, cache=self.call_cache)
        if kind == "retries":
            return [
                dict(
                    **r,
                    previous_status=prior.status if prior else None,
                    previous_category=prior.error_category if prior else None,
                )
                for r in state.retries
                if sel(r["tool"], r["turn_id"])
                for prior in (obs.get((r["run_id"], r["previous"])),)
            ]
        calls = [r for r in sorted(obs.values(), key=lambda r: r.started_at or 0) if sel(r.name, r.turn_id)]
        if kind == "statistics":
            counts: dict[str, Counter] = {}
            for r in calls:
                counts.setdefault(r.name, Counter())[r.status] += 1
            return dict(records=[dict(tool=n, counts=dict(v)) for n, v in counts.items()], evidence_window="retained_calls")
        prior_cats, records = {}, []
        for call in calls:
            if kind == "failures" and call.status != "failed":
                continue
            row = call.row()
            if call.status == "failed":
                if (prev := prior_cats.get((call.turn_id, call.name))) is not None and prev != call.error_category:
                    row["previous_error_category"] = prev
                prior_cats[(call.turn_id, call.name)] = call.error_category
            records.append(row)
        return records

    def chat_tool_evidence(self, question: str) -> list[dict]:
        mentioned = set(re.findall(r"[a-z0-9_]+(?:[.-][a-z0-9_]+)*", question.casefold()))
        relevant = [r for r in self.session_evidence("failures") if r["name"].casefold() in mentioned]
        return [{k: r[k] for k in ("name", "run_id", "turn_id", "tool_call_id", "error_category")} for r in relevant[-4:]]

    async def host_query(self, kind, args) -> str:
        self.sync_session()
        thread, generation, budget = self.thread, self.session_generation, QueryBudget(self.config.rpc_timeout_seconds)
        try:
            async with asyncio.timeout(self.config.rpc_timeout_seconds):
                result = await self._host_query(kind, args, thread, budget)
            if self.session() != thread or generation != self.session_generation:
                result = diagnostic_error("request_expired", "The active session changed.")
        except TimeoutError:
            result = diagnostic_error("tool_timeout", "Host read-only query timed out.")
        except (OSError, ValueError, TypeError, sqlite3.Error):
            result = diagnostic_error("query_failed", "Host read-only query failed.")
        finally:
            budget.cancelled.set()
        return result if isinstance(result, str) else format_inspect_response(result)

    async def _host_query(self, kind, args, thread, budget):
        if not isinstance(kind, str) or not isinstance(args, dict):
            return diagnostic_error("invalid_query", "Query arguments must be an object.")
        if kind == "inspect_current_session":
            if self.inspect_session is None:
                return diagnostic_error("inspector_unavailable", "Session inspector unavailable.")
            inspect = self.inspect_session(
                view=str(args.get("view") or "recent_tools"), tool_call_id=args.get("tool_call_id"),
                run_id=args.get("run_id"), limit=args.get("limit", 10), status=args.get("status"), order=args.get("order", "asc"),
            )
            return await asyncio.to_thread(inspect, budget)
        if kind in ("timeline", "git"):
            now = time()
            raw_end = args.get("end")
            raw_start = args.get("start")
            if raw_end is None:
                end = now
            else:
                if isinstance(raw_end, bool):
                    return diagnostic_error("invalid_query", "Query timestamp must be numeric.")
                end_val = float(raw_end)
                if not math.isfinite(end_val):
                    return diagnostic_error("invalid_query", "Query timestamp must be finite.")
                end = min(end_val, now)
            if raw_start is None:
                start = end - 14 * 86400
            else:
                if isinstance(raw_start, bool):
                    return diagnostic_error("invalid_query", "Query timestamp must be numeric.")
                start_val = float(raw_start)
                if not math.isfinite(start_val):
                    return diagnostic_error("invalid_query", "Query timestamp must be finite.")
                start = max(start_val, end - 14 * 86400)
            if start > end:
                return diagnostic_error("invalid_query", "Query start must not exceed end.")
            raw_limit = args.get("limit")
            if raw_limit is None:
                limit = 16
            else:
                if isinstance(raw_limit, bool):
                    return diagnostic_error("invalid_query", "Query limit must be an integer.")
                limit_val = int(raw_limit)
                if limit_val <= 0:
                    return diagnostic_error("invalid_query", "Query limit must be positive.")
                limit = min(20, limit_val)
            return await asyncio.to_thread(
                timeline_window, self.database, thread, kind, start, end, budget,
                tool_name=args.get("tool_name"), turn_id=args.get("turn_id"),
                event_type=args.get("event_type"), limit=limit,
            )
        if kind in ("search", "files"):
            remote_repo = self._remote_repository_provider() if self._remote_repository_provider else None
            term, directory = str(args.get("term", ""))[:160], str(args.get("directory") or "")
            if remote_repo is not None:
                return await asyncio.to_thread(remote_repo.remote_repository_search, term, directory=directory, paths_only=kind == "files", secrets=self.secrets)
            return await asyncio.to_thread(self.repository.search, term, directory=directory, paths_only=kind == "files", budget=budget)
        if kind == "read":
            remote_repo = self._remote_repository_provider() if self._remote_repository_provider else None
            raw_start = args.get("start", 1)
            raw_limit = args.get("limit")
            if isinstance(raw_start, bool) or (raw_limit is not None and isinstance(raw_limit, bool)):
                return diagnostic_error("invalid_query", "Query line range must be integer.")
            start_line = max(1, int(raw_start))
            limit_lines = self.config.source_read_lines if raw_limit is None else min(self.config.source_read_lines, int(raw_limit))
            if limit_lines <= 0:
                return diagnostic_error("invalid_query", "Query limit must be positive.")
            path = str(args.get("path", ""))[:512]
            if remote_repo is not None:
                return await asyncio.to_thread(remote_repo.remote_repository_read, path, start_line, limit_lines, secrets=self.secrets)
            return await asyncio.to_thread(self.repository.read, path, start_line, limit_lines, budget=budget)
        if kind not in {"statistics", "failures", "retries", "sequence", "turns"}:
            return diagnostic_error("unknown_tool", "Unknown host query.")
        raw_limit = args.get("limit")
        if raw_limit is None:
            limit = 10
        else:
            if isinstance(raw_limit, bool):
                return diagnostic_error("invalid_query", "Query limit must be an integer.")
            limit_val = int(raw_limit)
            if limit_val <= 0:
                return diagnostic_error("invalid_query", "Query limit must be positive.")
            limit = min(20, limit_val)
        ev = self.session_evidence(kind, tool_name=args.get("tool_name"), turn_id=args.get("turn_id"))
        if isinstance(ev, list):
            resp = {"records": ev[-limit:], "order": "asc", "truncated": len(ev) > limit}
            if kind in {"failures", "retries", "sequence"}:
                resp["detail_view"] = "inspect_current_session(view=tool_detail, tool_call_id, run_id)"
            return resp
        return {**ev, "records": ev["records"][:limit], "truncated": len(ev["records"]) > limit}

    async def observe(self) -> None:
        failures = 0
        while failures < 3:
            if failures:
                await asyncio.sleep(2 ** (failures - 1))
            try:
                status = await self.worker_session()
            except (OSError, ValueError, TimeoutError, sqlite3.Error, asyncio.LimitOverrunError):
                self.log(f"{self.persona_name()}的连接中断了。", "Status")
                status = None
            if status in ("no key", "prompt error"):
                return
            failures = 0 if status in ("request_expired", "request_timeout") else failures + 1
        self.log(f"{self.persona_name()}离线，本地监测继续。", "Status")

    async def _exchange(self, process, identity, snapshot, current):
        async def _send(payload):
            process.stdin.write(json.dumps(dict(**identity, **payload), ensure_ascii=False).encode() + b"\n")
            await process.stdin.drain()

        if self.execute_environment is not None and (env := await asyncio.to_thread(self.execute_environment)):
            snapshot["execute_environment"] = env
        await _send({"snapshot": snapshot})
        is_question = "question" in snapshot
        while True:
            reply = json.loads(await process.stdout.readline())
            if any(reply.get(k) != v for k, v in identity.items()):
                raise ValueError("mismatched companion response")
            if "partial" in reply:
                if is_question and current() and isinstance(reply["partial"], str):
                    self._update_chat_preview(reply["partial"])
                continue
            if "query" not in reply:
                return reply
            data = diagnostic_error("request_expired", "The active session changed.")
            if current():
                data = (await self.host_query(reply["query"], reply.get("args") or {})) if is_question else diagnostic_error("forbidden_tool", "Observation cannot query the host.")
            if not current():
                data = diagnostic_error("request_expired", "The active session changed.")
            await _send(dict(query_id=reply.get("query_id"), data=data if isinstance(data, str) else format_inspect_response(data)))

    async def worker_session(self):
        process, restart = None, False
        spawn = asyncio.create_task(
            start_worker(self.config_dir, self.config, self.api_key, trust_env=True)
            if self._trust_env else start_worker(self.config_dir, self.config, self.api_key)
        )
        try:
            process = await asyncio.shield(spawn)
            hello = json.loads(await asyncio.wait_for(process.stdout.readline(), 30))
            if hello.get("status") == "no key":
                self.log("未配置 Companion 密钥，本地监测继续。", "Status")
                self._clear_chat_reply()
                return "no key"
            if hello.get("status") == "prompt error":
                self.log(f"无法读取{self.persona_name()}提示词：{clean(hello.get('path', ''))}。", "Status")
                self._clear_chat_reply()
                return "prompt error"
            if hello.get("status") != "ready":
                raise ValueError("worker unavailable")
            self.worker_ready, self.connection = True, "CONNECTED"
            while True:
                self.sync_session()
                if not self.question:
                    self.changed.clear()
                    try:
                        await asyncio.wait_for(self.changed.wait(), 1)
                    except TimeoutError:
                        if process.returncode is not None:
                            return
                    continue
                question, state, generation = self.question, self.timeline, self.session_generation
                snapshot = dict(
                    question=redact_diagnostic_text(question, self.secrets), snapshot_version=state.version,
                    profile=self.profile(), tool_evidence=self.chat_tool_evidence(question),
                    recent_errors=list(self.errors), latest_review=self.session_evidence("turns")[-1:],
                    conversation=self.chat_history(question),
                    host_metrics=dict(target=self.telemetry_target, connected=self.telemetry_connected, cpu=self.metrics[0], gpu=self.metrics[1], ram=self.metrics[2], disk=self.metrics[3]),
                )
                if self.services:
                    snapshot["services"] = [
                        dict(
                            name=r.name, pid=r.pid, target=r.target, external=r.external, proc_count=r.proc_count,
                            ports=list(r.ports), cpu_pct=r.cpu_pct, gpu_pct=r.gpu_pct,
                            vram=(f"{format_bytes(r.vram_bytes)}/{format_bytes(r.vram_total_bytes)}" if r.vram_bytes is not None and r.vram_total_bytes else (format_bytes(r.vram_bytes) if r.vram_bytes is not None else None)),
                            ram=format_bytes(r.ram_bytes) if r.ram_bytes is not None else None, ram_pct=r.ram_pct,
                            io_read_bps=format_rate(r.io_read_bps) if r.io_read_bps is not None else None,
                            io_write_bps=format_rate(r.io_write_bps) if r.io_write_bps is not None else None,
                        )
                        for r in self.services[:8]
                    ]
                self.request_version += 1
                identity = dict(session=self.thread, seq=self.request_version, token=uuid4().hex)
                current = lambda: self.session() == identity["session"] and generation == self.session_generation  # noqa: E731
                timeout = max(0, self.question_deadline - perf_counter()) if question else self.config.question_timeout_seconds
                self.active_request = asyncio.create_task(self._exchange(process, identity, snapshot, current))
                try:
                    async with asyncio.timeout(timeout):
                        reply = await self.active_request
                except TimeoutError:
                    if current() and question:
                        self._clear_chat_reply()
                        self.log(self._reply_error("request_timeout"), "Status")
                    restart = True
                    return "request_timeout"
                except asyncio.CancelledError:
                    if asyncio.current_task().cancelling():
                        raise
                    restart = True
                    return "request_expired"
                finally:
                    self.active_request = None
                self.sync_session()
                if not current():
                    continue
                stamp = self._clear_chat_reply()
                if reply.get("status") == "ok":
                    self.log(reply_text(redact_diagnostic_text(str(reply.get("message") or ""), self.secrets)), stamp=stamp)
                else:
                    self.log(self._reply_error(reply.get("status")), "Status")
        finally:
            if not restart:
                if self.question:
                    self.log(f"{self.persona_name()}的 IPC 连接中断了。", "Status")
                self._clear_chat_reply()
            self.worker_ready, self.connection = False, ("STARTING" if restart else "OFFLINE")
            if process is None and not spawn.cancelled():
                try:
                    process = await asyncio.shield(spawn)
                except (OSError, asyncio.CancelledError):
                    pass
            if process is not None and process.returncode is None:
                try:
                    process.terminate()
                except ProcessLookupError:
                    pass
                try:
                    await asyncio.shield(asyncio.wait_for(process.wait(), 1))
                except (TimeoutError, asyncio.CancelledError):
                    try:
                        process.kill()
                    except ProcessLookupError:
                        pass
                    try:
                        await asyncio.shield(asyncio.wait_for(process.wait(), 1))
                    except (TimeoutError, asyncio.CancelledError):
                        pass
