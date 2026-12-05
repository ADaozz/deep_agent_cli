"""Presentation state and lifecycle-owned work for the right-hand panel."""

import asyncio
from collections import OrderedDict, deque
from datetime import datetime
from dataclasses import asdict
from collections import Counter
from hashlib import sha256
import json
import os
from pathlib import Path
import re
import sqlite3
import sys
from time import monotonic, perf_counter, time
from uuid import uuid4

from agent.companion import STATES
from agent.companion.config import CompanionConfig
from agent.companion.diagnostic_io import QueryBudget
from agent.companion.timeline import (
    Timeline,
    ToolObservation,
    category,
    restore_session,
    timeline_window,
    transact,
)
from agent.companion.repository import Repository
from agent.companion.redaction import redact_diagnostic_text
from agent.companion.session_inspector import (
    CALL_CACHE_LIMIT, CallDetails, call_arguments, call_result, diagnostic_error, format_inspect_response,
    observation_views, result_status,
)
from agent.companion.diagnosis import reply_text
from agent.companion.monitor import Resources, Service, ServiceMonitor, format_bytes, format_rate
from agent.companion.pixel_icon import icon_for_target


REPLY_TICK_SECONDS = 0.25
QUESTION_LIMIT = 4000
CONVERSATION_LIMIT = 4000
MAX_EXPANDED_SERVICES = 2
SERVICE_HISTORY_LEN = 16
_REPLY_ERRORS = {
    "request_timeout": "这次问答已超时，可以重新提问。",
    "model_timeout": "模型响应超时，可以重新提问。",
    "model_connection_error": "无法连接玲音的模型，可以重新提问。",
    "model_error": "玲音的模型请求出错，可以重新提问。",
    "recursion_limit": "玲音达到本轮工具调用上限，可以缩小问题范围再问。",
    "ipc_error": "玲音的进程通信出错，可以重新提问。",
}


def clean(value):
    return "".join(c for c in str(value)[:512] if c.isprintable())[:240]


from agent.core.http_env import HTTP_ENV_VARS

COMPANION_IPC_LIMIT = 4 * 1024 * 1024
MAX_PENDING_RECORDS = 4096


async def start_worker(config_dir, config: CompanionConfig, api_key=None, *, trust_env: bool = False):
    # Isolated Python ignores user site packages and PYTHONPATH. Inject only
    # the install root so the same entry point also works in a source checkout.
    root = str(Path(__file__).resolve().parents[2])
    bootstrap = (
        "import runpy,sys;sys.path.insert(0,sys.argv.pop(1));"
        "runpy.run_module('agent.companion.worker',run_name='__main__')"
    )
    allowed = ("HOME", "PATH", "LANG") + (HTTP_ENV_VARS if trust_env else ())
    env = {k: os.environ[k] for k in allowed if k in os.environ}
    if trust_env:
        env["DEEP_AGENT_TRUST_ENV"] = "1"
    if api_key:
        env["DEEPSEEK_API_KEY"] = api_key
    return await asyncio.create_subprocess_exec(
        sys.executable,
        "-I",
        "-B",
        "-c",
        bootstrap,
        root,
        str(config_dir),
        str(config.persona_prompt),
        str(config.chat_prompt),
        str(config.rpc_timeout_seconds),
        str(config.question_timeout_seconds),
        env=env,
        limit=COMPANION_IPC_LIMIT,
        stdin=asyncio.subprocess.PIPE,
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.DEVNULL,
    )


class Companion:
    def __init__(
        self,
        *,
        workspace,
        config_dir,
        session,
        geometry,
        invalidate,
        timezone,
        protected=(),
        secrets=(),
        api_key=None,
        profile=None,
        window=None,
        execute_environment=None,
        config: CompanionConfig | None = None,
        inspect_session=None,
        is_resizing=None,
        telemetry_provider=None,
        target_header_provider=None,
        remote_repository_provider=None,
        trust_env: bool = False,
    ):
        self.workspace = workspace.resolve()
        self.protected = (config_dir, *protected)
        self.api_key = api_key
        self._trust_env = bool(trust_env)
        from agent.redaction import SecretRef, secret_values

        refs: list[SecretRef] = []
        for item in secrets:
            if isinstance(item, SecretRef):
                if item.value:
                    refs.append(item)
            elif item:
                refs.append(SecretRef(name="secret", value=str(item)))
        if api_key:
            refs.append(SecretRef(name="llm.models.deepseek.api_key", value=str(api_key)))
        self.secrets = tuple(refs)
        self._secret_values = secret_values(self.secrets)
        self.repository = Repository(self.workspace, self.protected, self.secrets)
        self.inspect_session = inspect_session
        self.worker_ready = False
        self.question = None
        self.question_deadline = 0.0
        self.active_request: asyncio.Task | None = None
        self.reply_stamp = None
        self.reply_preview = ""
        self.reply_wait_started = 0.0
        self.reply_refresh = None
        self.errors = deque(maxlen=10)
        self.session_generation = 0
        self.session = session
        self.geometry = geometry
        self.invalidate = invalidate
        self.timezone = timezone
        self.execute_environment = execute_environment
        self._is_resizing = is_resizing or (lambda: False)
        self._telemetry_provider = telemetry_provider
        self._target_header_provider = target_header_provider
        self._remote_repository_provider = remote_repository_provider
        self.telemetry_target = "local"
        self.telemetry_connected = True
        workspace_id = sha256(os.fsencode(workspace.resolve())).hexdigest()[:24]
        self.config_dir = config_dir
        self.config = config or CompanionConfig()
        self.database = config_dir / "companion" / (workspace_id + ".sqlite3")
        self.thread = session()
        self.run = uuid4().hex
        self.profile = profile or (lambda: ("fixed model", "default"))
        try:
            self.window = max(
                1, min(500, int(window or os.getenv("LAIN_FAILURE_WINDOW", "20")))
            )
        except ValueError:
            self.window = 20
        self.timeline = Timeline(self.thread, self.window)
        self.loaded = False
        self.next_prune = 0
        self.starts = {}
        self.turn = self.run
        self.turn_query = ""
        self.turn_start = None
        self.turn_profile = self.profile()
        self.last_profile = None
        self.turn_metrics = []
        self.turn_git = []
        self.last_git = None
        self.request_version = 0
        self.calls = {}
        self.call_cache = OrderedDict()
        self.pending = []
        self.storage_lock = asyncio.Lock()
        self.batches = {}
        self.behavior = "idle"
        self.until = 0
        self.behavior_queue: deque[tuple[str, bool]] = deque()
        self.connection = "STARTING"
        self.metrics = (None, None, None, None)
        self.services: tuple[Service, ...] = ()
        self.watches: list[str] = []
        self.pinned_keys: list[str] = []
        self._pending_watch_pins: list[str] = []
        self.service_history: dict[str, deque[tuple[float | None, float | None, float | None]]] = {}
        self._service_monitor = ServiceMonitor()
        self._monitor_wakeup = asyncio.Event()
        self.logs = deque(maxlen=240)
        self.log_sequence = 0
        self.anchor = None
        self.changed = asyncio.Event()
        if "COMPANION_DEEPSEEK_API_KEY" in os.environ or (config_dir / "companion.key").exists():
            import warnings
            warnings.warn("旧 Companion 凭据已停用，请配置 llm.models.deepseek.api_key", UserWarning, stacklevel=2)

    def is_remote_ssh(self) -> bool:
        if self.telemetry_target.startswith("ssh:"):
            return True
        override = self.target_header()
        return bool(override and str(override[0]).startswith("SSH"))

    def persona_name(self) -> str:
        return "Muko Aoi" if self.is_remote_ssh() else "玲音"

    def _reply_error(self, key: str) -> str:
        msg = _REPLY_ERRORS.get(key, _REPLY_ERRORS["model_error"])
        return msg.replace("玲音", self.persona_name())

    def ask(self, text):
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

    def _schedule_reply_refresh(self):
        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            return
        self.reply_refresh = loop.call_later(REPLY_TICK_SECONDS, self._refresh_waiting_reply)

    def _refresh_waiting_reply(self):
        self.reply_refresh = None
        if self.question and self.reply_stamp is None:
            self.invalidate()
            self._schedule_reply_refresh()

    def _stop_reply_refresh(self):
        if self.reply_refresh is not None:
            self.reply_refresh.cancel()
            self.reply_refresh = None

    def chat_preview(self):
        if not self.question:
            return None
        if self.reply_stamp is None:
            ticks = int((monotonic() - self.reply_wait_started) / REPLY_TICK_SECONDS)
            return "·" * (1 + ticks % 3), "Lain", None
        return self.reply_stamp, "Lain", self.reply_preview or None

    def _update_chat_preview(self, text):
        text = redact_diagnostic_text(text, self.secrets)
        text = reply_text("".join(c for c in text if c.isprintable() or c == "\n"))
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

    def log(self, message, speaker="Lain", *, stamp=None):
        self.log_sequence += 1
        limit = QUESTION_LIMIT if speaker == "You" else 1600
        if stamp is None:
            now = datetime.now(self.timezone)
            # Status uses full wall time for app-log style rows in the panel.
            stamp = now.strftime("%Y-%m-%d %H:%M:%S" if speaker == "Status" else "%H:%M:%S")
        self.logs.append(
            (
                stamp,
                speaker,
                "".join(c for c in str(message) if c.isprintable() or c in "\n\t")[:limit],
            )
        )
        self.invalidate()

    def chat_history(self, question):
        remaining = CONVERSATION_LIMIT
        history = []
        current = "".join(c for c in question if c.isprintable() or c in "\n\t")
        for _, role, message in reversed(self.logs):
            if role not in ("You", "Lain"):
                continue
            if role == "You" and message == current:
                current = None
                continue
            safe = redact_diagnostic_text(message, self.secrets)
            remaining -= len(role) + 1
            if remaining <= 0:
                break
            if len(safe) > remaining:
                history.append((role, safe[:remaining - 1].rstrip() + "…"))
                break
            history.append((role, safe))
            remaining -= len(safe)
        return list(reversed(history))

    def sync_session(self):
        current = self.session()
        if current != self.thread:
            self.close_turn("unknown")
            self.pending.extend(self.timeline.pending)
            self.timeline = Timeline(current, self.window)
            self.loaded = False
            self.last_git = None
            self.last_profile = None
            self.thread = current
            self.session_generation += 1
            if self.active_request is not None:
                self.active_request.cancel()
            self.call_cache.clear()
            self.starts.clear()
            self.errors.clear()
            self._clear_chat_reply()
            self.changed.clear()
            self.logs.clear()
            self.log_sequence += 1
            self.anchor = None
            self.behavior = "idle"
            self.until = 0
            self.behavior_queue.clear()
            self.batches.clear()
            self.run = uuid4().hex
            self.turn = self.run
            self.turn_query = ""
            self.services = ()
            self.service_history.clear()
            self.pinned_keys.clear()

    def close_call(self, obs, outcome, wall, tick, error="", exit_code=None):
        if obs.finished_at is not None:
            return
        obs.outcome = outcome
        obs.finished_at = wall
        start = self.starts.pop((obs.run_id, obs.tool_call_id), None)
        obs.duration_ms = (
            max(0, round((tick - start) * 1000)) if start is not None else None
        )
        obs.error_category = error
        obs.exit_code = exit_code
        self.timeline.completed(obs)
        self.timeline.record(
            "tool",
            asdict(obs),
            key=obs.run_id + "/" + obs.tool_call_id,
            stamp=wall,
            turn=obs.turn_id,
        )
        if self.timeline.queue:
            self.changed.set()

    def close_turn(self, outcome, wall=None, tick=None):
        wall = time() if wall is None else wall
        tick = monotonic() if tick is None else tick
        if self.turn_start is None and not self.calls:
            return
        tools = {}
        for obs in self.calls.values():
            if obs.outcome == "waiting" and outcome != "cancelled":
                continue
            self.close_call(
                obs, "cancelled" if outcome == "cancelled" else "unknown", wall, tick
            )
            key = (obs.model_id, obs.reasoning_effort, obs.tool_name)
            row = tools.setdefault(key, dict(outcomes=Counter(), duration_ms=0))
            row["outcomes"][obs.outcome] += 1
            row["duration_ms"] += obs.duration_ms or 0
            known = row["outcomes"]["success"] + row["outcomes"]["failed"]
            row["success_pct"] = (
                round(100 * row["outcomes"]["success"] / known, 2) if known else None
            )
        elapsed = (
            max(0, round((tick - self.turn_start) * 1000))
            if self.turn_start is not None
            else None
        )
        summary = dict(
            turn=self.turn,
            run=self.run,
            query=self.turn_query,
            profile=self.turn_profile,
            outcome=outcome,
            duration_ms=elapsed,
            git=self.turn_git,
            resources=self.turn_metrics,
            tools=[
                dict(model=m, effort=e, tool=t, **d)
                for (m, e, t), d in tools.items()
            ],
        )
        self.timeline.record("turn", summary, key=self.turn, stamp=wall, turn=self.turn)
        self.timeline.summaries.append(summary)
        self.calls.clear()
        self.turn_query = ""
        self.turn_start = None
        self.turn_metrics = []
        self.turn_git = []

    def target_header(self) -> tuple[str, str] | None:
        """Dynamic (runtime, distribution) override when monitoring a remote SSH target."""
        if self._target_header_provider is None:
            return None
        try:
            return self._target_header_provider()
        except Exception:  # noqa: BLE001
            return None

    def git_changed(self, summary):
        self.sync_session()
        value = asdict(summary)
        if self.telemetry_target != "local":
            value = {**value, "target": self.telemetry_target}
        if value != self.last_git:
            self.last_git = value
            self.timeline.sample(
                "git", value, self.turn if self.turn_start is not None else ""
            )
            if self.turn_start is not None:
                self.turn_git[:] = (self.turn_git[:1] + [value])[-2:]

    def event(
        self,
        event,
        model,
        effort="default",
        agent="main",
        wall=None,
        tick=None,
        turn_id=None,
    ):
        self.sync_session()
        wall = time() if wall is None else wall
        tick = monotonic() if tick is None else tick
        kind = event.type
        run = event.run_id or self.run
        identity = run, event.tool_call_id
        if kind in ("run_started", "turn_started"):
            if event.turn_id and (
                self.turn == event.turn_id
                or any(r["turn"] == event.turn_id for r in self.timeline.summaries)
            ):
                return
            self.close_turn("unknown", wall, tick)
            self.run = event.run_id or uuid4().hex
            self.turn = event.turn_id or turn_id or self.run
            self.turn_query = redact_diagnostic_text(event.content or "", self.secrets)
            self.turn_start = tick
            self.turn_profile = (model, effort)
            self.last_profile = (model, effort)
            self.turn_metrics = [self.metrics]
            self.turn_git = [self.last_git] if self.last_git else []
            self.timeline.record(
                "run",
                dict(model=model, effort=effort, agent=agent, run=self.run, query=self.turn_query),
                key=self.turn,
                stamp=wall,
                turn=self.turn,
            )
            self.batches.clear()
            self.queue_behavior("focused")
        elif kind in ("tool_started", "tool_resumed") and event.tool_call_id:
            if event.checkpoint_replay or identity in self.timeline.active or identity in self.timeline.finished:
                return
            if kind == "tool_resumed":
                resumed = self.resumable_call(event)
                if resumed is not None:
                    identity = resumed.run_id, resumed.tool_call_id
                    resumed.outcome = "running"
                    self.timeline.started(resumed)
                    self.calls[identity] = resumed
                    self.starts[identity] = tick
                    self.cache_call(identity, call_arguments(event.arguments, self.secrets))
                    self.invalidate()
                    return
            name = clean(event.name)
            obs = ToolObservation(
                self.thread,
                self.turn,
                run,
                agent,
                model,
                effort,
                name,
                event.tool_call_id,
                wall,
                message_id=event.message_id,
                resumed_from_checkpoint=kind == "tool_resumed",
            )
            series = self.timeline.series.get((model, effort, name))
            previous = series.last_failed if series else None
            details = call_arguments(event.arguments, self.secrets)
            if (
                previous
                and previous.run_id == run
                and previous.turn_id == obs.turn_id
                and previous.agent_id == agent
                and 0 <= wall - previous.finished_at <= 60
                and details.matches_arguments(self.call_cache.get((run, previous.tool_call_id), CallDetails()))
            ):
                obs.retry_of = previous.tool_call_id
                obs.retry_basis = "matching_visible_arguments"
            self.calls[identity] = obs
            self.starts[identity] = tick
            self.cache_call(identity, details)
            self.timeline.started(obs)
            self.timeline.record(
                "tool",
                asdict(obs),
                key=run + "/" + obs.tool_call_id,
                stamp=wall,
                turn=self.turn,
            )
            if event.message_id:
                self.batches.setdefault(event.message_id, []).append(name)
            self.queue_behavior("observing")
        elif kind == "tool_completed" and event.tool_call_id:
            if identity in self.timeline.finished:
                return
            obs = self.timeline.active.get(identity)
            if obs is None:
                obs = self.resumable_call(event)
            if obs is None:
                obs = ToolObservation(self.thread, self.turn, run, agent, model, effort,
                                      clean(event.name) or "tool", event.tool_call_id, wall,
                                      message_id=event.message_id, resumed_from_checkpoint=bool(event.message_id))
            if obs.finished_at is not None:
                return
            artifact = event.artifact if isinstance(event.artifact, dict) else {}
            code = artifact.get("exit_code")
            code = code if type(code) is int else None
            content = event.content or (event.result if isinstance(event.result, str) else "")
            outcome = result_status(
                "completed", name=obs.tool_name, content=content, artifact=artifact,
                is_error=event.is_error or code not in (None, 0),
            )
            error = category(content, code) if outcome == "failed" else ""
            identity = obs.run_id, obs.tool_call_id
            self.calls[identity] = obs
            details = call_result(self.call_cache.get(identity, CallDetails()), content, artifact, self.secrets,
                                  status=outcome)
            self.cache_call(identity, details)
            self.close_call(obs, outcome, wall, tick, error, code)
            if outcome == "failed":
                self.errors.append(
                    (
                        obs.tool_name,
                        clean(details.output_excerpt),
                    )
                )
        elif kind == "turn_completed":
            self.close_turn("completed", wall, tick)
        elif kind == "interaction_requested":
            pending = {call.get("toolCallId") for call in getattr(event.result, "pending_tool_calls", ())}
            for obs in self.timeline.active.values():
                if obs.run_id == run and (obs.tool_call_id in pending or (
                    obs.tool_name == "request_human_input" and getattr(event.result, "status", None) == "waiting_human"
                )):
                    obs.outcome = "waiting"
            self.queue_behavior("curious")
        elif kind in ("run_failed", "run_completed", "run_cancelled"):
            behavior = {
                "run_failed": "concerned",
                "run_completed": "relieved",
                "run_cancelled": "idle",
            }[kind]
            self.queue_behavior(behavior, temporary=behavior != "idle")
            self.close_turn(kind.removeprefix("run_"), wall, tick)
        self.invalidate()

    def resumable_call(self, event):
        pending = self.timeline.interrupted | {
            key: obs for key, obs in self.timeline.active.items()
            if obs.outcome == "waiting" or event.message_id and obs.message_id == event.message_id
        }
        matches = [obs for obs in pending.values() if obs.tool_call_id == event.tool_call_id]
        if event.message_id:
            exact = [obs for obs in matches if obs.message_id == event.message_id]
            matches = exact or [obs for obs in matches if not obs.message_id]
        return matches[0] if len(matches) == 1 else None

    def cache_call(self, identity, details):
        self.call_cache[identity] = details
        self.call_cache.move_to_end(identity)
        if len(self.call_cache) > CALL_CACHE_LIMIT:
            self.call_cache.popitem(last=False)

    def child_event(self, event, wall):
        session, run, turn = event["scope"]
        self.sync_session()
        if session != self.thread:
            return
        call = event["tool_run_id"]
        duration = event.get("elapsed_seconds", 0)
        obs = ToolObservation(
            session,
            turn,
            run,
            event["agent"],
            event["model"],
            event["effort"],
            event["tool_name"],
            call,
            wall - duration,
        )
        if (run, call) in self.timeline.finished:
            return
        if event["phase"] == "tool_start":
            self.timeline.started(obs)
        else:
            obs.finished_at, obs.duration_ms = wall, round(duration * 1000)
            obs.exit_code = event.get("exit_code")
            obs.outcome = {
                "cancelled": "cancelled",
                "failed": "failed",
                "completed": "success",
            }.get(event["status"], "unknown")
            if obs.outcome == "failed":
                recorded = event.get("error_category")
                obs.error_category = recorded if isinstance(recorded, str) and recorded else category("", obs.exit_code)
            self.timeline.completed(obs)
            if turn == self.turn and self.turn_start is not None:
                self.calls[run, call] = obs
            else:
                for summary in self.timeline.summaries:
                    if summary["turn"] == turn:
                        summary.setdefault("background_completions", []).append(
                            asdict(obs)
                        )
                        self.timeline.record(
                            "turn", summary.copy(), key=turn, turn=turn
                        )
                        break
            if self.timeline.queue:
                self.changed.set()
        self.timeline.record(
            "tool", asdict(obs), key=run + "/" + call, stamp=wall, turn=turn
        )
        self.invalidate()

    async def save_statistics(self, *, read=False):
        async with self.storage_lock:
            state = self.timeline
            if not self.loaded:
                if self.pending:
                    count = len(self.pending)
                    await asyncio.to_thread(
                        transact, self.database, self.pending[:count]
                    )
                    del self.pending[:count]
                combined = await asyncio.to_thread(
                    restore_session, self.database, state.session, self.window
                )
                if state is not self.timeline:
                    return
                combined.merge_live_events(state.pending)
                for obs in state.active.values():
                    combined.started(obs)
                self.timeline = state = combined
                self.loaded = True
                self.invalidate()
            self.pending.extend(state.pending)
            state.pending.clear()
            if len(self.pending) > MAX_PENDING_RECORDS:
                # Bound memory if SQLite is persistently unwritable.
                del self.pending[: len(self.pending) - MAX_PENDING_RECORDS]
            if not self.pending:
                return
            count = len(self.pending)
            prune = monotonic() >= self.next_prune
            await asyncio.to_thread(
                transact, self.database, self.pending[:count], None, prune
            )
            if prune:
                self.next_prune = monotonic() + 60
            del self.pending[:count]

    async def finish(self):
        self.close_turn("unknown")
        try:
            await self.save_statistics()
        except (OSError, sqlite3.Error):
            pass

    def active_icon_name(self) -> str:
        return icon_for_target(is_ssh=self.is_remote_ssh())

    def _service_matches_spec(self, row: Service, spec: str) -> bool:
        clean_spec = spec.strip()
        if not clean_spec:
            return False
        if clean_spec.isdigit():
            num = int(clean_spec)
            return row.pid == num or row.host_pid == num
        needle = clean_spec.lower()
        return needle in row.name.lower() or needle in row.key.lower()

    def _pin_key(self, service_key: str) -> None:
        if service_key in self.pinned_keys:
            self.pinned_keys.remove(service_key)
        self.pinned_keys.append(service_key)
        while len(self.pinned_keys) > MAX_EXPANDED_SERVICES:
            self.pinned_keys.pop(0)
        self.invalidate()

    def toggle_expand(self, service_key: str) -> bool:
        """Toggle expanded 4-dim card for ``service_key`` (up to MAX_EXPANDED_SERVICES)."""
        if service_key in self.pinned_keys:
            self.pinned_keys.remove(service_key)
            self.invalidate()
            return False
        self._pin_key(service_key)
        return True

    def expanded_service_keys(self) -> tuple[str, ...]:
        present = {row.key for row in self.services}
        active_pins = [k for k in self.pinned_keys if k in present]
        return tuple(active_pins[-MAX_EXPANDED_SERVICES:])

    def watch_target(self, spec: str) -> str:
        """Pin an active service or add an external process watch spec (locally or over SSH)."""
        clean_spec = spec.strip()
        if not clean_spec:
            return "请指定 PID 或进程名，例如 /watch vllm 或 /watch 12345。"
        matched = [row for row in self.services if self._service_matches_spec(row, clean_spec)]
        if matched:
            target = matched[0]
            self._pin_key(target.key)
            return (
                f"已展开 4 维监控：{target.name}（PID {target.pid}，"
                f"当前已展开 {len(self.expanded_service_keys())}/{MAX_EXPANDED_SERVICES}）"
            )
        if clean_spec not in self.watches:
            self.watches.append(clean_spec)
        if clean_spec not in self._pending_watch_pins:
            self._pending_watch_pins.append(clean_spec)
        self._monitor_wakeup.set()
        self.invalidate()
        scope = self.telemetry_target.removeprefix("ssh:") if self.telemetry_target.startswith("ssh:") else "本机"
        return (
            f"已添加外部进程监控 [{scope}]：{clean_spec}"
            f"（命中后自动展开，最多同时展开 {MAX_EXPANDED_SERVICES} 个）"
        )

    def unwatch_target(self, spec: str = "") -> str:
        """Unpin / remove one watch spec, or clear all when omitted or 'all'."""
        clean_spec = spec.strip()
        if not clean_spec or clean_spec.lower() == "all":
            self.pinned_keys.clear()
            self.watches.clear()
            self._pending_watch_pins.clear()
            self._monitor_wakeup.set()
            self.invalidate()
            return "已清除所有展开卡片与外部进程监控规则。"

        removed_watch = False
        lower = clean_spec.lower()
        new_watches = [w for w in self.watches if w.lower() != lower]
        if len(new_watches) != len(self.watches):
            self.watches = new_watches
            removed_watch = True
        self._pending_watch_pins = [w for w in self._pending_watch_pins if w.lower() != lower]

        unpinned = 0
        for row in self.services:
            if self._service_matches_spec(row, clean_spec) and row.key in self.pinned_keys:
                self.pinned_keys.remove(row.key)
                unpinned += 1

        if removed_watch or unpinned:
            self._monitor_wakeup.set()
            self.invalidate()
            parts = []
            if unpinned:
                parts.append(f"折叠 {unpinned} 个服务")
            if removed_watch:
                parts.append(f"移除外部规则 {clean_spec}")
            return "已" + "并".join(parts) + "。"
        return f"未找到匹配的展开服务或监控规则：{clean_spec}"

    def watch_status_lines(self) -> list[str]:
        expanded = set(self.expanded_service_keys())
        scope = self.telemetry_target if self.telemetry_target.startswith("ssh:") else "local"
        lines = [
            f"Target: {scope} | Expanded: {len(expanded)}/{MAX_EXPANDED_SERVICES} | External watches: "
            + (", ".join(self.watches) if self.watches else "none")
        ]
        if not self.services:
            lines.append("No active or matched services.")
            return lines
        for row in self.services:
            tag = "[PIN]" if row.key in expanded else "     "
            ext = " [ext]" if row.external else ""
            cnt = f"×{row.proc_count}" if row.proc_count > 1 else ""
            cpu = f"{row.cpu_pct:.0f}%" if row.cpu_pct is not None else "…"
            ram = format_bytes(row.ram_bytes)
            gpu = (
                f"GPU:{row.gpu_pct if row.gpu_pct is not None else '…'}% VRAM:{format_bytes(row.vram_bytes)}"
                if row.vram_bytes is not None or row.gpu_pct is not None
                else "GPU:--"
            )
            io_str = (
                f"I/O:{format_rate(row.io_read_bps)}/{format_rate(row.io_write_bps)}"
                if row.io_read_bps is not None or row.io_write_bps is not None
                else "I/O:--"
            )
            ports = " " + " ".join(f":{p}" for p in row.ports) if row.ports else ""
            lines.append(
                f"{tag} {row.name}{cnt}{ext} (PID {row.pid}{ports})  CPU:{cpu}  {gpu}  RAM:{ram}  {io_str}"
            )
        return lines

    def _record_service_history(self, current: tuple[Service, ...]) -> None:
        present = {row.key for row in current}
        for stale in list(self.service_history):
            if stale not in present:
                del self.service_history[stale]
        for row in current:
            hist = self.service_history.get(row.key)
            if hist is None:
                hist = deque(maxlen=SERVICE_HISTORY_LEN)
                self.service_history[row.key] = hist
            gpu_val: float | None = None
            if row.gpu_pct is not None:
                gpu_val = float(row.gpu_pct)
            elif row.vram_bytes is not None and row.vram_total_bytes:
                gpu_val = min(100.0, 100.0 * row.vram_bytes / row.vram_total_bytes)
            io_val: float | None = None
            if row.io_read_bps is not None or row.io_write_bps is not None:
                io_val = (row.io_read_bps or 0.0) + (row.io_write_bps or 0.0)
            hist.append((row.cpu_pct, gpu_val, io_val))

        # Auto-pin newly matched external watch targets requested via /watch.
        if self._pending_watch_pins and current:
            remaining: list[str] = []
            for spec in self._pending_watch_pins:
                matched = next((r for r in current if self._service_matches_spec(r, spec)), None)
                if matched is not None:
                    self._pin_key(matched.key)
                else:
                    remaining.append(spec)
            self._pending_watch_pins = remaining

    def _apply_services_update(
        self,
        current: tuple[Service, ...],
        *,
        target_key: str,
        prev_target: str,
        prev_connected: bool,
    ) -> None:
        old_services = self.services
        self.services = current
        self._record_service_history(current)

        def _topology(rows: tuple[Service, ...]) -> tuple[tuple[str, str, int, tuple[int, ...]], ...]:
            return tuple((r.key, r.name, r.pid, r.ports) for r in rows)

        is_remote = target_key.startswith("ssh:")
        alias = target_key.removeprefix("ssh:")
        if prev_target != target_key:
            self.pinned_keys = [k for k in self.pinned_keys if any(r.key == k for r in current)]
            sample_payload = (
                dict(target=target_key, items=[(r.name, r.pid) for r in current])
                if is_remote
                else [(r.name, r.pid) for r in current]
            )
            self.timeline.sample("services", sample_payload, self.turn if self.turn_start is not None else "")
            return

        if _topology(current) == _topology(old_services):
            return

        old_by_key = {row.key: row for row in old_services}
        for row in current:
            if old_by_key.pop(row.key, None) is None:
                if row.external:
                    tag = f" [{alias}]" if is_remote else ""
                    self.log(f"开始监控外部进程{tag}：{row.name}（PID {row.pid}）", "Status")
                elif is_remote:
                    self.log(f"远程服务已启动 [{alias}]：{row.name}（PID {row.pid}）", "Status")
                else:
                    self.log(f"服务已启动：{row.name}（PID {row.pid}）", "Status")
        if prev_connected:
            for row in old_by_key.values():
                if row.external:
                    tag = f" [{alias}]" if is_remote else ""
                    self.log(f"外部监控进程已退出{tag}：{row.name}（PID {row.pid}）", "Status")
                elif is_remote:
                    self.log(f"远程服务已停止 [{alias}]：{row.name}（PID {row.pid}）", "Status")
                else:
                    self.log(f"服务已停止：{row.name}（PID {row.pid}）", "Status")

        sample_payload = (
            dict(target=target_key, items=[(r.name, r.pid) for r in current])
            if is_remote
            else [(r.name, r.pid) for r in current]
        )
        self.timeline.sample("services", sample_payload, self.turn if self.turn_start is not None else "")

    async def _wait_monitor(self, seconds: float) -> None:
        if self._monitor_wakeup.is_set():
            self._monitor_wakeup.clear()
            return
        sleep_task = asyncio.create_task(asyncio.sleep(seconds))
        wake_task = asyncio.create_task(self._monitor_wakeup.wait())
        try:
            done, pending = await asyncio.wait(
                (sleep_task, wake_task),
                return_when=asyncio.FIRST_COMPLETED,
            )
            self._monitor_wakeup.clear()
            for task in pending:
                task.cancel()
            await asyncio.gather(*pending, return_exceptions=True)
            if sleep_task in done and sleep_task.cancelled():
                raise asyncio.CancelledError
            for task in done:
                if not task.cancelled():
                    exc = task.exception()
                    if exc is not None:
                        raise exc
        finally:
            for task in (sleep_task, wake_task):
                if not task.done():
                    task.cancel()

    async def monitor(self):
        sampler = Resources(self.workspace)
        while True:
            self.sync_session()
            self._advance_behavior()
            try:
                await self.save_statistics()
            except (OSError, sqlite3.Error):
                pass
            profile = self.profile()
            if self.last_profile != profile:
                self.timeline.sample(
                    "profile", profile, self.turn if self.turn_start is not None else ""
                )
                self.last_profile = profile

            prev_target = self.telemetry_target
            prev_connected = self.telemetry_connected
            watches_tuple = tuple(self.watches)
            remote_result = None
            if self._telemetry_provider is not None:
                try:
                    remote_result = await asyncio.to_thread(self._telemetry_provider, watches_tuple)
                except TypeError:
                    try:
                        remote_result = await asyncio.to_thread(self._telemetry_provider)
                    except Exception:  # noqa: BLE001
                        remote_result = None
                except Exception:  # noqa: BLE001
                    remote_result = None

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
                        self.services = ()
                        self.service_history.clear()
                        self.metrics = (None, None, None, None)
                    if prev_connected or prev_target != target_key:
                        self.log(f"SSH 连接已断开（{alias}），远端监控暂停。", "Status")
                    self.invalidate()
                    await self._wait_monitor(3)
                    continue
                if prev_target == target_key and not prev_connected:
                    self.log(f"SSH 连接已恢复（{alias}）。", "Status")
                self.telemetry_connected = True
                self.metrics = snap.metrics
                self.timeline.sample(
                    "resources",
                    dict(percent=self.metrics, disk_bytes=snap.disk_bytes, target=target_key),
                    self.turn if self.turn_start is not None else "",
                )
                if self.turn_start is not None:
                    self.turn_metrics[:] = self.turn_metrics[:1] + [self.metrics]
                self._apply_services_update(
                    snap.services,
                    target_key=target_key,
                    prev_target=prev_target,
                    prev_connected=prev_connected,
                )
                self.invalidate()
                await self._wait_monitor(2)
                continue

            self.telemetry_target = "local"
            self.telemetry_connected = True
            self.metrics = await asyncio.to_thread(sampler.sample)
            self.timeline.sample(
                "resources",
                dict(percent=self.metrics, disk_bytes=sampler.disk_bytes),
                self.turn if self.turn_start is not None else "",
            )
            if self.turn_start is not None:
                self.turn_metrics[:] = self.turn_metrics[:1] + [self.metrics]
            try:
                current = await asyncio.to_thread(self._service_monitor.sample, watches_tuple)
            except OSError:
                current = self.services
            self._apply_services_update(
                current,
                target_key="local",
                prev_target=prev_target,
                prev_connected=prev_connected,
            )
            self.invalidate()
            await self._wait_monitor(2)

    def queue_behavior(self, behavior: str, *, temporary: bool = False) -> None:
        self.behavior = behavior
        self.until = monotonic() + 4.8 if temporary else 0
        self.behavior_queue.clear()

    def _advance_behavior(self) -> bool:
        if self.behavior_queue:
            self.behavior, temporary = self.behavior_queue.popleft()
            self.until = monotonic() + 4.8 if temporary else 0
            return True
        if self.until and monotonic() >= self.until:
            self.behavior, self.until = "idle", 0
            return True
        return False

    def session_evidence(self, kind, *, tool_name=None, turn_id=None):
        state = self.timeline

        def selected(name, turn):
            return (not tool_name or name == tool_name) and (not turn_id or turn == turn_id)

        if kind == "statistics" and not turn_id:
            rows = [
                dict(model=m, effort=e, tool=t, **series.statistics())
                for (m, e, t), series in state.series.items()
                if (m, e) == self.profile() and selected(t, None)
            ]
            return dict(
                overall=state.overall.statistics() if not tool_name else None,
                current_profile=self.profile(),
                records=sorted(rows, key=lambda r: r["counts"].get("failed", 0), reverse=True),
            )
        if kind == "turns":
            return [
                dict(
                    turn_id=summary["turn"],
                    query=summary.get("query", ""),
                    outcome=summary["outcome"],
                    duration_ms=summary["duration_ms"],
                )
                for summary in state.summaries
                if (not turn_id or turn_id == summary["turn"])
                and (not tool_name or any(row["tool"] == tool_name for row in summary.get("tools") or ()))
            ]

        observations = observation_views(state, cache=self.call_cache)
        if kind == "retries":
            records = []
            for row in state.retries:
                if selected(row["tool"], row["turn_id"]):
                    prior = observations.get((row["run_id"], row["previous"]))
                    records.append(dict(
                        **row, previous_status=prior.status if prior else None,
                        previous_category=prior.error_category if prior else None,
                    ))
            return records

        ordered = sorted(observations.values(), key=lambda row: row.started_at or 0)
        calls = [row for row in ordered if selected(row.name, row.turn_id)]
        if kind == "statistics":
            counts = {}
            for row in calls:
                counts.setdefault(row.name, Counter())[row.status] += 1
            return dict(records=[dict(tool=name, counts=dict(values)) for name, values in counts.items()],
                        evidence_window="retained_calls")

        prior_categories = {}
        records = []
        for call in calls:
            if kind == "failures" and call.status != "failed":
                continue
            row = call.row()
            if call.status == "failed":
                key = call.turn_id, call.name
                previous = prior_categories.get(key)
                if previous is not None and previous != call.error_category:
                    row["previous_error_category"] = previous
                prior_categories[key] = call.error_category
            records.append(row)
        return records

    def chat_tool_evidence(self, question):
        mentioned = set(re.findall(r"[a-z0-9_]+(?:[.-][a-z0-9_]+)*", question.casefold()))
        failures = self.session_evidence("failures")
        relevant = [row for row in failures if row["name"].casefold() in mentioned]
        return [
            {key: row[key] for key in ("name", "run_id", "turn_id", "tool_call_id", "error_category")}
            for row in relevant[-4:]
        ]

    async def host_query(self, kind, args):
        self.sync_session()
        thread, generation = self.thread, self.session_generation
        budget = QueryBudget(self.config.rpc_timeout_seconds)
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
                view=str(args.get("view") or "recent_tools"),
                tool_call_id=args.get("tool_call_id"), run_id=args.get("run_id"),
                limit=args.get("limit", 10), status=args.get("status"), order=args.get("order", "asc"),
            )
            return await asyncio.to_thread(inspect, budget)
        if kind in ("timeline", "git"):
            end = min(float(args.get("end") or time()), time())
            start = max(float(args.get("start") or end - 14 * 86400), end - 14 * 86400)
            return await asyncio.to_thread(
                timeline_window, self.database, thread, kind, start, end, budget,
                tool_name=args.get("tool_name"), turn_id=args.get("turn_id"),
                event_type=args.get("event_type"),
                limit=max(1, min(20, int(args.get("limit") or 16))),
            )
        if kind in ("search", "files"):
            remote_repo = self._remote_repository_provider() if self._remote_repository_provider is not None else None
            if remote_repo is not None:
                return await asyncio.to_thread(
                    remote_repo.remote_repository_search,
                    str(args.get("term", ""))[:160],
                    directory=str(args.get("directory") or ""),
                    paths_only=kind == "files",
                    secrets=self.secrets,
                )
            return await asyncio.to_thread(
                self.repository.search, str(args.get("term", ""))[:160],
                directory=str(args.get("directory") or ""), paths_only=kind == "files", budget=budget,
            )
        if kind == "read":
            remote_repo = self._remote_repository_provider() if self._remote_repository_provider is not None else None
            if remote_repo is not None:
                return await asyncio.to_thread(
                    remote_repo.remote_repository_read,
                    str(args.get("path", ""))[:512],
                    int(args.get("start", 1)),
                    min(self.config.source_read_lines, int(args.get("limit") or self.config.source_read_lines)),
                    secrets=self.secrets,
                )
            return await asyncio.to_thread(
                self.repository.read, str(args.get("path", ""))[:512],
                int(args.get("start", 1)), min(self.config.source_read_lines,
                                               int(args.get("limit") or self.config.source_read_lines)),
                budget=budget,
            )
        if kind not in {"statistics", "failures", "retries", "sequence", "turns"}:
            return diagnostic_error("unknown_tool", "Unknown host query.")
        limit = max(1, min(20, int(args.get("limit") or 10)))
        evidence = self.session_evidence(kind, tool_name=args.get("tool_name"), turn_id=args.get("turn_id"))
        if isinstance(evidence, list):
            response = {"records": evidence[-limit:], "order": "asc", "truncated": len(evidence) > limit}
            if kind in {"failures", "retries", "sequence"}:
                response["detail_view"] = "inspect_current_session(view=tool_detail, tool_call_id, run_id)"
            return response
        rows = evidence["records"]
        return {**evidence, "records": rows[:limit], "truncated": len(rows) > limit}

    async def observe(self):
        failures = 0
        while failures < 3:
            if failures:
                await asyncio.sleep(2 ** (failures - 1))
            try:
                status = await self.worker_session()
            except (OSError, ValueError, TimeoutError, sqlite3.Error):
                self.log(f"{self.persona_name()}的连接中断了。", "Status")
                status = None
            if status in ("no key", "prompt error"):
                return
            if status in ("request_expired", "request_timeout"):
                failures = 0
            else:
                failures += 1
        self.log(f"{self.persona_name()}离线，本地监测继续。", "Status")

    async def _exchange(self, process, identity, snapshot, current):
        async def send(payload):
            process.stdin.write(
                json.dumps(dict(**identity, **payload), ensure_ascii=False).encode() + b"\n"
            )
            await process.stdin.drain()

        if self.execute_environment is not None:
            environment = await asyncio.to_thread(self.execute_environment)
            if environment:
                snapshot["execute_environment"] = environment
        await send({"snapshot": snapshot})
        question = "question" in snapshot
        while True:
            reply = json.loads(await process.stdout.readline())
            if any(reply.get(k) != v for k, v in identity.items()):
                raise ValueError("mismatched companion response")
            if "partial" in reply:
                if question and current() and isinstance(reply["partial"], str):
                    self._update_chat_preview(reply["partial"])
                continue
            if "query" not in reply:
                return reply
            data = diagnostic_error("request_expired", "The active session changed.")
            if current():
                if question:
                    data = await self.host_query(reply["query"], reply.get("args") or {})
                else:
                    data = diagnostic_error("forbidden_tool", "Observation cannot query the host.")
            if not current():
                data = diagnostic_error("request_expired", "The active session changed.")
            await send(dict(
                query_id=reply.get("query_id"),
                data=data if isinstance(data, str) else format_inspect_response(data),
            ))

    async def worker_session(self):
        process = None
        restart = False
        spawn = asyncio.create_task(
            start_worker(self.config_dir, self.config, self.api_key, trust_env=True)
            if self._trust_env
            else start_worker(self.config_dir, self.config, self.api_key)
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
            self.worker_ready = True
            self.connection = "CONNECTED"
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
                question = self.question
                state = self.timeline
                generation = self.session_generation
                snapshot = dict(
                    question=redact_diagnostic_text(question, self.secrets),
                    snapshot_version=state.version,
                    profile=self.profile(),
                    tool_evidence=self.chat_tool_evidence(question),
                    recent_errors=list(self.errors),
                    latest_review=self.session_evidence("turns")[-1:],
                    conversation=self.chat_history(question),
                    host_metrics=dict(
                        target=self.telemetry_target,
                        connected=self.telemetry_connected,
                        cpu=self.metrics[0],
                        gpu=self.metrics[1],
                        ram=self.metrics[2],
                        disk=self.metrics[3],
                    ),
                )
                if self.services:
                    snapshot["services"] = [
                        dict(
                            name=r.name,
                            pid=r.pid,
                            target=r.target,
                            external=r.external,
                            proc_count=r.proc_count,
                            ports=list(r.ports),
                            cpu_pct=r.cpu_pct,
                            gpu_pct=r.gpu_pct,
                            vram=(
                                f"{format_bytes(r.vram_bytes)}/{format_bytes(r.vram_total_bytes)}"
                                if r.vram_bytes is not None and r.vram_total_bytes
                                else (format_bytes(r.vram_bytes) if r.vram_bytes is not None else None)
                            ),
                            ram=format_bytes(r.ram_bytes) if r.ram_bytes is not None else None,
                            ram_pct=r.ram_pct,
                            io_read_bps=format_rate(r.io_read_bps) if r.io_read_bps is not None else None,
                            io_write_bps=format_rate(r.io_write_bps) if r.io_write_bps is not None else None,
                        )
                        for r in self.services[:8]
                    ]
                self.request_version += 1
                identity = dict(
                    session=self.thread, seq=self.request_version, token=uuid4().hex
                )

                def current():
                    return (
                        self.session() == identity["session"]
                        and generation == self.session_generation
                    )

                timeout = self.config.question_timeout_seconds
                if question:
                    timeout = max(0, self.question_deadline - perf_counter())
                request = asyncio.create_task(self._exchange(process, identity, snapshot, current))
                self.active_request = request
                try:
                    async with asyncio.timeout(timeout):
                        reply = await request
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
            self.worker_ready = False
            self.connection = "STARTING" if restart else "OFFLINE"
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
