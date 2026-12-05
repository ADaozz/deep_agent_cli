from __future__ import annotations

import asyncio
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from contextvars import ContextVar, copy_context
from dataclasses import replace
from functools import partial
import logging
import os
import signal
import sqlite3
import time
import warnings
from time import monotonic
from collections.abc import Callable, Iterable, Iterator
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

from prompt_toolkit import ANSI, Application
from prompt_toolkit.buffer import Buffer
from prompt_toolkit.document import Document
from prompt_toolkit.filters import Condition, has_focus
from prompt_toolkit.formatted_text import FormattedText, to_formatted_text
from prompt_toolkit.history import DummyHistory, InMemoryHistory
from prompt_toolkit.input.ansi_escape_sequences import ANSI_SEQUENCES
from prompt_toolkit.key_binding import KeyBindings, merge_key_bindings
from prompt_toolkit.keys import Keys
from prompt_toolkit.layout import (
    ConditionalContainer,
    Float,
    FloatContainer,
    HSplit,
    Layout,
    VSplit,
    Window,
)
from prompt_toolkit.layout.containers import WindowAlign
from prompt_toolkit.layout.controls import BufferControl, FormattedTextControl
from prompt_toolkit.layout.dimension import Dimension
from prompt_toolkit.layout.processors import PasswordProcessor
from prompt_toolkit.output import DummyOutput, Output
from prompt_toolkit.output.color_depth import ColorDepth
from prompt_toolkit.styles import DynamicStyle, Style
from prompt_toolkit.utils import get_cwidth
from langgraph.checkpoint.sqlite import SqliteSaver

from agent.companion.chart import ActivityHeatmap
from agent.companion.controller import Companion
from agent.companion.diagnostic_io import readonly_database
from agent.companion.session_inspector import build_session_inspector
from agent.companion.panel import build_panel, geometry
from agent.sessions.reader import read_transcript
from agent.cli.widgets import (
    EDITOR_PADDING_LINES,
    EDITOR_PROMPT,
    build_input_editor,
    interaction_render_key,
    _SelectablePane,
    _ScrollableTextControl,
    _InteractionControl,
    _BackToBottomControl,
    _InlineCompletionControl,
    _TranscriptControl,
    _EditorScrollControl,
    _PastedContentProcessor,
    _TranscriptWindow,
    _TurnTranscriptWindow,
)
from agent.cli.viewport import CoalescedApplication, render_rich_unit
from agent.cli.formatting import (
    format_workspace_path,
    format_context_usage,
    format_context_meter,
    _fit_footer_line,
    _truncate_cells,
)
from agent.cli.clipboard import ClipboardAdapter, ClipboardError, copy_to_clipboard, write_osc52
from agent.version import package_version
from agent.cli.commands import command_table
from agent.cli.completion import SlashCompleter, model_display_name
from agent.cli.key_bindings import create_bindings
from agent.cli.attachments_controller import AttachmentsController
from agent.cli.transcript_navigation import TranscriptNavigation
from agent.cli.run_events_controller import RunEventsController
from agent.cli.skill_selection import SkillSelection
from agent.cli.context_compaction import ContextCompaction
from agent.cli.view_state import DialogState, InputDrafts, RunPresentation
from agent.cli.model_selection import ModelSelection
from agent.cli.theme import CompanionPalette, DEFAULT_THEME, ThemeRegistry, TuiTheme
from agent.cli.theme_selection import ThemeSelection
from agent.cli.access_selection import AccessSelection
from agent.cli.run_dispatch import RunDispatch
from agent.cli.interaction_flow import InteractionFlow
from agent.cli.gitinfo import REFRESH_SECONDS, GitProbe
from agent.cli.input import Keymap
from agent.cli.interactions import InteractionController
from agent.cli.mcp_ui import finish_mcp_interaction
from agent.cli.secrets_ui import finish_secrets_interaction
from agent.cli.ssh_ui import finish_ssh_interaction
from agent.cli.pasted_content import PastedContentDraft
from agent.cli.skills import SkillDraft
from agent.cli.rendering import (
    TranscriptDocument,
    TranscriptRenderer,
    render_interaction,
    render_queued_messages_unit,
    spinner_frame,
)
from agent.cli.session_controller import SessionController
from agent.cli.session_summaries import SessionSummaries
from agent.cli.state import CliState
from agent.cli.working_messages import WorkingMessageRotation, load_working_messages
from agent.bootstrap.config import require_keybindings_outside_workspace
from agent.cli.display import DEFAULT_UI_DISPLAY_LIMITS, DEFAULT_UI_TIMEZONE
from agent.cli.lifecycle import AppLifecycle, TaskStop, restore_terminal_modes
from agent.cli.mcp_controller import MCPController
from agent.cli.input_actions import (
    DOUBLE_PRESS_WINDOW_SECONDS,
    InputAction,
    InputActionRouter,
    InputView,
)
from agent.runtime.metrics import model_metric_groups, tool_usage_by_model
from agent.mcp.logging import MCPLogHandler
from agent.runtime.runner import AgentRunner
from agent.runtime.contracts import RunEvent, observation_scope


# Workspace/model and execution settings on the left; git/context on the right.
FOOTER_LINES = 2
INPUT_CLEARED_HINT = "Input cleared · press Ctrl+C again to exit"
STATUS_NOTICE_SECONDS = 1.0

_RUN_EPOCH: ContextVar[int | None] = ContextVar("deep_agent_tui_run_epoch", default=None)


def _call_in_run_epoch(epoch: int, func: Callable[..., Any], /, *args: Any, **kwargs: Any) -> Any:
    """Run a Runner operation in a context tagged with its run epoch.

    LangGraph copies the context into node and tool threads, so every event
    the operation emits carries the epoch back to the UI loop.
    """
    def call() -> Any:
        _RUN_EPOCH.set(epoch)
        return func(*args, **kwargs)
    return copy_context().run(call)


class CliApplication:
    """pi-inspired terminal presentation over the existing synchronous runner."""

    def __init__(
        self,
        runner: AgentRunner,
        *,
        config_dir: Path | None = None,
        input: Any = None,
        output: Any = None,
    ) -> None:
        self.runner = runner
        manager = getattr(runner, "mcp", None)
        mcp_config_dir = config_dir or (manager.path.parent if manager is not None else None)
        self._mcp_log_path = (
            mcp_config_dir / "logs" / f"mcp-{os.getpid()}.log" if mcp_config_dir is not None else None
        )
        if config_dir is not None:
            sandbox = runner.settings.sandbox if runner.settings is not None else runner._sandbox_config
            workspace = sandbox.workspace if sandbox is not None else Path.cwd()
            require_keybindings_outside_workspace(config_dir, workspace)
        _register_terminal_sequences()
        self.state = CliState(session_id=runner.thread_id)
        self.dialogs = DialogState()
        self.drafts = InputDrafts()
        self.run_view = RunPresentation()
        self.state.load_model_metrics(runner.model_metrics_history())
        self.state.context_pristine = not runner.thread_has_content()
        if not self.state.context_pristine:
            self.state.usage = runner.latest_usage()
        self.commands = command_table()
        self.command_by_name = {item.name: item for item in self.commands}
        effective_config_dir = config_dir or (runner.settings.config_dir if runner.settings is not None else None)
        keymap_path = (effective_config_dir / "keybindings.json") if effective_config_dir else None
        self.keymap = Keymap.load(keymap_path)
        self.dialogs.current: InteractionController | None = None
        self.dialogs.deferred: InteractionController | None = None
        self._io_executor = ThreadPoolExecutor(max_workers=2, thread_name_prefix="deep-agent-io")
        self.run_view.loop: asyncio.AbstractEventLoop | None = None
        self.run_view.task: asyncio.Task[None] | None = None
        # Each dispatched run gets an epoch; its Runner events carry it so a
        # late event of an earlier run cannot change the current run's UI.
        self.run_view.epoch = 0
        self.run_view.cancel_sent = False
        self.run_view.compacting = False
        self._input_actions = InputActionRouter()
        self._status_notice_handle: asyncio.TimerHandle | None = None
        self._status_before_notice = "Ready"
        self._status_notice: str | None = None
        self._status_is_panel_hint = False
        self.lifecycle = AppLifecycle(
            state=self.state, runner=self.runner,
            notify_session_exit=lambda: self.sessions.notify_exit(),
            stop_status_notice=self._cancel_status_notice,
            stop_selection=lambda: self.transcript._stop_selection_scroll(),
            output=lambda: self.application.output,
            exit_ui=lambda: self.application.exit(),
            shutdown_io=lambda: self._io_executor.shutdown(wait=False, cancel_futures=True),
            finish_shutdown=lambda: setattr(self, "_git_task", None),
        )
        self.terminated_by: signal.Signals | None = None
        self.mcp_controller = MCPController()
        self._mcp_draft: dict[str, str] = {}
        self._secret_draft: dict[str, str] = {}
        self._ssh_draft: dict[str, Any] = {}
        self._ssh_task: asyncio.Task[None] | None = None
        self._attached_execution: tuple[str, str] | None = None
        self._attached_pty_size: tuple[int, int] | None = None
        self._stdin_queue: deque[tuple[str, str, str, str]] = deque()
        self._stdin_task: asyncio.Task[None] | None = None
        # None = stick to bottom (follow new output); int = pinned scroll row.
        self._queue_scroll = 0
        self._queue_preview_cache: tuple[Any, FormattedText, int] | None = None
        self._interaction_height_cache: tuple[tuple[Any, ...], int] | None = None
        timezone_name = runner.settings.ui_timezone if runner.settings is not None else DEFAULT_UI_TIMEZONE
        display_limits = runner.settings.ui_display_limits if runner.settings is not None else DEFAULT_UI_DISPLAY_LIMITS
        self._config_theme_default = runner.settings.ui_theme if runner.settings is not None else None
        self._companion_follow_theme = runner.settings.companion.follow_theme if runner.settings is not None else True
        self.theme_registry = ThemeRegistry(effective_config_dir)
        self.theme, theme_notices = self.theme_registry.resolve_startup_theme(self._config_theme_default)
        self._ptk_style_cache: tuple[Any, CompanionPalette, Style] | None = None
        self._renderer = TranscriptRenderer(
            ZoneInfo(timezone_name), limits=display_limits, show_header=False, theme=self.theme,
        )
        self._git = GitProbe(self._workspace(), remote_provider=self._remote_git_summary)
        self._git_summary = self._git.summary
        self._git_task: asyncio.Task[None] | None = None

        sandbox = runner.settings.sandbox if runner.settings else runner._sandbox_config
        protected = list(sandbox.protected_files) if sandbox else []
        if sandbox and sandbox.protected_config_dir:
            protected.append(sandbox.protected_config_dir)
        self.companion = Companion(
            workspace=self._workspace(), config_dir=effective_config_dir or default_config_dir(),
            api_key=runner.prepared.spec.deepseek_api_key,
            protected=protected, secrets=runner.summary_secrets(), profile=self._companion_profile,
            config=runner.settings.companion if runner.settings is not None else None,
            session=lambda: self.runner.thread_id, geometry=self._companion_viewport,
            invalidate=lambda: self.application.invalidate(), timezone=ZoneInfo(timezone_name),
            execute_environment=runner.execute_environment_context,
            is_resizing=lambda: self.application.is_resizing if hasattr(self, "application") else False,
            telemetry_provider=self._remote_telemetry,
            target_header_provider=self._remote_target_header,
            remote_repository_provider=self._remote_repository,
            inspect_session=build_session_inspector(
                load_blocks=self._companion_session_blocks,
                companion_provider=lambda: self.companion,
                secrets=runner.summary_secrets,
            ),
        )

        self.slash_completer = SlashCompleter(
            self.commands,
            model_profiles=self.runner.list_models,
            permission_modes=lambda: ["ask"] + (["auto"] if self.runner.auto_available() else []) + (["allow"] if self.access_selection._allow_available() else []),
            sandbox_modes=lambda: ["restricted", "full-access", "mounts"],
            active_executions=self.runner.list_active_executions,
            theme_entries=lambda: [(item.name, f"{item.label} · {item.description}") for item in self.theme_registry.list_themes()],
            ssh_entries=self._ssh_completion_entries,
            watch_entries=self._watch_completion_entries,
        )
        self.buffer = Buffer(
            multiline=True,
            history=InMemoryHistory(),
            completer=self.slash_completer,
            complete_while_typing=True,
        )
        # Isolated secret input buffer: single-line, no history, no completer,
        # never touches drafts.pasted or self.buffer.
        self.secret_buffer = Buffer(
            multiline=False,
            history=DummyHistory(),
            complete_while_typing=False,
        )
        self.drafts.pasted = PastedContentDraft()
        self.drafts.skill = SkillDraft()
        self.dialogs.approval_draft: tuple[Document, PastedContentDraft, SkillDraft] | None = None
        self.dialogs.skill_picker_draft: tuple[str, int] | None = None
        self.model_selection = ModelSelection(
            dialogs=self.dialogs,
            run_events=lambda: self.run_events,
            runner=self.runner,
            sessions=lambda: self.sessions,
            set_status=lambda *args, **kwargs: self.set_status(*args, **kwargs),
            state=self.state,
            invalidate=lambda: self.application.invalidate(),
        )
        self.theme_selection = ThemeSelection(
            dialogs=self.dialogs,
            registry=self.theme_registry,
            current_theme=lambda: self.theme,
            apply_theme=self.apply_theme,
            set_status=lambda *args, **kwargs: self.set_status(*args, **kwargs),
            state=self.state,
            invalidate=lambda: self.application.invalidate(),
        )
        self.access_selection = AccessSelection(
            dialogs=self.dialogs,
            interaction_flow=lambda: self.interaction_flow,
            run_events=lambda: self.run_events,
            runner=self.runner,
            sessions=lambda: self.sessions,
            set_status=lambda *args, **kwargs: self.set_status(*args, **kwargs),
            state=self.state,
            invalidate=lambda: self.application.invalidate(),
        )
        self.attachments_controller = AttachmentsController(
            _run_blocking=lambda *args, **kwargs: self._run_blocking(*args, **kwargs),
            buffer=self.buffer,
            clipboard=ClipboardAdapter(),
            drafts=self.drafts,
            lifecycle=lambda: self.lifecycle,
            runner=self.runner,
            set_status=lambda *args, **kwargs: self.set_status(*args, **kwargs),
            state=self.state,
            invalidate=lambda: self.application.invalidate(),
        )
        self.transcript = TranscriptNavigation(
            _copy_selection=self._queue_clipboard_copy,
            _transcript_document=lambda *args, **kwargs: self._transcript_document(*args, **kwargs),
            transcript_window=lambda: self.transcript_window,
            invalidate=lambda: self.application.invalidate(),
            output=lambda: self.application.output,
            on_toggle_target=self._toggle_transcript_target,
        )
        self.run_dispatch = RunDispatch(
            execute_command=lambda command, arg: command.handler(self, arg),
            _on_event_thread=lambda *args, **kwargs: self._on_event_thread(*args, **kwargs),
            _run_blocking=lambda *args, **kwargs: self._run_blocking(*args, **kwargs),
            _working_messages=lambda: self._working_messages,
            buffer=self.buffer,
            command_by_name=self.command_by_name,
            dialogs=self.dialogs,
            drafts=self.drafts,
            interaction_flow=lambda: self.interaction_flow,
            lifecycle=lambda: self.lifecycle,
            run_events=lambda: self.run_events,
            run_view=self.run_view,
            runner=self.runner,
            sessions=lambda: self.sessions,
            set_status=lambda *args, **kwargs: self.set_status(*args, **kwargs),
            slash_completer=self.slash_completer,
            state=self.state,
            invalidate=lambda: self.application.invalidate(),
            _call_in_run_epoch=_call_in_run_epoch,
            secret_buffer=self.secret_buffer,
            clear_secret_buffer=self._clear_secret_buffer,
            is_process_attached=lambda: self._attached_execution is not None,
            send_process_input=self.send_attached_input,
        )
        self.session_summaries = SessionSummaries(
            runner=self.runner, lifecycle=lambda: self.lifecycle,
            invalidate=lambda: self.application.invalidate(),
        )
        self.run_events = RunEventsController(
            run_view=self.run_view,
            request_summary=self.session_summaries.request,
            _allow_confirm_open=lambda *args, **kwargs: self.access_selection._allow_confirm_open(*args, **kwargs),
            _announce_mcp_switch=lambda *args, **kwargs: self._announce_mcp_switch(*args, **kwargs),
            _note_interrupt_behind_allow_confirm=lambda *args, **kwargs: self.access_selection._note_interrupt_behind_allow_confirm(*args, **kwargs),
            _reopen_pending_interaction=lambda *args, **kwargs: self.interaction_flow._reopen_pending_interaction(*args, **kwargs),
            _show_allow_confirm_status=lambda *args, **kwargs: self.access_selection._show_allow_confirm_status(*args, **kwargs),
            _start_queued_run=lambda *args, **kwargs: self.run_dispatch._start_queued_run(*args, **kwargs),
            _working_messages=lambda: self._working_messages,
            buffer=self.buffer,
            dialogs=self.dialogs,
            runner=self.runner,
            set_status=lambda *args, **kwargs: self.set_status(*args, **kwargs),
            state=self.state,
            invalidate=lambda: self.application.invalidate(),
            on_execution_finished=self._on_execution_finished,
        )
        self.interaction_flow = InteractionFlow(
            skills=lambda: self.skills,
            _on_event_thread=lambda *args, **kwargs: self._on_event_thread(*args, **kwargs),
            access_selection=lambda: self.access_selection,
            buffer=self.buffer,
            dialogs=self.dialogs,
            drafts=self.drafts,
            model_selection=lambda: self.model_selection,
            theme_selection=lambda: self.theme_selection,
            run_dispatch=lambda: self.run_dispatch,
            runner=self.runner,
            sessions=lambda: self.sessions,
            set_status=lambda *args, **kwargs: self.set_status(*args, **kwargs),
            state=self.state,
            invalidate=lambda: self.application.invalidate(),
            finish_mcp=lambda interaction, **kwargs: finish_mcp_interaction(self, interaction, **kwargs),
            finish_secrets=lambda interaction, **kwargs: finish_secrets_interaction(self, interaction, **kwargs),
            finish_ssh=lambda interaction, **kwargs: finish_ssh_interaction(self, interaction, **kwargs),
            clear_secret_buffer=self._clear_secret_buffer,
            attach_process=self.attach_process_input,
        )
        self.sessions = SessionController(
            summaries=lambda: self.session_summaries,
            _restore_queued_to_editor=lambda *args, **kwargs: self._restore_queued_to_editor(*args, **kwargs),
            _run_blocking=lambda *args, **kwargs: self._run_blocking(*args, **kwargs),
            buffer=self.buffer,
            dialogs=self.dialogs,
            interaction_flow=lambda: self.interaction_flow,
            lifecycle=lambda: self.lifecycle,
            reset_session_view=lambda *args, **kwargs: self.reset_session_view(*args, **kwargs),
            runner=self.runner,
            set_status=lambda *args, **kwargs: self.set_status(*args, **kwargs),
            state=self.state,
            invalidate=lambda: self.application.invalidate(),
        )
        self.skills = SkillSelection(
            runner=self.runner, sessions=lambda: self.sessions, dialogs=self.dialogs,
            drafts=self.drafts, buffer=self.buffer, run_view=self.run_view,
            is_exiting=lambda: self.lifecycle.exiting, run_blocking=self._run_blocking,
            set_status=self.set_status, state=self.state,
            invalidate=lambda: self.application.invalidate(),
        )
        self.context_compaction = ContextCompaction(
            runner=self.runner, sessions=lambda: self.sessions, dialogs=self.dialogs,
            run_view=self.run_view, run_blocking=self._run_blocking,
            set_status=self.set_status, state=self.state,
            invalidate=lambda: self.application.invalidate(),
        )
        self.transcript_control = _TranscriptControl(
            document=self._transcript_document,
            cursor=self.transcript._transcript_cursor,
            on_scroll=self.transcript.scroll_transcript,
            on_select=self.transcript._select_transcript,
            selected_line=self.transcript._selected_transcript_line,
        )
        select_only_dialog = Condition(
            lambda: self.dialogs.current is not None
            and not self.dialogs.current.accepts_text
            and not self.dialogs.current.accepts_secret
        )
        self.interaction_control = _InteractionControl(
            text=self._interaction_text, focusable=select_only_dialog, on_scroll=self.transcript.scroll_transcript,
            on_body_scroll=self._scroll_interaction_body,
            controller=lambda: self.dialogs.current,
            on_select_outside=self.transcript._select_below_transcript,
            theme_provider=lambda: self.theme,
        )
        self.attachment_control = _ScrollableTextControl(
            text=self._attachment_text, focusable=False, on_scroll=self.transcript.scroll_transcript,
            on_select_outside=self.transcript._select_below_transcript,
        )
        self.footer_control = _ScrollableTextControl(
            text=self._footer_text, focusable=False, on_scroll=self.transcript.scroll_transcript,
            on_select_outside=self.transcript._select_below_transcript,
        )
        messages_path = effective_config_dir / "working_messages.yaml" if effective_config_dir else None
        self._working_messages = WorkingMessageRotation(load_working_messages(messages_path))
        self.status_control = _ScrollableTextControl(
            text=self._status_text, focusable=False, on_scroll=self.transcript.scroll_transcript,
            on_select_outside=self.transcript._select_below_transcript,
        )
        self.queue_control = _ScrollableTextControl(
            text=self._queue_text, focusable=False, on_scroll=self._scroll_queue,
        )
        self.queue_window = _TranscriptWindow(
            self.queue_control, scroll_offset=self._queue_offset,
            height=self._queue_height, wrap_lines=False, always_hide_cursor=True,
            dont_extend_height=True, style="class:status",
        )
        self.back_to_bottom_control = _BackToBottomControl(
            text=lambda: FormattedText([("class:back-to-bottom", "↓ Back to bottom · esc")])
            if self.dialogs.current is None and self.transcript.transcript_away_from_bottom() else FormattedText([]),
            focusable=False,
            on_scroll=self.transcript.scroll_transcript,
            on_click=self.transcript.follow_transcript,
            on_select_outside=self.transcript._select_below_transcript,
        )
        self.editor_control = _EditorScrollControl(
            buffer=self.buffer, focusable=True, focus_on_click=True,
            on_scroll=self.transcript.scroll_transcript,
            on_select_outside=self.transcript._select_below_transcript,
            input_processors=[
                _PastedContentProcessor(self.drafts.pasted),
                _PastedContentProcessor(self.drafts.skill, "skill-block"),
            ],
        )
        self.secret_editor = _EditorScrollControl(
            buffer=self.secret_buffer, focusable=True, focus_on_click=True,
            on_scroll=self.transcript.scroll_transcript,
            on_select_outside=self.transcript._select_below_transcript,
            input_processors=[PasswordProcessor(char="•")],
        )
        self.completion_control = _InlineCompletionControl(
            buffer=self.buffer,
            max_visible=display_limits.completion_menu_lines,
            on_accept=lambda: self.run_dispatch._accept_command_completion(self.buffer),
            invalidate=lambda: self.application.invalidate(),
            terminal_rows=lambda: self._terminal_size()[1],
            on_select_outside=self.transcript._select_below_transcript,
        )
        self.completion_window = Window(
            self.completion_control,
            wrap_lines=False,
            always_hide_cursor=True,
            dont_extend_height=True,
            style="class:completion-inline",
        )

        interaction_visible = Condition(lambda: self.dialogs.current is not None)
        secret_input_active = Condition(
            lambda: self.dialogs.current is not None and self.dialogs.current.accepts_secret
        )
        process_input_active = Condition(
            lambda: self.dialogs.current is None and self._attached_execution is not None
        )
        editor_visible = Condition(lambda: self.dialogs.current is None or self.dialogs.current.accepts_text)
        completion_visible = Condition(self._completion_visible)
        attachments_visible = Condition(lambda: bool(self.state.attachments) and self.dialogs.current is None)
        back_to_bottom_visible = Condition(self.transcript.transcript_away_from_bottom)

        def editor_height() -> Any:
            try:
                rows = self.application.output.get_size().rows
            except Exception:  # noqa: BLE001
                rows = 30
            # Keep at least one input row even in an extremely short terminal.
            terminal_limit = max(1, rows // 3)
            maximum = min(5, display_limits.editor_max_lines, terminal_limit)
            lines = self.editor_control.visible_rows(self._editor_width(), maximum)
            return Dimension(min=1, preferred=lines, max=maximum)

        def interaction_height() -> Any:
            controller = self.dialogs.current
            if controller is None:
                self._interaction_height_cache = None
                return Dimension(min=3)
            width = self._width()
            key = interaction_render_key(controller, width, theme_key=self.theme.key)
            cached = self._interaction_height_cache
            if cached is not None and cached[0] == key:
                lines = cached[1]
            else:
                unit = render_rich_unit(controller.render(theme=self.theme), width)
                lines = unit.line_count if unit.line_count else 3
                self._interaction_height_cache = (key, lines)
            try:
                rows = self.application.output.get_size().rows
            except Exception:  # noqa: BLE001
                rows = 30
            maximum = max(8, rows - 8)
            return Dimension(min=3, preferred=min(max(lines, 3), maximum), max=maximum)

        self.transcript_window = _TurnTranscriptWindow(
            self.transcript_control,
            # Rich already wraps each captured transcript line to the viewport.
            # Re-wrapping those padded lines here makes physical rows diverge
            # from _transcript_line_count, shifting the viewport and editor.
            wrap_lines=False,
            height=Dimension(min=3, weight=1),
            always_hide_cursor=True,
            viewport=self.transcript,
            document=self._transcript_document,
            theme_provider=lambda: self.theme,
        )
        self.interaction_divider_window = Window(height=1, char="─", style="class:interaction-divider")
        self.interaction_bottom_divider_window = Window(height=1, char="─", style="class:interaction-divider")
        self.interaction_hint_window = Window(
            _BackToBottomControl(
                text=FormattedText([("class:back-to-bottom", "↓ Back to bottom · esc")]),
                focusable=False, on_scroll=self.transcript.scroll_transcript,
                on_click=self.transcript.follow_transcript, on_select_outside=self.transcript._select_below_transcript,
            ),
            height=1, dont_extend_height=True,
            align=WindowAlign.CENTER,
        )
        body = HSplit([
            self.transcript_window,
            ConditionalContainer(
                Window(
                    self.attachment_control,
                    wrap_lines=True,
                    height=lambda: len(self.state.attachments),
                    dont_extend_height=True,
                    style="class:attachments",
                ),
                filter=attachments_visible,
            ),
            ConditionalContainer(
                self.interaction_hint_window,
                filter=back_to_bottom_visible & interaction_visible,
            ),
            ConditionalContainer(
                self.interaction_divider_window,
                filter=interaction_visible,
            ),
            ConditionalContainer(
                Window(
                    self.interaction_control,
                    # Rich already wraps this content at the viewport width.
                    # A second wrap invalidates interaction_height's row count.
                    wrap_lines=False,
                    height=interaction_height,
                    dont_extend_height=True,
                    always_hide_cursor=True,
                    style="class:interaction",
                ),
                filter=interaction_visible,
            ),
            # Queue sits above the status line so Working stays next to the
            # editor: growing or draining messages never moves it.
            ConditionalContainer(self.queue_window, filter=Condition(self._queue_expanded)),
            ConditionalContainer(
                Window(
                    self.status_control,
                    height=1,
                    wrap_lines=False,
                    always_hide_cursor=True,
                    dont_extend_height=True,
                    style="class:status",
                ),
                filter=Condition(self._status_visible),
            ),
            ConditionalContainer(
                self.interaction_bottom_divider_window,
                filter=interaction_visible | Condition(lambda: self.state.status == "Waiting for input"),
            ),
            ConditionalContainer(
                Window(
                    self.back_to_bottom_control,
                    height=1, dont_extend_height=True, align=WindowAlign.CENTER,
                ),
                filter=back_to_bottom_visible & ~interaction_visible,
            ),
            ConditionalContainer(
                Window(
                    _ScrollableTextControl(
                        text=self._process_input_banner_text,
                        focusable=False,
                        on_scroll=self.transcript.scroll_transcript,
                        on_select_outside=self.transcript._select_below_transcript,
                    ),
                    height=1,
                    wrap_lines=False,
                    always_hide_cursor=True,
                    dont_extend_height=True,
                    style="class:process-input-banner",
                ),
                filter=process_input_active,
            ),
            ConditionalContainer(
                build_input_editor(self.editor_control, height=editor_height),
                filter=editor_visible,
            ),
            ConditionalContainer(
                self.completion_window,
                filter=completion_visible,
            ),
            ConditionalContainer(
                build_input_editor(
                    self.secret_editor,
                    height=1,
                    wrap_lines=False,
                    prompt_style="class:secret-editor-prompt",
                    box_style="class:secret-editor",
                    border_style="class:secret-editor-border",
                ),
                filter=secret_input_active,
            ),
            Window(
                self.footer_control,
                height=FOOTER_LINES,
                style="class:footer",
                dont_extend_height=True,
            ),
        ])
        left = FloatContainer(body, [])
        visible = Condition(lambda: bool(self._companion_geometry()[0]))
        self.lain_buffer = Buffer(multiline=False)
        self.lain_editor = BufferControl(buffer=self.lain_buffer, focus_on_click=True)
        self._companion_chart = ActivityHeatmap(
            self.companion,
            self._checkpoint_tool_artifacts,
            theme_provider=self._companion_palette,
        )
        self._companion_panel = build_panel(
            self.companion,
            lambda: self._git_summary,
            self._companion_chart,
            build_input_editor(
                self.lain_editor,
                height=1,
                prompt_style=lambda: self._companion_palette().accent,
                wrap_lines=False,
            ),
            footer_rows=FOOTER_LINES,
            theme_provider=self._companion_palette,
        )
        sidebar = _SelectablePane(
            self._companion_panel,
            copy_selection=self._queue_clipboard_copy,
            invalidate=lambda: self.application.invalidate(),
            selection_scope=lambda: self.companion.session_generation,
        )
        focused = has_focus(self.lain_editor)
        self.bindings = create_bindings(self, lambda: time.monotonic(), ~focused)
        available = visible & Condition(lambda: self.dialogs.current is None)
        companion_keys = KeyBindings()

        @companion_keys.add("c-right", filter=available & has_focus(self.editor_control))
        def focus_lain(event):
            event.app.layout.focus(self.lain_editor)

        @companion_keys.add("c-left", filter=focused & available)
        @companion_keys.add("escape", filter=focused)
        def leave_lain(event):
            event.app.layout.focus(self.editor_control)

        @companion_keys.add("enter", filter=focused & available)
        def send_lain(event):
            result = self.companion.ask(self.lain_buffer.text)
            if result.startswith("已发给"):
                self.lain_buffer.reset()
            else:
                self.set_status(result)

        avatar = self._companion_panel.avatar

        def restore_focus(app):
            avatar.before_render(app)
            if not visible():
                sidebar.selection.clear_selection()
            self._sync_attached_pty_size()
            if secret_input_active():
                if app.layout.current_control is not self.secret_editor:
                    app.layout.focus(self.secret_editor)
                return
            if select_only_dialog():
                if app.layout.current_control is not self.interaction_control:
                    app.layout.focus(self.interaction_control)
                return
            if app.layout.current_control in (self.secret_editor, self.interaction_control):
                app.layout.focus(self.editor_control)
            if app.layout.current_control is self.lain_editor and not available():
                app.layout.focus(self.editor_control)
        title = FormattedText([("class:title-brand", "DeepAgentCLI"),
                               ("class:title-version", f" v{package_version()}  terminal coding agent")])
        title_bar = HSplit([Window(FormattedTextControl(title), height=1),
                            Window(height=1, char="─", style="class:title-divider")])
        # A short approval needs room for its heading, selection and keyboard hints.
        show_title = Condition(lambda: self.dialogs.current is None or self.application.output.get_size().rows >= 20)
        root = HSplit([
            ConditionalContainer(title_bar, show_title),
            VSplit([left, ConditionalContainer(Window(width=1, char="│", style=lambda: self._companion_palette().border), visible),
                    ConditionalContainer(sidebar, visible)]),
        ], style="class:app-canvas")
        self.application: Application[None] = CoalescedApplication(
            layout=Layout(root, focused_element=self.editor_control),
            key_bindings=merge_key_bindings([self.bindings, companion_keys]),
            before_render=restore_focus,
            after_render=avatar.after_render,
            full_screen=True,
            mouse_support=Condition(lambda: not self._exiting),
            style=DynamicStyle(self._effective_ptk_style),
            color_depth=self._detect_color_depth(output),
            input=input,
            output=output,
            auto_refresh_interval=self._auto_refresh_interval,
        )
        self.application.ttimeoutlen = 0.05
        self.application.timeoutlen = 0.10
        if self.keymap.warning:
            self.state.add_system(self.keymap.warning, error=True)
        if self._working_messages.config.warning:
            self.state.add_system(self._working_messages.config.warning, error=True)
        for notice in theme_notices:
            self.state.add_system(notice, error=True)
        if self.runner.on_event is None:
            self.runner.on_event = self._on_event_thread

    @staticmethod
    def _detect_color_depth(output: Output | None) -> ColorDepth | None:
        """Enable 24-bit TrueColor automatically on modern terminals (WSL2/WT/COLORTERM).

        prompt_toolkit defaults xterm-256color to DEPTH_8_BIT even when COLORTERM=truecolor
        or running inside Windows Terminal / WSL2, which quantizes dark themes and pixel
        icons to grayscale. Explicit env overrides (NO_COLOR, PROMPT_TOOLKIT_COLOR_DEPTH)
        and caller-provided output depths always take precedence.
        """
        env_depth = ColorDepth.from_env()
        if env_depth is not None:
            return env_depth
        if output is not None:
            if isinstance(output, DummyOutput) or getattr(output, "default_color_depth", None) is not None:
                return None
        term = os.environ.get("TERM", "").strip().lower()
        if term in ("dumb",):
            return ColorDepth.DEPTH_1_BIT
        if term in ("linux", "eterm-color"):
            return ColorDepth.DEPTH_4_BIT
        colorterm = os.environ.get("COLORTERM", "").strip().lower()
        term_program = os.environ.get("TERM_PROGRAM", "").strip()
        if (
            colorterm in ("truecolor", "24bit")
            or os.environ.get("WT_SESSION")
            or os.environ.get("WSL_DISTRO_NAME")
            or term_program in {
                "vscode", "iTerm.app", "WezTerm", "Alacritty", "ghostty",
                "WarpTerminal", "Hyper", "rio", "Tabby",
            }
            or any(tok in term for tok in ("truecolor", "24bit", "kitty", "ghostty", "alacritty", "wezterm", "foot", "konsole", "gnome", "vte"))
        ):
            return ColorDepth.DEPTH_24_BIT
        return None

    def _companion_palette(self) -> CompanionPalette:
        return self.theme.companion if self._companion_follow_theme else DEFAULT_THEME.companion

    def _effective_ptk_style(self) -> Style:
        companion = self._companion_palette()
        cached = self._ptk_style_cache
        if cached is not None and cached[0] == self.theme.key and cached[1] == companion:
            return cached[2]
        built = self.theme.ptk_style(companion=companion)
        self._ptk_style_cache = (self.theme.key, companion, built)
        return built

    def apply_theme(self, theme: TuiTheme | str, *, persist: bool = False) -> TuiTheme:
        """Apply a theme live across Chrome, Transcript, Interactions, Syntax, and Companion."""
        if isinstance(theme, str):
            resolved, warning = self.theme_registry.resolve(theme)
            if warning:
                self.state.add_system(warning, error=True)
        else:
            resolved = theme
        self.theme = resolved
        self._ptk_style_cache = None
        self._renderer.set_theme(resolved)
        self._interaction_height_cache = None
        self._queue_preview_cache = None
        self._companion_chart.invalidate_theme()
        if hasattr(self._companion_panel, "chat_rows"):
            self._companion_panel.chat_rows.invalidate_theme()
        if persist:
            try:
                self.theme_registry.save_persisted_theme_name(
                    resolved.name, config_default=self._config_theme_default,
                )
            except OSError as exc:
                self.state.add_system(f"Could not save theme preference: {exc}", error=True)
        self.application.invalidate()
        return resolved

    def run(self) -> None:
        asyncio.run(self.run_async())

    async def run_async(self) -> None:
        self.run_view.loop = asyncio.get_running_loop()
        installed = self._install_signal_handlers(self.run_view.loop)
        try:
            self._start_git_watch()
            with self._capture_runtime_logs():
                try:
                    await self.sessions.start()
                    for job in (self.companion.monitor, self.companion.observe):
                        self.lifecycle.spawn(job(), stop=TaskStop.CANCEL, name=f"companion-{job.__name__}")
                    await self.application.run_async(pre_run=self._before_ui)
                finally:
                    self._companion_panel.avatar.close(self.application)
                    await self.lifecycle.shutdown()
                    await self.companion.finish()
        finally:
            # Removing a handler restores SIG_DFL, so a signal during
            # runner.close() terminates the process directly.
            for sig in installed:
                self.run_view.loop.remove_signal_handler(sig)

    def _install_signal_handlers(self, loop: asyncio.AbstractEventLoop) -> list[signal.Signals]:
        installed: list[signal.Signals] = []
        for sig in (signal.SIGTERM, signal.SIGHUP):
            try:
                loop.add_signal_handler(sig, self._on_terminate_signal, sig)
            except (NotImplementedError, RuntimeError, ValueError):
                continue
            installed.append(sig)
        return installed

    def _on_terminate_signal(self, sig: signal.Signals) -> None:
        """First signal leaves through the normal exit path; a second one stops now."""
        if self.terminated_by is None:
            self.terminated_by = sig
            if not self.application.is_running:
                # application.exit() needs a running UI; pre_run exits instead.
                return
            try:
                self.lifecycle.request_exit()
            except OSError:
                # SIGHUP: the terminal may already be gone.
                pass
            return
        restore_terminal_modes()
        signal.signal(sig, signal.SIG_DFL)
        os.kill(os.getpid(), sig)

    def _before_ui(self) -> None:
        if self.terminated_by is not None:
            self.lifecycle.request_exit()
            return
        self._start_mcp_connections()

    def _start_mcp_connections(self) -> None:
        manager = getattr(self.runner, "mcp", None)
        if manager is None or not manager.enabled or not manager.list_servers():
            return
        from agent.cli.mcp_ui import _start_operation
        _start_operation(self, manager.connect_pending, quiet_success=True)

    @contextmanager
    def _capture_runtime_logs(self) -> Iterator[None]:
        """Keep MCP logs in a private background file, away from terminal/UI output."""
        if getattr(self, "_runtime_logs_active", False):
            yield
            return
        class TranscriptHandler(logging.Handler):
            def emit(handler_self, record: logging.LogRecord) -> None:
                if record.levelno < logging.WARNING:
                    return
                message = record.getMessage()
                if self.run_view.loop is not None and self.run_view.loop.is_running():
                    self.run_view.loop.call_soon_threadsafe(self._show_runtime_log, message)
                else:
                    self._show_runtime_log(message)

        handler = TranscriptHandler()
        mcp_handler: logging.Handler = logging.NullHandler()
        if self._mcp_log_path is not None:
            self._mcp_log_path.parent.mkdir(parents=True, mode=0o700, exist_ok=True)
            self._mcp_log_path.parent.chmod(0o700)
            mcp_handler = MCPLogHandler(
                self._mcp_log_path, maxBytes=2 * 1024 * 1024, backupCount=2, encoding="utf-8",
            )
            mcp_handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(name)s: %(message)s"))
        previous_showwarning = warnings.showwarning

        def show_warning(message, category, filename, lineno, file=None, line=None):
            if file is not None:
                previous_showwarning(message, category, filename, lineno, file=file, line=line)
                return
            text = f"{category.__name__}: {str(message)[:2000]}"
            if any(part in str(filename).replace("\\", "/").split("/") for part in ("fastmcp", "mcp", "key_value")):
                logging.getLogger("mcp").warning(text)
                return
            if self.run_view.loop is not None and self.run_view.loop.is_running():
                self.run_view.loop.call_soon_threadsafe(self._show_runtime_log, text)
            else:
                self._show_runtime_log(text)

        previous = []
        for name in ("deepagents.backends.filesystem", "fastmcp", "mcp"):
            logger = logging.getLogger(name)
            previous.append((logger, logger.handlers[:], logger.propagate))
            logger.handlers = [handler if name == "deepagents.backends.filesystem" else mcp_handler]
            logger.propagate = False
        try:
            self._runtime_logs_active = True
            with warnings.catch_warnings():
                warnings.showwarning = show_warning
                yield
        finally:
            self._runtime_logs_active = False
            for logger, handlers, propagate in previous:
                logger.handlers = handlers
                logger.propagate = propagate
            handler.close()
            mcp_handler.close()

    def _show_runtime_log(self, message: str) -> None:
        self.state.add_system(message)
        self.application.invalidate()

    def _start_git_watch(self) -> None:
        if self._git_task is not None:
            return
        self._git_task = self.lifecycle.spawn(self._watch_git(), stop=TaskStop.CANCEL, name="git-watch")

    async def _watch_git(self) -> None:
        """Keep the Companion Git card fresh without ever blocking a render pass."""
        while True:
            summary = await self._git.refresh()
            self.companion.git_changed(summary)
            if summary != self._git_summary:
                self._git_summary = summary
                self.application.invalidate()
            await asyncio.sleep(REFRESH_SECONDS)

    async def _stop_git_watch(self) -> None:
        task = self._git_task
        if task is None:
            return
        try:
            if not task.done():
                task.cancel()
            await task
        except asyncio.CancelledError:
            pass
        finally:
            self._git_task = None

    def continue_session_message(self) -> str | None:
        if not self.runner.thread_has_content():
            return None
        model = self.runner.current_model()
        model_name = model_display_name(model) if model is not None else "fixed model"
        return (
            "To continue this session, run:\n"
            "\n"
            f"  deep-agent resume {self.runner.thread_id}\n"
            "\n"
            f"Or run deep-agent resume and select. Model: {model_name} · {self.runner.reasoning_effort()}"
        )

    def set_status(self, text: str, *, transient: bool = True, panel_hint: bool = False) -> None:
        """临时提示显示一秒后恢复原状态，持续状态由调用方显式指定。"""
        previous = self.state.status
        if self._status_notice == previous:
            previous = self._status_before_notice
        if previous == "Reading clipboard…" or (
            self.dialogs.current is None and self._status_is_panel_hint
        ):
            previous = "Working…  Esc to cancel" if self.state.running else "Ready"
        if self._status_notice_handle is not None:
            self._status_notice_handle.cancel()
            self._status_notice_handle = None
        self._status_notice = None
        self._status_is_panel_hint = bool(panel_hint) and not transient
        self.state.status = text
        if transient:
            try:
                loop = asyncio.get_running_loop()
            except RuntimeError:
                loop = self.run_view.loop
            if loop is not None and loop.is_running():
                self._status_before_notice = previous
                self._status_notice = text
                self._status_notice_handle = loop.call_later(
                    DOUBLE_PRESS_WINDOW_SECONDS if text == INPUT_CLEARED_HINT else STATUS_NOTICE_SECONDS,
                    self._hide_status_notice,
                )
        self.application.invalidate()

    def _show_input_cleared_hint(self) -> None:
        """空闲时短暂提示输入已清空，执行和待处理状态保持原样。"""
        if (self.state.running or self.run_view.compacting or self.state.compacting
                or self.state.status == "Waiting for input"
                or self.state.status.endswith("still pending · F2 to decide")):
            self.application.invalidate()
            return
        self.set_status(INPUT_CLEARED_HINT)

    def _cancel_status_notice(self) -> None:
        if self._status_notice_handle is not None:
            self._status_notice_handle.cancel()
            self._status_notice_handle = None

    def _hide_status_notice(self) -> None:
        """仅恢复仍有效的提示，避免覆盖后来出现的运行或审批状态。"""
        self._status_notice_handle = None
        notice = self._status_notice
        self._status_notice = None
        if self.state.status == notice:
            previous = self._status_before_notice
            if previous == "Compacting context" and not (self.run_view.compacting or self.state.compacting):
                previous = "Ready"
            self.set_status(previous, transient=False)


    def show_help(self) -> None:
        shortcuts = (
            ("Enter", "Submit"),
            ("Ctrl+J", "Insert a newline"),
            ("Alt+Enter", "Queue a follow-up"),
            ("Tab", "Accept completion or open subcommand completions"),
            ("Shift+Tab", "Step back in multi-step interactions"),
            ("Esc", "Cancel, close completion/dialog, or restore queued input"),
            ("PgUp / PgDn", "Scroll transcript, overflowing panel, or queue"),
            ("Ctrl+Home / End", "Jump to top or bottom of transcript"),
            ("← / →", "Jump between turns with empty input"),
            ("↑ / ↓", "Navigate completions/options or move cursor by display row"),
            ("Ctrl+→ / Ctrl+←", "Switch focus to / from Companion"),
            ("Ctrl+P / Alt+P", "Select the next or previous model"),
            ("Alt+Up", "Restore queued input"),
            ("Ctrl+O", "Expand tool output"),
            ("Ctrl+A", "Expand SubAgent results"),
            ("Ctrl+R", "Expand file changes"),
            ("F2", "Reopen a pending interaction"),
            ("Ctrl+T", "Toggle thinking"),
            ("Ctrl+B", "Toggle long messages"),
            ("Click card title", "Collapse or expand a tool card"),
            ("Mouse drag", "Select and copy transcript text"),
            ("Ctrl+V / Alt+V", "Paste image or text"),
            ("Ctrl+C", "Clear input or exit"),
            ("Ctrl+D", "Exit"),
        )
        commands = [(f"/{item.name}", item.description) for item in self.commands]
        width = max(get_cwidth(label) for label, _ in [*shortcuts, *commands])

        def rows(entries: Iterable[tuple[str, str]]) -> str:
            return "\n".join(label + " " * (width - get_cwidth(label) + 2) + value for label, value in entries)

        self.state.add_command_panel(
            "/help", f"Keyboard shortcuts\n{rows(shortcuts)}\n\nCommands\n{rows(commands)}",
        )

    def show_status(self) -> None:
        model = self.runner.current_model()
        model_name = model.model if model else "fixed model"
        workspace = self._workspace()
        instructions = workspace / "AGENTS.md"
        session_id = self.runner.thread_id
        title = self.session_summaries.label(session_id)
        permissions = f"{self.runner.sandbox_mode()}/{self.runner.permission_mode().value}"
        ssh_status = self.runner.ssh_status()
        if ssh_status.get("active"):
            state_tag = "" if ssh_status.get("connected") else " [DISCONNECTED]"
            server_label = f"SSH · {ssh_status['alias']} ({ssh_status['target']}){state_tag}"
            dir_label = f"{ssh_status['remote_dir']} (local: {format_workspace_path(workspace)})"
            perm_label = f"{permissions} (ssh-scope/permission, no bwrap)"
        else:
            server_label = "local AgentRuntime"
            dir_label = format_workspace_path(workspace)
            perm_label = f"{permissions} (sandbox/permission)"
        rows = [
            ("Model", f"{model_name} (reasoning {self.runner.reasoning_effort()})"),
            ("Model provider", model.source if model and model.source else "<unknown>"),
            ("Directory", dir_label),
            ("Permissions", perm_label),
            ("AGENTS.md", format_workspace_path(instructions) if instructions.is_file() else "<none>"),
            ("Thread name", title if title and title != session_id else "<none>"),
            ("Session", session_id or "<none>"),
        ]
        if ssh_status.get("active") and ssh_status.get("forwards"):
            fwd_text = ", ".join(
                f"127.0.0.1:{lp}→:{rp}" for lp, rp in sorted(ssh_status["forwards"].items())
            )
            rows.append(("SSH forwards", fwd_text))
        heading = f">_ DeepAgent CLI (v{package_version()})"
        lines = [heading, "", "Visit https://github.com/ADaozz/deep_agent_cli to view project.", ""]

        def row(label: str, value: str) -> str:
            return f"{label + ':':<21}{value}"

        lines.extend([row("Server", server_label), ""])
        lines.extend(row(label, value) for label, value in rows)
        context = format_context_meter(
            self.state.usage, self.runner.context_window(),
            empty_session=self.state.context_pristine and not self.state.running,
        )
        lines.extend(["", row("Context window", context)])
        self.state.add_command_panel("/status", "\n".join(lines), styled_spans=((0, len(heading), "bold"),))

    def show_status_details(self) -> None:
        prepared = self.runner.prepared
        tool_names = ", ".join(prepared.model_tool_names)
        tool_count = len(prepared.model_tool_names)
        tool_line = f"Tools: {tool_count}" + (f" · {tool_names}" if tool_names else "")
        model = self.runner.current_model()
        pending_model = self.runner.pending_model()
        model_line = (
            f"Model: {model_display_name(model)} · reasoning: {self.runner.reasoning_effort()}"
            + (f" → {model_display_name(pending_model)} (pending)" if pending_model else "")
            + f"\nInputs: {', '.join(model.input)}\n"
            if model is not None else "Model: (fixed)\n"
        )
        pending_effort = self.runner.pending_reasoning_effort()
        if pending_effort is not None:
            model_line += f"Reasoning: {self.runner.reasoning_effort()} → {pending_effort} (pending)\n"
        self.state.add_command_panel(
            "/status details",
            f"Status: {'running' if self.state.running else 'idle'}\n"
            f"{model_line}"
            f"{tool_line}\n"
            f"{self._model_metrics_lines()}\n\n"
            f"{self._tool_usage_lines()}"
        )

    def _tool_usage_lines(self) -> str:
        models, rows = tool_usage_by_model(self.state.model_metrics_history)
        if not rows:
            return "Tool usage: none yet"
        header = ["Tool", *models]
        table = [header, *([name, *(str(row.get(model, 0)) for model in models)] for name, row in rows)]
        widths = [max(get_cwidth(line[index]) for line in table) for index in range(len(header))]

        def format_line(cells: list[str]) -> str:
            name = cells[0] + " " * (widths[0] - get_cwidth(cells[0]))
            values = (" " * (widths[i] - get_cwidth(cell)) + cell for i, cell in enumerate(cells[1:], 1))
            return "  " + "  ".join([name, *values]).rstrip()

        return "Tool usage\n" + "\n".join(format_line(line) for line in table)

    def _model_metrics_lines(self) -> str:
        groups = model_metric_groups(self.state.model_metrics_history)
        if not groups:
            profile = self.runner.current_model()
            groups = model_metric_groups([{
                "model": profile.model if profile is not None else "unknown",
                "reasoning_effort": self.runner.reasoning_effort(),
            }])
        sections = []
        for group in groups:
            model = group["model"]
            effort = group["reasoning_effort"]
            label = f"{model}-{effort}" if effort != "default" else model
            lines = [label]
            for name, value in (
                ("5% low TPS", group["tps_low"]),
                ("5% top TPS", group["tps_top"]),
                ("Average TPS", group["tps_average"]),
            ):
                lines.append(f"  {name}: " + (f"{value:.1f}" if value is not None else "--"))
            sections.append("\n".join(lines))
        return "\n\n".join(sections)

    def new_session(self) -> None:
        self.sessions.new_session()

    async def resume_session(self, arg: str = "") -> None:
        await self.sessions.resume(arg)

    def _clear_secret_buffer(self) -> None:
        """Erase the isolated secret editor buffer, undo/redo stacks, and prompt_toolkit kill-ring."""
        self.secret_buffer.reset(append_to_history=False)
        self.secret_buffer._undo_stack.clear()
        self.secret_buffer._redo_stack.clear()
        app = getattr(self, "application", None)
        clipboard = getattr(app, "clipboard", None)
        if clipboard is not None:
            ring = getattr(clipboard, "_ring", None)
            if ring is not None and hasattr(ring, "clear"):
                ring.clear()
            if hasattr(clipboard, "set_text"):
                clipboard.set_text("")

    @property
    def attached_execution_id(self) -> str | None:
        return self._attached_execution[0] if self._attached_execution is not None else None

    def _process_input_banner_text(self) -> FormattedText:
        if self._attached_execution is None:
            return FormattedText([])
        exec_id, mode = self._attached_execution
        text = (
            f" ⌨ Process stdin · {exec_id} ({mode}) · "
            "Enter send · Ctrl+D EOF · Ctrl+C interrupt · Esc detach (plain input)"
        )
        return FormattedText([("class:process-input-banner", _truncate_cells(text, self._width()))])

    def _sync_attached_pty_size(self) -> None:
        if self._attached_execution is None:
            return
        exec_id, mode = self._attached_execution
        if mode != "pty":
            return
        try:
            size = self.application.output.get_size()
            dims = (max(1, int(size.rows)), max(1, int(size.columns)))
        except Exception:  # noqa: BLE001
            return
        if dims == self._attached_pty_size:
            return
        try:
            self.runner.resize_execution(exec_id, dims[0], dims[1])
            self._attached_pty_size = dims
        except Exception:  # noqa: BLE001
            pass

    def attach_process_input(self, execution_id: str, stdin_mode: str) -> None:
        self._attached_execution = (execution_id, stdin_mode)
        self._attached_pty_size = None
        self._sync_attached_pty_size()
        self.set_status(f"Process input mode: {execution_id} ({stdin_mode}) · Esc to detach", transient=False)
        self.application.invalidate()

    def _drop_queued_stdin(self, execution_id: str | None = None, *, cancel_task: bool = False) -> None:
        if execution_id is None:
            self._stdin_queue.clear()
        else:
            self._stdin_queue = deque(
                item for item in self._stdin_queue if item[0] != execution_id
            )
        if cancel_task and self._stdin_task is not None and not self._stdin_task.done():
            self._stdin_task.cancel()
            self._stdin_task = None

    def detach_process_input(
        self,
        *,
        announce: bool = True,
        reason: str = "",
        drop_pending: bool = False,
    ) -> None:
        if self._attached_execution is None:
            if drop_pending:
                self._drop_queued_stdin(None, cancel_task=True)
            return
        exec_id = self._attached_execution[0]
        self._attached_execution = None
        self._attached_pty_size = None
        if drop_pending:
            self._drop_queued_stdin(exec_id, cancel_task=True)
        if announce:
            self.set_status(reason or f"Detached from process {exec_id} (still running)")
        self.application.invalidate()

    def _on_execution_finished(self, execution_id: str) -> None:
        if execution_id:
            self._drop_queued_stdin(execution_id)
        if execution_id and self.attached_execution_id == execution_id:
            self.detach_process_input(
                reason=f"Process {execution_id} finished · returned to chat input",
                drop_pending=True,
            )

    def handle_stdin_command(self, arg: str) -> None:
        text = arg.strip()
        if text.lower() in {"off", "detach"}:
            if self._attached_execution is None:
                self.set_status("Not attached to any process")
            else:
                self.detach_process_input()
            return
        active = self.runner.list_active_executions()
        if text:
            matches = [
                item for item in active
                if str(item.get("execution_id") or "") == text
                or str(item.get("execution_id") or "").startswith(text)
            ]
            if not matches:
                self.state.add_system(f"No active interactive process matching {text!r}.", error=True)
                return
            if len(matches) > 1:
                self.state.add_system(f"Multiple active processes match {text!r}; pass the full execution_id.", error=True)
                return
            match = matches[0]
            self.attach_process_input(str(match["execution_id"]), str(match.get("stdin_mode") or "pipe"))
            return
        if not active:
            self.state.add_system("No active interactive process (pipe/pty) in this session.")
            return
        if len(active) == 1:
            only = active[0]
            self.attach_process_input(str(only["execution_id"]), str(only.get("stdin_mode") or "pipe"))
            return
        if self.dialogs.current is not None:
            self.set_status("Finish the current interaction before attaching to a process")
            return
        self.dialogs.current = InteractionController(
            kind="process_attach",
            title="Attach process stdin",
            question="Select a running interactive process. Plain process input is not a secure credential channel.",
            fields=[{
                "id": "execution_id",
                "type": "single_select",
                "label": "Process",
                "required": True,
                "options": [
                    {
                        "value": str(item["execution_id"]),
                        "label": f"{item['execution_id']} ({item.get('stdin_mode')})",
                        "description": str(item.get("command") or "")[:80],
                    }
                    for item in active
                ],
            }],
        )
        self.application.invalidate()

    def _report_stdin_sent(self, exec_id: str, mode: str, chars: str, action: str) -> None:
        if action == "close" or chars == "\x04":
            self.set_status(f"Sent EOF to {exec_id} ({mode})")
        elif action == "cancel" or chars == "\x03":
            self.set_status(f"Sent interrupt to {exec_id} ({mode})")
        else:
            self.set_status(f"Sent input to {exec_id} ({mode})")

    def _handle_stdin_error(self, exec_id: str, exc: Exception) -> bool:
        message = str(exc)
        self.state.add_system(f"Process input error ({exec_id}): {message}", error=True)
        if any(tok in message.lower() for tok in ("already finished", "not running", "has finished")):
            self._drop_queued_stdin(exec_id)
            if self.attached_execution_id == exec_id:
                self.detach_process_input(
                    reason=f"Process {exec_id} ended · returned to chat input",
                    drop_pending=False,
                )
        else:
            self.set_status(f"Process input error: {message}")
        return False

    def _send_stdin(self, exec_id: str, chars: str, action: str) -> Exception | None:
        """Run the blocking delivery; return the exception for shared handling."""
        try:
            self.runner.send_execution_input(exec_id, chars=chars, action=action)
        except KeyError as exc:
            return exc
        except (ValueError, OSError, TimeoutError, NotImplementedError) as exc:
            return exc
        return None

    def _finish_stdin(
        self, exec_id: str, mode: str, chars: str, action: str, error: Exception | None,
    ) -> bool:
        """Shared sync/async result and exception handling."""
        if isinstance(error, KeyError):
            self._drop_queued_stdin(exec_id)
            if self.attached_execution_id == exec_id:
                self.detach_process_input(reason=f"Process {exec_id} finished · returned to chat input")
            return False
        if error is not None:
            if not self.lifecycle.exiting:
                return self._handle_stdin_error(exec_id, error)
            return False
        if not self.lifecycle.exiting:
            self._report_stdin_sent(exec_id, mode, chars, action)
        return True

    def _deliver_stdin_sync(self, exec_id: str, mode: str, chars: str, action: str) -> bool:
        return self._finish_stdin(
            exec_id, mode, chars, action, self._send_stdin(exec_id, chars, action),
        )

    async def _dispatch_stdin_item(self, exec_id: str, mode: str, chars: str, action: str) -> bool:
        try:
            error = await asyncio.to_thread(self._send_stdin, exec_id, chars, action)
        except asyncio.CancelledError:
            raise
        return self._finish_stdin(exec_id, mode, chars, action, error)

    async def _drain_stdin_queue(self) -> None:
        try:
            while self._stdin_queue:
                if self.lifecycle.exiting:
                    self._stdin_queue.clear()
                    return
                exec_id, mode, chars, action = self._stdin_queue.popleft()
                ok = await self._dispatch_stdin_item(exec_id, mode, chars, action)
                if not ok and self.attached_execution_id != exec_id:
                    self._drop_queued_stdin(exec_id)
        finally:
            if self._stdin_task is asyncio.current_task():
                self._stdin_task = None

    async def flush_process_input(self) -> None:
        """Await queued async process stdin deliveries until the queue drains."""
        while self._stdin_task is not None and not self._stdin_task.done():
            task = self._stdin_task
            try:
                await asyncio.shield(task)
            except asyncio.CancelledError:
                break

    def send_attached_input(self, *, chars: str = "", action: str = "write") -> bool:
        if self._attached_execution is None or self.lifecycle.exiting:
            return False
        exec_id, mode = self._attached_execution
        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            loop = self.run_view.loop
        if loop is None or not loop.is_running():
            return self._deliver_stdin_sync(exec_id, mode, chars, action)
        if action == "cancel" or (action == "write" and chars == "\x03"):
            # Dispatch process interrupt immediately without blocking behind a stalled write ACK.
            self._drop_queued_stdin(exec_id)
            self.set_status(f"Interrupting {exec_id} ({mode})…")
            self.lifecycle.spawn(
                self._dispatch_stdin_item(exec_id, mode, chars if action == "write" else "", action),
                stop=TaskStop.CANCEL,
                name="process-stdin-cancel",
            )
            return True
        self._stdin_queue.append((exec_id, mode, chars, action))
        if action == "close" or chars == "\x04":
            self.set_status(f"Sending EOF to {exec_id} ({mode})…")
        else:
            self.set_status(f"Sending input to {exec_id} ({mode})…")
        if self._stdin_task is None or self._stdin_task.done():
            self._stdin_task = self.lifecycle.spawn(
                self._drain_stdin_queue(),
                stop=TaskStop.CANCEL,
                name="process-stdin",
            )
        return True

    def reset_session_view(self) -> None:
        """Drop editor chrome that belonged to the previous session."""
        self.companion.sync_session()
        self.lain_buffer.reset()
        self.detach_process_input(announce=False, drop_pending=True)
        self.interaction_flow.dismiss_current_dialog(clear_deferred=True)
        self._clear_secret_buffer()
        self._secret_draft = {}
        self._mcp_draft = {}
        self._ssh_draft = {}
        self.skills._clear_skill_draft()
        self.transcript.clear_transcript_selection()
        self._interaction_height_cache = None
        self.slash_completer.accepted_text = None
        self.slash_completer.subcommand_command = None
        self.transcript.jump_message_id = None
        self.transcript.transcript_anchor = None
        self.transcript._unit_anchor = None
        self._renderer.clear()


    def _restore_queued_to_editor(self, buffer: Any) -> list[str]:
        """Pull unapplied steering/follow-up back into the editor (pi Esc / Alt+Up)."""
        from agent.cli.state import MessageBlock

        restored_parts = self.runner.take_unapplied_messages()
        self.state.blocks = [
            block for block in self.state.blocks
            if not (isinstance(block, MessageBlock) and block.pending)
        ]
        self.state.pending_user_ids.clear()
        if restored_parts:
            existing = buffer.text.strip()
            restored = "\n\n".join(restored_parts)
            text = f"{existing}\n\n{restored}" if existing else restored
            buffer.text = text
            buffer.cursor_position = len(text)
        return restored_parts

    @property
    def _exiting(self) -> bool:
        return self.lifecycle.exiting

    @property
    def _last_ctrl_c(self) -> float | None:
        """Double-press clock. Owned by InputActionRouter; exposed for existing checks."""
        return self._input_actions.last_ctrl_c

    def _completion_visible(self) -> bool:
        state = self.buffer.complete_state
        return (
            self.dialogs.current is None
            and self._attached_execution is None
            and state is not None
            and bool(state.completions)
        )

    def _input_view(self, buffer: Buffer) -> InputView:
        text = buffer.text
        interaction = self.dialogs.current
        return InputView(
            has_interaction=interaction is not None,
            custom_entry=bool(interaction is not None and interaction.custom_entry),
            completion_open=bool(buffer.complete_state is not None and buffer.complete_state.completions),
            slash_line=text.startswith("/") and "\n" not in text,
            transcript_away=self.transcript.transcript_away_from_bottom(),
            session_waiting=self.sessions.waiting,
            compacting=self.run_view.compacting,
            running=self.state.running,
            cancel_sent=self.run_view.cancel_sent,
            mcp_busy=self.mcp_controller.busy,
            background_running=self.runner.background_task_count() > 0,
            buffer_empty=not text,
            exiting=self._exiting,
        )

    def apply_input_action(self, action: InputAction, buffer: Buffer) -> None:
        """Perform one decision from InputActionRouter. Does not choose another."""
        if action is InputAction.NONE:
            return
        if action is InputAction.DISMISS_COMPLETION:
            # Dismiss the menu without cancel_completion restoring its pre-selection document.
            buffer.complete_state = None
            self.slash_completer.subcommand_command = None
            self.application.invalidate()
            return
        if action is InputAction.CLEAR_SLASH_LINE:
            self.slash_completer.accepted_text = None
            self.slash_completer.subcommand_command = None
            buffer.reset()
            self.drafts.pasted.clear()
            self.drafts.skill.clear()
            self.application.invalidate()
            return
        if action is InputAction.FOLLOW_TRANSCRIPT:
            self.transcript.follow_transcript()
            return
        if action is InputAction.CANCEL_COMPLETION:
            self.slash_completer.subcommand_command = None
            buffer.cancel_completion()
            return
        if action is InputAction.CANCEL_SESSION_WAIT:
            self.sessions.cancel_wait()
            return
        if action is InputAction.EXIT_CUSTOM_ENTRY:
            assert self.dialogs.current is not None
            self.dialogs.current.exit_custom_entry()
            buffer.reset()
            self.drafts.pasted.clear()
            self.drafts.skill.clear()
            self.application.invalidate()
            return
        if action is InputAction.CANCEL_INTERACTION:
            self.interaction_flow._finish_interaction(cancelled=True)
            return
        if action is InputAction.WAIT_FOR_COMPACTION:
            self.set_status("Wait for compaction to finish")
            return
        if action is InputAction.CANCEL_ALREADY_SENT:
            self.set_status("Cancelling… waiting for the run to stop", transient=False)
            self.application.invalidate()
            return
        if action is InputAction.CANCEL_RUN:
            self.run_view.send_queue_after_cancel = bool(self.runner.control.pending_message_texts())
            self.run_view.cancel_sent = True
            self.runner.request_cancel()
            if self.run_view.send_queue_after_cancel:
                self.set_status("Interrupting… queued messages will be sent next", transient=False)
            else:
                self.set_status("Cancelling…", transient=False)
            self.application.invalidate()
            return
        if action is InputAction.CANCEL_BACKGROUND:
            self.runner.cancel_background_tasks()
            self.set_status("Cancelling background subagents…")
            self.application.invalidate()
            return
        if action is InputAction.MCP_STILL_RUNNING:
            self.set_status(
                "MCP is still running in the background; wait for completion or timeout",
                transient=False,
            )
            self.application.invalidate()
            return
        if action is InputAction.CLEAR_INPUT:
            if buffer is self.secret_buffer:
                self._clear_secret_buffer()
            else:
                buffer.reset()
                if buffer is not self.lain_buffer:
                    self.slash_completer.accepted_text = None
                    self.slash_completer.subcommand_command = None
                    self.drafts.pasted.clear()
                    self.drafts.skill.clear()
                    self.state.attachments.clear()
            self._show_input_cleared_hint()
            return
        if action is InputAction.REQUEST_EXIT:
            self.exit()
            return
        if action is InputAction.DELETE_AFTER_CURSOR:
            buffer.delete()
            return
        raise AssertionError(f"Unhandled input action: {action}")

    def request_command_exit(self) -> None:
        """`/exit` uses the same exit action as an empty Ctrl+D."""
        self.apply_input_action(self._input_actions.decide_exit_command(), self.buffer)

    def exit(self) -> None:
        """Ask the lifecycle to leave. Resource shutdown happens after the prompt loop."""
        self.detach_process_input(announce=False, drop_pending=True)
        self._clear_secret_buffer()
        self._secret_draft = {}
        self._mcp_draft = {}
        self._ssh_draft = {}
        if self.dialogs.current is not None:
            if self.dialogs.current.source == "runtime_auth" and callable(self.dialogs.current.auth_callback):
                callback = self.dialogs.current.auth_callback
                self.dialogs.current.auth_callback = None
                callback(None)
            self.dialogs.current.clear_secrets()
        if self.dialogs.deferred is not None:
            self.dialogs.deferred.clear_secrets()
        self.lifecycle.request_exit()

    async def _run_blocking(self, func: Any, /, *args: Any, **kwargs: Any) -> Any:
        loop = asyncio.get_running_loop()
        return await loop.run_in_executor(self._io_executor, partial(func, *args, **kwargs))

    def _workspace(self) -> Path:
        sandbox = (
            self.runner.settings.sandbox
            if self.runner.settings is not None else self.runner._sandbox_config
        )
        return Path(sandbox.workspace) if sandbox is not None else Path.cwd()

    def _editor_width(self) -> int:
        return max(1, self._width() - get_cwidth(EDITOR_PROMPT))

    def _terminal_size(self) -> tuple[int, int]:
        """Return (columns, rows) safely even when the PTY is detached or closed."""
        app = getattr(self, "application", None)
        if app is None:
            return 100, 30
        try:
            size = app.output.get_size()
            return max(1, int(size.columns)), max(1, int(size.rows))
        except (OSError, ValueError, AttributeError):
            return 100, 30

    def _companion_geometry(self) -> tuple[int, int]:
        if not hasattr(self, "application"):
            return 0, 0
        cols, rows = self._terminal_size()
        return geometry(
            cols, rows, editor_bottom_rows=FOOTER_LINES + EDITOR_PADDING_LINES
        )

    def _companion_viewport(self) -> tuple[int, int]:
        width, height = self._companion_geometry()
        return max(0, width - 4), height

    def _width(self) -> int:
        columns, _rows = self._terminal_size()
        right, _ = self._companion_geometry()
        return max(1, columns - right - bool(right))

    def _queue_clipboard_copy(self, content: str) -> None:
        self.lifecycle.spawn(self._copy_selection(content), stop=TaskStop.CANCEL, name="clipboard-copy")

    async def _copy_selection(self, content: str) -> None:
        try:
            await self._run_blocking(copy_to_clipboard, content, output=None)
        except ClipboardError as exc:
            # Fall back to OSC 52 on the UI event loop thread (never write raw escape codes from worker thread).
            try:
                write_osc52(content, self.application.output)
            except ClipboardError:
                self.set_status(f"Could not copy selection: {exc}")
                return
        self.set_status("Selection copied to clipboard")

    def _auto_refresh_interval(self) -> float | None:
        from agent.cli.state import ToolBlock

        if self.state.running or any(
            isinstance(block, ToolBlock) and block.status == "running"
            for block in self.state.blocks
        ):
            return 0.1
        if bool(self._companion_geometry()[0]):
            return 1.0
        return None

    def _transcript_document(self) -> TranscriptDocument:
        document = self._renderer.render_document(self.state, self._width(), lazy=True)
        self.transcript.transcript_line_count = document.line_count
        return document

    def _toggle_transcript_target(self, kind: str, target_id: str) -> bool:
        if kind == "card" and self.state.toggle_card(target_id):
            self.application.invalidate()
            return True
        return False

    def _interaction_text(self):  # type: ignore[no-untyped-def]
        return to_formatted_text(ANSI(render_interaction(self.dialogs.current, self._width(), theme=self.theme)))

    def _attachment_text(self):  # type: ignore[no-untyped-def]
        fragments = []
        for index, ref in enumerate(self.state.attachments, 1):
            size = f"{ref.size / (1024 * 1024):.1f} MiB" if ref.size >= 1024 * 1024 else f"{ref.size / 1024:.0f} KiB"
            fragments.append(("class:attachments", f" ▣ Image #{index}  {ref.filename} · {size}\n"))
        return FormattedText(fragments)

    def _scroll_interaction_body(self, delta: int) -> None:
        if self.dialogs.current is None:
            return
        self.dialogs.current.scroll_body(delta)
        self.application.invalidate()

    def _suppress_status_for_panel(self) -> bool:
        """Hide redundant panel prompt status from real interaction state, never English substring matching."""
        dialog = self.dialogs.current
        if dialog is None or self.state.running:
            return False
        if self._status_notice is not None and self.state.status == self._status_notice:
            return False
        if self._status_is_panel_hint:
            return True
        return dialog.panel_mode == "picker" and dialog.kind not in {"pause", "permission_confirm"}

    def _status_visible(self) -> bool:
        status = self.state.status
        suppress = self._suppress_status_for_panel()
        return bool(
            self.state.running or (status != "Ready" and not suppress)
            or self.state.subagent_count
            or self.runner.control.pending_steering_count()
            or self.runner.control.pending_follow_up_count()
        )

    def _queue_expanded(self) -> bool:
        return bool(self.runner.control.pending_message_texts())

    def _queue_text(self) -> FormattedText:
        key = (tuple(self.runner.control.pending_message_texts()), self._width(), self.theme.key)
        if self._queue_preview_cache is None or self._queue_preview_cache[0] != key:
            if key[0]:
                unit = render_queued_messages_unit(list(key[0]), key[1], theme=self.theme)
                fragments: list[tuple[str, str]] = []
                for idx in range(unit.line_count):
                    if idx:
                        fragments.append(("", "\n"))
                    fragments.extend(unit.get_line(idx))
                self._queue_preview_cache = (key, FormattedText(fragments), unit.line_count)
            else:
                self._queue_preview_cache = (key, FormattedText([]), 1)
            self._queue_scroll = 0
        return self._queue_preview_cache[1]

    def _queue_height(self) -> Dimension:
        self._queue_text()
        _cols, rows = self._terminal_size()
        height = min(self._queue_preview_cache[2], max(1, rows // 3))
        # Preferred, not exact: the queue sits above the status line and must
        # yield rows on a short terminal so Working stays next to the editor.
        return Dimension(min=1, preferred=height, max=height)

    def _queue_max_scroll(self) -> int:
        """Maximum scroll offset using the actual painted queue viewport height."""
        self._queue_text()
        assert self._queue_preview_cache is not None
        total = self._queue_preview_cache[2]
        height_dim = self._queue_height()
        info = self.queue_window.render_info
        if info is not None and info.window_height > 0:
            viewport = min(info.window_height, height_dim.max) if height_dim.max is not None else info.window_height
        else:
            viewport = height_dim.preferred
        return max(0, total - viewport)

    def _queue_offset(self, maximum: int) -> int:
        self._queue_scroll = max(0, min(self._queue_scroll, maximum))
        return self._queue_scroll

    def _scroll_queue(self, delta: int) -> None:
        maximum = self._queue_max_scroll()
        self._queue_scroll = max(0, min(maximum, self._queue_scroll + delta))
        self.application.invalidate()

    def _status_text(self) -> FormattedText:
        if not self._status_visible():
            self._working_messages.reset()
            return FormattedText([])
        active = self.state.running and self.dialogs.current is None and not self.state.status.startswith("Cancelling")
        now = monotonic()
        message = self._working_messages.current(active, now)
        spinner = f"{spinner_frame(now)} " if self.state.running else ""
        width = self._width()
        counter = ""
        if self.state.subagent_count:
            count = self.state.subagent_count
            counter = _truncate_cells(f"{count} subagent" + ("s" if count != 1 else ""), width)
        left_width = max(0, width - get_cwidth(counter) - 1) if counter else width
        label = self.state.status if self.state.running or self.state.status != "Ready" else ""
        if self._suppress_status_for_panel():
            label = ""
        if (self.run_view.compacting or self.state.compacting) and not label.startswith("Cancelling"):
            label = "Compacting context"
        elif not label and counter:
            # The main agent is idle; only background subagents are working.
            label = "Background  Esc to cancel"
        raw_status = f" {spinner}{label}"
        status = _truncate_cells(raw_status, left_width)
        fragments = [("class:status", status)]
        remaining = left_width - get_cwidth(status)
        if message is not None and remaining > 3:
            fragments.append(("class:status-message", " · " + _truncate_cells(message.display, remaining - 3)))
        if counter:
            used = sum(get_cwidth(text) for _, text in fragments)
            fragments.append(("class:status", " " * max(0, width - used - get_cwidth(counter)) + counter))
        return FormattedText(fragments)

    def _footer_text(self):  # type: ignore[no-untyped-def]
        mode = self.runner.prepared.execution_mode.value.lower()
        ssh_status = self.runner.ssh_status()
        if ssh_status.get("active"):
            mode = f"ssh:{ssh_status['alias']}" + ("" if ssh_status.get("connected") else "[OFFLINE]")
        elif mode == "sandboxed":
            mode = "sandbox"
        perm = self.runner.permission_mode().value
        pending_permission = self.runner.pending_permission_mode()
        if pending_permission is not None:
            perm += f"→{pending_permission.value}(pending)"
        width = self._width()
        model = self.runner.current_model()
        model_label = model.model if model is not None else "fixed model"
        model_label += f" · {self.runner.reasoning_effort()}"
        pending_model = self.runner.pending_model()
        pending_effort = self.runner.pending_reasoning_effort()
        if pending_model is not None:
            model_label += f" → {pending_model.model} · {pending_effort or 'default'} (pending)"
        elif pending_effort is not None:
            model_label += f" → {pending_effort} (pending)"
        resume_id = self.session_summaries.label(self.runner.thread_id) or "New session"
        context = format_context_usage(
            self.state.usage, self.runner.context_window(),
            empty_session=self.state.context_pristine and not self.state.running,
        )
        filesystem = self.runner.sandbox_mode()
        pending_filesystem = self.runner.pending_sandbox_mode()
        if pending_filesystem is not None:
            filesystem = f"{filesystem}→{pending_filesystem}(pending)"
        status = f" {mode}/permission:{filesystem}/{perm}"
        workspace_display = (
            f"{ssh_status['alias']}:{ssh_status['remote_dir']}"
            if ssh_status.get("active") else format_workspace_path(self._workspace())
        )
        companion_visible = bool(self._companion_geometry()[0])
        git_label = "" if companion_visible else self._git_summary.label()
        git_fit = ""
        if git_label and width >= get_cwidth(resume_id) + 18:
            git_max = max(0, min(get_cwidth(git_label), max(12, width - get_cwidth(resume_id) - 12)))
            if git_max >= 8:
                if self._git_summary.available and get_cwidth(git_label) > git_max:
                    branch, _, state = git_label.rpartition(" · ")
                    room = git_max - get_cwidth(state) - 3
                    git_fit = f"{_truncate_cells(branch, room)} · {state}" if room > 2 else _truncate_cells(git_label, git_max)
                else:
                    git_fit = _truncate_cells(git_label, git_max)
        fragments = []
        left_budget = width - (get_cwidth(git_fit) + 2 if git_fit else 0)
        if left_budget < get_cwidth(resume_id) + 8:
            fragments.append(("class:footer-resume-id", _truncate_cells(resume_id, width)))
        else:
            model_fit = _truncate_cells(model_label, left_budget - get_cwidth(resume_id) - 7)
            workspace_fit = _truncate_cells(
                workspace_display,
                left_budget - get_cwidth(model_fit) - get_cwidth(resume_id) - 7,
            )
            fragments.extend([
                ("class:footer", " "), ("class:footer-workspace", workspace_fit),
                ("class:footer", " · "), ("class:footer-model", model_fit),
                ("class:footer", " · "), ("class:footer-resume-id", resume_id),
            ])
            if git_fit:
                left_used = 1 + get_cwidth(workspace_fit) + 3 + get_cwidth(model_fit) + 3 + get_cwidth(resume_id)
                pad = max(1, width - left_used - get_cwidth(git_fit))
                fragments.append(("class:footer", " " * pad + git_fit))
        fragments.append(("class:footer", "\n"))
        fragments.append(("class:footer", _fit_footer_line(status, context, width)))
        return FormattedText(fragments)

    def _checkpoint_tool_artifacts(self, tool_call_ids: Iterable[str] | None = None):
        """Artifacts already restored onto tool cards. Not written to Companion."""
        from agent.cli.state import ToolBlock

        if tool_call_ids is not None:
            wanted = {call_id for call_id in tool_call_ids if call_id}
            if not wanted:
                return {}
            found: dict[str, Any] = {}
            for block in reversed(self.state.blocks):
                if isinstance(block, ToolBlock) and block.tool_call_id in wanted:
                    if block.tool_call_id not in found:
                        found[block.tool_call_id] = block.artifact
                        if len(found) == len(wanted):
                            break
            return found
        return {
            block.tool_call_id: block.artifact
            for block in self.state.blocks
            if isinstance(block, ToolBlock) and block.tool_call_id
        }

    def _companion_session_blocks(self, thread_id, budget):
        store = self.runner.session_store
        if not thread_id or store is None:
            return []
        # The store owns schema creation and migrations. A private read-only
        # connection avoids waiting on the active graph's saver lock.
        with readonly_database(store.path, budget) as database:
            database.setlimit(sqlite3.SQLITE_LIMIT_LENGTH, 8 * 1024 * 1024)
            columns = {row[1] for row in database.execute("PRAGMA table_info(writes)")}
            if not columns:
                return []
            saver = SqliteSaver(database, serde=store.checkpointer.serde)
            saver.is_setup = True
            saver._has_task_path = "task_path" in columns
            graph = self.runner.prepared.graph.copy({"checkpointer": saver})
            blocks, _, truncated = read_transcript(
                graph, thread_id, max_messages=400, include_thinking=False,
            )
            return blocks, truncated

    def _companion_profile(self):
        model = self.runner.current_model()
        return (model.id if model else "fixed model", self.runner.reasoning_effort())

    def _remote_telemetry(self, watches: tuple[str, ...] = ()):
        backend = self.runner.active_ssh_backend()
        if backend is None:
            return None
        return backend.target_key, backend.sample_telemetry(watches=watches)

    def _remote_target_header(self) -> tuple[str, str] | None:
        backend = self.runner.active_ssh_backend()
        if backend is None:
            return None
        return backend.target_header()

    def _remote_repository(self):
        return self.runner.active_ssh_backend()

    def _remote_git_summary(self):
        backend = self.runner.active_ssh_backend()
        if backend is None:
            return None
        return backend.git_status()

    def _ssh_completion_entries(self) -> list[tuple[str, str]]:
        try:
            profiles, _ = self.runner.ssh.list_profiles()
        except Exception:  # noqa: BLE001
            return []
        return [
            (item.alias, f"{item.display_target()} · {item.remote_dir} [{item.source}]")
            for item in profiles
        ]

    def _watch_completion_entries(self) -> list[tuple[str, str]]:
        entries: list[tuple[str, str]] = []
        seen: set[str] = set()
        for row in getattr(self.companion, "services", ()) or ():
            ports = " ".join(f":{p}" for p in row.ports)
            desc = f"PID {row.pid}" + (f" {ports}" if ports else "") + (" [ext]" if row.external else "")
            if row.name not in seen:
                entries.append((row.name, desc))
                seen.add(row.name)
            pid_text = str(row.pid)
            if pid_text not in seen:
                entries.append((pid_text, f"{row.name}" + (f" {ports}" if ports else "")))
                seen.add(pid_text)
        return entries

    def _on_event_thread(self, event: RunEvent) -> None:
        epoch = _RUN_EPOCH.get()
        context = None
        if event.type in {"run_started", "turn_started", "turn_completed", "companion_tool", "tool_started", "tool_resumed", "tool_completed", "interaction_requested",
                          "run_failed", "run_completed", "run_cancelled"}:
            scope = observation_scope.get()
            thread_id = scope[0] if scope else self.runner.thread_id
            if scope and not event.run_id:
                event = replace(event, run_id=scope[1], turn_id=scope[2])
            context = (thread_id, *self._companion_profile(), time.time(), time.monotonic())
        if self.run_view.loop is not None:
            self.run_view.loop.call_soon_threadsafe(self._apply_run_event, event, epoch, context)
        else:
            self._apply_run_event(event, epoch, context)

    def _apply_run_event(self, event: RunEvent, epoch: int | None, context=None) -> None:
        if event.type == "companion_tool":
            if context and event.result["scope"][0] == self.runner.thread_id:
                self.companion.child_event(event.result, context[-2])
            return
        # Events without an epoch come from the UI thread (steering, control).
        # Summary metadata carries its own thread_id and survives a later UI run.
        if (epoch is not None and epoch != self.run_view.epoch
                and event.type != "session_summary_requested"):
            return
        self.run_events._apply_event(event)
        if context and context[0] == self.runner.thread_id:
            _, model, effort, wall, tick = context
            self.companion.event(event, model, effort, "main", wall, tick)


    def _announce_mcp_switch(self) -> None:
        """Show the global MCP state only after the rebuilt graph has published it."""
        from agent.cli.mcp_ui import _announce_published_switch

        if getattr(self.runner, "mcp", None) is None:
            return
        _announce_published_switch(self)


    def _toggle_file_changes(self) -> None:
        """Expand or collapse file diffs in the existing cards. Ctrl+O uses the same body."""
        self.state.diffs_expanded = not self.state.diffs_expanded
        self.set_status(f"File changes: {'expanded' if self.state.diffs_expanded else 'collapsed'}")


def default_config_dir() -> Path:
    configured = os.environ.get("DEEP_AGENT_CONFIG_DIR")
    return Path(configured).expanduser() if configured else Path.home() / ".deep-agent"


def _register_terminal_sequences() -> None:
    # Kitty/CSI-u and xterm modified-key encodings used for Shift+Enter.
    # Ctrl+J remains the portable fallback when a terminal does not distinguish it.
    ANSI_SEQUENCES.setdefault("\x1b[13;2u", Keys.ControlJ)
    ANSI_SEQUENCES.setdefault("\x1b[13;2~", Keys.ControlJ)
