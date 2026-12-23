"""Terminal presentation layer over AgentRunner, ModalHost, and Companion."""

from __future__ import annotations

import asyncio
import codecs
from collections.abc import Callable, Iterable, Iterator
from contextlib import contextmanager
from contextvars import ContextVar, copy_context
from dataclasses import replace
import io
import logging
import os
from pathlib import Path
import signal
import sys
import threading
import time
from time import monotonic
from typing import Any
import warnings
from zoneinfo import ZoneInfo

from prompt_toolkit import ANSI, Application
from prompt_toolkit.buffer import Buffer
from prompt_toolkit.filters import Condition, has_focus
from prompt_toolkit.formatted_text import FormattedText, to_formatted_text
from prompt_toolkit.history import DummyHistory, InMemoryHistory
from prompt_toolkit.input.ansi_escape_sequences import ANSI_SEQUENCES
from prompt_toolkit.key_binding import KeyBindings, merge_key_bindings
from prompt_toolkit.keys import Keys
from prompt_toolkit.layout import ConditionalContainer, FloatContainer, HSplit, Layout, VSplit, Window
from prompt_toolkit.layout.containers import WindowAlign
from prompt_toolkit.layout.controls import BufferControl, FormattedTextControl
from prompt_toolkit.layout.dimension import Dimension
from prompt_toolkit.layout.processors import PasswordProcessor
from prompt_toolkit.styles import DynamicStyle, Style
from prompt_toolkit.utils import get_cwidth

from agent.bootstrap.config import require_keybindings_outside_workspace
from agent.cli.access_selection import AccessSelection
from agent.cli.attachments_controller import AttachmentsController
from agent.cli.clipboard import ClipboardAdapter, ClipboardError, copy_to_clipboard, write_osc52
from agent.cli.commands import command_table
from agent.cli.completion import SlashCompleter, model_display_name
from agent.cli.context_compaction import ContextCompaction
from agent.cli.display import DEFAULT_UI_DISPLAY_LIMITS, DEFAULT_UI_TIMEZONE
from agent.cli.formatting import _fit_footer_line, _truncate_cells, format_context_usage, format_workspace_path
from agent.cli.gitinfo import REFRESH_SECONDS, GitProbe
from agent.cli.input import Keymap
from agent.cli.input_actions import DOUBLE_PRESS_WINDOW_SECONDS, InputAction, InputActionRouter, InputView
from agent.cli.interaction_flow import InteractionFlow
from agent.cli.key_bindings import create_bindings
from agent.cli.lifecycle import AppLifecycle, TaskStop, restore_terminal_modes
from agent.cli.mcp_ui import MCPController
from agent.cli.modal_host import ModalHost
from agent.cli.model_selection import ModelSelection
from agent.cli.rendering import (
    TranscriptDocument,
    TranscriptRenderer,
    render_interaction,
    render_queued_messages_unit,
    spinner_frame,
)
from agent.cli.run_dispatch import RunDispatch
from agent.cli.run_events_controller import RunEventsController
from agent.cli.session_controller import SessionController
from agent.cli.session_summaries import SessionSummaries
from agent.cli.skill_selection import SkillSelection
from agent.cli.state import CliState
from agent.cli.theme import DEFAULT_THEME, CompanionPalette, ThemeRegistry, TuiTheme
from agent.cli.theme_selection import ThemeSelection
from agent.cli.transcript_navigation import TranscriptNavigation
from agent.cli.ui_context import (
    ProcessStdinController,
    UiExecutors,
    detect_color_depth,
    format_help_panel,
    format_status_details_panel,
    format_status_panel,
)
from agent.cli.view_state import InputDrafts, RunPresentation
from agent.cli.viewport import CoalescedApplication, render_rich_unit
from agent.cli.widgets import (
    EDITOR_PADDING_LINES,
    EDITOR_PROMPT,
    _BackToBottomControl,
    _EditorScrollControl,
    _InlineCompletionControl,
    _InteractionControl,
    _PastedContentProcessor,
    _ScrollableTextControl,
    _SelectablePane,
    _TranscriptControl,
    _TranscriptWindow,
    _TurnTranscriptWindow,
    build_input_editor,
    interaction_render_key,
)
from agent.cli.working_messages import WorkingMessageRotation, load_working_messages
from agent.companion.chart import ActivityHeatmap
from agent.companion.controller import Companion
from agent.companion.panel import build_panel, geometry
from agent.companion.session_inspector import build_session_inspector
from agent.mcp.contracts import MCPLogHandler
from agent.redaction import redact_diagnostic_text
from agent.runtime.contracts import RunEvent, observation_scope
from agent.runtime.runner import AgentRunner
from agent.sessions.reader import read_readonly_transcript
from agent.version import package_version

FOOTER_LINES = 2
INPUT_CLEARED_HINT = "Input cleared · press Ctrl+C again to exit"
STATUS_NOTICE_SECONDS = 1.0

_RUN_EPOCH: ContextVar[int | None] = ContextVar("deep_agent_tui_run_epoch", default=None)


def _call_in_run_epoch(epoch: int, func: Callable[..., Any], /, *args: Any, **kwargs: Any) -> Any:
    """Run a Runner operation in a context tagged with its run epoch."""
    def call() -> Any:
        _RUN_EPOCH.set(epoch)
        return func(*args, **kwargs)
    return copy_context().run(call)


class CliApplication:
    """pi-inspired terminal presentation over AgentRunner and ModalHost."""

    _detect_color_depth = staticmethod(detect_color_depth)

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
        self._mcp_log_path = mcp_config_dir / "logs" / f"mcp-{os.getpid()}.log" if mcp_config_dir is not None else None
        self._runtime_log_path = mcp_config_dir / "logs" / f"runtime-{os.getpid()}.log" if mcp_config_dir is not None else None
        self._runtime_log_handler: logging.Handler | None = None
        if config_dir is not None:
            sandbox = runner.settings.sandbox if runner.settings is not None else runner._sandbox_config
            require_keybindings_outside_workspace(config_dir, sandbox.workspace if sandbox is not None else Path.cwd())
        _register_terminal_sequences()
        self.state = CliState(session_id=runner.thread_id)
        self.drafts = InputDrafts()
        self.run_view = RunPresentation()
        self.state.load_model_metrics(runner.model_metrics_history())
        self.state.context_pristine = not runner.thread_has_content()
        if not self.state.context_pristine:
            self.state.usage = runner.latest_usage()
        self.commands = command_table()
        self.command_by_name = {item.name: item for item in self.commands}
        effective_config_dir = config_dir or (runner.settings.config_dir if runner.settings is not None else None)
        self.keymap = Keymap.load((effective_config_dir / "keybindings.json") if effective_config_dir else None)

        self._executors = UiExecutors()
        self._io_executor = self._executors.run_pool
        self._input_actions = InputActionRouter()
        self._status_notice_handle: asyncio.TimerHandle | None = None
        self._status_before_notice = "Ready"
        self._status_notice: str | None = None
        self._status_is_panel_hint = False
        self.terminated_by: signal.Signals | None = None
        self.mcp_controller = MCPController()
        self._ssh_task: asyncio.Task[None] | None = None
        self._queue_scroll = 0
        self._queue_preview_cache: tuple[Any, FormattedText, int] | None = None
        self._interaction_height_cache: tuple[tuple[Any, ...], int] | None = None
        self._render_spinner_tick: tuple[int, int] | None = None
        self._last_spinner_tick: int | None = None

        timezone_name = runner.settings.ui_timezone if runner.settings is not None else DEFAULT_UI_TIMEZONE
        display_limits = runner.settings.ui_display_limits if runner.settings is not None else DEFAULT_UI_DISPLAY_LIMITS
        self._config_theme_default = runner.settings.ui_theme if runner.settings is not None else None
        self._companion_follow_theme = runner.settings.companion.follow_theme if runner.settings is not None else True
        self.theme_registry = ThemeRegistry(effective_config_dir)
        self.theme, theme_notices = self.theme_registry.resolve_startup_theme(self._config_theme_default)
        self._ptk_style_cache: tuple[Any, CompanionPalette, Style] | None = None
        self._renderer = TranscriptRenderer(ZoneInfo(timezone_name), limits=display_limits, show_header=False, theme=self.theme)
        self._git = GitProbe(self._workspace(), remote_provider=self._remote_git_summary)
        self._git_summary = self._git.summary
        self._git_task: asyncio.Task[None] | None = None
        self._working_messages = WorkingMessageRotation(
            load_working_messages(effective_config_dir / "working_messages.yaml" if effective_config_dir else None)
        )

        self.lifecycle = AppLifecycle(
            state=self.state, runner=self.runner,
            notify_session_exit=lambda: self.sessions.notify_exit(),
            stop_status_notice=self._cancel_status_notice,
            stop_selection=lambda: self.transcript._stop_selection_scroll(),
            output=lambda: self.application.output,
            exit_ui=lambda: self.application.exit(),
            shutdown_io=self._executors.shutdown,
            finish_shutdown=lambda: setattr(self, "_git_task", None),
        )

        sandbox = runner.settings.sandbox if runner.settings else runner._sandbox_config
        protected = list(sandbox.protected_files) if sandbox else []
        if sandbox and sandbox.protected_config_dir:
            protected.append(sandbox.protected_config_dir)
        inv = lambda: self.application.invalidate()
        self.companion = Companion(
            workspace=self._workspace(), config_dir=effective_config_dir or default_config_dir(),
            api_key=runner.prepared.spec.deepseek_api_key,
            protected=protected, secrets=runner.summary_secrets, profile=self._companion_profile,
            trust_env=bool(runner._spec.trust_env),
            config=runner.settings.companion if runner.settings is not None else None,
            session=lambda: self.runner.thread_id, geometry=self._companion_viewport,
            invalidate=inv, timezone=ZoneInfo(timezone_name),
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
            active_executions=self.runner.executions.list_active,
            theme_entries=lambda: [(t.name, f"{t.label} · {t.description}") for t in self.theme_registry.list_themes()],
            ssh_entries=self._ssh_completion_entries,
            watch_entries=self._watch_completion_entries,
        )
        self.buffer = Buffer(multiline=True, history=InMemoryHistory(), completer=self.slash_completer, complete_while_typing=True)

        def _restore_exact_slash_completion(_buf: Buffer) -> None:
            if self.buffer.complete_state is None and (
                exact := self.slash_completer.consume_pending_exact(self.buffer.document)
            ) is not None:
                from prompt_toolkit.buffer import CompletionState

                self.buffer.complete_state = CompletionState(self.buffer.document, [exact])
                inv()

        self.buffer.on_completions_changed += _restore_exact_slash_completion
        self.secret_buffer = Buffer(multiline=False, history=DummyHistory(), complete_while_typing=False)
        self.modals = self.dialogs = ModalHost(
            buffer=self.buffer, drafts=self.drafts, invalidate=inv,
            set_status=self.set_status, clear_secret_buffer=self._clear_secret_buffer,
        )
        self.process_stdin = ProcessStdinController(
            runner=self.runner, state=self.state, dialogs=self.dialogs, run_view=self.run_view,
            lifecycle=lambda: self.lifecycle, set_status=self.set_status, invalidate=inv,
            terminal_size=self._terminal_size, width=self._width,
        )
        self._init_controllers(inv)
        self._init_layout(display_limits, inv, input=input, output=output)

        for notice in (*(w for w in (self.keymap.warning, self._working_messages.config.warning) if w), *theme_notices):
            self.state.add_system(notice, error=True)
        if self.runner.on_event is None:
            self.runner.on_event = self._on_event_thread

    def _init_controllers(self, inv: Callable[[], None]) -> None:
        self.model_selection = ModelSelection(
            dialogs=self.dialogs, run_events=lambda: self.run_events, runner=self.runner,
            sessions=lambda: self.sessions, set_status=self.set_status, state=self.state, invalidate=inv,
        )
        self.theme_selection = ThemeSelection(
            dialogs=self.dialogs, registry=self.theme_registry, current_theme=lambda: self.theme,
            apply_theme=self.apply_theme, set_status=self.set_status, state=self.state, invalidate=inv,
        )
        self.access_selection = AccessSelection(
            dialogs=self.dialogs, interaction_flow=lambda: self.interaction_flow, run_events=lambda: self.run_events,
            runner=self.runner, sessions=lambda: self.sessions, set_status=self.set_status, state=self.state, invalidate=inv,
        )
        self.attachments_controller = AttachmentsController(
            _run_blocking=self._run_ui_io, buffer=self.buffer, clipboard=ClipboardAdapter(),
            drafts=self.drafts, lifecycle=lambda: self.lifecycle, runner=self.runner,
            set_status=self.set_status, state=self.state, invalidate=inv,
        )
        self.transcript = TranscriptNavigation(
            _copy_selection=self._queue_clipboard_copy,
            _transcript_document=lambda *args, **kwargs: self._transcript_document(*args, **kwargs),
            transcript_window=lambda: self.transcript_window, invalidate=inv,
            output=lambda: self.application.output, on_toggle_target=self._toggle_transcript_target,
        )
        self.run_dispatch = RunDispatch(
            execute_command=lambda command, arg: command.handler(self, arg),
            _on_event_thread=self._on_event_thread, _run_blocking=self._run_blocking,
            _working_messages=lambda: self._working_messages, buffer=self.buffer,
            command_by_name=self.command_by_name, dialogs=self.dialogs, drafts=self.drafts,
            interaction_flow=lambda: self.interaction_flow, lifecycle=lambda: self.lifecycle,
            run_events=lambda: self.run_events, run_view=self.run_view, runner=self.runner,
            sessions=lambda: self.sessions, set_status=self.set_status, slash_completer=self.slash_completer,
            state=self.state, invalidate=inv, _call_in_run_epoch=_call_in_run_epoch,
            secret_buffer=self.secret_buffer, clear_secret_buffer=self._clear_secret_buffer,
            is_process_attached=lambda: self.process_stdin.attached is not None,
            send_process_input=self.send_attached_input,
        )
        self.session_summaries = SessionSummaries(runner=self.runner, lifecycle=lambda: self.lifecycle, invalidate=inv)
        self.run_events = RunEventsController(
            run_view=self.run_view, request_summary=self.session_summaries.request,
            _allow_confirm_open=lambda: self.access_selection._allow_confirm_open(),
            _announce_mcp_switch=self._announce_mcp_switch,
            _note_interrupt_behind_allow_confirm=lambda s: self.access_selection._note_interrupt_behind_allow_confirm(s),
            _reopen_pending_interaction=lambda **kw: self.interaction_flow._reopen_pending_interaction(**kw),
            _show_allow_confirm_status=lambda: self.access_selection._show_allow_confirm_status(),
            _start_queued_run=lambda: self.run_dispatch._start_queued_run(),
            _working_messages=lambda: self._working_messages, buffer=self.buffer,
            dialogs=self.dialogs, runner=self.runner, set_status=self.set_status,
            state=self.state, invalidate=inv, on_execution_finished=self._on_execution_finished,
        )
        self.interaction_flow = InteractionFlow(
            _on_event_thread=self._on_event_thread, access_selection=lambda: self.access_selection,
            buffer=self.buffer, dialogs=self.dialogs, drafts=self.drafts,
            run_dispatch=lambda: self.run_dispatch, runner=self.runner,
            set_status=self.set_status, state=self.state, invalidate=inv,
            clear_secret_buffer=self._clear_secret_buffer,
        )
        self.sessions = SessionController(
            summaries=lambda: self.session_summaries, _restore_queued_to_editor=self._restore_queued_to_editor,
            _run_blocking=self._run_blocking, buffer=self.buffer, dialogs=self.dialogs,
            interaction_flow=lambda: self.interaction_flow, lifecycle=lambda: self.lifecycle,
            reset_session_view=self.reset_session_view, runner=self.runner,
            set_status=self.set_status, state=self.state, invalidate=inv,
        )
        self.skills = SkillSelection(
            runner=self.runner, sessions=lambda: self.sessions, dialogs=self.dialogs,
            drafts=self.drafts, buffer=self.buffer, run_view=self.run_view,
            is_exiting=lambda: self.lifecycle.exiting, run_blocking=self._run_ui_io,
            set_status=self.set_status, state=self.state, invalidate=inv,
        )
        self.context_compaction = ContextCompaction(
            runner=self.runner, sessions=lambda: self.sessions, dialogs=self.dialogs,
            run_view=self.run_view, run_blocking=self._run_blocking,
            set_status=self.set_status, state=self.state, invalidate=inv,
        )

    def _init_layout(self, display_limits: Any, inv: Callable[[], None], *, input: Any, output: Any) -> None:
        self.transcript_control = _TranscriptControl(
            document=self._transcript_document, cursor=self.transcript._transcript_cursor,
            on_scroll=self.transcript.scroll_transcript, on_select=self.transcript._select_transcript,
            selected_line=self.transcript._selected_transcript_line,
        )
        select_only_dialog = Condition(
            lambda: self.dialogs.current is not None and not self.dialogs.current.accepts_text and not self.dialogs.current.accepts_secret
        )
        scroll, sel_out = self.transcript.scroll_transcript, self.transcript._select_below_transcript
        self.interaction_control = _InteractionControl(
            text=self._interaction_text, focusable=select_only_dialog, on_scroll=scroll,
            on_body_scroll=self._scroll_interaction_body, controller=lambda: self.dialogs.current,
            on_select_outside=sel_out, theme_provider=lambda: self.theme,
        )
        self.attachment_control = _ScrollableTextControl(text=self._attachment_text, focusable=False, on_scroll=scroll, on_select_outside=sel_out)
        self.footer_control = _ScrollableTextControl(text=self._footer_text, focusable=False, on_scroll=scroll, on_select_outside=sel_out)
        self.status_control = _ScrollableTextControl(text=self._status_text, focusable=False, on_scroll=scroll, on_select_outside=sel_out)
        self.queue_control = _ScrollableTextControl(text=self._queue_text, focusable=False, on_scroll=self._scroll_queue)
        self.queue_window = _TranscriptWindow(
            self.queue_control, scroll_offset=self._queue_offset, height=self._queue_height,
            wrap_lines=False, always_hide_cursor=True, dont_extend_height=True, style="class:status",
        )
        self.back_to_bottom_control = _BackToBottomControl(
            text=lambda: FormattedText([("class:back-to-bottom", "↓ Back to bottom · esc")])
            if self.dialogs.current is None and self.transcript.transcript_away_from_bottom() else FormattedText([]),
            focusable=False, on_scroll=scroll, on_click=self.transcript.follow_transcript, on_select_outside=sel_out,
        )
        self.editor_control = _EditorScrollControl(
            buffer=self.buffer, focusable=True, focus_on_click=True, on_scroll=scroll, on_select_outside=sel_out,
            input_processors=[_PastedContentProcessor(self.drafts.pasted), _PastedContentProcessor(self.drafts.skill, "skill-block")],
        )
        self.secret_editor = _EditorScrollControl(
            buffer=self.secret_buffer, focusable=True, focus_on_click=True, on_scroll=scroll,
            on_select_outside=sel_out, input_processors=[PasswordProcessor(char="•")],
        )
        self.completion_control = _InlineCompletionControl(
            buffer=self.buffer, max_visible=display_limits.completion_menu_lines,
            on_accept=lambda: self.run_dispatch._accept_command_completion(self.buffer),
            invalidate=inv, terminal_rows=lambda: self._terminal_size()[1], on_select_outside=sel_out,
        )
        self.completion_window = Window(
            self.completion_control, wrap_lines=False, always_hide_cursor=True,
            dont_extend_height=True, style="class:completion-inline",
        )

        interaction_visible = Condition(lambda: self.dialogs.current is not None)
        secret_input_active = Condition(lambda: self.dialogs.current is not None and self.dialogs.current.accepts_secret)
        process_input_active = Condition(lambda: self.dialogs.current is None and self.process_stdin.attached is not None)
        editor_visible = Condition(lambda: self.dialogs.current is None or self.dialogs.current.accepts_text)
        completion_visible = Condition(self._completion_visible)
        attachments_visible = Condition(lambda: bool(self.state.attachments) and self.dialogs.current is None)
        back_to_bottom_visible = Condition(self.transcript.transcript_away_from_bottom)

        def editor_height() -> Dimension:
            _cols, rows = self._terminal_size()
            maximum = min(5, display_limits.editor_max_lines, max(1, rows // 3))
            return Dimension(min=1, preferred=self.editor_control.visible_rows(self._editor_width(), maximum), max=maximum)

        def interaction_height() -> Dimension:
            controller = self.dialogs.current
            if controller is None:
                self._interaction_height_cache = None
                return Dimension(min=3)
            width = self._width()
            key = interaction_render_key(controller, width, theme_key=self.theme.key)
            if self._interaction_height_cache is not None and self._interaction_height_cache[0] == key:
                lines = self._interaction_height_cache[1]
            else:
                unit = render_rich_unit(controller.render(theme=self.theme), width)
                lines = unit.line_count or 3
                self._interaction_height_cache = (key, lines)
            _cols, rows = self._terminal_size()
            maximum = max(8, rows - 8)
            return Dimension(min=3, preferred=min(max(lines, 3), maximum), max=maximum)

        self.transcript_window = _TurnTranscriptWindow(
            self.transcript_control, wrap_lines=False, height=Dimension(min=3, weight=1),
            always_hide_cursor=True, viewport=self.transcript, document=self._transcript_document,
            theme_provider=lambda: self.theme,
        )
        self.interaction_divider_window = Window(height=1, char="─", style="class:interaction-divider")
        self.interaction_bottom_divider_window = Window(height=1, char="─", style="class:interaction-divider")
        self.interaction_hint_window = Window(
            _BackToBottomControl(
                text=FormattedText([("class:back-to-bottom", "↓ Back to bottom · esc")]),
                focusable=False, on_scroll=scroll, on_click=self.transcript.follow_transcript, on_select_outside=sel_out,
            ),
            height=1, dont_extend_height=True, align=WindowAlign.CENTER,
        )
        body = HSplit([
            self.transcript_window,
            ConditionalContainer(Window(self.attachment_control, wrap_lines=True, height=lambda: len(self.state.attachments), dont_extend_height=True, style="class:attachments"), filter=attachments_visible),
            ConditionalContainer(self.interaction_hint_window, filter=back_to_bottom_visible & interaction_visible),
            ConditionalContainer(self.interaction_divider_window, filter=interaction_visible),
            ConditionalContainer(Window(self.interaction_control, wrap_lines=False, height=interaction_height, dont_extend_height=True, always_hide_cursor=True, style="class:interaction"), filter=interaction_visible),
            ConditionalContainer(self.queue_window, filter=Condition(self._queue_expanded)),
            ConditionalContainer(Window(self.status_control, height=1, wrap_lines=False, always_hide_cursor=True, dont_extend_height=True, style="class:status"), filter=Condition(self._status_visible)),
            ConditionalContainer(self.interaction_bottom_divider_window, filter=interaction_visible | Condition(lambda: self.state.status == "Waiting for input")),
            ConditionalContainer(Window(self.back_to_bottom_control, height=1, dont_extend_height=True, align=WindowAlign.CENTER), filter=back_to_bottom_visible & ~interaction_visible),
            ConditionalContainer(Window(_ScrollableTextControl(text=self.process_stdin.banner_text, focusable=False, on_scroll=scroll, on_select_outside=sel_out), height=1, wrap_lines=False, always_hide_cursor=True, dont_extend_height=True, style="class:process-input-banner"), filter=process_input_active),
            ConditionalContainer(build_input_editor(self.editor_control, height=editor_height), filter=editor_visible),
            ConditionalContainer(self.completion_window, filter=completion_visible),
            ConditionalContainer(build_input_editor(self.secret_editor, height=1, wrap_lines=False, prompt_style="class:secret-editor-prompt", box_style="class:secret-editor", border_style="class:secret-editor-border"), filter=secret_input_active),
            Window(self.footer_control, height=FOOTER_LINES, style="class:footer", dont_extend_height=True),
        ])
        visible = Condition(lambda: bool(self._companion_geometry()[0]))
        self.lain_buffer = Buffer(multiline=False)
        self.lain_editor = BufferControl(buffer=self.lain_buffer, focus_on_click=True)
        self._companion_chart = ActivityHeatmap(self.companion, self._checkpoint_tool_artifacts, theme_provider=self._companion_palette)
        self._companion_panel = build_panel(
            self.companion, lambda: self._git_summary, self._companion_chart,
            build_input_editor(self.lain_editor, height=1, prompt_style=lambda: self._companion_palette().accent, wrap_lines=False),
            footer_rows=FOOTER_LINES, theme_provider=self._companion_palette,
        )
        sidebar = _SelectablePane(
            self._companion_panel, copy_selection=self._queue_clipboard_copy,
            invalidate=inv, selection_scope=lambda: self.companion.session_generation,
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
            self.lain_buffer.reset() if result.startswith("已发给") else self.set_status(result)

        avatar = self._companion_panel.avatar

        def restore_focus(app):
            tick = self._renderer.current_spinner_tick()
            self._render_spinner_tick = (app.render_counter, tick)
            self._last_spinner_tick = tick
            avatar.before_render(app)
            if not visible():
                sidebar.selection.clear_selection()
            self.process_stdin.sync_pty_size()
            if secret_input_active():
                if app.layout.current_control is not self.secret_editor:
                    app.layout.focus(self.secret_editor)
                return
            if select_only_dialog():
                if app.layout.current_control is not self.interaction_control:
                    app.layout.focus(self.interaction_control)
                return
            if app.layout.current_control in (self.secret_editor, self.interaction_control) or (
                app.layout.current_control is self.lain_editor and not available()
            ):
                app.layout.focus(self.editor_control)

        def finish_render(app):
            self._render_spinner_tick = None
            avatar.after_render(app)

        title = FormattedText([("class:title-brand", "DeepAgentCLI"), ("class:title-version", f" v{package_version()}  terminal coding agent")])
        title_bar = HSplit([Window(FormattedTextControl(title), height=1), Window(height=1, char="─", style="class:title-divider")])
        show_title = Condition(lambda: self.dialogs.current is None or self._terminal_size()[1] >= 20)
        root = HSplit([
            ConditionalContainer(title_bar, show_title),
            VSplit([
                FloatContainer(body, []),
                ConditionalContainer(Window(width=1, char="│", style=lambda: self._companion_palette().border), visible),
                ConditionalContainer(sidebar, visible),
            ]),
        ], style="class:app-canvas")
        self.application: Application[None] = CoalescedApplication(
            layout=Layout(root, focused_element=self.editor_control),
            key_bindings=merge_key_bindings([self.bindings, companion_keys]),
            before_render=restore_focus, after_render=finish_render,
            full_screen=True, mouse_support=Condition(lambda: not self._exiting),
            style=DynamicStyle(self._effective_ptk_style),
            color_depth=self._detect_color_depth(output),
            input=input, output=output, auto_refresh_interval=self._auto_refresh_interval,
        )
        self.application.ttimeoutlen = 0.05
        self.application.timeoutlen = 0.10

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
        if isinstance(theme, str):
            resolved, warning = self.theme_registry.resolve(theme)
            if warning:
                self.state.add_system(warning, error=True)
        else:
            resolved = theme
        self.theme = resolved
        self._ptk_style_cache = self._interaction_height_cache = self._queue_preview_cache = None
        self._renderer.set_theme(resolved)
        self._companion_chart.invalidate_theme()
        if hasattr(self._companion_panel, "chat_rows"):
            self._companion_panel.chat_rows.invalidate_theme()
        if persist:
            try:
                self.theme_registry.save_persisted_theme_name(resolved.name, config_default=self._config_theme_default)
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
                    with self._capture_terminal_stdio():
                        await self.application.run_async(pre_run=self._before_ui)
                finally:
                    self._companion_panel.avatar.close(self.application)
                    await self.lifecycle.shutdown()
                    await self.companion.finish()
        finally:
            for sig in installed:
                self.run_view.loop.remove_signal_handler(sig)
            self.run_view.loop = None

    def _install_signal_handlers(self, loop: asyncio.AbstractEventLoop) -> list[signal.Signals]:
        installed: list[signal.Signals] = []
        for sig in (signal.SIGTERM, signal.SIGHUP):
            try:
                loop.add_signal_handler(sig, self._on_terminate_signal, sig)
                installed.append(sig)
            except (NotImplementedError, RuntimeError, ValueError):
                continue
        return installed

    def _on_terminate_signal(self, sig: signal.Signals) -> None:
        if self.terminated_by is None:
            self.terminated_by = sig
            if self.application.is_running:
                try:
                    self.lifecycle.request_exit()
                except OSError:
                    pass
            return
        restore_terminal_modes()
        signal.signal(sig, signal.SIG_DFL)
        os.kill(os.getpid(), sig)

    def _before_ui(self) -> None:
        if self.terminated_by is not None:
            self.lifecycle.request_exit()
        else:
            self._start_mcp_connections()

    def _start_mcp_connections(self) -> None:
        manager = getattr(self.runner, "mcp", None)
        if manager is None or not manager.enabled or not manager.list_servers():
            return
        from agent.cli.mcp_ui import _start_operation
        _start_operation(self, manager.connect_pending, quiet_success=True)

    @contextmanager
    def _capture_terminal_stdio(self) -> Iterator[None]:
        def _sink(stream_name: str, line: str) -> None:
            handler = self._runtime_log_handler
            if handler is None:
                return
            record = logging.LogRecord(f"stdio.{stream_name}", logging.WARNING, "", 0, line, (), None)
            handler.handle(record)

        prev_stdout, prev_stderr = sys.stdout, sys.stderr
        out_proxy = _CapturedTerminalStream("stdout", lambda line: _sink("stdout", line))
        err_proxy = _CapturedTerminalStream("stderr", lambda line: _sink("stderr", line))
        sys.stdout = out_proxy  # type: ignore[assignment]
        sys.stderr = err_proxy  # type: ignore[assignment]
        try:
            yield
        finally:
            sys.stdout, sys.stderr = prev_stdout, prev_stderr
            out_proxy.flush()
            err_proxy.flush()

    @contextmanager
    def _capture_runtime_logs(self) -> Iterator[None]:
        if getattr(self, "_runtime_logs_active", False):
            yield
            return

        def _post(msg: str) -> None:
            loop = self.run_view.loop
            if loop is not None and not loop.is_closed() and loop.is_running():
                try:
                    loop.call_soon_threadsafe(self._show_runtime_log, msg)
                    return
                except RuntimeError:
                    pass
            self._show_runtime_log(msg)

        class TranscriptHandler(logging.Handler):
            def emit(self_h, record: logging.LogRecord) -> None:
                if record.levelno >= logging.WARNING:
                    _post(record.getMessage())

        secrets_provider = getattr(self.runner, "summary_secrets", lambda: ())
        log_fmt = "%(asctime)s %(levelname)s %(name)s: %(message)s"
        handler = TranscriptHandler()
        mcp_handler: logging.Handler = logging.NullHandler()
        if self._mcp_log_path is not None:
            self._mcp_log_path.parent.mkdir(parents=True, mode=0o700, exist_ok=True)
            self._mcp_log_path.parent.chmod(0o700)
            mcp_handler = MCPLogHandler(self._mcp_log_path, maxBytes=2 * 1024 * 1024, backupCount=2, encoding="utf-8")
            mcp_handler.setFormatter(_RedactingLogFormatter(log_fmt, secrets_provider))
        runtime_handler: logging.Handler = logging.NullHandler()
        if self._runtime_log_path is not None:
            try:
                self._runtime_log_path.parent.mkdir(parents=True, mode=0o700, exist_ok=True)
                self._runtime_log_path.parent.chmod(0o700)
                runtime_handler = MCPLogHandler(
                    self._runtime_log_path, maxBytes=2 * 1024 * 1024, backupCount=2,
                    encoding="utf-8", delay=True,
                )
                runtime_handler.setFormatter(_RedactingLogFormatter(log_fmt, secrets_provider))
            except OSError:
                runtime_handler = logging.NullHandler()
        runtime_handler.setLevel(logging.WARNING)
        stdio_streams = tuple(s for s in (sys.stdout, sys.stderr, sys.__stdout__, sys.__stderr__) if s is not None)
        prev_warn = warnings.showwarning

        def show_warning(message, category, filename, lineno, file=None, line=None):
            if file is not None and file not in stdio_streams and not isinstance(file, _CapturedTerminalStream):
                prev_warn(message, category, filename, lineno, file=file, line=line)
                return
            text = f"{category.__name__}: {str(message)[:2000]}"
            if any(p in str(filename).replace("\\", "/").split("/") for p in ("fastmcp", "mcp", "key_value")):
                logging.getLogger("mcp").warning(text)
            else:
                _post(text)

        dedicated_names = ("deepagents.backends.filesystem", "fastmcp", "mcp")
        previous = []
        for name in dedicated_names:
            logger = logging.getLogger(name)
            previous.append((logger, logger.handlers[:], logger.propagate))
            logger.handlers = [handler if name == "deepagents.backends.filesystem" else mcp_handler]
            logger.propagate = False
        dedicated_set = set(dedicated_names)
        for obj in list(logging.Logger.manager.loggerDict.values()):
            if not isinstance(obj, logging.Logger) or obj.name in dedicated_set:
                continue
            if any(_is_stdio_log_handler(h, stdio_streams) for h in obj.handlers):
                previous.append((obj, obj.handlers[:], obj.propagate))
                new_handlers = [h for h in obj.handlers if not _is_stdio_log_handler(h, stdio_streams)]
                if runtime_handler not in new_handlers:
                    new_handlers.append(runtime_handler)
                obj.handlers = new_handlers
        root = logging.getLogger()
        prev_root_handlers = root.handlers[:]
        prev_last_resort = logging.lastResort
        root.handlers = [h for h in prev_root_handlers if not _is_stdio_log_handler(h, stdio_streams)] + [runtime_handler]
        logging.lastResort = runtime_handler
        self._runtime_log_handler = runtime_handler
        try:
            self._runtime_logs_active = True
            with warnings.catch_warnings():
                warnings.showwarning = show_warning
                yield
        finally:
            self._runtime_logs_active = False
            self._runtime_log_handler = None
            logging.lastResort = prev_last_resort
            root.handlers = prev_root_handlers
            for logger, handlers, propagate in previous:
                logger.handlers, logger.propagate = handlers, propagate
            handler.close()
            mcp_handler.close()
            runtime_handler.close()

    def _show_runtime_log(self, message: str) -> None:
        try:
            secrets = self.runner.summary_secrets()
        except Exception:  # noqa: BLE001
            secrets = ()
        self.state.add_system(redact_diagnostic_text(message, secrets))
        self.application.invalidate()

    def _start_git_watch(self) -> None:
        if self._git_task is None:
            self._git_task = self.lifecycle.spawn(self._watch_git(), stop=TaskStop.CANCEL, name="git-watch")

    async def _watch_git(self) -> None:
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
        name = model_display_name(model) if model is not None else "fixed model"
        return (
            f"To continue this session, run:\n\n  deep-agent resume {self.runner.thread_id}\n\n"
            f"Or run deep-agent resume and select. Model: {name} · {self.runner.reasoning_effort()}"
        )

    def set_status(self, text: str, *, transient: bool = True, panel_hint: bool = False) -> None:
        previous = self._status_before_notice if self._status_notice == self.state.status else self.state.status
        if previous == "Reading clipboard…" or (self.dialogs.current is None and self._status_is_panel_hint):
            previous = "Working…  Esc to cancel" if self.state.running else "Ready"
        self._cancel_status_notice()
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
                delay = DOUBLE_PRESS_WINDOW_SECONDS if text == INPUT_CLEARED_HINT else STATUS_NOTICE_SECONDS
                self._status_notice_handle = loop.call_later(delay, self._hide_status_notice)
        self.application.invalidate()

    def _show_input_cleared_hint(self) -> None:
        if (
            self.state.running or self.run_view.compacting or self.state.compacting
            or self.state.status == "Waiting for input"
            or self.state.status.endswith("still pending · F2 to decide")
        ):
            self.application.invalidate()
            return
        self.set_status(INPUT_CLEARED_HINT)

    def _cancel_status_notice(self) -> None:
        if self._status_notice_handle is not None:
            self._status_notice_handle.cancel()
            self._status_notice_handle = None

    def _hide_status_notice(self) -> None:
        self._status_notice_handle = None
        notice, self._status_notice = self._status_notice, None
        if self.state.status == notice:
            prev = self._status_before_notice
            if prev == "Compacting context" and not (self.run_view.compacting or self.state.compacting):
                prev = "Ready"
            self.set_status(prev, transient=False)

    def show_help(self) -> None:
        self.state.add_command_panel("/help", format_help_panel(self.commands))

    def show_status(self) -> None:
        text, spans = format_status_panel(
            self.runner, self.state, self._workspace(), self.session_summaries.label(self.runner.thread_id),
        )
        self.state.add_command_panel("/status", text, styled_spans=spans)

    def show_status_details(self) -> None:
        self.state.add_command_panel("/status details", format_status_details_panel(self.runner, self.state))

    def new_session(self) -> None:
        self.sessions.new_session()

    async def resume_session(self, arg: str = "") -> None:
        await self.sessions.resume(arg)

    def _clear_secret_buffer(self) -> None:
        """Erase secret buffer, undo/redo stacks, and prompt_toolkit kill-ring."""
        self.secret_buffer.reset(append_to_history=False)
        self.secret_buffer._undo_stack.clear()
        self.secret_buffer._redo_stack.clear()
        clipboard = getattr(getattr(self, "application", None), "clipboard", None)
        if clipboard is not None:
            if (ring := getattr(clipboard, "_ring", None)) is not None and hasattr(ring, "clear"):
                ring.clear()
            if hasattr(clipboard, "set_text"):
                clipboard.set_text("")

    @property
    def _attached_execution(self) -> tuple[str, str] | None:
        return self.process_stdin.attached

    @property
    def attached_execution_id(self) -> str | None:
        return self.process_stdin.execution_id

    def attach_process_input(self, execution_id: str, stdin_mode: str) -> None:
        self.process_stdin.attach(execution_id, stdin_mode)

    def detach_process_input(self, *, announce: bool = True, reason: str = "", drop_pending: bool = False) -> None:
        self.process_stdin.detach(announce=announce, reason=reason, drop_pending=drop_pending)

    def _on_execution_finished(self, execution_id: str) -> None:
        self.process_stdin.on_execution_finished(execution_id)

    def handle_stdin_command(self, arg: str) -> None:
        self.process_stdin.handle_command(arg)

    async def flush_process_input(self) -> None:
        await self.process_stdin.flush()

    def send_attached_input(self, *, chars: str = "", action: str = "write") -> bool:
        return self.process_stdin.send(chars=chars, action=action)

    def reset_session_view(self) -> None:
        self.companion.sync_session()
        self.lain_buffer.reset()
        self.process_stdin.detach(announce=False, drop_pending=True)
        self.dialogs.dismiss(clear_stack=True)
        self._clear_secret_buffer()
        self.skills._clear_skill_draft()
        self.transcript.clear_transcript_selection()
        self._interaction_height_cache = None
        self.slash_completer.accepted_text = self.slash_completer.subcommand_command = None
        self.transcript.jump_message_id = self.transcript.transcript_anchor = self.transcript._unit_anchor = None
        self._renderer.clear()

    def _restore_queued_to_editor(self, buffer: Any) -> list[str]:
        from agent.cli.state import MessageBlock

        restored_parts = self.runner.take_unapplied_messages()
        self.state.blocks = [b for b in self.state.blocks if not (isinstance(b, MessageBlock) and b.pending)]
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
        return self._input_actions.last_ctrl_c

    def _completion_visible(self) -> bool:
        state = self.buffer.complete_state
        return self.dialogs.current is None and self.process_stdin.attached is None and state is not None and bool(state.completions)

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
            background_running=self.runner.tasks.background_count > 0,
            buffer_empty=not text,
            exiting=self._exiting,
        )

    def apply_input_action(self, action: InputAction, buffer: Buffer) -> None:
        if action is InputAction.NONE:
            return
        if action is InputAction.DISMISS_COMPLETION:
            self.slash_completer.clear_pending_exact()
            buffer.complete_state = None
            self.slash_completer.subcommand_command = None
        elif action is InputAction.CLEAR_SLASH_LINE:
            self.slash_completer.clear_pending_exact()
            self.slash_completer.accepted_text = self.slash_completer.subcommand_command = None
            buffer.reset()
            self.drafts.pasted.clear()
            self.drafts.skill.clear()
        elif action is InputAction.FOLLOW_TRANSCRIPT:
            self.transcript.follow_transcript()
            return
        elif action is InputAction.CANCEL_COMPLETION:
            self.slash_completer.clear_pending_exact()
            self.slash_completer.subcommand_command = None
            buffer.cancel_completion()
            return
        elif action is InputAction.CANCEL_SESSION_WAIT:
            self.sessions.cancel_wait()
            return
        elif action is InputAction.EXIT_CUSTOM_ENTRY:
            assert self.dialogs.current is not None
            self.dialogs.current.exit_custom_entry()
            buffer.reset()
            self.drafts.pasted.clear()
            self.drafts.skill.clear()
        elif action is InputAction.CANCEL_INTERACTION:
            self.interaction_flow._finish_interaction(cancelled=True)
            return
        elif action is InputAction.WAIT_FOR_COMPACTION:
            self.set_status("Wait for compaction to finish")
            return
        elif action is InputAction.CANCEL_ALREADY_SENT:
            self.set_status("Cancelling… waiting for the run to stop", transient=False)
        elif action is InputAction.CANCEL_RUN:
            self.run_view.send_queue_after_cancel = bool(self.runner.control.pending_message_texts())
            self.run_view.cancel_sent = True
            self.runner.request_cancel()
            msg = "Interrupting… queued messages will be sent next" if self.run_view.send_queue_after_cancel else "Cancelling…"
            self.set_status(msg, transient=False)
        elif action is InputAction.CANCEL_BACKGROUND:
            self.runner.tasks.cancel_all()
            self.set_status("Cancelling background subagents…")
        elif action is InputAction.MCP_STILL_RUNNING:
            self.set_status("MCP is still running in the background; wait for completion or timeout", transient=False)
        elif action is InputAction.CLEAR_INPUT:
            if buffer is self.secret_buffer:
                self._clear_secret_buffer()
            else:
                buffer.reset()
                if buffer is not self.lain_buffer:
                    self.slash_completer.accepted_text = self.slash_completer.subcommand_command = None
                    self.drafts.pasted.clear()
                    self.drafts.skill.clear()
                    self.state.attachments.clear()
            self._show_input_cleared_hint()
            return
        elif action is InputAction.REQUEST_EXIT:
            self.exit()
            return
        elif action is InputAction.DELETE_AFTER_CURSOR:
            buffer.delete()
            return
        else:
            raise AssertionError(f"Unhandled input action: {action}")
        self.application.invalidate()

    def request_command_exit(self) -> None:
        self.apply_input_action(self._input_actions.decide_exit_command(), self.buffer)

    def exit(self) -> None:
        self.process_stdin.detach(announce=False, drop_pending=True)
        self.dialogs.wipe_secrets()
        self.lifecycle.request_exit()

    async def _run_blocking(self, func: Any, /, *args: Any, **kwargs: Any) -> Any:
        return await self._executors.run_blocking(func, *args, **kwargs)

    async def _run_ui_io(self, func: Any, /, *args: Any, **kwargs: Any) -> Any:
        return await self._executors.run_ui_io(func, *args, **kwargs)

    def _workspace(self) -> Path:
        sandbox = self.runner.settings.sandbox if self.runner.settings is not None else self.runner._sandbox_config
        return Path(sandbox.workspace) if sandbox is not None else Path.cwd()

    def _editor_width(self) -> int:
        return max(1, self._width() - get_cwidth(EDITOR_PROMPT))

    def _terminal_size(self) -> tuple[int, int]:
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
        return geometry(cols, rows, editor_bottom_rows=FOOTER_LINES + EDITOR_PADDING_LINES)

    def _companion_viewport(self) -> tuple[int, int]:
        width, height = self._companion_geometry()
        return max(0, width - 4), height

    def _width(self) -> int:
        columns, _ = self._terminal_size()
        right, _ = self._companion_geometry()
        return max(1, columns - right - bool(right))

    def _queue_clipboard_copy(self, content: str) -> None:
        self.lifecycle.spawn(self._copy_selection(content), stop=TaskStop.CANCEL, name="clipboard-copy")

    async def _copy_selection(self, content: str) -> None:
        try:
            await self._run_ui_io(copy_to_clipboard, content, output=None)
        except ClipboardError as exc:
            try:
                write_osc52(content, self.application.output)
            except ClipboardError:
                self.set_status(f"Could not copy selection: {exc}")
                return
        self.set_status("Selection copied to clipboard")

    def _auto_refresh_interval(self) -> float | None:
        from agent.cli.rendering import block_has_running
        from agent.cli.state import ToolBlock

        if self.state.running or any(isinstance(b, ToolBlock) and block_has_running(b) for b in self.state.blocks):
            return 0.1
        return 1.0 if self._companion_geometry()[0] else None

    def _pinned_spinner_tick(self) -> int | None:
        pinned = self._render_spinner_tick
        if pinned is not None and pinned[0] == self.application.render_counter:
            return pinned[1]
        return self._last_spinner_tick

    def _transcript_document(self) -> TranscriptDocument:
        document = self._renderer.render_document(
            self.state, self._width(), lazy=True, spinner_tick=self._pinned_spinner_tick(),
        )
        self.transcript.transcript_line_count = document.line_count
        return document

    def _toggle_transcript_target(self, kind: str, target_id: str) -> bool:
        if kind == "card" and self.state.toggle_card(target_id):
            self.application.invalidate()
            return True
        return False

    def _interaction_text(self) -> FormattedText:
        return to_formatted_text(ANSI(render_interaction(self.dialogs.current, self._width(), theme=self.theme)))

    def _attachment_text(self) -> FormattedText:
        return FormattedText([
            (
                "class:attachments",
                f" ▣ Image #{idx}  {ref.filename} · "
                f"{f'{ref.size / (1024 * 1024):.1f} MiB' if ref.size >= 1024 * 1024 else f'{ref.size / 1024:.0f} KiB'}\n",
            )
            for idx, ref in enumerate(self.state.attachments, 1)
        ])

    def _scroll_interaction_body(self, delta: int) -> None:
        if self.dialogs.current is not None:
            self.dialogs.current.scroll_body(delta)
            self.application.invalidate()

    def _suppress_status_for_panel(self) -> bool:
        dialog = self.dialogs.current
        if dialog is None or self.state.running:
            return False
        if self._status_notice is not None and self.state.status == self._status_notice:
            return False
        return self._status_is_panel_hint or (dialog.panel_mode == "picker" and dialog.kind not in {"pause", "permission_confirm"})

    def _status_visible(self) -> bool:
        return bool(
            self.state.running
            or (self.state.status != "Ready" and not self._suppress_status_for_panel())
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
        _, rows = self._terminal_size()
        height = min(self._queue_preview_cache[2], max(1, rows // 3))
        return Dimension(min=1, preferred=height, max=height)

    def _queue_max_scroll(self) -> int:
        self._queue_text()
        assert self._queue_preview_cache is not None
        height_dim = self._queue_height()
        info = self.queue_window.render_info
        viewport = (
            min(info.window_height, height_dim.max) if (info is not None and info.window_height > 0 and height_dim.max is not None)
            else (info.window_height if info is not None and info.window_height > 0 else height_dim.preferred)
        )
        return max(0, self._queue_preview_cache[2] - viewport)

    def _queue_offset(self, maximum: int) -> int:
        self._queue_scroll = max(0, min(self._queue_scroll, maximum))
        return self._queue_scroll

    def _scroll_queue(self, delta: int) -> None:
        self._queue_scroll = max(0, min(self._queue_max_scroll(), self._queue_scroll + delta))
        self.application.invalidate()

    def _status_text(self) -> FormattedText:
        if not self._status_visible():
            self._working_messages.reset()
            return FormattedText([])
        active = self.state.running and self.dialogs.current is None and not self.state.status.startswith("Cancelling")
        now = monotonic()
        message = self._working_messages.current(active, now)
        spinner = f"{spinner_frame(now, tick=self._pinned_spinner_tick())} " if self.state.running else ""
        width = self._width()
        counter = _truncate_cells(f"{self.state.subagent_count} subagent{'s' if self.state.subagent_count != 1 else ''}", width) if self.state.subagent_count else ""
        left_width = max(0, width - get_cwidth(counter) - 1) if counter else width
        label = "" if self._suppress_status_for_panel() else (self.state.status if self.state.running or self.state.status != "Ready" else "")
        if (self.run_view.compacting or self.state.compacting) and not label.startswith("Cancelling"):
            label = "Compacting context"
        elif not label and counter:
            label = "Background  Esc to cancel"
        status = _truncate_cells(f" {spinner}{label}", left_width)
        fragments = [("class:status", status)]
        remaining = left_width - get_cwidth(status)
        if message is not None and remaining > 3:
            fragments.append(("class:status-message", " · " + _truncate_cells(message.display, remaining - 3)))
        if counter:
            used = sum(get_cwidth(t) for _, t in fragments)
            fragments.append(("class:status", " " * max(0, width - used - get_cwidth(counter)) + counter))
        return FormattedText(fragments)

    def _footer_text(self) -> FormattedText:
        mode = self.runner.prepared.execution_mode.value.lower()
        ssh_status = self.runner.ssh_status()
        if ssh_status.get("active"):
            mode = f"ssh:{ssh_status['alias']}" + ("" if ssh_status.get("connected") else "[OFFLINE]")
        elif mode == "sandboxed":
            mode = "sandbox"
        perm = self.runner.permission_mode().value
        if (pending_perm := self.runner.pending_permission_mode()) is not None:
            perm += f"→{pending_perm.value}(pending)"
        width = self._width()
        model = self.runner.current_model()
        model_label = f"{model.model if model is not None else 'fixed model'} · {self.runner.reasoning_effort()}"
        pending_model, pending_effort = self.runner.pending_model(), self.runner.pending_reasoning_effort()
        if pending_model is not None:
            model_label += f" → {pending_model.model} · {pending_effort or 'default'} (pending)"
        elif pending_effort is not None:
            model_label += f" → {pending_effort} (pending)"
        resume_id = self.session_summaries.label(self.runner.thread_id) or "New session"
        context = format_context_usage(
            self.state.usage, self.runner.context_window(), empty_session=self.state.context_pristine and not self.state.running,
        )
        fs = self.runner.sandbox_mode()
        if (pending_fs := self.runner.pending_sandbox_mode()) is not None:
            fs = f"{fs}→{pending_fs}(pending)"
        status = f" {mode}/permission:{fs}/{perm}"
        workspace_display = f"{ssh_status['alias']}:{ssh_status['remote_dir']}" if ssh_status.get("active") else format_workspace_path(self._workspace())
        git_label = "" if self._companion_geometry()[0] else self._git_summary.label()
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
        fragments: list[tuple[str, str]] = []
        left_budget = width - (get_cwidth(git_fit) + 2 if git_fit else 0)
        if left_budget < get_cwidth(resume_id) + 8:
            fragments.append(("class:footer-resume-id", _truncate_cells(resume_id, width)))
        else:
            model_fit = _truncate_cells(model_label, left_budget - get_cwidth(resume_id) - 7)
            ws_fit = _truncate_cells(workspace_display, left_budget - get_cwidth(model_fit) - get_cwidth(resume_id) - 7)
            fragments.extend([
                ("class:footer", " "), ("class:footer-workspace", ws_fit),
                ("class:footer", " · "), ("class:footer-model", model_fit),
                ("class:footer", " · "), ("class:footer-resume-id", resume_id),
            ])
            if git_fit:
                pad = max(1, width - (1 + get_cwidth(ws_fit) + 3 + get_cwidth(model_fit) + 3 + get_cwidth(resume_id)) - get_cwidth(git_fit))
                fragments.append(("class:footer", " " * pad + git_fit))
        fragments.extend([("class:footer", "\n"), ("class:footer", _fit_footer_line(status, context, width))])
        return FormattedText(fragments)

    def _checkpoint_tool_artifacts(self, tool_call_ids: Iterable[str] | None = None) -> dict[str, Any]:
        from agent.cli.state import ToolBlock

        if tool_call_ids is not None:
            wanted = {cid for cid in tool_call_ids if cid}
            if not wanted:
                return {}
            found: dict[str, Any] = {}
            for block in reversed(self.state.blocks):
                if isinstance(block, ToolBlock) and block.tool_call_id in wanted and block.tool_call_id not in found:
                    found[block.tool_call_id] = block.artifact
                    if len(found) == len(wanted):
                        break
            return found
        return {b.tool_call_id: b.artifact for b in self.state.blocks if isinstance(b, ToolBlock) and b.tool_call_id}

    def _companion_session_blocks(self, thread_id: str, budget: Any) -> Any:
        store = self.runner.session_store
        if not thread_id or store is None:
            return [], False
        return read_readonly_transcript(
            store.path, store.checkpointer.serde, self.runner.prepared.graph,
            thread_id, budget=budget, max_messages=400, include_thinking=False,
        )

    def _companion_profile(self) -> tuple[str, str]:
        model = self.runner.current_model()
        return (model.id if model else "fixed model", self.runner.reasoning_effort())

    def _remote_telemetry(self, watches: tuple[str, ...] = ()) -> Any:
        backend = self.runner.active_ssh_backend()
        return (backend.target_key, backend.sample_telemetry(watches=watches)) if backend is not None else None

    def _remote_target_header(self) -> tuple[str, str] | None:
        backend = self.runner.active_ssh_backend()
        return backend.target_header() if backend is not None else None

    def _remote_repository(self) -> Any:
        return self.runner.active_ssh_backend()

    def _remote_git_summary(self) -> Any:
        backend = self.runner.active_ssh_backend()
        return backend.git_status() if backend is not None else None

    def _ssh_completion_entries(self) -> list[tuple[str, str]]:
        try:
            profiles, _ = self.runner.ssh.list_profiles()
        except Exception:  # noqa: BLE001
            return []
        return [(p.alias, f"{p.display_target()} · {p.remote_dir} [{p.source}]") for p in profiles]

    def _watch_completion_entries(self) -> list[tuple[str, str]]:
        entries: list[tuple[str, str]] = []
        seen: set[str] = set()
        for row in getattr(self.companion, "services", ()) or ():
            ports = " ".join(f":{p}" for p in row.ports)
            desc = f"PID {row.pid}" + (f" {ports}" if ports else "") + (" [ext]" if row.external else "")
            for key, label in ((row.name, desc), (str(row.pid), f"{row.name}" + (f" {ports}" if ports else ""))):
                if key not in seen:
                    entries.append((key, label))
                    seen.add(key)
        return entries

    def _on_event_thread(self, event: RunEvent) -> None:
        epoch = _RUN_EPOCH.get()
        context = None
        if event.type in {
            "run_started", "turn_started", "turn_completed", "companion_tool", "tool_started",
            "tool_resumed", "tool_completed", "interaction_requested", "run_failed", "run_completed", "run_cancelled",
        }:
            scope = observation_scope.get()
            thread_id = scope[0] if scope else self.runner.thread_id
            if scope and not event.run_id:
                event = replace(event, run_id=scope[1], turn_id=scope[2])
            context = (thread_id, *self._companion_profile(), time.time(), time.monotonic())
        loop = self.run_view.loop
        if loop is not None and not loop.is_closed() and loop.is_running():
            try:
                loop.call_soon_threadsafe(self._apply_run_event, event, epoch, context)
                return
            except RuntimeError:
                pass
        self._apply_run_event(event, epoch, context)

    def _apply_run_event(self, event: RunEvent, epoch: int | None, context: Any = None) -> None:
        if event.type == "companion_tool":
            if context and event.result["scope"][0] == self.runner.thread_id:
                self.companion.child_event(event.result, context[-2])
            return
        if epoch is not None and epoch != self.run_view.epoch and event.type != "session_summary_requested":
            return
        self.run_events._apply_event(event)
        if context and context[0] == self.runner.thread_id:
            _, model, effort, wall, tick = context
            self.companion.event(event, model, effort, "main", wall, tick)

    def _announce_mcp_switch(self) -> None:
        from agent.cli.mcp_ui import _announce_published_switch
        if getattr(self.runner, "mcp", None) is not None:
            _announce_published_switch(self)

    def _toggle_file_changes(self) -> None:
        self.state.diffs_expanded = not self.state.diffs_expanded
        self.set_status(f"File changes: {'expanded' if self.state.diffs_expanded else 'collapsed'}")


def default_config_dir() -> Path:
    configured = os.environ.get("DEEP_AGENT_CONFIG_DIR")
    return Path(configured).expanduser() if configured else Path.home() / ".deep-agent"


class _RedactingLogFormatter(logging.Formatter):
    """Format log records while redacting known secrets and terminal control codes."""

    def __init__(self, fmt: str, secrets_provider: Callable[[], Any]) -> None:
        super().__init__(fmt)
        self._secrets_provider = secrets_provider

    def format(self, record: logging.LogRecord) -> str:
        formatted = super().format(record)
        try:
            secrets = self._secrets_provider()
        except Exception:  # noqa: BLE001
            secrets = ()
        return redact_diagnostic_text(formatted, secrets)


class _CapturedBinaryStream:
    """Thread-safe binary view backing ``_CapturedTerminalStream.buffer``."""

    def __init__(self, text_stream: _CapturedTerminalStream) -> None:
        self._text = text_stream
        self._lock = threading.Lock()
        self._decoder = codecs.getincrementaldecoder(text_stream.encoding)(errors=text_stream.errors)

    def isatty(self) -> bool:
        return False

    def writable(self) -> bool:
        return True

    def readable(self) -> bool:
        return False

    def fileno(self) -> int:
        raise io.UnsupportedOperation("fileno")

    def write(self, data: bytes | bytearray | memoryview) -> int:
        raw = bytes(data)
        if not raw:
            return 0
        with self._lock:
            decoded = self._decoder.decode(raw, final=False)
        if decoded:
            self._text.write(decoded)
        return len(raw)

    def writelines(self, lines: Iterable[bytes | bytearray | memoryview]) -> None:
        for line in lines:
            self.write(line)

    def _flush_decoder(self) -> None:
        with self._lock:
            tail = self._decoder.decode(b"", final=True)
        if tail:
            self._text.write(tail)

    def flush(self) -> None:
        self._flush_decoder()
        self._text.flush()

    def close(self) -> None:
        self.flush()


class _CapturedTerminalStream:
    """Thread-safe text stream proxy that diverts direct stdout/stderr writes off the TUI."""

    encoding = "utf-8"
    errors = "replace"
    _MAX_BUFFER_CHARS = 8192

    def __init__(self, stream_name: str, sink: Callable[[str], None]) -> None:
        self._stream_name = stream_name
        self._sink = sink
        self._lock = threading.Lock()
        self._local = threading.local()
        self._buffer = ""
        self.buffer = _CapturedBinaryStream(self)

    def isatty(self) -> bool:
        return False

    def writable(self) -> bool:
        return True

    def readable(self) -> bool:
        return False

    def fileno(self) -> int:
        raise io.UnsupportedOperation("fileno")

    def _emit_lines(self, lines: list[str]) -> None:
        if getattr(self._local, "active", False):
            return
        self._local.active = True
        try:
            for line in lines:
                if line:
                    self._sink(line)
        finally:
            self._local.active = False

    def write(self, data: str) -> int:
        if not data:
            return 0
        text = str(data).replace("\r", "")
        to_emit: list[str] = []
        with self._lock:
            combined = self._buffer + text
            if "\n" in combined:
                parts = combined.split("\n")
                to_emit = parts[:-1]
                self._buffer = parts[-1]
            else:
                self._buffer = combined
            if len(self._buffer) > self._MAX_BUFFER_CHARS:
                to_emit.append(self._buffer)
                self._buffer = ""
        if to_emit:
            self._emit_lines(to_emit)
        return len(data)

    def writelines(self, lines: Iterable[str]) -> None:
        for line in lines:
            self.write(line)

    def flush(self) -> None:
        self.buffer._flush_decoder()
        with self._lock:
            pending = self._buffer
            self._buffer = ""
        if pending:
            self._emit_lines([pending])

    def close(self) -> None:
        self.flush()


def _is_stdio_log_handler(handler: logging.Handler, stdio_streams: tuple[Any, ...]) -> bool:
    if isinstance(handler, logging.FileHandler):
        return False
    stream = getattr(handler, "stream", None)
    if stream is None:
        console = getattr(handler, "console", None)
        if console is None:
            return False
        if getattr(console, "_file", None) is None:
            return True
        stream = getattr(console, "file", None)
    if stream is None:
        return False
    if stream in stdio_streams:
        return True
    try:
        return bool(stream.isatty())
    except Exception:  # noqa: BLE001
        return False


def _register_terminal_sequences() -> None:
    ANSI_SEQUENCES.setdefault("\x1b[13;2u", Keys.ControlJ)
    ANSI_SEQUENCES.setdefault("\x1b[13;2~", Keys.ControlJ)
