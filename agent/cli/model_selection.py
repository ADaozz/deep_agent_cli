"""CLI model selection workflow built on ModalHost."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, Callable

from agent.cli.completion import model_display_name
from agent.cli.modal_host import ModalResult
from agent.models.profile import ModelProfile
from agent.runtime.contracts import InterruptKind, RunEvent

if TYPE_CHECKING:
    from agent.cli.modal_host import ModalHost
    from agent.cli.run_events_controller import RunEventsController
    from agent.cli.session_controller import SessionController
    from agent.cli.state import CliState
    from agent.runtime.runner import AgentRunner


class ModelSelection:
    def __init__(
        self,
        *,
        dialogs: ModalHost,
        run_events: Callable[[], RunEventsController],
        runner: AgentRunner,
        sessions: Callable[[], SessionController],
        set_status: Callable[..., None],
        state: CliState,
        invalidate: Callable[[], None],
    ) -> None:
        self.dialogs = dialogs
        self.run_events = run_events
        self.runner = runner
        self.sessions = sessions
        self.set_status = set_status
        self.state = state
        self.invalidate = invalidate

    def _switch_model(self, id_or_prefix: str, *, reasoning_effort: str | None = None) -> ModelProfile:
        profile = self.runner.request_model_change(id_or_prefix, reasoning_effort=reasoning_effort)
        interrupt = self.runner.current_interrupt()
        if not self.state.running and interrupt is None:
            events: list[RunEvent] = []
            if not self.runner.apply_pending_config_if_idle(events.append):
                events = []
            for event in events:
                self.run_events()._apply_event(event, announce=False)
            if any(event.type == "runtime_config_failed" for event in events):
                self.set_status("Model switch failed")
                return profile
        pending_eff = self.runner.pending_reasoning_effort()
        if self.runner.pending_model() is None and pending_eff is None:
            notice = f"Model: {model_display_name(profile)} · {self.runner.reasoning_effort()}"
        else:
            notice = f"Model queued: {model_display_name(profile)} · {pending_eff or self.runner.reasoning_effort()}"
        if interrupt is not None and interrupt.kind is InterruptKind.WAITING_CONFIRMATION:
            notice += " · F2: pending approval"
        self.set_status(notice)
        return profile

    def _check_gate(self) -> list[ModelProfile] | None:
        if self.sessions().waiting:
            self.set_status(self.sessions().wait_status(), transient=False)
            return None
        if self.dialogs.current is not None:
            self.set_status("Finish the current interaction before switching models")
            return None
        if self.state.attachments:
            self.set_status("Clear pending images before switching models")
            return None
        return self.runner.list_models()

    async def select_model(self, arg: str = "") -> None:
        profiles = self._check_gate()
        if profiles is None:
            return
        if not profiles:
            self.state.add_system("/model is unavailable: configure llm.models in the agent config", error=True)
            return
        if self.state.running:
            self.set_status("Finish the current run before selecting a model")
            return
        try:
            query = arg.strip()
            if query:
                groups = {item.id.split("/", 1)[0] for item in profiles if "/" in item.id}
                if query in groups:
                    self._show_model_choices(query, profiles)
                    return
                profile = self.runner.settings.get_profile(query)
                self._show_reasoning_choices(profile, profile.source if "/" in profile.id else "")
                return
            if any("/" in item.id for item in profiles):
                self._show_model_sources(profiles)
            else:
                self._show_model_choices("", profiles)
        except (KeyError, RuntimeError, ValueError) as exc:
            self.state.add_system(str(exc), error=True)

    def _show_model_sources(self, profiles: list[ModelProfile]) -> None:
        current = self.runner.current_model()
        current_source = current.id.split("/", 1)[0] if current and "/" in current.id else ""
        sources = list(dict.fromkeys(item.id.split("/", 1)[0] for item in profiles))
        options = [
            {"value": src, "label": src + (" · current" if src == current_source else "")}
            for src in sources
        ]
        initial = sources.index(current_source) if current_source in sources else 0

        def _on_finish(_ctrl: Any, res: ModalResult[Any]) -> None:
            if not res.submitted:
                self.set_status("Model switch cancelled")
                return
            try:
                self._show_model_choices(str(res.value or ""), self.runner.list_models())
            except KeyError as exc:
                self.state.add_system(str(exc), error=True)

        self.dialogs.show_select(
            "Select model source", options,
            kind="model_source", field_id="source", label="Source",
            initial=initial, on_finish=_on_finish,
        )

    def _show_model_choices(self, source: str, profiles: list[ModelProfile], *, highlight_id: str | None = None) -> None:
        filtered = [item for item in profiles if item.id.startswith(f"{source}/")] if source else profiles
        if not filtered:
            raise KeyError(f"Unknown model source: {source}")
        current = self.runner.current_model()
        current_id = current.id if current else ""
        options = [
            {
                "value": item.id,
                "label": (item.model if source else model_display_name(item)) + (" · current" if item.id == current_id else ""),
                "description": "",
            }
            for item in filtered
        ]
        target_id = highlight_id or current_id
        initial = next((i for i, opt in enumerate(options) if opt["value"] == target_id), 0)

        def _on_finish(_ctrl: Any, res: ModalResult[Any]) -> None:
            if not res.submitted:
                if source:
                    self._show_model_sources(self.runner.list_models())
                else:
                    self.set_status("Model switch cancelled")
                return
            model_id = str(res.value or "")
            if not model_id:
                self.state.add_system("No model selected", error=True)
                return
            try:
                self._show_reasoning_choices(self.runner.settings.get_profile(model_id), source)
            except (KeyError, RuntimeError, ValueError) as exc:
                self.state.add_system(str(exc), error=True)

        self.dialogs.show_select(
            f"Select model · {source}" if source else "Select model", options,
            kind="model", field_id="model", label="Model",
            initial=initial, values={"source": source} if source else {},
            on_finish=_on_finish,
        )

    def _show_reasoning_choices(self, profile: ModelProfile, source: str = "") -> None:
        current = self.runner.current_model()
        current_effort = self.runner.reasoning_effort() if current and current.id == profile.id else None
        selected = current_effort or "default"
        pending = self.runner.pending_model() or current
        if pending and pending.id == profile.id and self.runner.pending_reasoning_effort() is not None:
            selected = self.runner.pending_reasoning_effort()
        efforts = ["default", *(e for e in profile.reasoning_efforts if e != "default")]
        options = [
            {"value": e, "label": e + (" · current" if e == current_effort else ""), "description": ""}
            for e in efforts
        ]
        initial = efforts.index(selected) if selected in efforts else 0

        def _on_finish(_ctrl: Any, res: ModalResult[Any]) -> None:
            if not res.submitted:
                profiles = self.runner.list_models()
                try:
                    self._show_model_choices(source, profiles, highlight_id=profile.id)
                except KeyError:
                    try:
                        self._show_model_choices("", profiles, highlight_id=profile.id)
                    except KeyError:
                        self.set_status("Model switch cancelled")
                return
            try:
                self._switch_model(profile.id, reasoning_effort=str(res.value or "default"))
            except (KeyError, RuntimeError, ValueError) as exc:
                self.state.add_system(str(exc), error=True)

        self.dialogs.show_select(
            f"Reasoning effort · {model_display_name(profile)}", options,
            kind="model_reasoning", field_id="effort", label="Reasoning effort",
            initial=initial, values={"model": profile.id, "source": source},
            on_finish=_on_finish,
        )

    def cycle_model(self, *, delta: int = 1) -> None:
        profiles = self._check_gate()
        if profiles is None:
            return
        if len(profiles) < 2:
            if not profiles:
                self.set_status("No models configured in the agent config")
            else:
                self.set_status(f"Only one model configured: {model_display_name(self.runner.current_model() or profiles[0])}")
            return
        current = self.runner.pending_model() or self.runner.current_model()
        current_id = current.id if current else profiles[0].id
        index = next((i for i, item in enumerate(profiles) if item.id == current_id), 0)
        try:
            self._switch_model(profiles[(index + delta) % len(profiles)].id)
        except (KeyError, RuntimeError) as exc:
            self.state.add_system(str(exc), error=True)
            return
        self.invalidate()
