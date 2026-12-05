"""CLI theme selection workflow with live preview, Esc revert, reload, and export."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, Callable

from agent.cli.interactions import InteractionController
from agent.cli.modal_host import ModalResult
from agent.cli.theme import DEFAULT_THEME_NAME, ThemeRegistry, TuiTheme

if TYPE_CHECKING:
    from agent.cli.modal_host import ModalHost
    from agent.cli.state import CliState


class ThemeSelection:
    def __init__(
        self,
        *,
        dialogs: ModalHost,
        registry: ThemeRegistry,
        current_theme: Callable[[], TuiTheme],
        apply_theme: Callable[..., None],
        set_status: Callable[..., None],
        state: CliState,
        invalidate: Callable[[], None],
    ) -> None:
        self.dialogs = dialogs
        self.registry = registry
        self.current_theme = current_theme
        self.apply_theme = apply_theme
        self.set_status = set_status
        self.state = state
        self.invalidate = invalidate

    def handle_command(self, arg: str = "") -> None:
        raw = arg.strip()
        if not raw:
            self.open_picker()
            return
        lower = raw.lower()
        if lower == "reload":
            warnings = self.registry.reload()
            reloaded, fallback_warn = self.registry.resolve(self.current_theme().name)
            self.apply_theme(reloaded, persist=False)
            for warning in (*warnings, *([fallback_warn] if fallback_warn else ())):
                self.state.add_system(warning, error=True)
            self.set_status(f"Themes reloaded ({len(self.registry.list_themes())} available · active: {reloaded.name})")
            self.invalidate()
            return
        if lower == "export" or lower.startswith("export "):
            target = raw[len("export"):].strip() or f"{self.current_theme().name}-custom"
            try:
                path = self.registry.export_theme(self.current_theme(), target)
            except (ValueError, OSError) as exc:
                self.state.add_system(str(exc), error=True)
            else:
                self.state.add_system(
                    f"Exported theme template to {path}\n"
                    "Edit palette/tokens/syntax/companion and run /theme reload to preview live."
                )
                self.set_status(f"Exported theme: {target}")
            self.invalidate()
            return
        theme = self._match_theme(raw)
        if theme is None:
            self.state.add_system(f"Unknown theme: {raw}. Available themes: {', '.join(self.registry.names())}", error=True)
        else:
            self.apply_theme(theme, persist=True)
            self.set_status(f"Theme: {theme.label} ({theme.name})")
        self.invalidate()

    def _match_theme(self, query: str) -> TuiTheme | None:
        if (direct := self.registry.get(query)) is not None:
            return direct
        lowered = query.lower()
        themes = self.registry.list_themes()
        for item in themes:
            if item.name.lower() == lowered or item.label.lower() == lowered:
                return item
        prefixes = [item for item in themes if item.name.lower().startswith(lowered)]
        return prefixes[0] if len(prefixes) == 1 else None

    def open_picker(self) -> None:
        if self.dialogs.current is not None:
            self.set_status("Finish the current interaction before switching themes")
            return
        for warning in self.registry.reload():
            self.state.add_system(warning, error=True)
        original = self.current_theme()
        themes = self.registry.list_themes()
        options = [
            {
                "value": item.name,
                "label": item.label + (" · current" if item.name == original.name else ""),
                "description": f"{item.name} · {item.description}",
            }
            for item in themes
        ]
        initial = next((i for i, opt in enumerate(options) if opt["value"] == original.name), 0)
        self.dialogs.show_select(
            "Select theme",
            options,
            kind="theme",
            field_id="theme",
            label="Theme",
            initial=initial,
            values={"_original_theme": original.name},
            on_preview=self._preview_option,
            on_finish=self._finish_theme,
            on_dismiss=lambda ctrl: self._revert(ctrl),
        )

    def _preview_option(self, option: dict[str, Any]) -> None:
        theme = self.registry.get(str(option.get("value") or ""))
        if theme is not None:
            self.apply_theme(theme, persist=False)

    def _revert(self, ctrl: InteractionController) -> None:
        original_name = str(ctrl.values.get("_original_theme") or DEFAULT_THEME_NAME)
        original, _ = self.registry.resolve(original_name)
        self.apply_theme(original, persist=False)
        self.set_status(f"Theme reverted: {original.label}")

    def _finish_theme(self, ctrl: InteractionController, res: ModalResult[Any]) -> None:
        if not res.submitted:
            self._revert(ctrl)
            return
        chosen, warning = self.registry.resolve(str(res.value or ""))
        if warning:
            self.state.add_system(warning, error=True)
        self.apply_theme(chosen, persist=True)
        self.set_status(f"Theme: {chosen.label} ({chosen.name})")
