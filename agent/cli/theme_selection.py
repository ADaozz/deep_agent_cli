"""CLI theme selection workflow with live preview, Esc revert, reload, and export."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, Callable

from agent.cli.interactions import InteractionController
from agent.cli.theme import DEFAULT_THEME_NAME, ThemeRegistry, TuiTheme


if TYPE_CHECKING:
    from agent.cli.state import CliState
    from agent.cli.view_state import DialogState


class ThemeSelection:
    def __init__(
        self,
        *,
        dialogs: DialogState,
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
            active_name = self.current_theme().name
            reloaded, fallback_warn = self.registry.resolve(active_name)
            self.apply_theme(reloaded, persist=False)
            for warning in warnings:
                self.state.add_system(warning, error=True)
            if fallback_warn:
                self.state.add_system(fallback_warn, error=True)
            count = len(self.registry.list_themes())
            self.set_status(f"Themes reloaded ({count} available · active: {reloaded.name})")
            self.invalidate()
            return
        if lower == "export" or lower.startswith("export "):
            target = raw[len("export"):].strip() or f"{self.current_theme().name}-custom"
            try:
                path = self.registry.export_theme(self.current_theme(), target)
            except (ValueError, OSError) as exc:
                self.state.add_system(str(exc), error=True)
                self.invalidate()
                return
            self.state.add_system(
                f"Exported theme template to {path}\n"
                "Edit palette/tokens/syntax/companion and run /theme reload to preview live."
            )
            self.set_status(f"Exported theme: {target}")
            self.invalidate()
            return

        theme = self._match_theme(raw)
        if theme is None:
            available = ", ".join(self.registry.names())
            self.state.add_system(
                f"Unknown theme: {raw}. Available themes: {available}",
                error=True,
            )
            self.invalidate()
            return
        self.apply_theme(theme, persist=True)
        self.set_status(f"Theme: {theme.label} ({theme.name})")
        self.invalidate()

    def _match_theme(self, query: str) -> TuiTheme | None:
        direct = self.registry.get(query)
        if direct is not None:
            return direct
        lowered = query.lower()
        themes = self.registry.list_themes()
        for item in themes:
            if item.name.lower() == lowered or item.label.lower() == lowered:
                return item
        prefixes = [item for item in themes if item.name.lower().startswith(lowered)]
        if len(prefixes) == 1:
            return prefixes[0]
        return None

    def open_picker(self) -> None:
        if self.dialogs.current is not None:
            self.set_status("Finish the current interaction before switching themes")
            return
        warnings = self.registry.reload()
        for warning in warnings:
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
        controller = InteractionController(
            kind="theme",
            title="Select theme",
            question="",
            values={"_original_theme": original.name},
            fields=[{
                "id": "theme",
                "type": "single_select",
                "label": "Theme",
                "required": True,
                "options": options,
            }],
            on_option_change=self._preview_option,
        )
        for index, option in enumerate(options):
            if option["value"] == original.name:
                controller.option_index = index
                break
        self.dialogs.current = controller
        self.invalidate()

    def _preview_option(self, option: dict[str, Any]) -> None:
        name = str(option.get("value") or "")
        theme = self.registry.get(name)
        if theme is not None:
            self.apply_theme(theme, persist=False)

    def finish_interaction(self, interaction: InteractionController, *, cancelled: bool = False) -> None:
        self.dialogs.current = None
        if cancelled:
            original_name = str(interaction.values.get("_original_theme") or DEFAULT_THEME_NAME)
            original, _ = self.registry.resolve(original_name)
            self.apply_theme(original, persist=False)
            self.set_status(f"Theme reverted: {original.label}")
            self.invalidate()
            return
        chosen_name = str(interaction.values.get("theme") or "")
        chosen, warning = self.registry.resolve(chosen_name)
        if warning:
            self.state.add_system(warning, error=True)
        self.apply_theme(chosen, persist=True)
        self.set_status(f"Theme: {chosen.label} ({chosen.name})")
        self.invalidate()
