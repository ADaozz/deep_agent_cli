"""Slash command completion and model labels."""

from __future__ import annotations

from collections.abc import Callable, Iterator, Sequence

from prompt_toolkit.completion import Completer, Completion
from prompt_toolkit.formatted_text import StyleAndTextTuples
from prompt_toolkit.utils import get_cwidth

from agent.cli.commands import Command
from agent.cli.formatting import _truncate_cells
from agent.models.profile import ModelProfile
from agent.runtime.permissions import permission_completion_description


def model_display_name(profile: ModelProfile) -> str:
    """Include the configured source when two providers expose the same model."""
    return f"{profile.source} · {profile.model}" if profile.source else profile.model


class SlashCompleter(Completer):
    def __init__(
        self,
        commands: tuple[Command, ...],
        *,
        model_profiles: Callable[[], list[ModelProfile]] | None = None,
        permission_modes: Callable[[], list[str]] | None = None,
        sandbox_modes: Callable[[], list[str]] | None = None,
        active_executions: Callable[[], list[dict[str, object]]] | None = None,
        theme_entries: Callable[[], list[tuple[str, str]]] | None = None,
        ssh_entries: Callable[[], list[tuple[str, str]]] | None = None,
        watch_entries: Callable[[], list[tuple[str, str]]] | None = None,
    ) -> None:
        self.commands = commands
        self.model_profiles = model_profiles or (lambda: [])
        self.permission_modes = permission_modes or (lambda: [])
        self.sandbox_modes = sandbox_modes or (lambda: [])
        self.active_executions = active_executions or (lambda: [])
        self.theme_entries = theme_entries or (lambda: [])
        self.ssh_entries = ssh_entries or (lambda: [])
        self.watch_entries = watch_entries or (lambda: [])
        self.accepted_text: str | None = None
        # Subcommand completions are not opened automatically while typing;
        # they activate only when explicitly requested via Tab for this command.
        self.subcommand_command: str | None = None
        # Single exact-match completion preserved across prompt_toolkit's
        # completion_does_nothing() filter so typing "/model" keeps its menu visible.
        self._pending_exact: tuple[str, Completion] | None = None

    def clear_pending_exact(self) -> None:
        self._pending_exact = None

    def consume_pending_exact(self, document) -> Completion | None:  # type: ignore[no-untyped-def]
        pending = self._pending_exact
        self._pending_exact = None
        if pending is None:
            return None
        before = document.text_before_cursor
        if before == self.accepted_text or before != pending[0]:
            return None
        return pending[1]

    @staticmethod
    def _rank(name: str, query: str) -> tuple[int, int, int] | None:
        if name == query:
            return (0, 0, len(name))
        if name.startswith(query):
            return (1, 0, len(name))
        offset = name.find(query)
        return (2, offset, len(name)) if offset >= 0 else None

    def has_subcommands(self, name: str, arg: str = "") -> bool:
        """Return True if ``/<name> <arg>`` has at least one subcommand candidate."""
        if " " in arg:
            return False
        return any(True for _ in self._argument_completions(name, arg))

    def get_completions(self, document, complete_event):  # type: ignore[no-untyped-def]
        self._pending_exact = None
        before = document.text_before_cursor
        if "\n" in before or not before.startswith("/"):
            self.subcommand_command = None
            return
        if before == self.accepted_text:
            return
        if " " in before:
            name, arg = before[1:].split(" ", 1)
            name = name.lower()
            if " " in arg:
                self.subcommand_command = None
                return
            if (
                complete_event is not None
                and complete_event.text_inserted
                and not complete_event.completion_requested
                and (self.subcommand_command or "").lower() != name
            ):
                return
            items = list(self._argument_completions(name, arg))
            if len(items) == 1 and items[0].text == arg:
                self._pending_exact = (before, items[0])
            yield from items
            return
        self.subcommand_command = None
        prefix = before[1:].lower()
        candidates = []
        for index, command in enumerate(self.commands):
            rank = self._rank(command.name.lower(), prefix)
            if rank is not None:
                candidates.append((rank, index, command))
        items = [
            Completion(
                f"/{command.name}",
                start_position=-len(before),
                display_meta=command.description,
            )
            for _, _, command in sorted(candidates)
        ]
        if len(items) == 1 and items[0].text == before:
            self._pending_exact = (before, items[0])
        yield from items

    def _argument_completions(self, name: str, arg: str) -> Iterator[Completion]:
        name = name.lower()
        candidates: list[tuple[str, str]] = []
        if name == "model":
            profiles = self.model_profiles()
            sources = list(dict.fromkeys(profile.id.split("/", 1)[0]
                                         for profile in profiles if "/" in profile.id))
            candidates.extend((source, "Model source") for source in sources)
            candidates.extend((profile.id, f"Model: {model_display_name(profile)}") for profile in profiles)
        elif name == "permission":
            candidates.extend(
                (mode, permission_completion_description(mode))
                for mode in self.permission_modes()
            )
        elif name == "sandbox":
            descriptions = {
                "restricted": "Workspace, skills, and declared mounts; system directories stay read-only",
                "full-access": "Write the real filesystem except the agent install and configuration (HIGH RISK)",
                "mounts": "Show effective sandbox mount policy",
            }
            candidates.extend((mode, descriptions[mode]) for mode in self.sandbox_modes() if mode in descriptions)
        elif name == "mcp":
            candidates.extend((
                ("enable", "Enable MCP and connect configured servers"),
                ("disable", "Disable MCP without deleting servers or tokens"),
                ("add", "Add a host MCP server"),
                ("remove", "Remove a configured server"),
                ("test", "Connect and list tools"),
                ("tools", "Show one server's tools"),
            ))
        elif name == "secrets":
            candidates.extend((
                ("list", "List credential metadata (no values)"),
                ("set", "Add or update a credential via secure input"),
                ("update", "Update an existing credential"),
                ("delete", "Delete a stored credential"),
            ))
        elif name == "ssh":
            candidates.extend((
                ("connect", "Connect to a saved host, ~/.ssh/config alias, or user@host[:port][:/dir]"),
                ("disconnect", "Disconnect SSH and return to local workspace"),
                ("reconnect", "Reconnect to the active SSH target"),
                ("status", "Show active SSH target, port forwards, and saved hosts"),
                ("add", "Save a new SSH host profile to ~/.deep-agent/ssh.json"),
                ("remove", "Remove a saved SSH host profile"),
                ("upload", "Upload a local workspace file to the remote host"),
                ("download", "Download a remote file into the local workspace"),
                ("forward", "Forward local 127.0.0.1 port to a remote port ([local:]remote)"),
                ("unforward", "Cancel an active local port forward"),
                ("scope", "Switch remote file scope (restricted or full-access)"),
            ))
            candidates.extend(self.ssh_entries())
        elif name == "stdin":
            candidates.append(("off", "Detach from process input mode (process keeps running)"))
            for item in self.active_executions():
                exec_id = str(item.get("execution_id") or "")
                mode = str(item.get("stdin_mode") or "")
                cmd = str(item.get("command") or "")[:40]
                if exec_id:
                    candidates.append((exec_id, f"{mode} · {cmd}" if cmd else mode))
        elif name == "status":
            candidates.append(("details", "Show runtime, tools, and per-model TPS metrics"))
        elif name == "lain":
            candidates.append(("stats", "Show last turn tool metrics without calling the model"))
        elif name == "watch":
            candidates.extend((
                ("list", "Show expanded cards, external watch rules, and 4-dim process stats"),
                ("off", "Collapse pinned cards or remove external watch rules (/watch off [target])"),
            ))
            candidates.extend(self.watch_entries())
        elif name == "image":
            candidates.extend((
                ("clipboard", "Attach an image from the clipboard"),
                ("clear", "Clear all pending image attachments"),
            ))
        elif name == "attachments":
            candidates.append(("cleanup", "Delete image files no longer referenced by any session"))
        elif name == "theme":
            candidates.extend(self.theme_entries())
            candidates.append(("reload", "Reload custom theme templates from ~/.deep-agent/themes"))
            candidates.append(("export", "Export current theme template to ~/.deep-agent/themes/<name>.yaml"))
        ranked = []
        for index, (value, description) in enumerate(candidates):
            rank = self._rank(value.lower(), arg.lower())
            if rank is not None:
                ranked.append((rank, index, value, description))
        for _, _, value, description in sorted(ranked):
            yield Completion(value, start_position=-len(arg), display_meta=description)


def format_completion_menu(
    completions: Sequence[Completion],
    *,
    selected_index: int,
    scroll_top: int,
    max_visible: int,
    width: int,
) -> tuple[list[StyleAndTextTuples], int]:
    """Format a borderless, two-column inline completion list with no row background fill.

    All completable root commands and subcommands share this single formatter.
    """
    total = len(completions)
    if total == 0 or width <= 0:
        return [], 0

    visible_count = min(total, max(1, max_visible))
    active = max(0, min(selected_index, total - 1))
    max_top = max(0, total - visible_count)
    top = max(0, min(scroll_top, max_top))
    if active < top:
        top = active
    elif active >= top + visible_count:
        top = active - visible_count + 1

    # Measure the left column across ALL candidates so right-column descriptions
    # stay stably aligned while scrolling up and down.
    labels = [item.display_text for item in completions]
    raw_left = max((get_cwidth(label) for label in labels), default=0)
    prefix_width = 2  # "> " or "  "
    gap_width = 2     # "  "
    if width <= prefix_width + 4:
        left_width = max(1, width - prefix_width)
        desc_budget = 0
    else:
        max_left = max(8, width // 2 - prefix_width)
        left_width = min(raw_left, max_left, max(1, width - prefix_width))
        desc_budget = max(0, width - prefix_width - left_width - gap_width)

    lines: list[StyleAndTextTuples] = []
    for index in range(top, top + visible_count):
        item = completions[index]
        selected = index == active
        label = _truncate_cells(labels[index], left_width)
        pad = " " * max(0, left_width - get_cwidth(label))
        meta = " ".join(item.display_meta_text.split())
        row: StyleAndTextTuples = []
        if selected:
            row.append(("class:completion-selected-marker", "> "))
            row.append(("class:completion-selected-name", label))
            if pad:
                row.append(("", pad))
            if desc_budget > 0 and meta:
                row.append(("", "  "))
                row.append(("class:completion-selected-meta", _truncate_cells(meta, desc_budget)))
        else:
            row.append(("", "  "))
            row.append(("class:completion-name", label))
            if pad:
                row.append(("", pad))
            if desc_budget > 0 and meta:
                row.append(("", "  "))
                row.append(("class:completion-meta", _truncate_cells(meta, desc_budget)))
        lines.append(row)

    if total > visible_count:
        below = total - (top + visible_count)
        notice = f"  ↓ {below} more" if below > 0 else f"  ↑ {top} more"
        lines.append([("class:completion-more", _truncate_cells(notice, width))])

    return lines, top
