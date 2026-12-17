"""Session tool activity in fixed groups of three recorded completions."""

from collections import Counter
from collections.abc import Callable, Iterable, Mapping
import inspect
from typing import Any

from prompt_toolkit.utils import get_cwidth

from agent.cli.formatting import _fit_footer_parts, _truncate_cells
from agent.cli.previews import format_mcp_display_name
from agent.companion.config import ACCENT, MUTED, TEXT


ACTIVITY_HEIGHT = 9
CALLS_PER_GROUP = 3
TOOL_ROWS = 3
ACTIVITY_CELLS = tuple((color, "■") for color in ("#FFFFFF", "#FFD5EC", "#F7BDD7", ACCENT))
FAILED_CELL = ("#FF5585 bold", "×")


class ActivityHeatmap:
    def __init__(
        self,
        companion,
        artifacts: Callable[..., Mapping[str, Any]] | None = None,
        theme_provider: Callable[[], Any] | None = None,
    ):
        self.companion = companion
        # Checkpoint artifacts already loaded for the cards. Not stored again.
        self.artifacts = artifacts
        self._theme_provider = theme_provider
        self._artifacts_accepts_ids = False
        if artifacts is not None:
            try:
                self._artifacts_accepts_ids = bool(inspect.signature(artifacts).parameters)
            except (TypeError, ValueError):
                self._artifacts_accepts_ids = False
        self.cache_key = None
        self.rows = []

    def _palette(self) -> tuple[str, str, str, tuple[tuple[str, str], ...], tuple[str, str]]:
        if self._theme_provider is None:
            return ACCENT, MUTED, TEXT, ACTIVITY_CELLS, FAILED_CELL
        pal = self._theme_provider()
        cells = tuple((color, "■") for color in pal.heatmap)
        failed = (f"{pal.failed} bold" if pal.failed else "bold", "×")
        return pal.accent, pal.muted, pal.text, cells, failed

    def invalidate_theme(self) -> None:
        self.cache_key = None

    def draw(self, width, height):
        state = self.companion.timeline
        recent = state.recent_tool_calls
        if not recent or self.artifacts is None:
            recorded: Mapping[str, Any] = {}
        elif self._artifacts_accepts_ids:
            recorded = self.artifacts([getattr(obs, "tool_call_id", "") for obs in recent])
        else:
            recorded = self.artifacts()
        signature = tuple(
            (getattr(obs, "tool_call_id", ""), id(recorded.get(getattr(obs, "tool_call_id", ""))))
            for obs in recent
        )
        palette = self._palette()
        key = (state, state.activity_version, width, height, signature, palette)
        if key != self.cache_key:
            self.rows = self._render(recent, width, recorded, palette=palette)[:height]
            self.cache_key = key
        return self.rows

    @staticmethod
    def _render(calls, width, artifacts=None, *, palette=None):
        if palette is None:
            accent, muted, text_color, activity_cells, failed_cell = ACCENT, MUTED, TEXT, ACTIVITY_CELLS, FAILED_CELL
        else:
            accent, muted, text_color, activity_cells, failed_cell = palette
        if not calls:
            title, gap, stats = _fit_footer_parts("Tool Health", "0 calls", width)
            return [[(accent, title), ("", gap), (muted, stats)]]

        total = len(calls)
        failed = sum(obs.outcome == "failed" for obs in calls)
        success = total - failed
        rate = f"{100 * success / total:.1f}".rstrip("0").rstrip(".")
        calls_label = "call" if total == 1 else "calls"
        summary = f"{total} {calls_label} · {rate}% success"
        heading = "Tool Health" if get_cwidth(summary) + 12 <= width else "Tools"
        if get_cwidth(summary) + 6 > width:
            summary = summary.removesuffix(" success")
        title, gap, stats = _fit_footer_parts(heading, summary, width)
        max_name_width = max(1, min(24, width // 2))
        columns = max(1, (width - max_name_width - 1) // 2)
        groups = [calls[i:i + CALLS_PER_GROUP] for i in range(0, total, CALLS_PER_GROUP)][-columns:]
        shown = sum(map(len, groups))
        rows = [
            [(accent, title), ("", gap), (failed_cell[0] if failed else text_color, stats)],
        ]
        if shown < total:
            window_label = f"Last {total} {calls_label} · {shown} shown"
            rows.append([(muted, _truncate_cells(window_label, width))])

        frequency = Counter(obs.tool_name for obs in calls)
        top = sorted(frequency, key=lambda name: (-frequency[name], name))[:TOOL_ROWS]
        has_other = len(frequency) > len(top)
        labels = tool_health_labels(calls, max_name_width, artifacts)
        row_names = [*top, None] if has_other else top
        row_labels: list[tuple[str | None, str]] = []
        for name in row_names:
            if name is None:
                label = _truncate_cells("other", max_name_width)
            elif name == "other" and has_other:
                label = _truncate_cells("other tool", max_name_width)
            else:
                label = labels.get(name, _truncate_cells(name, max_name_width))
            row_labels.append((name, label))
        label_width = max((get_cwidth(label) for _, label in row_labels), default=1)
        matrix_width = label_width + 2 + 2 * len(groups) - 1
        margin = " " * max(0, (width - matrix_width) // 2)
        counts = []
        for group in groups:
            buckets = [(obs.tool_name if obs.tool_name in top else None, obs.outcome) for obs in group]
            counts.append((
                Counter(name for name, _ in buckets),
                {name for name, outcome in buckets if outcome == "failed"},
            ))
        for name, label in row_labels:
            pad = " " * (label_width - get_cwidth(label))
            row = [(text_color, f"{margin}{pad}{label}  ")]
            for i, (activity, failures) in enumerate(counts):
                if i:
                    row.append(("", " "))
                row.append(failed_cell if name in failures else activity_cells[activity[name]])
            rows.append(row)

        rows.append(_legend(width, failed, muted=muted, activity_cells=activity_cells, failed_cell=failed_cell))
        return rows


def tool_health_labels(
    calls: Iterable[object], width: int, artifacts: Mapping[str, Any] | None = None,
) -> dict[str, str]:
    """Row labels for Tool Health. Counts stay keyed by the registered name.

    MCP rows use the shared identity formatter without server names
    (``MCP · <tool_name>``), falling back to the full registered name when
    original tool metadata is unavailable.
    """
    recorded = artifacts or {}
    labels: dict[str, str] = {}
    for obs in calls:
        name = str(getattr(obs, "tool_name", "") or "")
        if not name:
            continue
        artifact = recorded.get(str(getattr(obs, "tool_call_id", "") or ""))
        title = format_mcp_display_name(
            name,
            artifact=artifact,
            include_server=False,
            prefix="MCP",
        )
        if name not in labels or (labels[name] == name and title != name):
            labels[name] = title
    return {name: _truncate_cells(title, width) for name, title in labels.items()}


def _legend(width, failed, *, muted=MUTED, activity_cells=ACTIVITY_CELLS, failed_cell=FAILED_CELL):
    colors = [(muted, "Less ")]
    for i, cell in enumerate(activity_cells):
        if i:
            colors.append(("", " "))
        colors.append(cell)
    colors.append((muted, " More"))
    legend_width = sum(get_cwidth(text) for _, text in colors)
    if not failed:
        return colors
    label = f" {failed} failed"
    if legend_width + get_cwidth(label) + 2 > width:
        colors = colors[1:-1]
        legend_width = sum(get_cwidth(text) for _, text in colors)
    gap = " " * max(1, width - legend_width - get_cwidth(label) - 1)
    return [*colors, ("", gap), failed_cell, (failed_cell[0], label)]
