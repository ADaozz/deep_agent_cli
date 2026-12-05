"""Lazy tool exports so importing `agent.tools.catalog` never loads LangChain/LangGraph."""

from __future__ import annotations

from typing import Any

__all__ = [
    "build_example_tools",
    "build_execute_tool",
    "build_human_input_tools",
]

_EXPORTS = {
    "build_example_tools": ("agent.tools.examples", "build_example_tools"),
    "build_execute_tool": ("agent.tools.execute", "build_execute_tool"),
    "build_human_input_tools": ("agent.tools.human_input", "build_human_input_tools"),
}


def __getattr__(name: str) -> Any:
    target = _EXPORTS.get(name)
    if target is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    module_name, attr_name = target
    from importlib import import_module

    value = getattr(import_module(module_name), attr_name)
    globals()[name] = value
    return value
