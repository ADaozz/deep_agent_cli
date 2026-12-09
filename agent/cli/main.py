#!/usr/bin/env python3
"""Installed entry point for the interactive Deep Agent CLI (lazy cold-start)."""

from __future__ import annotations

import argparse
from importlib import import_module
import os
import signal
import sys
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from agent.bootstrap.config import Settings
    from agent.runtime.runner import AgentRunner


_LAZY_EXPORTS: dict[str, tuple[str, str]] = {
    "Console": ("rich.console", "Console"),
    "CliApplication": ("agent.cli.app", "CliApplication"),
    "default_config_dir": ("agent.cli.app", "default_config_dir"),
    "restore_terminal_modes": ("agent.cli.lifecycle", "restore_terminal_modes"),
    "initialize_user_files": ("agent.bootstrap.setup", "initialize_user_files"),
    "ConfigError": ("agent.bootstrap.config", "ConfigError"),
    "Settings": ("agent.bootstrap.config", "Settings"),
    "require_keybindings_outside_workspace": ("agent.bootstrap.config", "require_keybindings_outside_workspace"),
    "AgentRunner": ("agent.runtime.runner", "AgentRunner"),
    "SandboxUnavailableError": ("agent.execution.types", "SandboxUnavailableError"),
    "SessionStore": ("agent.sessions.store", "SessionStore"),
    "MCPManager": ("agent.mcp.manager", "MCPManager"),
}


def __getattr__(name: str) -> Any:
    target = _LAZY_EXPORTS.get(name)
    if target is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    module_name, attr_name = target
    value = getattr(import_module(module_name), attr_name)
    globals()[name] = value
    return value


def _dep(name: str) -> Any:
    if name in globals():
        return globals()[name]
    return __getattr__(name)


def package_version() -> str:
    from agent.version import package_version as _pkg_version

    return _pkg_version()


def create_runner(settings: Settings) -> AgentRunner:
    session_store = _dep("SessionStore").for_workspace(
        settings.sandbox.workspace,
        override=settings.state_path,
    )
    config_dir = settings.sandbox.protected_config_dir or settings.config_dir or _dep("default_config_dir")()
    mcp_manager = _dep("MCPManager")(
        config_dir / "mcp.json", trust_env=settings.trust_env, http_proxy_mode=settings.http_proxy_mode,
    )
    mcp_manager.load()
    sandbox_unavailable = _dep("SandboxUnavailableError")
    try:
        return _dep("AgentRunner")(
            settings=settings,
            sandbox_config=settings.sandbox,
            session_store=session_store,
            enable_sessions=True,
            persist_on_first_message=True,
            workspace=settings.sandbox.workspace,
            mcp_manager=mcp_manager,
        )
    except sandbox_unavailable as exc:
        mcp_manager.close()
        raise SystemExit(str(exc)) from exc
    except BaseException:
        mcp_manager.close()
        raise


def parse_startup_args(argv: list[str]) -> tuple[str | None, bool]:
    parser = argparse.ArgumentParser(
        prog="deep-agent",
        description="Interactive sandboxed coding agent for Linux and WSL2 (Python 3.12+).",
        epilog=(
            "First launch creates ~/.deep-agent/config.yaml and exits. Configure your model "
            "endpoint and key, then launch from your project in an interactive terminal. "
            "DEEP_AGENT_CONFIG selects an alternate config outside the workspace. "
            "Sandboxing requires working Bubblewrap."
        ),
    )
    parser.add_argument("--version", action="version", version=f"%(prog)s {package_version()}")
    commands = parser.add_subparsers(dest="command", title="commands")
    resume = commands.add_parser("resume", help="Resume a saved session or open the session picker")
    resume.add_argument("session_id", nargs="?", help="Session ID or unique prefix; omit to select interactively")
    args = parser.parse_args(argv)
    return getattr(args, "session_id", None), args.command == "resume"


def main(argv: list[str] | None = None) -> None:
    startup_args = sys.argv[1:] if argv is None else argv
    resume_id, open_picker = parse_startup_args(startup_args)
    try:
        created = _dep("initialize_user_files")()
    except (ValueError, OSError) as exc:
        print(f"Configuration error: {exc}", file=sys.stderr)
        raise SystemExit(2) from None
    if created is not None:
        print(
            f"Created {created} and ~/.deep-agent/skills/.\n"
            "Edit the model endpoint and API key in the config, then run deep-agent again.",
            file=sys.stderr,
        )
        return
    if not sys.stdin.isatty() or not sys.stdout.isatty():
        print(
            "deep-agent requires an interactive terminal (TTY) for stdin and stdout. "
            "Run it directly in a terminal; piped input/output is not supported.",
            file=sys.stderr,
        )
        raise SystemExit(2)
    config_error = _dep("ConfigError")
    try:
        settings = _dep("Settings").load()
        config_dir = settings.config_dir or _dep("default_config_dir")()
        _dep("require_keybindings_outside_workspace")(config_dir, settings.sandbox.workspace)
    except (config_error, FileNotFoundError) as exc:
        print(f"Configuration error: {exc}", file=sys.stderr)
        raise SystemExit(2) from None
    try:
        runner = create_runner(settings)
    except ValueError as exc:
        print(f"Startup error: {exc}\nCheck the sandbox and model settings in your config.", file=sys.stderr)
        raise SystemExit(2) from None
    console_cls = _dep("Console")
    console_cls(stderr=True).print(f"[dim]workspace={settings.sandbox.workspace}[/dim]")
    app = _dep("CliApplication")(runner, config_dir=config_dir)
    if resume_id:
        app.sessions.startup_session_id = resume_id
    elif open_picker:
        app.sessions.open_picker_on_start = True
    restore_modes = _dep("restore_terminal_modes")
    with app._capture_runtime_logs():
        try:
            app.run()
        finally:
            restore_modes()
            message = app.continue_session_message()
            hung_up = app.terminated_by is signal.SIGHUP
            try:
                runner.close()
            except RuntimeError as exc:
                if not hung_up:
                    print(
                        f"{exc}\nThe session lock is not released early; the operating "
                        "system releases it when this process actually exits.",
                        file=sys.stderr,
                    )
            if message and not hung_up:
                console_cls().print(message)
    if app.terminated_by is not None:
        _exit_by_signal(app.terminated_by)


def _exit_by_signal(sig: signal.Signals) -> None:
    """Die from ``sig`` after a clean shutdown so the parent sees the real cause."""
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.flush()
        except (OSError, ValueError):
            pass
    signal.signal(sig, signal.SIG_DFL)
    os.kill(os.getpid(), sig)


if __name__ == "__main__":
    main()
