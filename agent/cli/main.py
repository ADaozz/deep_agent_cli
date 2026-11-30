#!/usr/bin/env python3
"""Installed entry point for the interactive Deep Agent CLI."""

from __future__ import annotations

import argparse
import os
import signal
import sys

from rich.console import Console

from agent.cli import CliApplication
from agent.cli.app import default_config_dir
from agent.cli.lifecycle import restore_terminal_modes
from agent.bootstrap.setup import initialize_user_files
from agent.bootstrap.config import ConfigError, Settings, require_keybindings_outside_workspace
from agent.runtime.runner import AgentRunner
from agent.execution.types import SandboxUnavailableError
from agent.sessions.store import SessionStore
from agent.version import package_version
from agent.mcp.manager import MCPManager


def create_runner(settings: Settings) -> AgentRunner:
    session_store = SessionStore.for_workspace(
        settings.sandbox.workspace,
        override=settings.state_path,
    )
    config_dir = settings.sandbox.protected_config_dir or settings.config_dir or default_config_dir()
    mcp_manager = MCPManager(
        config_dir / "mcp.json", trust_env=settings.trust_env, http_proxy_mode=settings.http_proxy_mode,
    )
    mcp_manager.load()
    try:
        return AgentRunner(
            settings=settings,
            sandbox_config=settings.sandbox,
            session_store=session_store,
            enable_sessions=True,
            persist_on_first_message=True,
            workspace=settings.sandbox.workspace,
            mcp_manager=mcp_manager,
        )
    except SandboxUnavailableError as exc:
        mcp_manager.close()
        raise SystemExit(str(exc)) from exc
    except BaseException:
        mcp_manager.close()
        raise


def parse_startup_args(argv: list[str]) -> tuple[str | None, bool]:
    parser = argparse.ArgumentParser(
        prog="deep-agent",
        description="Interactive sandboxed coding agent for Linux and WSL2 (Python 3.12+).",
        epilog=("First launch creates ~/.deep-agent/config.yaml and exits. Configure your model "
                "endpoint and key, then launch from your project in an interactive terminal. "
                "DEEP_AGENT_CONFIG selects an alternate config outside the workspace. "
                "Sandboxing requires working Bubblewrap."),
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
        created = initialize_user_files()
    except (ValueError, OSError) as exc:
        print(f"Configuration error: {exc}", file=sys.stderr)
        raise SystemExit(2) from None
    if created is not None:
        Console(stderr=True).print(
            f"Created {created} and ~/.deep-agent/skills/.\n"
            "Edit the model endpoint and API key in the config, then run deep-agent again."
        )
        return
    if not sys.stdin.isatty() or not sys.stdout.isatty():
        print("deep-agent requires an interactive terminal (TTY) for stdin and stdout. "
              "Run it directly in a terminal; piped input/output is not supported.", file=sys.stderr)
        raise SystemExit(2)
    try:
        settings = Settings.load()
        config_dir = settings.config_dir or default_config_dir()
        require_keybindings_outside_workspace(config_dir, settings.sandbox.workspace)
    except (ConfigError, FileNotFoundError) as exc:
        print(f"Configuration error: {exc}", file=sys.stderr)
        raise SystemExit(2) from None
    try:
        runner = create_runner(settings)
    except ValueError as exc:
        print(f"Startup error: {exc}\nCheck the sandbox and model settings in your config.", file=sys.stderr)
        raise SystemExit(2) from None
    Console(stderr=True).print(f"[dim]workspace={settings.sandbox.workspace}[/dim]")
    app = CliApplication(runner, config_dir=config_dir)
    # Startup resume shares the controller workflow: a busy session waits
    # inside the TUI (Esc cancels) instead of aborting the launch.
    if resume_id:
        app.sessions.startup_session_id = resume_id
    elif open_picker:
        app.sessions.open_picker_on_start = True
    # Keep SDK logs in the file until connection tasks and clients have drained,
    # including the interval after the TUI has restored the terminal.
    with app._capture_runtime_logs():
        try:
            app.run()
        finally:
            restore_terminal_modes()
            # run() already asked UI tasks to stop. That does not release the
            # session lease; close() still decides after the loop is gone.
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
                Console().print(message)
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
