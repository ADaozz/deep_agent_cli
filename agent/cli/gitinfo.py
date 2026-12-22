"""Workspace git summary for the Companion Git card.

The TUI repaints several times a second, so git is probed on a timer in the
background and the UI only ever reads the last known summary.
"""

from __future__ import annotations

import asyncio
from collections.abc import Callable
import os
import signal
import subprocess
from dataclasses import replace
from pathlib import Path

from agent.core.repo_search import GitSummary, parse_git_status as parse_status


REFRESH_SECONDS = 5.0
TIMEOUT_SECONDS = 10.0


class GitProbe:
    """Background `git status` whose last result is safe to read from a render pass."""

    def __init__(
        self,
        workspace: Path,
        *,
        remote_provider: Callable[[], GitSummary | None] | None = None,
    ) -> None:
        self.workspace = workspace
        self.remote_provider = remote_provider
        self.summary = GitSummary(error="checking git")

    async def refresh(self) -> GitSummary:
        if self.remote_provider is not None:
            try:
                remote = await asyncio.to_thread(self.remote_provider)
            except Exception:  # noqa: BLE001
                remote = GitSummary(error="git error")
            if remote is not None:
                self.summary = remote
                return self.summary
        process: asyncio.subprocess.Process | None = None
        spawn: asyncio.Task[asyncio.subprocess.Process] | None = None
        try:
            spawn = asyncio.create_task(asyncio.create_subprocess_exec(
                "git", "status", "--porcelain", "--branch", "--untracked-files=no",
                cwd=str(self.workspace),
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
                env={**os.environ, "GIT_OPTIONAL_LOCKS": "0", "LC_ALL": "C"},
                start_new_session=True,
            ))
            # Cancellation during spawn must not lose ownership of the child.
            process = await asyncio.shield(spawn)
            stdout, stderr = await asyncio.wait_for(process.communicate(), timeout=TIMEOUT_SECONDS)
            if process.returncode == 0:
                self.summary = parse_status(stdout.decode("utf-8", "replace"))
            elif "not a git repository" in stderr.decode("utf-8", "replace").lower():
                self.summary = GitSummary()
            else:
                self.summary = replace(self.summary, error="git error")
        except TimeoutError:
            self.summary = replace(self.summary, error="git timeout")
        except FileNotFoundError:
            self.summary = replace(self.summary, error="git unavailable")
        except (OSError, ValueError, subprocess.SubprocessError):
            self.summary = replace(self.summary, error="git error")
        finally:
            if process is None and spawn is not None:
                try:
                    process = await spawn
                except (OSError, ValueError, subprocess.SubprocessError):
                    pass
            if process is not None:
                if process.returncode is None:
                    try:
                        os.killpg(process.pid, signal.SIGKILL)
                    except (ProcessLookupError, PermissionError, OSError):
                        try:
                            process.kill()
                        except ProcessLookupError:
                            pass
                # wait() alone does not drain/close subprocess pipe transports.
                try:
                    await asyncio.wait_for(process.communicate(), timeout=2.0)
                except (TimeoutError, OSError):
                    pass
        return self.summary
