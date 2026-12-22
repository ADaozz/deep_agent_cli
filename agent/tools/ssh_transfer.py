"""Controlled local <-> remote SSH file transfer tools (gated by /permission)."""

from __future__ import annotations

from typing import Annotated, Any

from langchain_core.tools import BaseTool, StructuredTool, ToolException
from pydantic import Field

from agent.runtime.cancellation import get_cancel_context


def build_ssh_transfer_tools(backend: Any) -> list[BaseTool]:
    """Build ssh_upload and ssh_download bound to an active SSHExecutionBackend."""

    def _check_cancelled(label: str) -> None:
        if (ctx := get_cancel_context()) is not None and ctx.cancelled:
            raise ToolException(f"Error: {label} cancelled by user.")

    def ssh_upload(
        local_path: Annotated[str, Field(description="Path inside the local workspace to upload.")],
        remote_path: Annotated[str, Field(description="Destination path on the remote SSH host.")],
    ) -> str:
        try:
            _check_cancelled("SSH upload")
            info = backend.upload_local_file(local_path, remote_path)
            return (
                f"Uploaded {info['bytes']} byte(s) from local '{info['local_path']}' "
                f"to remote '{info['remote_path']}' ({backend.profile.alias})."
            )
        except ToolException:
            raise
        except Exception as exc:  # noqa: BLE001
            raise ToolException(f"Error: {exc}") from None

    def ssh_download(
        remote_path: Annotated[str, Field(description="Source file path on the remote SSH host.")],
        local_path: Annotated[str, Field(description="Destination path inside the local workspace.")],
    ) -> str:
        try:
            _check_cancelled("SSH download")
            info = backend.download_remote_file(remote_path, local_path)
            return (
                f"Downloaded {info['bytes']} byte(s) from remote '{info['remote_path']}' "
                f"({backend.profile.alias}) to local '{info['local_path']}'."
            )
        except ToolException:
            raise
        except Exception as exc:  # noqa: BLE001
            raise ToolException(f"Error: {exc}") from None

    return [
        StructuredTool.from_function(
            func=ssh_upload,
            name="ssh_upload",
            handle_tool_error=True,
            description=(
                "Upload a single file from the local workspace to the active remote SSH host over SFTP. "
                "Local paths must stay inside the local workspace and cannot read protected config directories. "
                "Remote paths follow the active SSH scope (restricted to remote_dir unless switched to full-access)."
            ),
        ),
        StructuredTool.from_function(
            func=ssh_download,
            name="ssh_download",
            handle_tool_error=True,
            description=(
                "Download a single file from the active remote SSH host into the local workspace over SFTP. "
                "Remote paths follow the active SSH scope; local destinations must stay inside the local workspace."
            ),
        ),
    ]
