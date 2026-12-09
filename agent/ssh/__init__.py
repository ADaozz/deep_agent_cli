"""OpenSSH remote execution, host profiles, credentials, and telemetry."""

from agent.ssh.config import (
    SSHConfigError,
    SSHConfigStore,
    SSHHostProfile,
    SSHScope,
    discover_ssh_config_aliases,
    parse_ssh_spec,
    valid_alias,
)

__all__ = [
    "SSHConfigError",
    "SSHConfigStore",
    "SSHHostProfile",
    "SSHScope",
    "discover_ssh_config_aliases",
    "parse_ssh_spec",
    "valid_alias",
]
