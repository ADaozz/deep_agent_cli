"""Cohesive SSH lifecycle manager: profiles, known_hosts TOFU, SecretStore binding, and active backend."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import replace
from pathlib import Path
import threading
from typing import Any

from agent.core.io_atomic import private_runtime_dir
from agent.core.proc_sampler import Service
from agent.secrets.store import ManagedStorage, SecretAccessError, SecretStore
from agent.ssh.askpass import (
    AskPassSession,
    KnownHostStatus,
    check_known_host,
    resolve_ssh_effective_host_port,
    trust_known_host,
)
from agent.ssh.backend import SSHExecutionBackend
from agent.ssh.config import (
    SSHConfigStore,
    SSHHostProfile,
    SSHScope,
    discover_ssh_config_aliases,
    parse_ssh_spec,
    valid_alias,
)
from agent.ssh.transport import SSHConnection, SSHDisconnectedError, SSHError


class SSHManager:
    """Single authority for saved SSH hosts, credential binding, and the active SSH connection."""

    def __init__(
        self, *, config_dir: Path | None, secret_store: SecretStore, local_workspace: Path,
        protected_local_paths: Sequence[Path] = (), known_hosts: Path | None = None,
        ssh_config_path: Path | None = None,
    ) -> None:
        from agent.execution.layout import _validated_skills_dir

        self.store = SSHConfigStore(config_dir)
        self.runtime_dir = private_runtime_dir(self.store.directory)
        self.secret_store = secret_store
        self.local_workspace = local_workspace.expanduser().resolve()
        self.protected_local_paths = tuple(p.expanduser().resolve() for p in protected_local_paths)
        self.local_skills_dir = _validated_skills_dir(self.local_workspace)
        self.known_hosts = known_hosts
        self.ssh_config_path = ssh_config_path
        self._lock = threading.RLock()
        self._active_profile: SSHHostProfile | None = None
        self._active_backend: SSHExecutionBackend | None = None
        self._active_session_id: str | None = None

    @property
    def active_profile(self) -> SSHHostProfile | None:
        return self._active_profile

    @property
    def active_backend(self) -> SSHExecutionBackend | None:
        return self._active_backend

    @property
    def is_connected(self) -> bool:
        return self._active_backend is not None and not self._active_backend.disconnected

    @property
    def is_active(self) -> bool:
        return self._active_backend is not None

    def list_profiles(self) -> tuple[list[SSHHostProfile], dict[str, str]]:
        saved, errors = self.store.load()
        seen = set(saved)
        result = list(saved.values()) + [
            SSHHostProfile(alias=a, host=a, source="ssh_config")
            for a in discover_ssh_config_aliases(self.ssh_config_path) if a not in seen and not seen.add(a)
        ]
        result.sort(key=lambda item: (0 if item.source == "saved" else 1, item.alias.lower()))
        return result, errors

    def resolve_spec(self, raw: str) -> SSHHostProfile:
        saved, _ = self.store.load()
        return parse_ssh_spec(raw, saved=saved, ssh_config_aliases=discover_ssh_config_aliases(self.ssh_config_path))

    def add_profile(self, profile: SSHHostProfile) -> SSHHostProfile:
        return self.store.upsert(profile)

    def remove_profile(self, alias: str) -> bool:
        return self.store.remove(alias)

    def check_host_key(self, profile: SSHHostProfile) -> KnownHostStatus:
        host, port, uses_proxy = resolve_ssh_effective_host_port(profile)
        return check_known_host(host, port, uses_proxy=uses_proxy, known_hosts=self.known_hosts)

    def trust_host_key(self, status: KnownHostStatus, profile: SSHHostProfile) -> SSHHostProfile:
        if status.status != "unknown" or not status.key_line:
            raise SSHError("Can only trust an unknown host key with a scanned key entry")
        trust_known_host(status.key_line, known_hosts=self.known_hosts)
        updated = replace(profile, host_key_fingerprint=status.fingerprint)
        if profile.source == "saved" and (saved := self.store.update_host_key_fingerprint(profile.alias, status.fingerprint)) is not None:
            return saved
        return updated

    def resolve_bound_credential(self, profile: SSHHostProfile, *, session_id: str | None) -> str | None:
        if not (ref := profile.credential_ref or profile.default_credential_ref()):
            return None
        try:
            resolved = self.secret_store.resolve_secret(
                ref, scope="host", consumer=profile.secret_consumer(), session_id=session_id, allow_session=True, allow_env=False,
            )
            return resolved.value if resolved is not None else None
        except SecretAccessError:
            raise
        except Exception:  # noqa: BLE001
            return None

    def store_bound_credential(
        self, profile: SSHHostProfile, secret: str, *, storage: ManagedStorage, session_id: str | None,
    ) -> SSHHostProfile:
        if not secret:
            raise ValueError("Credential value must not be empty")
        ref = profile.default_credential_ref()
        self.secret_store.set_secret(
            ref, secret, scope="host", storage=storage, session_id=session_id, consumers=(profile.secret_consumer(),), overwrite=True,
        )
        updated = replace(profile, credential_ref=ref)
        if profile.source == "saved" or (storage == "persistent" and valid_alias(updated.alias)):
            updated = self.store.upsert(updated)
        return updated

    def _connect_transport(
        self, profile: SSHHostProfile, *, session_id: str | None, secret: str | None = None,
        prompt_secret: Callable[[str], str | None] | None = None, allow_interactive: bool = True,
    ) -> SSHConnection:
        conn = SSHConnection(profile, known_hosts=self.known_hosts, runtime_dir=self.runtime_dir)
        bound = secret if secret is not None else self.resolve_bound_credential(profile, session_id=session_id)
        if bound is None and (not allow_interactive or prompt_secret is None):
            conn.start(askpass=None)
            return conn
        used = False

        def _handler(prompt: str) -> str | None:
            nonlocal used
            if bound is not None and not used:
                used = True
                return bound
            return prompt_secret(prompt) if allow_interactive and prompt_secret is not None else None

        with AskPassSession(_handler, runtime_dir=self.runtime_dir) as askpass:
            conn.start(askpass=askpass)
        return conn

    def prepare_connection(
        self, profile: SSHHostProfile, *, session_id: str | None = None, secret: str | None = None,
        save_storage: ManagedStorage | None = None, prompt_secret: Callable[[str], str | None] | None = None,
        verified_fingerprint: str = "", timeout_seconds: int | None = 120, max_output_bytes: int = 100_000,
    ) -> SSHExecutionBackend:
        effective = profile
        if verified_fingerprint:
            if profile.host_key_fingerprint and profile.host_key_fingerprint != verified_fingerprint:
                raise SSHError(f"Host key fingerprint mismatch for {profile.alias}: saved {profile.host_key_fingerprint}, observed {verified_fingerprint}")
            if not profile.host_key_fingerprint:
                effective = replace(profile, host_key_fingerprint=verified_fingerprint)
                if profile.source == "saved":
                    self.store.update_host_key_fingerprint(profile.alias, verified_fingerprint)
        conn = self._connect_transport(
            effective, session_id=session_id, secret=secret, prompt_secret=prompt_secret, allow_interactive=prompt_secret is not None,
        )
        backend: SSHExecutionBackend | None = None
        try:
            if secret and save_storage in {"session", "persistent"}:
                effective = self.store_bound_credential(effective, secret, storage=save_storage, session_id=session_id)

            def _silent_reconnect() -> SSHConnection | None:
                try:
                    return self._connect_transport(effective, session_id=self._active_session_id or session_id, allow_interactive=False)
                except (SSHError, SecretAccessError):
                    return None

            backend = SSHExecutionBackend(
                effective, conn, local_workspace=self.local_workspace, protected_local_paths=self.protected_local_paths,
                local_skills_dir=self.local_skills_dir, timeout_seconds=timeout_seconds, max_output_bytes=max_output_bytes,
                reconnect_callback=_silent_reconnect,
            )
            backend.initialize()
            return backend
        except BaseException:
            backend.close(stop_services=False) if backend is not None else conn.close()
            raise

    def prepare_reconnect(
        self, *, session_id: str | None = None, secret: str | None = None,
        save_storage: ManagedStorage | None = None, prompt_secret: Callable[[str], str | None] | None = None,
    ) -> SSHExecutionBackend:
        with self._lock:
            profile, current, active_session = self._active_profile, self._active_backend, self._active_session_id
        if profile is None:
            raise SSHError("No active SSH target to reconnect")
        saved_fwds = (current.connection.list_forwards() or dict(current._saved_forwards_for_restore)) if current is not None else {}
        backend = self.prepare_connection(
            profile, session_id=session_id or active_session, secret=secret, save_storage=save_storage,
            prompt_secret=prompt_secret, verified_fingerprint=profile.host_key_fingerprint,
        )
        backend._restore_forwards_on_activate, backend._saved_forwards_for_restore = True, dict(saved_fwds)
        return backend

    def commit_active_backend(self, backend: SSHExecutionBackend, *, session_id: str | None = None) -> SSHExecutionBackend | None:
        with self._lock:
            old = self._active_backend
            self._active_profile, self._active_backend = backend.profile, backend
            if session_id is not None:
                self._active_session_id = session_id
            return None if old is backend else old

    def disconnect(self, *, stop_services: bool = False) -> dict[str, Any]:
        with self._lock:
            backend, profile = self._active_backend, self._active_profile
            self._active_backend = self._active_profile = None
        if backend is None:
            return {"disconnected": False, "alias": "", "stopped_services": [], "remaining_services": []}
        return {"disconnected": True, "alias": profile.alias if profile is not None else "", **backend.close(stop_services=stop_services)}

    def list_active_remote_services(self) -> tuple[Service, ...]:
        return () if (b := self._active_backend) is None or b.disconnected else b.list_remote_services()

    def set_scope(self, scope: SSHScope) -> SSHScope:
        if (b := self._active_backend) is None:
            raise SSHError("Not connected to any SSH host")
        updated = b.set_scope(scope)
        b.profile = replace(b.profile, scope=updated)
        if self._active_profile is not None:
            self._active_profile = replace(self._active_profile, scope=updated)
        return updated

    def forward_port(self, local_port: int, remote_port: int) -> None:
        if (b := self._active_backend) is None or b.disconnected:
            raise SSHDisconnectedError("Not connected to an active SSH host")
        b.connection.forward_port(local_port, remote_port)

    def unforward_port(self, local_port: int) -> bool:
        return False if (b := self._active_backend) is None else b.connection.unforward_port(local_port)

    def status_summary(self) -> dict[str, Any]:
        if (b := self._active_backend) is None or (p := self._active_profile) is None:
            return {"active": False, "connected": False}
        return {
            "active": True, "connected": not b.disconnected, "alias": p.alias, "target": p.display_target(),
            "remote_dir": b.workspace_root, "scope": b.scope, "forwards": b.connection.list_forwards(),
            "disconnect_reason": b.disconnect_reason, "os_name": b.remote_info.get("os_name", "unknown"),
            "user": b.remote_info.get("user", p.user or "unknown"),
        }
