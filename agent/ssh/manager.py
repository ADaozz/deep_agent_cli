"""Cohesive SSH lifecycle manager: profiles, known_hosts TOFU, SecretStore binding, and active backend."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import replace
from pathlib import Path
import threading
from typing import Any

from agent.companion.monitor import Service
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
    SSHConfigError,
    SSHConfigStore,
    SSHHostProfile,
    SSHScope,
    discover_ssh_config_aliases,
    parse_ssh_spec,
)
from agent.ssh.transport import SSHAuthRequiredError, SSHConnection, SSHDisconnectedError, SSHError


class SSHManager:
    """Single authority for saved SSH hosts, credential binding, and the active SSH connection."""

    def __init__(
        self,
        *,
        config_dir: Path | None,
        secret_store: SecretStore,
        local_workspace: Path,
        protected_local_paths: Sequence[Path] = (),
        known_hosts: Path | None = None,
        ssh_config_path: Path | None = None,
    ) -> None:
        self.store = SSHConfigStore(config_dir)
        self.secret_store = secret_store
        self.local_workspace = local_workspace.expanduser().resolve()
        self.protected_local_paths = tuple(p.expanduser().resolve() for p in protected_local_paths)
        from agent.execution.layout import _validated_skills_dir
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
        backend = self._active_backend
        return backend is not None and not backend.disconnected

    @property
    def is_active(self) -> bool:
        return self._active_backend is not None

    def list_profiles(self) -> tuple[list[SSHHostProfile], dict[str, str]]:
        """Return merged list of saved profiles + discovered ~/.ssh/config aliases, plus parse errors."""
        saved, errors = self.store.load()
        result: list[SSHHostProfile] = list(saved.values())
        seen = set(saved.keys())
        for alias in discover_ssh_config_aliases(self.ssh_config_path):
            if alias not in seen:
                result.append(SSHHostProfile(alias=alias, host=alias, source="ssh_config"))
                seen.add(alias)
        result.sort(key=lambda item: (0 if item.source == "saved" else 1, item.alias.lower()))
        return result, errors

    def resolve_spec(self, raw: str) -> SSHHostProfile:
        saved, _ = self.store.load()
        aliases = discover_ssh_config_aliases(self.ssh_config_path)
        return parse_ssh_spec(raw, saved=saved, ssh_config_aliases=aliases)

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
        if profile.source == "saved":
            saved = self.store.update_host_key_fingerprint(profile.alias, status.fingerprint)
            if saved is not None:
                updated = saved
        return updated

    def resolve_bound_credential(self, profile: SSHHostProfile, *, session_id: str | None) -> str | None:
        """Resolve a host-scope credential strictly bound to this profile's target & host-key fingerprint."""
        ref = profile.credential_ref or profile.default_credential_ref()
        if not ref:
            return None
        try:
            resolved = self.secret_store.resolve_secret(
                ref,
                scope="host",
                consumer=profile.secret_consumer(),
                session_id=session_id,
                allow_session=True,
                allow_env=False,
            )
            return resolved.value if resolved is not None else None
        except SecretAccessError:
            raise
        except Exception:  # noqa: BLE001
            return None

    def store_bound_credential(
        self,
        profile: SSHHostProfile,
        secret: str,
        *,
        storage: ManagedStorage,
        session_id: str | None,
    ) -> SSHHostProfile:
        """Store an SSH password/passphrase in SecretStore (scope=host, consumer-bound)."""
        if not secret:
            raise ValueError("Credential value must not be empty")
        ref = profile.default_credential_ref()
        consumer = profile.secret_consumer()
        self.secret_store.set_secret(
            ref,
            secret,
            scope="host",
            storage=storage,
            session_id=session_id,
            consumers=(consumer,),
            overwrite=True,
        )
        updated = replace(profile, credential_ref=ref)
        if profile.source == "saved":
            self.store.upsert(updated)
        elif storage == "persistent":
            from agent.ssh.config import valid_alias
            if valid_alias(updated.alias):
                updated = self.store.upsert(updated)
        return updated

    def _connect_transport(
        self,
        profile: SSHHostProfile,
        *,
        session_id: str | None,
        secret: str | None = None,
        prompt_secret: Callable[[str], str | None] | None = None,
        allow_interactive: bool = True,
    ) -> SSHConnection:
        conn = SSHConnection(profile, known_hosts=self.known_hosts)
        bound_secret = secret
        if bound_secret is None:
            bound_secret = self.resolve_bound_credential(profile, session_id=session_id)

        if bound_secret is None and (not allow_interactive or prompt_secret is None):
            conn.start(askpass=None)
            return conn

        used_bound = False

        def _handler(prompt: str) -> str | None:
            nonlocal used_bound
            if bound_secret is not None and not used_bound:
                used_bound = True
                return bound_secret
            if allow_interactive and prompt_secret is not None:
                return prompt_secret(prompt)
            return None

        with AskPassSession(_handler) as askpass:
            conn.start(askpass=askpass)
        return conn

    def prepare_connection(
        self,
        profile: SSHHostProfile,
        *,
        session_id: str | None = None,
        secret: str | None = None,
        save_storage: ManagedStorage | None = None,
        prompt_secret: Callable[[str], str | None] | None = None,
        verified_fingerprint: str = "",
        timeout_seconds: int | None = 120,
        max_output_bytes: int = 100_000,
    ) -> SSHExecutionBackend:
        """Prepare a verified SSH ControlMaster + Worker backend without switching active runtime state.

        The caller (AgentRunner safepoint) commits activation via ``commit_active_backend()``
        once graph/tool rebuild succeeds, or closes the prepared backend on rollback/cancel.
        """
        effective_profile = profile
        if verified_fingerprint:
            if profile.host_key_fingerprint and profile.host_key_fingerprint != verified_fingerprint:
                raise SSHError(
                    f"Host key fingerprint mismatch for {profile.alias}: "
                    f"saved {profile.host_key_fingerprint}, observed {verified_fingerprint}"
                )
            if not profile.host_key_fingerprint:
                effective_profile = replace(profile, host_key_fingerprint=verified_fingerprint)
                if profile.source == "saved":
                    self.store.update_host_key_fingerprint(profile.alias, verified_fingerprint)

        conn = self._connect_transport(
            effective_profile,
            session_id=session_id,
            secret=secret,
            prompt_secret=prompt_secret,
            allow_interactive=prompt_secret is not None,
        )
        backend: SSHExecutionBackend | None = None
        try:
            # Persist user-provided credential only after SSH authentication succeeded.
            if secret and save_storage in {"session", "persistent"}:
                effective_profile = self.store_bound_credential(
                    effective_profile,
                    secret,
                    storage=save_storage,
                    session_id=session_id,
                )

            def _silent_reconnect() -> SSHConnection | None:
                try:
                    return self._connect_transport(
                        effective_profile,
                        session_id=self._active_session_id or session_id,
                        secret=None,
                        prompt_secret=None,
                        allow_interactive=False,
                    )
                except (SSHError, SecretAccessError):
                    return None

            backend = SSHExecutionBackend(
                effective_profile,
                conn,
                local_workspace=self.local_workspace,
                protected_local_paths=self.protected_local_paths,
                local_skills_dir=self.local_skills_dir,
                timeout_seconds=timeout_seconds,
                max_output_bytes=max_output_bytes,
                reconnect_callback=_silent_reconnect,
            )
            backend.initialize()
            return backend
        except BaseException:
            if backend is not None:
                backend.close(stop_services=False)
            else:
                conn.close()
            raise

    def prepare_reconnect(
        self,
        *,
        session_id: str | None = None,
        secret: str | None = None,
        save_storage: ManagedStorage | None = None,
        prompt_secret: Callable[[str], str | None] | None = None,
    ) -> SSHExecutionBackend:
        """Prepare a fresh connection for the currently active SSH target without mutating active state.

        Active port forwards are NOT re-bound here because the old ControlMaster may still
        hold those local listening ports until the Runner safepoint closes it. Instead, the
        prepared backend records that forwards must be restored right after teardown.
        """
        with self._lock:
            profile = self._active_profile
            current_backend = self._active_backend
            active_session = self._active_session_id
        if profile is None:
            raise SSHError("No active SSH target to reconnect")
        saved_forwards = (
            (current_backend.connection.list_forwards() or dict(current_backend._saved_forwards_for_restore))
            if current_backend is not None else {}
        )
        backend = self.prepare_connection(
            profile,
            session_id=session_id or active_session,
            secret=secret,
            save_storage=save_storage,
            prompt_secret=prompt_secret,
            verified_fingerprint=profile.host_key_fingerprint,
        )
        backend._restore_forwards_on_activate = True
        backend._saved_forwards_for_restore = dict(saved_forwards)
        return backend

    def commit_active_backend(
        self,
        backend: SSHExecutionBackend,
        *,
        session_id: str | None = None,
    ) -> SSHExecutionBackend | None:
        """Atomically record the runner-activated SSH backend and return any superseded backend."""
        with self._lock:
            old = self._active_backend
            self._active_profile = backend.profile
            self._active_backend = backend
            if session_id is not None:
                self._active_session_id = session_id
            return None if old is backend else old

    def disconnect(self, *, stop_services: bool = False) -> dict[str, Any]:
        with self._lock:
            backend = self._active_backend
            profile = self._active_profile
            self._active_backend = None
            self._active_profile = None
        if backend is None:
            return {"disconnected": False, "alias": "", "stopped_services": [], "remaining_services": []}
        cleanup = backend.close(stop_services=stop_services)
        return {
            "disconnected": True,
            "alias": profile.alias if profile is not None else "",
            **cleanup,
        }

    def list_active_remote_services(self) -> tuple[Service, ...]:
        backend = self._active_backend
        if backend is None or backend.disconnected:
            return ()
        return backend.list_remote_services()

    def set_scope(self, scope: SSHScope) -> SSHScope:
        backend = self._active_backend
        if backend is None:
            raise SSHError("Not connected to any SSH host")
        updated = backend.set_scope(scope)
        backend.profile = replace(backend.profile, scope=updated)
        if self._active_profile is not None:
            self._active_profile = replace(self._active_profile, scope=updated)
        return updated

    def forward_port(self, local_port: int, remote_port: int) -> None:
        backend = self._active_backend
        if backend is None or backend.disconnected:
            raise SSHDisconnectedError("Not connected to an active SSH host")
        backend.connection.forward_port(local_port, remote_port)

    def unforward_port(self, local_port: int) -> bool:
        backend = self._active_backend
        if backend is None:
            return False
        return backend.connection.unforward_port(local_port)

    def status_summary(self) -> dict[str, Any]:
        backend = self._active_backend
        profile = self._active_profile
        if backend is None or profile is None:
            return {"active": False, "connected": False}
        return {
            "active": True,
            "connected": not backend.disconnected,
            "alias": profile.alias,
            "target": profile.display_target(),
            "remote_dir": backend.workspace_root,
            "scope": backend.scope,
            "forwards": backend.connection.list_forwards(),
            "disconnect_reason": backend.disconnect_reason,
            "os_name": backend.remote_info.get("os_name", "unknown"),
            "user": backend.remote_info.get("user", profile.user or "unknown"),
        }
