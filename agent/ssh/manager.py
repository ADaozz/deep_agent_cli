"""Cohesive SSH lifecycle manager: profiles, known_hosts TOFU, SecretStore binding, and active backend."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass, replace
from pathlib import Path
import threading
from typing import Any

from agent.core.io_atomic import private_runtime_dir
from agent.core.proc_sampler import Service
from agent.secrets.store import ManagedStorage, SecretAccessError, SecretStore
from agent.ssh.askpass import (
    AskPassPromptInfo,
    AskPassPromptKind,
    AskPassSession,
    classify_askpass_prompt,
)
from agent.ssh.backend import SSHExecutionBackend
from agent.ssh.config import (
    SSHConfigStore,
    SSHHostProfile,
    SSHScope,
    discover_ssh_config_aliases,
    normalize_identity_path,
    parse_ssh_spec,
    valid_alias,
)
from agent.ssh.known_hosts import (
    KnownHostStatus,
    SSHResolvedConfig,
    _lookup_known_hosts_entries,
    _partition_known_hosts_entries,
    check_known_host,
    resolve_ssh_effective_config,
    trust_known_host,
)
from agent.ssh.transport import SSHAuthRequiredError, SSHConnection, SSHDisconnectedError, SSHError, _quote_ssh_opt


@dataclass(frozen=True)
class _SSHConnectionBinding:
    """Verified connection identity pinned across host check, transport start, and reconnect."""

    resolved: SSHResolvedConfig
    host_key_fingerprint: str = ""
    pinned_known_hosts_lines: tuple[str, ...] = ()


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
        saved, errors = self.store.load()
        if "_file" in errors:
            raise SSHError(errors["_file"])
        return parse_ssh_spec(raw, saved=saved, ssh_config_aliases=discover_ssh_config_aliases(self.ssh_config_path))

    def add_profile(self, profile: SSHHostProfile) -> SSHHostProfile:
        return self.store.upsert(profile)

    def remove_profile(self, alias: str) -> bool:
        saved, _ = self.store.load()
        target = saved.get(alias)
        removed = self.store.remove(alias)
        if removed and target is not None:
            ref = target.credential_ref or target.default_credential_ref()
            shared = any(
                other.alias != alias and (other.credential_ref or other.default_credential_ref()) == ref
                for other in saved.values()
            )
            if not shared:
                try:
                    self.secret_store.delete_secret(ref, scope="host")
                except Exception:  # noqa: BLE001
                    pass
        return removed

    def resolve_effective_config(self, profile: SSHHostProfile) -> SSHResolvedConfig:
        return resolve_ssh_effective_config(profile, ssh_config_path=self.ssh_config_path)

    def check_host_key(self, profile: SSHHostProfile) -> KnownHostStatus:
        resolved = self.resolve_effective_config(profile)
        return check_known_host(
            resolved.hostname,
            resolved.port,
            uses_proxy=resolved.uses_proxy,
            known_hosts=self.known_hosts,
            host_key_alias=resolved.host_key_alias,
            expected_fingerprint=profile.host_key_fingerprint,
            resolved_config=resolved,
        )

    def trust_host_key(self, status: KnownHostStatus, profile: SSHHostProfile) -> SSHHostProfile:
        if status.status != "unknown" or not status.key_line:
            raise SSHError("Can only trust an unknown host key with a scanned key entry")
        target_kh = self.known_hosts
        if target_kh is None and status.resolved_config and status.resolved_config.user_known_hosts_files:
            target_kh = Path(status.resolved_config.user_known_hosts_files[0])
        trust_known_host(status.key_line, known_hosts=target_kh)
        updated = replace(profile, host_key_fingerprint=status.fingerprint)
        if profile.source == "saved" and (saved := self.store.update_host_key_fingerprint(profile.alias, status.fingerprint)) is not None:
            return saved
        return updated

    def credential_consumer(
        self,
        profile: SSHHostProfile,
        *,
        resolved: SSHResolvedConfig | None = None,
        auth_kind: str = "password",
        key_path: str = "",
    ) -> str:
        eff = resolved or self.resolve_effective_config(profile)
        eff_fp = eff.identity_fingerprint(profile.host_key_fingerprint)
        return profile.secret_consumer_for(eff_fp, auth_kind=auth_kind, key_path=key_path)

    def resolve_bound_credential(
        self,
        profile: SSHHostProfile,
        *,
        session_id: str | None,
        resolved: SSHResolvedConfig | None = None,
        auth_kind: str = "password",
        key_path: str = "",
    ) -> str | None:
        if not (ref := profile.credential_ref or profile.default_credential_ref()):
            return None
        consumer = self.credential_consumer(profile, resolved=resolved, auth_kind=auth_kind, key_path=key_path)
        try:
            resolved_sec = self.secret_store.resolve_secret(
                ref, scope="host", consumer=consumer, session_id=session_id, allow_session=True, allow_env=False,
            )
            return resolved_sec.value if resolved_sec is not None else None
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
        resolved: SSHResolvedConfig | None = None,
        auth_kind: str = "password",
        key_path: str = "",
    ) -> SSHHostProfile:
        if not secret:
            raise ValueError("Credential value must not be empty")
        if auth_kind not in {"password", "passphrase"}:
            raise ValueError(f"Only password or passphrase credentials can be saved (got {auth_kind!r})")
        ref = profile.default_credential_ref()
        consumer = self.credential_consumer(profile, resolved=resolved, auth_kind=auth_kind, key_path=key_path)
        self.secret_store.set_secret(
            ref, secret, scope="host", storage=storage, session_id=session_id, consumers=(consumer,), overwrite=True,
        )
        updated = replace(profile, credential_ref=ref)
        if profile.source == "saved" or (storage == "persistent" and valid_alias(updated.alias)):
            updated = self.store.upsert(updated)
        return updated

    def _resolve_connection_binding(
        self,
        profile: SSHHostProfile,
        *,
        verified_fingerprint: str = "",
        previous_binding: _SSHConnectionBinding | None = None,
    ) -> tuple[SSHHostProfile, _SSHConnectionBinding]:
        resolved = self.resolve_effective_config(profile)
        if resolved.known_hosts_command:
            raise SSHError(
                f"SSH KnownHostsCommand ({resolved.known_hosts_command!r}) is not supported for {profile.alias}; "
                "configure static known_hosts before connecting."
            )
        if previous_binding is not None and resolved.config_fingerprint() != previous_binding.resolved.config_fingerprint():
            raise SSHError(
                f"SSH configuration for {profile.alias} changed since initial connection "
                f"(target {resolved.user}@{resolved.hostname}:{resolved.port}); "
                "reconnect aborted so you can re-verify the host identity."
            )
        if verified_fingerprint and profile.host_key_fingerprint and profile.host_key_fingerprint != verified_fingerprint:
            raise SSHError(
                f"Host key fingerprint mismatch for {profile.alias}: "
                f"saved {profile.host_key_fingerprint}, observed {verified_fingerprint}"
            )
        expected_fp = (
            verified_fingerprint
            or (previous_binding.host_key_fingerprint if previous_binding is not None else "")
            or profile.host_key_fingerprint
        )
        raw_kh = _lookup_known_hosts_entries(
            resolved.hostname,
            resolved.port,
            known_hosts=self.known_hosts,
            host_key_alias=resolved.host_key_alias,
            resolved_config=resolved,
        )
        trusted_kh, revoked_kh, ca_kh = _partition_known_hosts_entries(raw_kh)
        pinned_lines: tuple[str, ...] = ()
        bound_fp = expected_fp
        if raw_kh or resolved.revoked_host_keys:
            status = check_known_host(
                resolved.hostname,
                resolved.port,
                uses_proxy=resolved.uses_proxy,
                known_hosts=self.known_hosts,
                host_key_alias=resolved.host_key_alias,
                expected_fingerprint=expected_fp,
                resolved_config=resolved,
            )
            if status.status in {"changed", "error"}:
                raise SSHError(status.error or f"Could not verify host key for {profile.alias}")
            if status.status == "trusted":
                if expected_fp:
                    matched = [it for it in status.matched_entries if it[0] == expected_fp]
                    if not matched:
                        raise SSHError(
                            f"Host key fingerprint mismatch for {profile.alias}: "
                            f"expected {expected_fp}, observed {status.fingerprint}. "
                            "Re-confirm host identity before connecting."
                        )
                    bound_fp = matched[0][0]
                    pinned_lines = (matched[0][2], *status.revoked_lines)
                else:
                    bound_fp = status.fingerprint
                    pinned_lines = ((status.key_line,) if status.key_line else ()) + status.revoked_lines
            else:
                if previous_binding is not None:
                    raise SSHError(status.error or f"Could not verify host key for {profile.alias}")
                if not trusted_kh:
                    if verified_fingerprint:
                        raise SSHError(
                            f"Verified host key {verified_fingerprint} for {profile.alias} is missing from known_hosts"
                        )
                    if self.known_hosts is not None or ca_kh or revoked_kh:
                        raise SSHError(
                            status.error
                            or f"Host key for {resolved.known_hosts_lookup_host} is not trusted in known_hosts; "
                            "verify and trust the host key first"
                        )
                else:
                    matched_local = [it for it in trusted_kh if not expected_fp or it[0] == expected_fp]
                    if not matched_local:
                        raise SSHError(
                            f"Host key {expected_fp} for {profile.alias} was not found in known_hosts"
                        )
                    bound_fp = matched_local[0][0]
                    pinned_lines = (matched_local[0][2], *status.revoked_lines)
        else:
            if verified_fingerprint:
                raise SSHError(
                    f"Verified host key {verified_fingerprint} for {profile.alias} is missing from known_hosts"
                )
            if previous_binding is not None and previous_binding.host_key_fingerprint:
                raise SSHError(
                    f"Previously trusted host key {previous_binding.host_key_fingerprint} for {profile.alias} "
                    "is no longer present in known_hosts"
                )
            if self.known_hosts is not None:
                raise SSHError(
                    f"Host key for {resolved.known_hosts_lookup_host} is not trusted in {self.known_hosts}; "
                    "verify and trust the host key first"
                )

        effective = profile
        if bound_fp and not profile.host_key_fingerprint:
            effective = replace(profile, host_key_fingerprint=bound_fp)
            if profile.source == "saved":
                self.store.update_host_key_fingerprint(profile.alias, bound_fp)
        return effective, _SSHConnectionBinding(
            resolved=resolved,
            host_key_fingerprint=bound_fp,
            pinned_known_hosts_lines=pinned_lines,
        )

    def _resolve_saved_auth_plan(
        self,
        profile: SSHHostProfile,
        *,
        session_id: str | None,
        binding: _SSHConnectionBinding | None,
    ) -> tuple[str, str, str] | None:
        """Identify an explicitly authorized saved credential and its exact auth method before launching ssh."""
        if binding is None or not binding.pinned_known_hosts_lines:
            return None
        resolved = binding.resolved
        candidate_keys: list[str] = []
        for raw_key in (profile.identity_file, *resolved.identity_files):
            if raw_key:
                norm = normalize_identity_path(raw_key)
                if norm and norm not in candidate_keys:
                    candidate_keys.append(norm)
        secret_missing = False
        if resolved.allows_auth_method("passphrase"):
            for key_path in candidate_keys:
                try:
                    val = self.resolve_bound_credential(
                        profile,
                        session_id=session_id,
                        resolved=resolved,
                        auth_kind="passphrase",
                        key_path=key_path,
                    )
                except SecretAccessError:
                    continue
                if val is None:
                    secret_missing = True
                    break
                return ("passphrase", key_path, val)
        if not secret_missing and resolved.allows_auth_method("password"):
            try:
                val = self.resolve_bound_credential(
                    profile,
                    session_id=session_id,
                    resolved=resolved,
                    auth_kind="password",
                )
            except SecretAccessError:
                return None
            if val is not None:
                return ("password", "", val)
        return None

    @staticmethod
    def _build_auth_method_options(
        profile: SSHHostProfile,
        *,
        binding: _SSHConnectionBinding | None,
        secret: str | None,
        secret_kind: AskPassPromptKind | None,
        secret_key_path: str = "",
        saved_plan: tuple[str, str, str] | None = None,
    ) -> tuple[str, ...]:
        resolved = binding.resolved if binding is not None else None
        if secret is not None:
            if secret_kind == "password":
                if resolved is not None and not resolved.allows_auth_method("password"):
                    raise SSHError(f"Password authentication is disabled by SSH configuration for {profile.alias}")
                return (
                    "-o", "PreferredAuthentications=password",
                    "-o", "PasswordAuthentication=yes",
                    "-o", "KbdInteractiveAuthentication=no",
                    "-o", "PubkeyAuthentication=no",
                )
            if secret_kind == "passphrase":
                if resolved is not None and not resolved.allows_auth_method("passphrase"):
                    raise SSHError(f"Public key authentication is disabled by SSH configuration for {profile.alias}")
                opts = [
                    "-o", "PreferredAuthentications=publickey",
                    "-o", "PubkeyAuthentication=yes",
                    "-o", "PasswordAuthentication=no",
                    "-o", "KbdInteractiveAuthentication=no",
                ]
                if secret_key_path:
                    opts += ["-o", "IdentitiesOnly=yes", "-o", f"IdentityFile={_quote_ssh_opt(normalize_identity_path(secret_key_path))}"]
                return tuple(opts)
            if secret_kind == "keyboard_interactive":
                if resolved is not None and not resolved.allows_auth_method("keyboard_interactive"):
                    raise SSHError(
                        f"Keyboard-interactive authentication is disabled by SSH configuration for {profile.alias}"
                    )
                return (
                    "-o", "PreferredAuthentications=keyboard-interactive",
                    "-o", "KbdInteractiveAuthentication=yes",
                    "-o", "PasswordAuthentication=no",
                    "-o", "PubkeyAuthentication=no",
                )
            if secret_kind == "unknown":
                return ()
            # Explicit secret without declared kind targets password or passphrase only; disable kbd-int spoofing.
            return ("-o", "KbdInteractiveAuthentication=no")
        if saved_plan is not None:
            plan_kind, plan_key, _ = saved_plan
            if plan_kind == "passphrase":
                return (
                    "-o", "PreferredAuthentications=publickey",
                    "-o", "PubkeyAuthentication=yes",
                    "-o", "IdentitiesOnly=yes",
                    "-o", f"IdentityFile={_quote_ssh_opt(plan_key)}",
                    "-o", "PasswordAuthentication=no",
                    "-o", "KbdInteractiveAuthentication=no",
                )
            if plan_kind == "password":
                return (
                    "-o", "PreferredAuthentications=password",
                    "-o", "PasswordAuthentication=yes",
                    "-o", "KbdInteractiveAuthentication=no",
                    "-o", "PubkeyAuthentication=no",
                )
        return ()

    def _connect_transport(
        self,
        profile: SSHHostProfile,
        *,
        session_id: str | None,
        secret: str | None = None,
        secret_kind: AskPassPromptKind | None = None,
        secret_key_path: str = "",
        expected_prompt: str = "",
        prompt_secret: Callable[[str], str | None] | None = None,
        allow_interactive: bool = True,
        binding: _SSHConnectionBinding | None = None,
    ) -> SSHConnection:
        saved_plan = (
            self._resolve_saved_auth_plan(profile, session_id=session_id, binding=binding)
            if secret is None
            else None
        )
        return self._connect_transport_once(
            profile,
            session_id=session_id,
            secret=secret,
            secret_kind=secret_kind,
            secret_key_path=secret_key_path,
            expected_prompt=expected_prompt,
            prompt_secret=prompt_secret,
            allow_interactive=allow_interactive,
            binding=binding,
            saved_plan=saved_plan,
        )

    def _connect_transport_once(
        self,
        profile: SSHHostProfile,
        *,
        session_id: str | None,
        secret: str | None,
        secret_kind: AskPassPromptKind | None,
        secret_key_path: str,
        expected_prompt: str,
        prompt_secret: Callable[[str], str | None] | None,
        allow_interactive: bool,
        binding: _SSHConnectionBinding | None,
        saved_plan: tuple[str, str, str] | None,
    ) -> SSHConnection:
        auth_opts = self._build_auth_method_options(
            profile,
            binding=binding,
            secret=secret,
            secret_kind=secret_kind,
            secret_key_path=secret_key_path,
            saved_plan=saved_plan,
        )
        conn = SSHConnection(
            profile,
            known_hosts=self.known_hosts,
            runtime_dir=self.runtime_dir,
            ssh_config_path=self.ssh_config_path,
            pinned_known_hosts_lines=binding.pinned_known_hosts_lines if binding is not None else (),
            resolved_config=binding.resolved if binding is not None else None,
            auth_method_options=auth_opts,
        )
        used_explicit = False
        used_saved = False
        answered_info: AskPassPromptInfo | None = None
        saved_access_error: SecretAccessError | None = None
        expected_key_norm = normalize_identity_path(secret_key_path) if secret_key_path else ""
        expected_prompt_norm = expected_prompt.strip()

        def _handler(prompt: str) -> str | None:
            nonlocal used_explicit, used_saved, answered_info, saved_access_error
            info = classify_askpass_prompt(prompt)
            # Never auto-answer host key confirmation prompts via AskPass.
            if info.kind == "host_confirm":
                return None
            if secret is not None:
                if not used_explicit:
                    if secret_kind == "passphrase":
                        if info.kind != "passphrase":
                            return None
                        if expected_key_norm and normalize_identity_path(info.key_path) != expected_key_norm:
                            return None
                    elif secret_kind == "unknown":
                        if not expected_prompt_norm or info.raw_prompt != expected_prompt_norm:
                            return None
                    elif secret_kind is not None:
                        if info.kind != secret_kind:
                            return None
                    elif info.kind not in {"password", "passphrase"}:
                        return None
                    used_explicit = True
                    answered_info = info
                    return secret
            elif info.kind in {"password", "passphrase"} and not used_saved:
                if binding is None or not binding.pinned_known_hosts_lines:
                    saved_access_error = SecretAccessError(
                        f"Refusing to submit saved SSH credential for {profile.alias} without a pinned host key"
                    )
                    return None
                if saved_plan is not None:
                    plan_kind, plan_key, plan_val = saved_plan
                    if info.kind == plan_kind and (
                        plan_kind == "password"
                        or (bool(info.key_path) and normalize_identity_path(info.key_path) == plan_key)
                    ):
                        used_saved = True
                        answered_info = info
                        return plan_val
                    saved_access_error = SecretAccessError(
                        f"Saved SSH credential for {profile.alias} is bound to {plan_kind}, not {info.kind}"
                    )
                    return None
                # No protocol-bound saved auth plan: never auto-submit, but surface authorization denial if a secret exists.
                try:
                    probe = self.resolve_bound_credential(
                        profile,
                        session_id=session_id,
                        resolved=binding.resolved,
                        auth_kind=info.kind,
                        key_path=info.key_path,
                    )
                except SecretAccessError as exc:
                    saved_access_error = exc
                    return None
                if probe is not None:
                    saved_access_error = SecretAccessError(
                        f"Refusing to auto-submit saved SSH credential for {profile.alias} without strict auth method binding"
                    )
                    return None
            if allow_interactive and prompt_secret is not None:
                ans = prompt_secret(prompt)
                if ans is not None:
                    answered_info = info
                return ans
            return None

        max_prompts = 4 if allow_interactive and prompt_secret is not None else 3
        with AskPassSession(_handler, max_prompts=max_prompts, runtime_dir=self.runtime_dir) as askpass:
            try:
                conn.start(askpass=askpass)
            except SSHAuthRequiredError as exc:
                if saved_access_error is not None:
                    raise saved_access_error from exc
                if saved_plan is not None and allow_interactive and prompt_secret is not None:
                    # Saved credential was rejected by the server; fall back to full interactive auth (incl. kbd-int).
                    return self._connect_transport_once(
                        profile,
                        session_id=session_id,
                        secret=None,
                        secret_kind=None,
                        secret_key_path="",
                        expected_prompt="",
                        prompt_secret=prompt_secret,
                        allow_interactive=True,
                        binding=binding,
                        saved_plan=None,
                    )
                raise
        conn.auth_prompt_info = answered_info
        return conn

    def prepare_connection(
        self,
        profile: SSHHostProfile,
        *,
        session_id: str | None = None,
        secret: str | None = None,
        secret_kind: AskPassPromptKind | None = None,
        secret_key_path: str = "",
        expected_prompt: str = "",
        save_storage: ManagedStorage | None = None,
        prompt_secret: Callable[[str], str | None] | None = None,
        verified_fingerprint: str = "",
        timeout_seconds: int | None = 120,
        max_output_bytes: int = 100_000,
        _previous_binding: _SSHConnectionBinding | None = None,
    ) -> SSHExecutionBackend:
        effective, binding = self._resolve_connection_binding(
            profile, verified_fingerprint=verified_fingerprint, previous_binding=_previous_binding,
        )
        conn = self._connect_transport(
            effective,
            session_id=session_id,
            secret=secret,
            secret_kind=secret_kind,
            secret_key_path=secret_key_path,
            expected_prompt=expected_prompt,
            prompt_secret=prompt_secret,
            allow_interactive=prompt_secret is not None,
            binding=binding,
        )
        backend: SSHExecutionBackend | None = None
        try:
            if secret and save_storage in {"session", "persistent"}:
                prompt_info = getattr(conn, "auth_prompt_info", None)
                if isinstance(prompt_info, AskPassPromptInfo) and prompt_info.kind in {"password", "passphrase"}:
                    effective = self.store_bound_credential(
                        effective,
                        secret,
                        storage=save_storage,
                        session_id=session_id,
                        resolved=binding.resolved,
                        auth_kind=prompt_info.kind,
                        key_path=prompt_info.key_path,
                    )

            def _silent_reconnect() -> SSHConnection | None:
                try:
                    re_profile, re_binding = self._resolve_connection_binding(
                        effective,
                        verified_fingerprint=binding.host_key_fingerprint,
                        previous_binding=binding,
                    )
                    return self._connect_transport(
                        re_profile,
                        session_id=self._active_session_id or session_id,
                        allow_interactive=False,
                        binding=re_binding,
                    )
                except (SSHError, SecretAccessError):
                    return None

            backend = SSHExecutionBackend(
                effective, conn, local_workspace=self.local_workspace, protected_local_paths=self.protected_local_paths,
                local_skills_dir=self.local_skills_dir, timeout_seconds=timeout_seconds, max_output_bytes=max_output_bytes,
                reconnect_callback=_silent_reconnect,
            )
            backend._ssh_binding = binding  # type: ignore[attr-defined]
            backend.initialize()
            return backend
        except BaseException:
            backend.close(stop_services=False) if backend is not None else conn.close()
            raise

    def prepare_reconnect(
        self,
        *,
        session_id: str | None = None,
        secret: str | None = None,
        secret_kind: AskPassPromptKind | None = None,
        secret_key_path: str = "",
        expected_prompt: str = "",
        save_storage: ManagedStorage | None = None,
        prompt_secret: Callable[[str], str | None] | None = None,
    ) -> SSHExecutionBackend:
        with self._lock:
            profile, current, active_session = self._active_profile, self._active_backend, self._active_session_id
        if profile is None:
            raise SSHError("No active SSH target to reconnect")
        saved_fwds = (current.connection.list_forwards() or dict(current._saved_forwards_for_restore)) if current is not None else {}
        prev_binding = getattr(current, "_ssh_binding", None) if current is not None else None
        if not isinstance(prev_binding, _SSHConnectionBinding):
            prev_binding = None
        backend = self.prepare_connection(
            profile,
            session_id=session_id or active_session,
            secret=secret,
            secret_kind=secret_kind,
            secret_key_path=secret_key_path,
            expected_prompt=expected_prompt,
            save_storage=save_storage,
            prompt_secret=prompt_secret,
            verified_fingerprint=profile.host_key_fingerprint,
            _previous_binding=prev_binding,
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
        with self._lock:
            b = self._active_backend
        return () if b is None or b.disconnected else b.list_remote_services()

    def set_scope(self, scope: SSHScope) -> SSHScope:
        with self._lock:
            b = self._active_backend
        if b is None:
            raise SSHError("Not connected to any SSH host")
        updated = b.set_scope(scope)
        with self._lock:
            b.profile = replace(b.profile, scope=updated)
            if self._active_backend is b and self._active_profile is not None:
                self._active_profile = replace(self._active_profile, scope=updated)
        return updated

    def forward_port(self, local_port: int, remote_port: int) -> None:
        with self._lock:
            b = self._active_backend
        if b is None or b.disconnected:
            raise SSHDisconnectedError("Not connected to an active SSH host")
        b.connection.forward_port(local_port, remote_port)

    def unforward_port(self, local_port: int) -> bool:
        with self._lock:
            b = self._active_backend
        return False if b is None else b.connection.unforward_port(local_port)

    def status_summary(self) -> dict[str, Any]:
        with self._lock:
            b, p = self._active_backend, self._active_profile
        if b is None or p is None:
            return {"active": False, "connected": False}
        return {
            "active": True, "connected": not b.disconnected, "alias": p.alias, "target": p.display_target(),
            "remote_dir": b.workspace_root, "scope": b.scope, "forwards": b.connection.list_forwards(),
            "disconnect_reason": b.disconnect_reason, "os_name": b.remote_info.get("os_name", "unknown"),
            "user": b.remote_info.get("user", p.user or "unknown"),
        }
