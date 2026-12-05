"""Typed YAML configuration loader and validator for deep-agent-cli."""

from __future__ import annotations

from dataclasses import dataclass, field, replace
import math
import os
from pathlib import Path
import re
from typing import Any, Mapping
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError
import yaml

from agent.cli.display import DEFAULT_UI_TIMEZONE, UiDisplayLimits
from agent.companion.config import CompanionConfig
from agent.execution.policy import BindMount, SandboxConfig, SandboxMode, default_skills_dir, parse_sandbox_mode
from agent.models.catalog import ModelCatalog
from agent.models.profile import (
    DEFAULT_REQUEST_TIMEOUT,
    InputKind,
    ModelProfile,
    _model_headers,
    _model_max_retries,
    _model_stream_chunk_timeout,
)
from agent.subagents.configuration import SubAgentConfig


_DEFAULT_CONFIG_NAME = "config.yaml"
DEFAULT_COMPACTION_THRESHOLD = 0.85
_INPUT_KINDS = frozenset({"text", "image"})
_REASONING_EFFORT_ORDER = ("none", "minimal", "low", "medium", "high", "xhigh", "max")
_REASONING_EFFORT_RANK = {name: i for i, name in enumerate(_REASONING_EFFORT_ORDER)}
_ENV_REFERENCE = re.compile(r"^\$\{([A-Za-z_][A-Za-z0-9_]*)\}$")
_REMOVED_SANDBOX_FIELDS = {
    "protected_workspace_paths": (
        "sandbox.protected_workspace_paths was removed; move skills to "
        "~/.deep-agent/skills and use explicit read-only mounts for other resources"
    ),
    "allow_unsandboxed": "sandbox.allow_unsandboxed was removed; Bubblewrap is required",
    "dev": "sandbox.dev was removed; use extra_read_write_mounts with dev_bind: true for host device nodes",
}


class ConfigError(ValueError):
    """A user configuration error safe to display without a traceback."""


def _default_profiles() -> tuple[ModelProfile, ...]:
    return (ModelProfile(id="default", model="qwen3.5-plus", api_key="sk-local", base_url="http://localhost:8000/v1"),)


@dataclass(frozen=True)
class Settings:
    llm_profiles: tuple[ModelProfile, ...] = field(default_factory=_default_profiles)
    llm_default: str = "default"
    subagents: SubAgentConfig = field(default_factory=SubAgentConfig)
    sandbox: SandboxConfig = field(default_factory=SandboxConfig)
    state_path: Path | None = None
    config_dir: Path | None = None
    source_path: Path | None = None
    agent_instructions: str | None = None
    ui_timezone: str = DEFAULT_UI_TIMEZONE
    ui_display_limits: UiDisplayLimits = field(default_factory=UiDisplayLimits)
    ui_theme: str | None = None
    hidden_tools: tuple[str, ...] = ()
    resolved_deepseek_api_key: str | None = field(default=None, repr=False)
    trust_env: bool = False
    http_proxy_mode: str = "inherit"
    request_timeout: float = DEFAULT_REQUEST_TIMEOUT
    compaction_threshold: float = DEFAULT_COMPACTION_THRESHOLD
    companion: CompanionConfig = field(default_factory=CompanionConfig)
    redaction_replacements: tuple[tuple[str, str], ...] = ()

    def effective_compaction_fraction(self, model_fraction: float | None = None) -> float:
        configured = float(self.compaction_threshold)
        return configured if model_fraction is None else min(float(model_fraction), configured)

    def __post_init__(self) -> None:
        ct = self.compaction_threshold
        if isinstance(ct, bool) or not isinstance(ct, (int, float)) or not (0 < ct <= 1):
            raise ValueError("agent.compaction_threshold must be a number greater than 0 and at most 1")
        if not isinstance(self.trust_env, bool):
            raise ValueError("trust_env must be a boolean")
        if self.http_proxy_mode not in ("inherit", "auto"):
            raise ValueError("http_proxy_mode must be inherit or auto")
        profile = self.active_profile
        if self.subagents.model is not None:
            profile = next((p for p in self.llm_profiles if p.id == self.subagents.model), None)
            if profile is None:
                raise ValueError(f"Unknown subagents.model: {self.subagents.model}")
        effort = self.subagents.reasoning_effort
        if effort != "default" and effort not in profile.reasoning_efforts:
            raise ValueError(f"Unsupported subagents.reasoning_effort for {profile.id}: {effort}")
        object.__setattr__(self, "sandbox", replace(self.sandbox, trust_env=self.trust_env))
        object.__setattr__(self, "request_timeout", _model_request_timeout(self.request_timeout, field_name="llm.timeout"))

    @property
    def llm_model(self) -> str:
        return self.active_profile.model

    @property
    def llm_api_key(self) -> str:
        return self.active_profile.api_key

    @property
    def llm_base_url(self) -> str:
        return self.active_profile.base_url

    @property
    def active_profile(self) -> ModelProfile:
        return self.get_profile(self.llm_default)

    @property
    def model_catalog(self) -> ModelCatalog:
        return ModelCatalog(self.llm_profiles, self.llm_default)

    def get_profile(self, id_or_prefix: str) -> ModelProfile:
        return self.model_catalog.get_profile(id_or_prefix)

    def list_profiles(self) -> tuple[ModelProfile, ...]:
        return self.llm_profiles

    @classmethod
    def load(
        cls, path: str | Path | None = None, *, base_dir: Path | None = None, workspace: Path | None = None,
    ) -> "Settings":
        resolved = resolve_config_path(path, base_dir=base_dir)
        if resolved is None:
            return cls.from_mapping({}, workspace=workspace) if workspace is not None else cls()
        try:
            data = _read_yaml(resolved)
            if "llm" not in data:
                raise ValueError("llm.models must define grouped model sources")
            return cls.from_mapping(data, base_dir=resolved.parent, source_path=resolved, workspace=workspace)
        except yaml.YAMLError as exc:
            mark = getattr(exc, "problem_mark", None)
            loc = f" at line {mark.line + 1}, column {mark.column + 1}" if mark else ""
            raise ConfigError(f"{resolved}: invalid YAML syntax{loc}") from exc
        except OSError as exc:
            raise ConfigError(f"{resolved}: cannot read configuration ({exc.strerror or type(exc).__name__})") from exc
        except ValueError as exc:
            raise ConfigError(f"{resolved}: {exc}") from exc

    @classmethod
    def from_mapping(
        cls,
        data: Mapping[str, Any] | None,
        *,
        base_dir: Path | None = None,
        source_path: Path | None = None,
        workspace: Path | None = None,
    ) -> "Settings":
        raw = dict(data or {})
        trust_env = raw.get("trust_env", False)
        if not isinstance(trust_env, bool):
            raise ValueError("trust_env must be a boolean")
        root = (base_dir or Path.cwd()).expanduser().resolve()
        llm, agent, tools = _section(raw, "llm"), _section(raw, "agent"), _section(raw, "tools")
        ui, paths = _section(raw, "ui"), _section(raw, "paths")
        sandbox_raw = dict(_section(raw, "sandbox"))
        if workspace is not None:
            sandbox_raw["workspace"] = workspace.expanduser().resolve()
        for removed_key, message in _REMOVED_SANDBOX_FIELDS.items():
            if removed_key in sandbox_raw:
                raise ValueError(message)
        if _section(raw, "web_tools").get("api_key") not in (None, ""):
            raise ConfigError("web_tools.api_key was removed; use llm.models.deepseek.api_key")
        hidden_tools = tools.get("hidden", [])
        if not isinstance(hidden_tools, list) or any(not isinstance(n, str) or not n.strip() for n in hidden_tools):
            raise ValueError("tools.hidden must be a list of non-empty tool names")
        profiles, default_id = _llm_profiles_from_mapping(llm) if "llm" in raw else (_default_profiles(), "default")
        instructions = agent.get("instructions")
        if instructions is not None and not isinstance(instructions, str):
            raise ValueError("agent.instructions must be a string or null")
        raw_theme = ui.get("theme")
        if raw_theme is not None and (not isinstance(raw_theme, str) or not raw_theme.strip()):
            raise ValueError("ui.theme must be a non-empty theme name or null")
        timezone_name = ui.get("timezone", DEFAULT_UI_TIMEZONE)
        if not isinstance(timezone_name, str) or not timezone_name.strip():
            raise ValueError("ui.timezone must be a valid IANA time zone name")
        try:
            ZoneInfo(timezone_name)
        except (ZoneInfoNotFoundError, ValueError) as exc:
            raise ValueError(f"ui.timezone is invalid: {timezone_name}") from exc

        result = cls(
            trust_env=trust_env,
            http_proxy_mode=raw.get("http_proxy_mode", "inherit"),
            hidden_tools=tuple(dict.fromkeys(n.strip() for n in hidden_tools)),
            subagents=SubAgentConfig.from_mapping(_section(raw, "subagents")),
            llm_profiles=profiles,
            llm_default=default_id,
            sandbox=_sandbox_from_mapping(sandbox_raw, base_dir=root),
            state_path=_optional_path(paths.get("state_path"), base_dir=root),
            config_dir=_optional_path(paths.get("config_dir"), base_dir=root),
            source_path=source_path.resolve() if source_path is not None else None,
            agent_instructions=instructions,
            compaction_threshold=agent.get("compaction_threshold", DEFAULT_COMPACTION_THRESHOLD),
            ui_timezone=timezone_name,
            ui_display_limits=UiDisplayLimits.from_mapping(ui),
            ui_theme=raw_theme.strip() if isinstance(raw_theme, str) else None,
            companion=_companion_from_mapping(_section(raw, "companion"), base_dir=root),
            resolved_deepseek_api_key=next((p.api_key or None for p in profiles if p.source == "deepseek"), None),
            request_timeout=_model_request_timeout(llm.get("timeout"), field_name="llm.timeout"),
            redaction_replacements=_redaction_replacements_from_mapping(_section(raw, "redaction")),
        )
        if result.source_path is not None:
            require_outside_workspace(result.source_path, result.sandbox.workspace, label="config file")
        if result.config_dir is not None:
            require_keybindings_outside_workspace(result.config_dir, result.sandbox.workspace)
        config_dir = (result.config_dir or (Path.home() / ".deep-agent")).expanduser().resolve()
        protected = tuple(
            p.expanduser().resolve()
            for p in (result.source_path, result.state_path)
            if p is not None and not p.expanduser().resolve().is_relative_to(config_dir)
        )
        return replace(result, sandbox=replace(result.sandbox, protected_config_dir=config_dir, protected_files=protected))


def resolve_config_path(path: str | Path | None = None, *, base_dir: Path | None = None) -> Path | None:
    if path is not None:
        candidate = Path(path).expanduser()
        if not candidate.is_file():
            raise FileNotFoundError(f"config file not found: {candidate}")
        return candidate.resolve()
    env = os.environ.get("DEEP_AGENT_CONFIG")
    if env:
        candidate = Path(env).expanduser()
        if not candidate.is_file():
            raise FileNotFoundError(f"DEEP_AGENT_CONFIG not found: {candidate}")
        return candidate.resolve()
    root = base_dir.expanduser().resolve() if base_dir is not None else Path.home() / ".deep-agent"
    candidate = root / _DEFAULT_CONFIG_NAME
    return candidate.resolve() if candidate.is_file() else None


def require_outside_workspace(path: Path, workspace: Path, *, label: str) -> None:
    if path.expanduser().resolve().is_relative_to(workspace.expanduser().resolve()):
        raise ConfigError(
            f"{label} must be outside workspace: {path}\n"
            "Launch deep-agent from a project directory that does not contain this path "
            "(for example, cd ~/projects/my-app)."
        )


def require_keybindings_outside_workspace(config_dir: Path, workspace: Path) -> None:
    require_outside_workspace(config_dir, workspace, label="keybindings directory")
    require_outside_workspace(config_dir / "keybindings.json", workspace, label="keybindings file")


def _read_yaml(path: Path) -> dict[str, Any]:
    loaded = yaml.safe_load(path.read_text(encoding="utf-8"))
    if loaded is None:
        return {}
    if not isinstance(loaded, dict):
        raise ValueError(f"config root must be a mapping: {path}")
    return loaded


def _section(data: Mapping[str, Any], name: str) -> dict[str, Any]:
    value = data.get(name)
    if value is None:
        return {}
    if not isinstance(value, dict):
        raise ValueError(f"config.{name} must be a mapping")
    return value


def _optional_path(value: Any, *, base_dir: Path) -> Path | None:
    if value is None or value == "":
        return None
    path = Path(str(value)).expanduser()
    return (path if path.is_absolute() else base_dir / path).resolve()


def _companion_from_mapping(data: Mapping[str, Any], *, base_dir: Path) -> CompanionConfig:
    def _path(val: Any, name: str) -> Path | None:
        if val is not None and (not isinstance(val, str) or not val.strip()):
            raise ValueError(f"companion.{name} must be a non-empty path or null")
        return _optional_path(val, base_dir=base_dir)

    defaults = CompanionConfig()
    return CompanionConfig(
        persona_prompt=_path(data.get("persona_prompt"), "persona_prompt") or defaults.persona_prompt,
        chat_prompt=_path(data.get("chat_prompt"), "chat_prompt") or defaults.chat_prompt,
        rpc_timeout_seconds=data.get("rpc_timeout_seconds", defaults.rpc_timeout_seconds),
        question_timeout_seconds=data.get("question_timeout_seconds", defaults.question_timeout_seconds),
        source_read_lines=data.get("source_read_lines", defaults.source_read_lines),
        follow_theme=_as_bool(data.get("follow_theme", defaults.follow_theme), field_name="companion.follow_theme"),
    )


def _workspace_path(value: Any, *, base_dir: Path) -> Path:
    if value is None or value == "" or str(value).strip() in {".", "./"}:
        return Path.cwd().resolve()
    return _optional_path(value, base_dir=base_dir) or Path.cwd().resolve()


def _as_bool(value: Any, *, field_name: str) -> bool:
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)) and value in {0, 1}:
        return bool(value)
    if isinstance(value, str):
        norm = value.strip().lower()
        if norm in {"1", "true", "yes", "on"}:
            return True
        if norm in {"0", "false", "no", "off"}:
            return False
    raise ValueError(f"{field_name} must be a boolean, got {value!r}")


def _as_positive_int(value: Any, *, field_name: str, default: int) -> int:
    if value is None:
        return default
    if isinstance(value, bool):
        raise ValueError(f"{field_name} must be an integer, got {value!r}")
    try:
        number = int(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{field_name} must be an integer, got {value!r}") from exc
    if number <= 0:
        raise ValueError(f"{field_name} must be positive, got {number}")
    return number


def _as_str_tuple(value: Any, *, field_name: str) -> tuple[str, ...]:
    if value is None:
        return ()
    if isinstance(value, str):
        return tuple(p.strip() for p in value.split(",") if p.strip())
    if isinstance(value, (list, tuple)):
        return tuple(str(i).strip() for i in value if str(i).strip())
    raise ValueError(f"{field_name} must be a list of strings, got {value!r}")


def _as_str_dict(value: Any, *, field_name: str) -> dict[str, str]:
    if value is None:
        return {}
    if not isinstance(value, Mapping):
        raise ValueError(f"{field_name} must be a mapping, got {value!r}")
    return {str(k): str(v) for k, v in value.items()}


def _redaction_replacements_from_mapping(data: Mapping[str, Any]) -> tuple[tuple[str, str], ...]:
    unknown = set(data) - {"replacements"}
    if unknown:
        raise ValueError(f"redaction has unsupported fields: {', '.join(sorted(unknown))}")
    raw = data.get("replacements")
    if raw is None:
        return ()
    if not isinstance(raw, Mapping):
        raise ValueError("redaction.replacements must be a mapping of literal to display name")
    pairs: list[tuple[str, str]] = []
    for k, v in raw.items():
        literal = str(k).strip() if k is not None else ""
        name = str(v).strip() if v is not None else ""
        if not literal or not name:
            raise ValueError("redaction.replacements entries must have non-empty literal keys and display names")
        pairs.append((literal, name))
    return tuple(pairs)


def _mount_modes(value: Any, *, field_name: str) -> tuple[SandboxMode, ...] | None:
    if value is None:
        return None
    if not isinstance(value, list) or not value:
        raise ValueError(f"{field_name} must list restricted and/or full-access")
    modes: list[SandboxMode] = []
    for item in value:
        parsed = parse_sandbox_mode(item) if isinstance(item, str) else None
        if parsed is None or parsed in modes:
            raise ValueError(f"{field_name} has an invalid or duplicate mode: {item!r}")
        modes.append(parsed)
    return tuple(modes)


def _as_mounts(value: Any, *, field_name: str, base_dir: Path) -> tuple[BindMount, ...]:
    if value is None:
        return ()
    if not isinstance(value, list):
        raise ValueError(f"{field_name} must be a list of mounts, got {value!r}")
    mounts: list[BindMount] = []
    for i, item in enumerate(value):
        if not isinstance(item, Mapping):
            raise ValueError(f"{field_name}[{i}] must be a mapping")
        source, dest = item.get("source"), item.get("destination")
        if source is None or dest is None:
            raise ValueError(f"{field_name}[{i}] requires source and destination")
        src_path = Path(str(source)).expanduser()
        src_path = src_path.resolve() if src_path.is_absolute() else (base_dir / src_path).resolve()
        optional = _as_bool(item.get("optional", False), field_name=f"{field_name}[{i}].optional")
        dev_bind = _as_bool(item.get("dev_bind", False), field_name=f"{field_name}[{i}].dev_bind")
        modes = _mount_modes(item.get("modes"), field_name=f"{field_name}[{i}].modes")
        if dev_bind and field_name == "sandbox.extra_read_only_mounts":
            raise ValueError(f"{field_name}[{i}].dev_bind cannot be true; device binds must be extra_read_write_mounts")
        if optional and not src_path.exists():
            continue
        mounts.append(BindMount(source=src_path, destination=str(dest), optional=optional, dev_bind=dev_bind, modes=modes))
    return tuple(mounts)


def _llm_profiles_from_mapping(llm: Mapping[str, Any]) -> tuple[tuple[ModelProfile, ...], str]:
    _reject_removed_protocol_fields(llm, field_name="llm")
    source_fields = {
        "model", "api_key", "base_url", "input", "api", "context_window", "source",
        "reasoning_efforts", "max_retries", "stream_chunk_timeout", "headers",
    }
    unsupported = source_fields.intersection(llm)
    if unsupported:
        raise ValueError(f"llm.{sorted(unsupported)[0]} is unsupported; configure it under llm.models.<source>")
    groups = llm.get("models")
    if not isinstance(groups, Mapping) or not groups:
        raise ValueError("llm.models must be a non-empty mapping of grouped model sources")
    profiles: list[ModelProfile] = []
    for source_key, group in groups.items():
        if not isinstance(source_key, str) or not source_key.strip() or "/" in source_key:
            raise ValueError("llm.models source keys must be non-empty strings containing no slash")
        source = source_key.strip()
        if not isinstance(group, Mapping) or not isinstance(group.get("models"), Mapping) or not group["models"]:
            raise ValueError(f"llm.models.{source}.models must be a non-empty mapping")
        group_api = _model_api(group, field_name=f"llm.models.{source}")
        _model_max_retries(group.get("max_retries"), field_name=f"llm.models.{source}.max_retries")
        _model_stream_chunk_timeout(group.get("stream_chunk_timeout"), field_name=f"llm.models.{source}.stream_chunk_timeout")
        if "timeout" in group:
            raise ValueError(f"llm.models.{source}.timeout is not per model; set llm.timeout once for every model")
        _model_reasoning_efforts(group.get("reasoning_efforts"), field_name=f"llm.models.{source}.reasoning_efforts")
        _model_headers(group.get("headers"), field_name=f"llm.models.{source}.headers")
        deepseek_key = _optional_secret(group.get("api_key"), field_name="llm.models.deepseek.api_key", allow_missing=True) if source == "deepseek" else None
        for model_key, item in group["models"].items():
            if not isinstance(model_key, str) or not model_key.strip() or "/" in model_key:
                raise ValueError(f"llm.models.{source}.models keys must be non-empty strings containing no slash")
            name = model_key.strip()
            prefix = f"llm.models.{source}.models.{name}"
            if not isinstance(item, Mapping):
                raise ValueError(f"{prefix} must be a mapping")
            if "timeout" in item:
                raise ValueError(f"{prefix}.timeout is not per model; set llm.timeout once for every model")
            inh = lambda k, _i=item, _g=group: _i.get(k, _g.get(k))  # noqa: E731
            model_name = item.get("model", name)
            if not isinstance(model_name, str) or not model_name.strip():
                raise ValueError(f"{prefix}.model must be a non-empty string")
            if source == "deepseek" and item.get("api_key") not in (None, ""):
                raise ConfigError(f"{prefix}.api_key was removed; use llm.models.deepseek.api_key")
            profiles.append(ModelProfile(
                id=f"{source}/{name}",
                model=model_name.strip(),
                api_key=(deepseek_key or "") if source == "deepseek" else _optional_secret(
                    _model_text(inh("api_key"), field_name=f"{prefix}.api_key", default="sk-local"),
                    field_name=f"{prefix}.api_key",
                ) or "sk-local",
                base_url=_model_text(inh("base_url"), field_name=f"{prefix}.base_url", default="http://localhost:8000/v1"),
                input=_model_inputs(inh("input"), field_name=f"{prefix}.input"),
                api=_model_api(item, field_name=prefix, default=group_api),
                context_window=_model_context_window(inh("context_window"), field_name=f"{prefix}.context_window"),
                reasoning_efforts=_model_reasoning_efforts(inh("reasoning_efforts"), field_name=f"{prefix}.reasoning_efforts"),
                max_retries=_model_max_retries(inh("max_retries"), field_name=f"{prefix}.max_retries"),
                stream_chunk_timeout=_model_stream_chunk_timeout(inh("stream_chunk_timeout"), field_name=f"{prefix}.stream_chunk_timeout"),
                headers=_model_headers(inh("headers"), field_name=f"{prefix}.headers"),
                source=source,
            ))
    default = llm.get("default")
    if not isinstance(default, str) or not default.strip():
        raise ValueError("llm.default is required for grouped models (source/model)")
    default_id = default.strip()
    if default_id not in {p.id for p in profiles}:
        raise ValueError(f"llm.default must name a configured source/model; unknown: {default_id}")
    return tuple(profiles), default_id


def _model_text(value: Any, *, field_name: str, default: str) -> str:
    if value is None:
        return default
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{field_name} must be a non-empty string")
    return value.strip()


def _optional_secret(value: Any, *, field_name: str, allow_missing: bool = False) -> str | None:
    if value is None or value == "":
        return None
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{field_name} must be a non-empty string or null")
    secret = value.strip()
    match = _ENV_REFERENCE.fullmatch(secret)
    if match:
        variable = match.group(1)
        secret = os.environ.get(variable, "").strip()
        if not secret:
            if allow_missing:
                return None
            raise ValueError(f"{field_name} references missing environment variable {variable}")
    return secret


def _model_inputs(value: Any, *, field_name: str) -> tuple[InputKind, ...]:
    if value is None:
        return ("text",)
    if not isinstance(value, (list, tuple)) or not value:
        raise ValueError(f"{field_name} must be a non-empty list")
    result = tuple(str(item).strip().lower() for item in value)
    if any(not item for item in result):
        raise ValueError(f"{field_name} contains an empty input kind")
    if len(set(result)) != len(result):
        raise ValueError(f"{field_name} contains duplicate input kinds")
    unknown = sorted(set(result) - _INPUT_KINDS)
    if unknown:
        raise ValueError(f"{field_name} contains unsupported input kinds: {', '.join(unknown)}")
    if "text" not in result:
        raise ValueError(f"{field_name} must include text")
    return tuple(item for item in result)  # type: ignore[return-value]


def _reject_removed_protocol_fields(mapping: Mapping[str, Any], *, field_name: str) -> None:
    for removed in ("provider", "stream_usage"):
        if removed in mapping:
            raise ValueError(f"{field_name}.{removed} is unsupported; use api and remove obsolete fields")


def _model_api(mapping: Mapping[str, Any], *, field_name: str, default: str = "responses") -> Any:
    _reject_removed_protocol_fields(mapping, field_name=field_name)
    api = mapping.get("api", default)
    if not isinstance(api, str) or api not in {"responses", "chat_completions"}:
        raise ValueError(f"{field_name}.api must be responses or chat_completions")
    return api


def _model_reasoning_efforts(value: Any, *, field_name: str) -> tuple[str, ...]:
    if value is None:
        return ()
    if not isinstance(value, list) or any(
        not isinstance(item, str) or not item.strip() or item != item.strip() or item == "default"
        for item in value
    ):
        raise ValueError(f"{field_name} must be a list of non-empty strings excluding default")
    if len(set(value)) != len(value):
        raise ValueError(f"{field_name} contains duplicate reasoning efforts")
    unknown_rank = len(_REASONING_EFFORT_ORDER)
    return tuple(
        item for _, item in sorted(enumerate(value), key=lambda p: (_REASONING_EFFORT_RANK.get(p[1], unknown_rank), p[0]))
    )


def _model_context_window(value: Any, *, field_name: str) -> int:
    if value is None or isinstance(value, bool):
        return 0
    if isinstance(value, int):
        tokens = value
    elif isinstance(value, str):
        text = value.strip().lower().replace("_", "")
        if not text:
            return 0
        mult = 1_000 if text.endswith("k") else (1_000_000 if text.endswith("m") else 1)
        if mult > 1:
            text = text[:-1]
        try:
            scaled = float(text.strip()) * mult
            if not math.isfinite(scaled):
                raise ValueError("non-finite")
            tokens = int(scaled)
        except (ValueError, OverflowError):
            raise ValueError(f"{field_name} must be a token count like 128000, 128k or 1m") from None
    else:
        raise ValueError(f"{field_name} must be a token count like 128000, 128k or 1m")
    if tokens < 0:
        raise ValueError(f"{field_name} must not be negative")
    return tokens


def _sandbox_mode(value: Any) -> SandboxMode:
    if value is None:
        return "restricted"
    parsed = parse_sandbox_mode(value) if isinstance(value, str) else None
    if parsed is None:
        raise ValueError("sandbox.mode must be restricted or full-access")
    return parsed


def _sandbox_from_mapping(data: Mapping[str, Any], *, base_dir: Path) -> SandboxConfig:
    return SandboxConfig(
        workspace=_workspace_path(data.get("workspace"), base_dir=base_dir),
        bwrap_path=str(data.get("bwrap_path") or "bwrap"),
        mode=_sandbox_mode(data.get("mode")),
        timeout_seconds=(
            _as_positive_int(data["timeout_seconds"], field_name="sandbox.timeout_seconds", default=0)
            if data.get("timeout_seconds") is not None else None
        ),
        max_output_bytes=_as_positive_int(data.get("max_output_bytes"), field_name="sandbox.max_output_bytes", default=100_000),
        env_allowlist=_as_str_tuple(data.get("env_allowlist"), field_name="sandbox.env_allowlist"),
        env_set=_as_str_dict(data.get("env_set"), field_name="sandbox.env_set"),
        extra_read_only_mounts=_as_mounts(data.get("extra_read_only_mounts"), field_name="sandbox.extra_read_only_mounts", base_dir=base_dir),
        extra_read_write_mounts=_as_mounts(data.get("extra_read_write_mounts"), field_name="sandbox.extra_read_write_mounts", base_dir=base_dir),
    )


def _model_request_timeout(value: Any, *, field_name: str) -> float:
    if value is None:
        return DEFAULT_REQUEST_TIMEOUT
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{field_name} must be a positive number of seconds")
    number = float(value)
    if not (math.isfinite(number) and number > 0):
        raise ValueError(f"{field_name} must be a positive number of seconds")
    return number


__all__ = [
    "ConfigError",
    "DEFAULT_COMPACTION_THRESHOLD",
    "Settings",
    "default_skills_dir",
    "require_keybindings_outside_workspace",
    "require_outside_workspace",
    "resolve_config_path",
]
