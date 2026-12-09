"""YAML config loading."""
from __future__ import annotations

from pathlib import Path

import pytest
from langchain_openai import ChatOpenAI

from agent.bootstrap.config import Settings, require_keybindings_outside_workspace, resolve_config_path
from agent.cli.display import UiDisplayLimits
from agent.models.client import ResponsesChatOpenAI, build_chat_model
from agent.models.profile import ModelProfile

_MODEL_YAML = "llm:\n  default: local/test\n  models:\n    local:\n      models:\n        test: {}\n"


@pytest.mark.parametrize("value", [0, -1, 1.1, True, None, "0.6"])
def test_compaction_threshold_rejects_invalid_values(value: object) -> None:
    with pytest.raises(ValueError, match=r"agent\.compaction\.threshold"):
        Settings.from_mapping({"agent": {"compaction": {"threshold": value}}})


def test_legacy_compaction_threshold_is_rejected() -> None:
    with pytest.raises(ValueError, match="agent.compaction_threshold was removed"):
        Settings.from_mapping({"agent": {"compaction_threshold": 0.6}})


def test_compaction_config_defaults_and_loads() -> None:
    default = Settings.from_mapping({})
    assert default.compaction.threshold == 0.85
    assert default.compaction.model is None
    assert default.compaction.reasoning_effort is None
    assert default.compaction.max_summary_tokens == 6000

    loaded = Settings.from_mapping({
        "llm": {
            "default": "local/main",
            "models": {
                "local": {
                    "models": {
                        "main": {"reasoning_efforts": ["low", "high"]},
                        "fast": {"reasoning_efforts": ["low", "medium"]},
                    },
                },
            },
        },
        "agent": {
            "compaction": {
                "threshold": 0.6,
                "model": "local/fast",
                "reasoning_effort": "low",
                "max_summary_tokens": 4000,
            },
        },
    })
    assert loaded.compaction.threshold == 0.6
    assert loaded.compaction.model == "local/fast"
    assert loaded.compaction.reasoning_effort == "low"
    assert loaded.compaction.max_summary_tokens == 4000


def test_effective_compaction_fraction_does_not_hard_cap_at_default() -> None:
    """配置可高于默认 0.85；有效值是 min(模型默认, 配置)，不是固定 0.85 顶。"""
    high = Settings.from_mapping({"agent": {"compaction": {"threshold": 0.95}}})
    low = Settings.from_mapping({"agent": {"compaction": {"threshold": 0.6}}})
    assert high.effective_compaction_fraction() == 0.95
    assert high.effective_compaction_fraction(0.9) == 0.9
    assert high.effective_compaction_fraction(0.99) == 0.95
    assert low.effective_compaction_fraction(0.9) == 0.6
    assert low.effective_compaction_fraction(0.5) == 0.5


def test_redaction_replacements_load_and_reject_invalid() -> None:
    assert Settings.from_mapping({}).redaction_replacements == ()
    assert Settings.from_mapping({"redaction": {}}).redaction_replacements == ()
    loaded = Settings.from_mapping({"redaction": {"replacements": {"sk-XXXX": "密钥"}}})
    assert loaded.redaction_replacements == (("sk-XXXX", "密钥"),)
    with pytest.raises(ValueError, match="redaction.replacements"):
        Settings.from_mapping({"redaction": {"replacements": []}})
    with pytest.raises(ValueError, match="non-empty"):
        Settings.from_mapping({"redaction": {"replacements": {"": "密钥"}}})
    with pytest.raises(ValueError, match="unsupported"):
        Settings.from_mapping({"redaction": {"unknown": True}})


def test_load_defaults_when_missing(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("DEEP_AGENT_CONFIG", raising=False)
    settings = Settings.load(base_dir=tmp_path)
    assert settings.llm_model == "qwen3.5-plus"
    assert settings.sandbox.mode == "restricted"
    assert settings.sandbox.timeout_seconds is None
    assert settings.state_path is None
    assert settings.ui_timezone == "Asia/Shanghai"
    assert settings.ui_display_limits.tail_lines == 3
    assert settings.ui_display_limits.head_lines == 4


def test_secret_environment_references_and_web_tools_precedence(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("MODEL_API_KEY", "model-secret")
    monkeypatch.setenv("YAML_WEB_TOOLS_KEY", "yaml-secret")
    monkeypatch.delenv("DEEPSEEK_API_KEY", raising=False)
    data = {
        "llm": {"default": "local/test", "models": {"local": {
            "api_key": "${MODEL_API_KEY}", "models": {"test": {}},
        }}},

    }
    data["llm"]["models"]["deepseek"] = {"api_key": "${YAML_WEB_TOOLS_KEY}", "models": {"flash": {}}}
    settings = Settings.from_mapping(data)
    assert settings.llm_api_key == "model-secret"
    assert settings.resolved_deepseek_api_key == "yaml-secret"
    monkeypatch.setenv("DEEPSEEK_API_KEY", "env-secret")
    assert Settings.from_mapping(data).resolved_deepseek_api_key == "yaml-secret"


def test_missing_secret_reference_reports_field_without_value(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("MISSING_API_KEY", raising=False)
    monkeypatch.delenv("DEEPSEEK_API_KEY", raising=False)
    with pytest.raises(ValueError, match="web_tools.api_key was removed"):
        Settings.from_mapping({"web_tools": {"api_key": "${MISSING_API_KEY}"}})
    with pytest.raises(ValueError, match="llm.models.local.models.test.api_key references missing environment variable MISSING_API_KEY"):
        Settings.from_mapping({"llm": {"default": "local/test", "models": {
            "local": {"api_key": "${MISSING_API_KEY}", "models": {"test": {}}},
        }}})


def test_ui_timezone_can_be_configured_and_invalid_names_fail(tmp_path: Path) -> None:
    settings = Settings.from_mapping({"ui": {"timezone": "Asia/Tokyo"}})
    assert settings.ui_timezone == "Asia/Tokyo"
    for value in ("Mars/Olympus", "", 42):
        with pytest.raises(ValueError, match="ui.timezone"):
            Settings.from_mapping({"ui": {"timezone": value}})

    path = tmp_path / "config.yaml"
    path.write_text(_MODEL_YAML + "ui:\n  timezone: Mars/Olympus\n", encoding="utf-8")
    with pytest.raises(ValueError, match="ui.timezone"):
        Settings.load(path)


def test_tail_lines_can_be_configured(tmp_path: Path) -> None:
    path = tmp_path / "config.yaml"
    path.write_text(_MODEL_YAML + "ui:\n  tail_lines: 3\n", encoding="utf-8")
    assert Settings.load(path).ui_display_limits.tail_lines == 3


def test_companion_paths_resolve_relative_to_config_and_allow_partial_overrides(
    tmp_path: Path,
) -> None:
    path = tmp_path / "config.yaml"
    path.write_text(
        _MODEL_YAML
        + "companion:\n"
        + "  persona_prompt: prompts/persona.md\n"
        + "  chat_prompt: prompts/chat.md\n"
        + "  rpc_timeout_seconds: 2\n"
        + "  question_timeout_seconds: 70\n"
        + "  source_read_lines: 150\n",
        encoding="utf-8",
    )
    config = Settings.load(path).companion
    assert config.persona_prompt == tmp_path / "prompts/persona.md"
    assert config.chat_prompt == tmp_path / "prompts/chat.md"
    assert (config.rpc_timeout_seconds, config.question_timeout_seconds, config.source_read_lines) == (2, 70, 150)
    with pytest.raises(ValueError, match="companion.persona_prompt"):
        Settings.from_mapping({"companion": {"persona_prompt": True}})


@pytest.mark.parametrize("value", [0, -1, True, False, 3.5, "5", None])
def test_tail_lines_rejects_invalid_values(value: object) -> None:
    with pytest.raises(ValueError, match="ui.tail_lines must be a positive integer"):
        Settings.from_mapping({"ui": {"tail_lines": value}})


def test_all_ui_display_limits_are_loaded_and_validated() -> None:
    values = {name: 2 for name in UiDisplayLimits.__dataclass_fields__}
    configured = Settings.from_mapping({"ui": values}).ui_display_limits
    assert all(getattr(configured, name) == value for name, value in values.items())
    for name in values:
        for invalid in (0, -1, True, None, "2", 2.5):
            with pytest.raises(ValueError, match=f"ui.{name}"):
                Settings.from_mapping({"ui": {name: invalid}})
    assert Settings.from_mapping({"ui": {"head_lines": 1}}).ui_display_limits.head_lines == 1


def test_removed_protected_paths_fail_with_migration_message() -> None:
    with pytest.raises(ValueError, match="move skills to"):
        Settings.from_mapping({"sandbox": {"protected_workspace_paths": ["skills"]}})


def test_default_config_is_in_home_and_project_config_is_ignored(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    home = tmp_path / "home"
    config_dir = home / ".deep-agent"
    config_dir.mkdir(parents=True)
    home_config = config_dir / "config.yaml"
    home_config.write_text(
        "llm:\n  default: local/home\n  models:\n    local:\n      models:\n        home:\n          model: from-home\n",
        encoding="utf-8",
    )
    project = tmp_path / "project"
    project.mkdir()
    (project / "config.yaml").write_text(
        "llm:\n  default: local/project\n  models:\n    local:\n      models:\n        project:\n          model: from-project\n",
        encoding="utf-8",
    )
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.delenv("DEEP_AGENT_CONFIG", raising=False)
    monkeypatch.chdir(project)

    settings = Settings.load()
    assert settings.llm_model == "from-home"
    assert settings.source_path == home_config.resolve()
    home_config.unlink()
    assert Settings.load().source_path is None
    assert Settings.load().llm_model == "qwen3.5-plus"


def test_runtime_config_paths_must_be_outside_workspace(tmp_path: Path) -> None:
    workspace = tmp_path / "project"
    workspace.mkdir()
    local_config = workspace / "config.yaml"
    local_config.write_text(_MODEL_YAML + f"sandbox:\n  workspace: {workspace}\n", encoding="utf-8")
    with pytest.raises(ValueError, match="config file must be outside workspace"):
        Settings.load(local_config)

    external = tmp_path / "config.yaml"
    external.write_text(
        _MODEL_YAML + f"sandbox:\n  workspace: {workspace}\npaths:\n  config_dir: {workspace / 'keys'}\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="keybindings directory must be outside workspace"):
        Settings.load(external)
    with pytest.raises(ValueError, match="keybindings directory must be outside workspace"):
        require_keybindings_outside_workspace(workspace / "keys", workspace)
    require_keybindings_outside_workspace(tmp_path / "keys", workspace)


def test_keybindings_symlink_into_workspace_is_rejected(tmp_path: Path) -> None:
    workspace = tmp_path / "project"
    workspace.mkdir()
    keybindings = workspace / "keybindings.json"
    keybindings.write_text("{}\n", encoding="utf-8")
    external_dir = tmp_path / "keys"
    external_dir.mkdir()
    (external_dir / "keybindings.json").symlink_to(keybindings)
    config = tmp_path / "config.yaml"
    config.write_text(
        _MODEL_YAML + f"sandbox:\n  workspace: {workspace}\npaths:\n  config_dir: {external_dir}\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="keybindings file must be outside workspace"):
        Settings.load(config)


def test_config_symlink_into_workspace_is_rejected(tmp_path: Path) -> None:
    workspace = tmp_path / "project"
    workspace.mkdir()
    local_config = workspace / "config.yaml"
    local_config.write_text(_MODEL_YAML + f"sandbox:\n  workspace: {workspace}\n", encoding="utf-8")
    external_link = tmp_path / "config.yaml"
    external_link.symlink_to(local_config)
    with pytest.raises(ValueError, match="config file must be outside workspace"):
        Settings.load(external_link)


def test_home_as_workspace_rejects_home_config(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    config_dir = tmp_path / ".deep-agent"
    config_dir.mkdir()
    (config_dir / "config.yaml").write_text(_MODEL_YAML, encoding="utf-8")
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.delenv("DEEP_AGENT_CONFIG", raising=False)
    monkeypatch.chdir(tmp_path)
    with pytest.raises(ValueError, match="config file must be outside workspace"):
        Settings.load()


def test_load_config_yaml(tmp_path: Path) -> None:
    path = tmp_path / "config.yaml"
    path.write_text(
        """
agent:
  instructions: |
    优先使用中文回答。
llm:
  default: local/demo
  models:
    local:
      api_key: secret
      base_url: http://example.test/v1
      models:
        demo:
          model: demo-model
sandbox:
  workspace: work
  mode: full-access
  timeout_seconds: 30
  max_output_bytes: 2048
  env_allowlist:
    - JAVA_HOME
  env_set:
    APP_ENV: test
  extra_read_only_mounts:
    - source: mounts/ro
      destination: /opt/ro
paths:
  state_path: state/agent.sqlite3
  config_dir: conf
""",
        encoding="utf-8",
    )
    (tmp_path / "work").mkdir()
    (tmp_path / "mounts" / "ro").mkdir(parents=True)

    settings = Settings.load(path)
    assert settings.llm_default == "local/demo"
    assert settings.agent_instructions == "优先使用中文回答。\n"
    assert settings.llm_model == "demo-model"
    assert settings.llm_api_key == "secret"
    assert settings.llm_base_url == "http://example.test/v1"
    assert len(settings.llm_profiles) == 1
    assert settings.active_profile.id == "local/demo"
    assert settings.active_profile.input == ("text",)
    assert settings.sandbox.workspace == (tmp_path / "work").resolve()
    assert settings.sandbox.mode == "full-access"
    assert settings.sandbox.timeout_seconds == 30
    assert settings.sandbox.max_output_bytes == 2048
    assert settings.sandbox.env_allowlist == ("JAVA_HOME",)
    assert settings.sandbox.env_set == {"APP_ENV": "test"}
    assert settings.sandbox.extra_read_only_mounts[0].destination == "/opt/ro"
    assert settings.state_path == (tmp_path / "state" / "agent.sqlite3").resolve()
    assert settings.config_dir == (tmp_path / "conf").resolve()
    assert settings.source_path == path.resolve()


def test_optional_mount_is_skipped_when_source_is_missing(tmp_path: Path) -> None:
    present = tmp_path / "present"
    present.mkdir()
    config = tmp_path / "config.yaml"
    config.write_text(
        _MODEL_YAML
        + f"""
sandbox:
  extra_read_only_mounts:
    - source: {present}
      destination: /opt/present
      optional: true
    - source: {tmp_path / "missing"}
      destination: /opt/missing
      optional: true
    - source: {tmp_path / "required-missing"}
      destination: /opt/required
""",
        encoding="utf-8",
    )
    mounts = Settings.load(config).sandbox.extra_read_only_mounts
    assert [(mount.destination, mount.optional) for mount in mounts] == [
        ("/opt/present", True),
        ("/opt/required", False),
    ]
    assert mounts[0].dev_bind is False


def test_dev_bind_mount_from_config(tmp_path: Path) -> None:
    path = tmp_path / "config.yaml"
    path.write_text(
        _MODEL_YAML
        + """
sandbox:
  workspace: work
  extra_read_write_mounts:
    - source: /dev
      destination: /dev
      dev_bind: true
""",
        encoding="utf-8",
    )
    (tmp_path / "work").mkdir()
    mount = Settings.load(path).sandbox.extra_read_write_mounts[0]
    assert mount.source == Path("/dev")
    assert mount.destination == "/dev"
    assert mount.dev_bind is True


def test_dev_bind_on_read_only_mounts_from_config(tmp_path: Path) -> None:
    path = tmp_path / "config.yaml"
    path.write_text(
        _MODEL_YAML
        + """
sandbox:
  extra_read_only_mounts:
    - source: /dev
      destination: /dev
      dev_bind: true
""",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="cannot be true"):
        Settings.load(path)


def test_sandbox_timeout_is_optional_and_must_be_positive(tmp_path: Path) -> None:
    config = tmp_path / "config.yaml"
    config.write_text(_MODEL_YAML + "sandbox:\n  timeout_seconds: null\n", encoding="utf-8")
    assert Settings.load(config).sandbox.timeout_seconds is None
    config.write_text(_MODEL_YAML + "sandbox:\n  timeout_seconds: 0\n", encoding="utf-8")
    with pytest.raises(ValueError, match="sandbox.timeout_seconds must be positive"):
        Settings.load(config)


def test_deep_agent_config_env_override(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    path = tmp_path / "custom.yaml"
    path.write_text(
        "llm:\n  default: local/env\n  models:\n    local:\n      models:\n        env:\n          model: from-env\n",
        encoding="utf-8",
    )
    monkeypatch.setenv("DEEP_AGENT_CONFIG", str(path))
    settings = Settings.load(base_dir=tmp_path / "other")
    assert settings.llm_model == "from-env"
    assert resolve_config_path(base_dir=tmp_path / "other") == path.resolve()


def test_agent_instructions_rejects_non_text(tmp_path: Path) -> None:
    path = tmp_path / "config.yaml"
    path.write_text(_MODEL_YAML + "agent:\n  instructions: [not, text]\n", encoding="utf-8")
    with pytest.raises(ValueError, match="agent.instructions"):
        Settings.load(path)


def test_workspace_dot_follows_cwd(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    project = tmp_path / "project"
    project.mkdir()
    cfg_dir = tmp_path / "cfg"
    cfg_dir.mkdir()
    path = cfg_dir / "config.yaml"
    path.write_text(_MODEL_YAML + "sandbox:\n  workspace: .\n", encoding="utf-8")
    monkeypatch.chdir(project)
    settings = Settings.load(path)
    assert settings.sandbox.workspace == project.resolve()


def test_workspace_relative_resolves_against_config_dir(tmp_path: Path) -> None:
    work = tmp_path / "work"
    work.mkdir()
    path = tmp_path / "config.yaml"
    path.write_text(_MODEL_YAML + "sandbox:\n  workspace: work\n", encoding="utf-8")
    settings = Settings.load(path)
    assert settings.sandbox.workspace == work.resolve()


def test_multi_model_catalog_and_prefix(tmp_path: Path) -> None:
    path = tmp_path / "config.yaml"
    path.write_text(
        """
llm:
  default: local/qwen-plus
  models:
    local:
      api_key: a
      base_url: http://a.test/v1
      models:
        qwen-plus:
          model: qwen3.5-plus
        qwen-fast:
          model: qwen-turbo
          api_key: b
          base_url: http://b.test/v1
""",
        encoding="utf-8",
    )
    settings = Settings.load(path)
    assert settings.llm_default == "local/qwen-plus"
    assert [item.id for item in settings.llm_profiles] == ["local/qwen-plus", "local/qwen-fast"]
    assert settings.get_profile("local/qwen-f").id == "local/qwen-fast"
    with pytest.raises(KeyError, match="Ambiguous"):
        settings.get_profile("local/qwen")
    with pytest.raises(KeyError, match="Unknown"):
        settings.get_profile("missing")


def test_grouped_models_inherit_source_settings_and_reject_old_ids() -> None:
    settings = Settings.from_mapping({"llm": {
        "default": "token-plan/auto",
        "models": {
            "local": {"base_url": "http://local/v1", "models": {
                "qwen-plus": {"model": "qwen3.5-plus"},
                "qwen3.8-max": {},
            }},
            "token-plan": {
                "api_key": "secret", "base_url": "https://plan/v1",
                "api": "chat_completions",
                "context_window": "1m", "models": {
                    "auto": {"input": ["text"]},
                    "qwen3.8-max": {"input": ["text", "image"], "context_window": "128k"},
                },
            },
        },
    }})
    assert settings.active_profile.id == "token-plan/auto"
    assert settings.active_profile.model == "auto"
    assert settings.active_profile.api == "chat_completions"
    assert settings.active_profile.context_window == 1_000_000
    assert not hasattr(settings.active_profile, "stream_usage")
    assert settings.get_profile("token-plan/qwen3.8-max").context_window == 128_000
    for old_id in ("token-plan-auto", "qwen-plus", "qwen3.8-max", "token-plan-qwen3.8-max"):
        with pytest.raises(KeyError, match="Unknown"):
            settings.get_profile(old_id)


@pytest.mark.parametrize("llm", [
    {"model": "qwen3.5-plus"},
    {"default": "qwen-plus", "models": {"qwen-plus": {"model": "qwen3.5-plus"}}},
    {"default": "local/test", "api_key": "old", "models": {"local": {"models": {"test": {}}}}},
])
def test_old_model_config_is_rejected(llm: dict[str, object]) -> None:
    with pytest.raises(ValueError, match=r"llm\.(model|models|api_key)"):
        Settings.from_mapping({"llm": llm})


def test_config_file_requires_grouped_models(tmp_path: Path) -> None:
    path = tmp_path / "config.yaml"
    path.write_text("{}\n", encoding="utf-8")
    with pytest.raises(ValueError, match="llm.models must define grouped"):
        Settings.load(path)


@pytest.mark.parametrize("default", [None, "", "token-plan/missing", "missing/auto", 123])
def test_grouped_models_require_a_valid_explicit_default(default: object) -> None:
    with pytest.raises(ValueError, match="llm.default"):
        Settings.from_mapping({"llm": {"default": default, "models": {
            "token-plan": {"models": {"auto": {}}},
        }}})


def test_grouped_model_errors_include_field_and_config_path(tmp_path: Path) -> None:
    config = tmp_path / "config.yaml"
    config.write_text("llm:\n  default: token-plan/auto\n  models:\n    token-plan:\n      models:\n        auto:\n          context_window: huge\n", encoding="utf-8")
    with pytest.raises(ValueError, match=r"config.yaml: llm.models.token-plan.models.auto.context_window"):
        Settings.load(config)


def test_grouped_models_reject_non_string_connection_settings() -> None:
    with pytest.raises(ValueError, match=r"llm.models.token-plan.models.auto.api_key"):
        Settings.from_mapping({"llm": {
            "default": "token-plan/auto",
            "models": {"token-plan": {"api_key": ["bad"], "models": {"auto": {}}}},
        }})


def test_yaml_syntax_error_reports_location_without_source_text(tmp_path: Path) -> None:
    config = tmp_path / "config.yaml"
    config.write_text("llm:\n  models: [secret: value\n", encoding="utf-8")
    with pytest.raises(ValueError, match=r"config.yaml: invalid YAML syntax at line") as error:
        Settings.load(config)
    assert "secret" not in str(error.value)


def test_model_input_capabilities(tmp_path: Path) -> None:
    path = tmp_path / "config.yaml"
    path.write_text(
        "llm:\n  default: local/vision\n  models:\n    local:\n      models:\n        vision:\n          model: qwen\n          input: [text, image]\n",
        encoding="utf-8",
    )
    profile = Settings.load(path).active_profile
    assert profile.input == ("text", "image")
    assert profile.supports_input("image")


def test_context_window_accepts_counts_and_shorthand(tmp_path: Path) -> None:
    path = tmp_path / "config.yaml"
    path.write_text(
        """
llm:
  default: local/exact
  models:
    local:
      context_window: 32k
      models:
        exact:
          model: qwen3.5-plus
          context_window: 1000000
        shorthand:
          model: qwen-turbo
          context_window: 128k
        fractional:
          model: qwen-max
          context_window: 1.5m
        inherited:
          model: qwen-flash
""",
        encoding="utf-8",
    )
    windows = {item.id: item.context_window for item in Settings.load(path).llm_profiles}
    assert windows == {
        "local/exact": 1_000_000,
        "local/shorthand": 128_000,
        "local/fractional": 1_500_000,
        "local/inherited": 32_000,
    }


def test_context_window_rejects_nonsense(tmp_path: Path) -> None:
    path = tmp_path / "config.yaml"
    path.write_text(
        "llm:\n  default: local/broken\n  models:\n    local:\n      models:\n        broken:\n          model: qwen\n          context_window: huge\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="context_window"):
        Settings.load(path)


def test_api_selects_compatible_chatopenai_and_rejects_unknown(tmp_path: Path) -> None:
    path = tmp_path / "config.yaml"
    path.write_text(
        "llm:\n  default: gateway/compatible\n  models:\n    gateway:\n      api: chat_completions\n      models:\n        compatible:\n          model: local\n",
        encoding="utf-8",
    )
    model = build_chat_model(Settings.load(path).active_profile)
    assert isinstance(model, ChatOpenAI)
    assert model.use_responses_api is False
    path.write_text("llm:\n  default: gateway/compatible\n  models:\n    gateway:\n      api: unknown\n      models:\n        compatible: {}\n", encoding="utf-8")
    with pytest.raises(ValueError, match="api"):
        Settings.load(path)
    assert isinstance(build_chat_model(Settings().active_profile), ResponsesChatOpenAI)


def test_model_source_is_loaded_for_display(tmp_path: Path) -> None:
    path = tmp_path / "config.yaml"
    path.write_text(
        "llm:\n  default: token-plan/qwen3.6-flash\n  models:\n    token-plan:\n      models:\n        qwen3.6-flash: {}\n",
        encoding="utf-8",
    )
    assert Settings.load(path).active_profile.source == "token-plan"


def test_chat_completions_always_requests_stream_usage(tmp_path: Path) -> None:
    path = tmp_path / "config.yaml"
    path.write_text(
        "llm:\n  default: plan/auto\n  models:\n"
        "    plan:\n      api: chat_completions\n      models:\n        auto: {}\n"
        "    local:\n      api: chat_completions\n      models:\n        qwen3.6-flash: {}\n",
        encoding="utf-8",
    )
    settings = Settings.load(path)
    assert build_chat_model(settings.get_profile("plan/auto")).stream_usage is True
    assert build_chat_model(settings.get_profile("local/qwen3.6-flash")).stream_usage is True


@pytest.mark.parametrize("value,match", [
    ("[]", "non-empty"),
    ("[image]", "include text"),
    ("[text, text]", "duplicate"),
    ("[text, audio]", "unsupported"),
])
def test_invalid_model_inputs(tmp_path: Path, value: str, match: str) -> None:
    path = tmp_path / "config.yaml"
    path.write_text(
        f"llm:\n  default: local/bad\n  models:\n    local:\n      models:\n        bad:\n          model: qwen\n          input: {value}\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match=match):
        Settings.load(path)


def test_invalid_default_model_raises(tmp_path: Path) -> None:
    path = tmp_path / "config.yaml"
    path.write_text(
        """
llm:
  default: local/nope
  models:
    local:
      models:
        only:
          model: m
""",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="llm.default"):
        Settings.load(path)


def test_invalid_sandbox_mode_raises(tmp_path: Path) -> None:
    path = tmp_path / "config.yaml"
    path.write_text(_MODEL_YAML + "sandbox:\n  mode: maybe\n", encoding="utf-8")
    with pytest.raises(ValueError, match="sandbox.mode"):
        Settings.load(path)


def test_removed_sandbox_dev_raises(tmp_path: Path) -> None:
    path = tmp_path / "config.yaml"
    path.write_text(_MODEL_YAML + "sandbox:\n  dev: host\n", encoding="utf-8")
    with pytest.raises(ValueError, match="sandbox.dev was removed"):
        Settings.load(path)


def test_removed_allow_unsandboxed_raises(tmp_path: Path) -> None:
    path = tmp_path / "config.yaml"
    path.write_text(_MODEL_YAML + "sandbox:\n  allow_unsandboxed: true\n", encoding="utf-8")
    with pytest.raises(ValueError, match="allow_unsandboxed was removed"):
        Settings.load(path)


def test_reasoning_efforts_inherit_replace_and_clear() -> None:
    settings = Settings.from_mapping({"llm": {"default": "local/inherit", "models": {
        "local": {"reasoning_efforts": ["none", "low", "high"], "models": {
            "inherit": {}, "override": {"reasoning_efforts": ["high", "max"]},
            "empty": {"reasoning_efforts": []}, "null": {"reasoning_efforts": None},
        }}, "other": {"models": {"plain": {}}},
    }}})
    assert settings.get_profile("local/inherit").reasoning_efforts == ("none", "low", "high")
    assert settings.get_profile("local/override").reasoning_efforts == ("high", "max")
    for name in ("local/empty", "local/null", "other/plain"):
        assert settings.get_profile(name).reasoning_efforts == ()


def test_reasoning_efforts_sorted_low_to_high() -> None:
    settings = Settings.from_mapping({"llm": {"default": "local/a", "models": {
        "local": {"models": {
            "a": {"reasoning_efforts": ["max", "none", "high"]},
            "b": {"reasoning_efforts": ["xhigh", "minimal", "medium", "low"]},
            "c": {"reasoning_efforts": ["high", "custom-b", "low", "custom-a"]},
        }},
    }}})
    assert settings.get_profile("local/a").reasoning_efforts == ("none", "high", "max")
    assert settings.get_profile("local/b").reasoning_efforts == ("minimal", "low", "medium", "xhigh")
    assert settings.get_profile("local/c").reasoning_efforts == ("low", "high", "custom-b", "custom-a")


@pytest.mark.parametrize("value", ["low", True, [""], [1], ["default"], ["low", "low"], [" low "]])
def test_invalid_reasoning_efforts(value) -> None:
    with pytest.raises(ValueError, match="reasoning_efforts"):
        Settings.from_mapping({"llm": {"default": "local/test", "models": {
            "local": {"models": {"test": {"reasoning_efforts": value}}},
        }}})


def test_invalid_group_efforts_are_checked_even_when_model_overrides() -> None:
    with pytest.raises(ValueError, match="llm.models.local.reasoning_efforts"):
        Settings.from_mapping({"llm": {"default": "local/test", "models": {
            "local": {"reasoning_efforts": "low", "models": {"test": {"reasoning_efforts": []}}},
        }}})


def test_headers_inherit_replace_and_clear() -> None:
    settings = Settings.from_mapping({"llm": {"default": "local/inherit", "models": {
        "local": {
            "headers": {"User-Agent": "deep-agent/1", "x-opencode-session": "{session_id}"},
            "models": {
                "inherit": {},
                "override": {"headers": {"User-Agent": "custom/2", "X-Trace": 7}},
                "empty": {"headers": {}},
                "null": {"headers": None},
            },
        },
        "other": {"models": {"plain": {}}},
    }}})
    assert settings.get_profile("local/inherit").headers == (
        ("User-Agent", "deep-agent/1"), ("x-opencode-session", "{session_id}"),
    )
    assert settings.get_profile("local/override").headers == (
        ("User-Agent", "custom/2"), ("X-Trace", "7"),
    )
    for name in ("local/empty", "local/null", "other/plain"):
        assert settings.get_profile(name).headers == ()


@pytest.mark.parametrize("value", ["X: y", ["X"], 1])
def test_invalid_headers_are_rejected(value) -> None:
    with pytest.raises(ValueError, match="headers must be a mapping"):
        Settings.from_mapping({"llm": {"default": "local/test", "models": {
            "local": {"headers": value, "models": {"test": {}}},
        }}})


@pytest.mark.parametrize("value,match", [
    ({"": "v"}, "header names"),
    ({" padded": "v"}, "header names"),
    ({"bad name": "v"}, "valid HTTP header name"),
    ({"X-Test": "line\nbreak"}, "newlines"),
    ({"X-Test": {"nested": 1}}, "must be a string"),
    ({"X-Test": "ok", "x-test": "dup"}, "duplicate header"),
])
def test_invalid_header_entries_are_rejected(value, match) -> None:
    with pytest.raises(ValueError, match=match):
        Settings.from_mapping({"llm": {"default": "local/test", "models": {
            "local": {"models": {"test": {"headers": value}}},
        }}})


def test_headers_are_not_a_top_level_llm_field() -> None:
    with pytest.raises(ValueError, match="llm.headers is unsupported"):
        Settings.from_mapping({"llm": {
            "default": "local/test", "headers": {"X-Test": "v"},
            "models": {"local": {"models": {"test": {}}}},
        }})


def test_profile_resolves_session_header_placeholder() -> None:
    profile = ModelProfile("local/test", "test", headers={
        "User-Agent": "deep-agent/1", "x-opencode-session": "{session_id}",
    })
    assert profile.has_session_headers is True
    assert profile.resolved_headers("session-a") == {
        "User-Agent": "deep-agent/1", "x-opencode-session": "session-a",
    }
    # No identity yet: the session-dependent header is not sent empty or literal.
    assert profile.resolved_headers(None) == {"User-Agent": "deep-agent/1"}
    assert ModelProfile("local/plain", "test").has_session_headers is False


@pytest.mark.parametrize("api", ["responses", "chat_completions"])
def test_build_chat_model_passes_resolved_headers_to_both_clients(api: str) -> None:
    profile = ModelProfile(
        "local/test", "test", api=api,
        headers={"User-Agent": "deep-agent/1", "x-opencode-session": "{session_id}"},
    )
    expected = {"User-Agent": "deep-agent/1", "x-opencode-session": "session-a"}
    model = build_chat_model(profile, session_id="session-a")
    assert model.default_headers == expected
    sync = getattr(model.root_client, "_target", model.root_client)
    asynchronous = getattr(model.root_async_client, "_target", model.root_async_client)
    assert sync._custom_headers == expected
    assert asynchronous._custom_headers == expected


@pytest.mark.parametrize("api", ["responses", "chat_completions"])
def test_api_inheritance_and_model_override(api):
    settings = Settings.from_mapping({"llm": {"default": "source/a", "models": {"source": {
        "api": api, "models": {"a": {}, "b": {"api": "chat_completions"}},
    }}}})
    assert settings.get_profile("source/a").api == api
    assert settings.get_profile("source/b").api == "chat_completions"
    assert not hasattr(settings.active_profile, "provider")
    assert not hasattr(settings.active_profile, "stream_usage")


@pytest.mark.parametrize("value", ["auto", None, {}])
@pytest.mark.parametrize("level", ["source", "model"])
def test_invalid_api_is_rejected(value, level):
    source = {"models": {"a": {}}}
    target = source if level == "source" else source["models"]["a"]
    target["api"] = value
    with pytest.raises(ValueError, match="api"):
        Settings.from_mapping({"llm": {"default": "source/a", "models": {"source": source}}})


@pytest.mark.parametrize("field,value", [
    ("provider", "qwen-responses"), ("provider", "openai-compatible"),
    ("stream_usage", True), ("stream_usage", False),
])
@pytest.mark.parametrize("level", ["llm", "source", "model"])
@pytest.mark.parametrize("explicit_api", [False, True])
def test_removed_protocol_fields_are_rejected(field, value, level, explicit_api):
    source = {"models": {"a": {}}}
    llm = {"default": "source/a", "models": {"source": source}}
    target = llm if level == "llm" else source if level == "source" else source["models"]["a"]
    target[field] = value
    if explicit_api:
        target["api"] = "responses"
    with pytest.raises(ValueError, match=rf"{field} is unsupported"):
        Settings.from_mapping({"llm": llm})


def test_api_loading_does_not_rewrite_config_file(tmp_path):
    path = tmp_path / "config.yaml"
    original = 'llm:\n  default: s/m\n  models:\n    s:\n      api: responses\n      models:\n        m: {}\n'
    path.write_text(original)
    assert Settings.load(path).active_profile.api == "responses"
    assert path.read_text() == original


def test_removed_fields_error_does_not_rewrite_config_file(tmp_path):
    path = tmp_path / "config.yaml"
    original = 'llm:\n  default: s/m\n  models:\n    s:\n      provider: qwen-responses\n      models:\n        m: {}\n'
    path.write_text(original)
    with pytest.raises(ValueError, match="provider is unsupported"):
        Settings.load(path)
    assert path.read_text() == original


@pytest.mark.parametrize("value", [-1, True, False, 1.5, "5"])
def test_model_max_retries_rejects_invalid_values(value):
    with pytest.raises(ValueError, match="max_retries"):
        Settings.from_mapping({"llm": {"default": "local/test", "models": {
            "local": {"max_retries": value, "models": {"test": {}}},
        }}})


@pytest.mark.parametrize("value", [-1, True, False, "120", float("nan"), float("inf")])
def test_stream_chunk_timeout_rejects_invalid_values(value):
    with pytest.raises(ValueError, match="stream_chunk_timeout"):
        Settings.from_mapping({"llm": {"default": "local/test", "models": {
            "local": {"stream_chunk_timeout": value, "models": {"test": {}}},
        }}})


def test_stream_chunk_timeout_is_not_a_top_level_llm_field():
    with pytest.raises(ValueError, match="llm.stream_chunk_timeout is unsupported"):
        Settings.from_mapping({"llm": {
            "default": "local/test", "stream_chunk_timeout": 30,
            "models": {"local": {"models": {"test": {}}}},
        }})


def test_stream_chunk_timeout_defaults_inheritance_and_override():
    from agent.models.profile import DEFAULT_STREAM_CHUNK_TIMEOUT

    assert Settings().active_profile.stream_chunk_timeout == DEFAULT_STREAM_CHUNK_TIMEOUT
    settings = Settings.from_mapping({"llm": {"default": "local/a", "models": {
        "local": {"stream_chunk_timeout": 30, "models": {
            "a": {}, "b": {"stream_chunk_timeout": 0}, "c": {"stream_chunk_timeout": 12.5},
        }},
    }}})
    assert settings.get_profile("local/a").stream_chunk_timeout == 30.0
    assert settings.get_profile("local/b").stream_chunk_timeout == 0.0
    assert settings.get_profile("local/c").stream_chunk_timeout == 12.5
    disabled = build_chat_model(settings.get_profile("local/b"))
    assert disabled.stream_chunk_timeout == 0.0


@pytest.mark.parametrize("value", [0, -1, True, False, "60", float("nan"), float("inf")])
def test_request_timeout_rejects_invalid_values(value):
    with pytest.raises(ValueError, match="llm.timeout"):
        Settings.from_mapping({"llm": {
            "default": "local/test", "timeout": value,
            "models": {"local": {"models": {"test": {}}}},
        }})


@pytest.mark.parametrize("placed", ["source", "model"])
def test_request_timeout_is_not_per_model(placed):
    source = {"models": {"test": {}}}
    if placed == "source":
        source["timeout"] = 30
    else:
        source["models"]["test"]["timeout"] = 30
    with pytest.raises(ValueError, match="set llm.timeout once"):
        Settings.from_mapping({"llm": {"default": "local/test", "models": {"local": source}}})


def test_request_timeout_is_shared_by_every_model():
    from agent.bootstrap.config import DEFAULT_REQUEST_TIMEOUT

    assert Settings().request_timeout == DEFAULT_REQUEST_TIMEOUT == 60.0
    settings = Settings.from_mapping({"llm": {
        "default": "local/a", "timeout": 45,
        "models": {"local": {"models": {"a": {}, "b": {}}}},
    }})
    assert settings.request_timeout == 45.0
    assert "timeout" not in settings.get_profile("local/a").__dataclass_fields__
    for profile in settings.list_profiles():
        model = build_chat_model(profile, timeout=settings.request_timeout)
        client = getattr(model.root_client, "_target", model.root_client)
        assert model.request_timeout == client.timeout == 45.0
    unset = build_chat_model(settings.get_profile("local/b"))
    assert unset.request_timeout == 60.0


def test_model_retry_defaults_inheritance_and_override():
    assert Settings().active_profile.max_retries == 5
    settings = Settings.from_mapping({"llm": {"default": "local/a", "models": {
        "local": {"max_retries": 3, "models": {"a": {}, "b": {"max_retries": 0}}},
    }}})
    assert settings.get_profile("local/a").max_retries == 3
    profile = settings.get_profile("local/b")
    assert profile.max_retries == 0
    model = build_chat_model(profile)
    assert model.max_retries == model.root_client.max_retries == model.root_async_client.max_retries == 0


def test_mount_modes_reject_empty_unknown_and_duplicate_values(tmp_path: Path) -> None:
    present = tmp_path / "present"
    present.mkdir()
    config = tmp_path / "config.yaml"
    config.write_text(
        _MODEL_YAML
        + f"""
sandbox:
  extra_read_write_mounts:
    - source: {present}
      destination: /opt/present
      modes: []
""",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="modes"):
        Settings.load(config)
    config.write_text(
        _MODEL_YAML
        + f"""
sandbox:
  extra_read_write_mounts:
    - source: {present}
      destination: /opt/present
      modes: [restricted, restricted]
""",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="duplicate"):
        Settings.load(config)
    config.write_text(
        _MODEL_YAML
        + f"""
sandbox:
  extra_read_only_mounts:
    - source: {present}
      destination: /opt/present
      modes: [full-access]
""",
        encoding="utf-8",
    )
    mount = Settings.load(config).sandbox.extra_read_only_mounts[0]
    assert mount.modes == ("full-access",)


def test_shipped_template_is_restricted_and_scopes_host_dev() -> None:
    import yaml
    from importlib.resources import files

    data = yaml.safe_load(files("agent").joinpath("config.example.yaml").read_text(encoding="utf-8"))
    sandbox = data["sandbox"]
    assert sandbox["mode"] == "restricted"
    dev = sandbox["extra_read_write_mounts"][0]
    assert dev["source"] == "/dev" and dev["dev_bind"] is True
    assert dev["modes"] == ["full-access"]


def test_hidden_tools_default_and_yaml_loading(tmp_path):
    assert Settings().hidden_tools == ()
    assert Settings.from_mapping({}).hidden_tools == ()
    path = tmp_path / "config.yaml"
    path.write_text(_MODEL_YAML + "tools:\n  hidden: [request_human_input, ls]\n")
    assert Settings.load(path).hidden_tools == ("request_human_input", "ls")


@pytest.mark.parametrize("value", [None, "request_human_input", [None], [1], [""], ["   "], {}])
def test_hidden_tools_rejects_invalid_lists(value):
    with pytest.raises(ValueError, match="tools.hidden"):
        Settings.from_mapping({"tools": {"hidden": value}})


@pytest.mark.parametrize("name", [
    "thinking_tail_lines", "execute_tail_lines", "tool_tail_lines", "expanded_tool_lines",
    "edit_preview_changed_lines", "write_preview_lines", "failure_preview_lines", "command_failure_tail_lines",
])
def test_removed_ui_line_settings_request_head_tail_migration(name) -> None:
    with pytest.raises(ValueError, match="use ui.head_lines and ui.tail_lines"):
        Settings.from_mapping({"ui": {name: 4}})


def test_template_and_code_share_folding_defaults() -> None:
    import yaml

    template = yaml.safe_load((Path(__file__).parents[1] / "agent/config.example.yaml").read_text())
    configured = UiDisplayLimits.from_mapping(template["ui"])
    defaults = UiDisplayLimits()
    assert configured.head_lines == defaults.head_lines == 4
    assert configured.tail_lines == defaults.tail_lines == 3
    assert {name for name in template["ui"] if name.endswith("_lines")} == {
        "head_lines", "tail_lines", "editor_max_lines", "completion_menu_lines",
    }


def test_subagents_defaults_and_validation():
    from agent.models.profile import ModelProfile
    from agent.subagents.configuration import SubAgentConfig
    from dataclasses import replace
    cfg = Settings.from_mapping({})
    assert cfg.subagents == SubAgentConfig()
    profile = ModelProfile('provider/test', 'test', reasoning_efforts=('low', 'high'))
    cfg = Settings(llm_profiles=(profile,), llm_default=profile.id,
                   subagents=SubAgentConfig(model=profile.id, reasoning_effort='low'))
    assert cfg.subagents.model == profile.id
    assert cfg.subagents.max_concurrent == 4
    assert cfg.subagents.max_total == 10
    assert cfg.subagents.max_subagent_depth == 2
    assert SubAgentConfig().may_create_subagent(0) and SubAgentConfig().may_create_subagent(1)
    assert not SubAgentConfig().may_create_subagent(2)
    assert not SubAgentConfig(max_subagent_depth=1).may_create_subagent(1)
    # Host ceilings: per-parent ≤4, total ≤10, depth ≤2.
    assert SubAgentConfig(max_concurrent=20).max_concurrent == 4
    assert SubAgentConfig(max_total=99).max_total == 10
    assert SubAgentConfig(max_subagent_depth=9).max_subagent_depth == 2
    assert SubAgentConfig(max_concurrent=2, max_total=3, max_subagent_depth=1).max_concurrent == 2
    assert SubAgentConfig(max_concurrent=2, max_total=3, max_subagent_depth=1).max_total == 3
    for values in ({'enabled': 'true'}, {'max_concurrent': 0}, {'max_concurrent': True},
                   {'max_total': 0}, {'max_subagent_depth': 0}, {'max_subagent_depth': True},
                   {'model': ''}, {'reasoning_effort': False}):
        with pytest.raises(ValueError):
            SubAgentConfig(**values)
    with pytest.raises(ValueError, match='Unknown subagents settings: permission'):
        SubAgentConfig.from_mapping({'permission': 'allow'})
    with pytest.raises(ValueError, match='Unknown subagents.model'):
        replace(cfg, subagents=SubAgentConfig(model='unknown'))
    with pytest.raises(ValueError, match='Unsupported subagents.reasoning_effort'):
        replace(cfg, subagents=SubAgentConfig(reasoning_effort='medium'))


@pytest.mark.parametrize('effort', ['default', None])
def test_subagent_default_effort_loads_without_model_capabilities(effort):
    import yaml
    raw = yaml.safe_load('subagents:\n  reasoning_effort: ' + ('null' if effort is None else effort))
    cfg = Settings.from_mapping(raw)
    assert cfg.subagents.reasoning_effort == 'default'
    assert cfg.active_profile.reasoning_efforts == ()


def test_subagent_example_uses_model_default_effort():
    import yaml
    from agent.subagents.configuration import SubAgentConfig
    template = yaml.safe_load((Path(__file__).parents[1] / 'agent/config.example.yaml').read_text())
    assert template['subagents']['reasoning_effort'] == SubAgentConfig().reasoning_effort == 'default'


@pytest.mark.parametrize('effort', ['low', 'high'])
def test_subagent_static_effort_is_validated(effort):
    from agent.models.profile import ModelProfile
    from agent.subagents.configuration import SubAgentConfig
    profile = ModelProfile('default', 'test', reasoning_efforts=('low', 'high'))
    cfg = Settings(llm_profiles=(profile,), subagents=SubAgentConfig(reasoning_effort=effort))
    assert cfg.subagents.reasoning_effort == effort
    with pytest.raises(ValueError, match='Unsupported subagents.reasoning_effort for default'):
        Settings(subagents=SubAgentConfig(reasoning_effort=effort))


def test_subagent_auto_is_reserved_and_rejected():
    from agent.subagents.configuration import SubAgentConfig
    with pytest.raises(ValueError, match='auto is not supported'):
        SubAgentConfig(reasoning_effort='auto')


def test_deepseek_optional_reference_is_resolved_once(monkeypatch):
    from agent.models.client import build_chat_model

    monkeypatch.delenv("UNIFIED_TEST_KEY", raising=False)
    data = {"llm": {"default": "other/model", "models": {
        "other": {"api_key": "other-secret", "models": {"model": {}}},
        "deepseek": {"api_key": "${UNIFIED_TEST_KEY}", "models": {"a": {}, "b": {}}},
    }}}
    settings = Settings.from_mapping(data)
    assert settings.resolved_deepseek_api_key is None
    assert settings.llm_api_key == "other-secret"
    with pytest.raises(ValueError, match="llm.models.deepseek.api_key"):
        build_chat_model(settings.get_profile("deepseek/a"))
    monkeypatch.setenv("UNIFIED_TEST_KEY", "unified")
    settings = Settings.from_mapping(data)
    monkeypatch.setenv("UNIFIED_TEST_KEY", "rotated")
    assert settings.resolved_deepseek_api_key == "unified"
    assert {settings.get_profile(f"deepseek/{m}").api_key for m in ("a", "b")} == {"unified"}
    data["llm"]["models"]["deepseek"]["models"]["a"]["api_key"] = "override"
    with pytest.raises(ValueError, match="use llm.models.deepseek.api_key"):
        Settings.from_mapping(data)
