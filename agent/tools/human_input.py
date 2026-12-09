"""Semantic Human Interaction Schema and ``request_human_input`` LangGraph interrupt tool."""

from __future__ import annotations

import json
from typing import Any, Literal, get_args
from uuid import uuid4

from langchain_core.tools import BaseTool, StructuredTool
from langgraph.types import interrupt
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from agent.secrets.store import SecretScope, validate_secret_name, validate_secret_scope

FieldType = Literal["text", "textarea", "single_select", "multi_select", "boolean", "secret"]
InteractionType = Literal["clarification", "decision", "confirmation", "review"]
InteractionSource = Literal["agent_input", "runtime_auth"]

FIELD_TYPES: tuple[str, ...] = tuple(get_args(FieldType))
INTERACTION_TYPES: tuple[str, ...] = tuple(get_args(InteractionType))
RESERVED_FIELD_ID_PREFIX = "__"
REQUEST_TOOL_NAME = "request_human_input"
_SECRET_TYPE_KEYWORDS = ("secret", "password", "passwd", "credential", "api_key", "apikey", "token", "passphrase", "private_key")
_OTHER_LABELS = frozenset({"other", "other:", "其他", "其他：", "其它", "其它："})


def validate_field_id(raw_id: Any) -> str:
    text = str(raw_id or "").strip()
    if text.startswith(RESERVED_FIELD_ID_PREFIX):
        raise ValueError(f"Invalid field id {text!r}: ids starting with {RESERVED_FIELD_ID_PREFIX!r} are reserved for system use")
    return text


def is_rejected_secret_type(raw_type: str) -> bool:
    low = raw_type.strip().lower()
    return bool(low) and low not in FIELD_TYPES and any(k in low for k in _SECRET_TYPE_KEYWORDS)


def ensure_other_option(options: list[dict[str, Any]]) -> list[dict[str, Any]]:
    result = [
        dict(o) for o in options
        if not (o.get("allowsCustomText") or str(o.get("label", "")).strip().lower() in _OTHER_LABELS)
    ]
    used, marker = {str(o.get("value")) for o in result}, "__other__"
    while marker in used:
        marker += "_"
    result.append({"value": marker, "label": "Other:", "description": "", "allowsCustomText": True})
    return result


def _normalize_options(options: Any) -> list[dict[str, Any]]:
    if not isinstance(options, list):
        return []
    out: list[dict[str, Any]] = []
    for item in options:
        if isinstance(item, dict) and (val := str(item.get("value") or "").strip()) and (lbl := str(item.get("label") or val).strip()):
            out.append({
                "value": val, "label": lbl, "description": str(item.get("description") or ""),
                **({"allowsCustomText": True} if item.get("allowsCustomText") else {}),
            })
    return out


def _normalize_field(item: Any, index: int, *, source: InteractionSource = "agent_input") -> dict[str, Any]:
    raw = item if isinstance(item, dict) else {"label": str(item)}
    raw_type = str(raw.get("type") or "text").strip().lower()
    if is_rejected_secret_type(raw_type):
        raise ValueError(f"Unsupported secret field type {raw_type!r}: use type='secret' with secret_name and secret_scope")
    if any(raw.get(k) not in (None, "") for k in ("secret_name", "secret_scope")) and raw_type != "secret":
        raise ValueError("Fields declaring secret_name or secret_scope must set type='secret'")
    ftype = raw_type if raw_type in FIELD_TYPES else "text"
    fid = validate_field_id(raw.get("id")) or f"field_{index}"
    options = _normalize_options(raw.get("options"))
    if ftype == "secret":
        if raw.get("options"):
            raise ValueError("Secret fields cannot declare options")
        res: dict[str, Any] = {
            "id": fid, "type": "secret", "label": str(raw.get("label") or fid),
            "required": bool(raw.get("required", source == "runtime_auth")),
            "placeholder": str(raw.get("placeholder") or ""), "options": [],
        }
        if source == "agent_input":
            res["secret_name"] = validate_secret_name(raw.get("secret_name"))
            res["secret_scope"] = validate_secret_scope(raw.get("secret_scope"))
        else:
            if raw.get("secret_name"):
                res["secret_name"] = validate_secret_name(raw.get("secret_name"))
            if raw.get("secret_scope"):
                res["secret_scope"] = validate_secret_scope(raw.get("secret_scope"))
        return res
    if ftype in {"single_select", "multi_select"}:
        options = ensure_other_option(options)
    return {
        "id": fid, "type": ftype, "label": str(raw.get("label") or fid),
        "required": bool(raw.get("required")), "placeholder": str(raw.get("placeholder") or ""), "options": options,
    }


def _normalize_fields(fields: list | None, *, source: InteractionSource = "agent_input") -> list[dict[str, Any]]:
    if not (isinstance(fields, list) and fields):
        return [{"id": "text", "type": "text", "label": "Reply", "required": True, "placeholder": "", "options": []}]
    normalized = [_normalize_field(item, idx, source=source) for idx, item in enumerate(fields)]
    seen_ids: set[str] = set()
    seen_secrets: set[str] = set()
    for item in normalized:
        if (fid := item["id"]) in seen_ids:
            raise ValueError(f"Duplicate human input field id: {fid!r}")
        seen_ids.add(fid)
        if (sn := item.get("secret_name")):
            if sn in seen_secrets:
                raise ValueError(f"Duplicate secret_name in one request: {sn!r}")
            seen_secrets.add(sn)
    return normalized


def normalize_interaction_request(
    reason: str, question: str, interaction_type: str | None = None, title: str | None = None,
    fields: list | None = None, recommendation: dict | None = None, impact: list | None = None,
    interaction_id: str | None = None, *, source: InteractionSource = "agent_input",
) -> dict[str, Any]:
    if source not in {"agent_input", "runtime_auth"}:
        raise ValueError(f"Unsupported interaction source: {source!r}")
    kind = (interaction_type or "clarification").strip().lower()
    payload: dict[str, Any] = {
        "type": "human_input", "source": source,
        "interactionType": kind if kind in INTERACTION_TYPES else "clarification",
        "title": (title or "").strip(), "reason": reason or "", "question": question or "",
        "fields": _normalize_fields(fields, source=source), "blocking": True,
        "impact": [str(i) for i in impact] if isinstance(impact, list) else [],
    }
    if interaction_id:
        payload["interactionId"] = interaction_id
    if isinstance(recommendation, dict) and recommendation:
        payload["recommendation"] = {"value": str(recommendation.get("value") or ""), "reason": str(recommendation.get("reason") or "")}
    return payload


def build_runtime_auth_request(
    *, interaction_id: str, title: str = "Authentication required",
    question: str = "Required to complete the current privileged operation.",
    reason: str = "", label: str = "sudo password",
) -> dict[str, Any]:
    if not interaction_id:
        raise ValueError("runtime_auth requires an interaction_id")
    return normalize_interaction_request(
        reason=reason, question=question, interaction_type="confirmation", title=title,
        fields=[{"id": "password", "type": "secret", "label": label, "required": True}],
        interaction_id=interaction_id, source="runtime_auth",
    )


def validate_human_input_values(values: Any, payload: dict[str, Any], *, allow_omitted_secrets: bool = False) -> None:
    if not isinstance(values, dict):
        raise ValueError("Human input response must contain a values object")
    for field in payload.get("fields") or ():
        ftype = field.get("type")
        if (ftype == "secret" and allow_omitted_secrets) or not field.get("required"):
            continue
        val = values.get(field["id"])
        if ftype == "secret":
            if val is None or (isinstance(val, str) and val == ""):
                raise ValueError("Required secret fields must not be empty")
        elif val is None or (isinstance(val, str) and not val.strip()) or (isinstance(val, list) and not val):
            raise ValueError("Required human input fields must not be empty")


def resume_values(answer: Any) -> dict[str, Any]:
    if not isinstance(answer, dict) or answer.get("type") != "human_input":
        raise ValueError("Human input response must have type human_input")
    if not isinstance(values := answer.get("values"), dict):
        raise ValueError("Human input response must contain a values object")
    return dict(values)


class FieldOption(BaseModel):
    model_config = ConfigDict(extra="ignore")
    value: str = Field(description="Value returned when selected.")
    label: str = Field(default="", description="Objective action/option label shown to the user; no 1st/2nd person ('I will', 'You', '我来', '你去').")
    description: str = Field(default="", description="Optional brief detail beyond label.")


class FieldSpec(BaseModel):
    model_config = ConfigDict(extra="ignore")
    id: str = Field(default="", description="Field id returned in answer values.")
    type: FieldType = Field(default="text", description="Field type. Use 'secret' for sensitive credentials.")
    label: str = Field(default="", description="Short field/credential name; do not repeat title or question.")
    required: bool = Field(default=False, description="Whether an answer is required.")
    placeholder: str = Field(default="", description="Optional input placeholder.")
    secret_name: str | None = Field(default=None, description="Required for secret: reference name returned (e.g. GITHUB_TOKEN), never the value.")
    secret_scope: SecretScope | None = Field(default=None, description="Required for secret: 'host' (e.g. MCP) or 'sandbox' (command env).")
    options: list[FieldOption] = Field(default_factory=list, max_length=3, description="At most 3 objective choices (no 1st/2nd person). System adds Other automatically.")

    @field_validator("id")
    @classmethod
    def _validate_id(cls, value: str) -> str:
        return validate_field_id(value)

    @field_validator("type", mode="before")
    @classmethod
    def _lenient_type(cls, value: Any) -> str:
        text = str(value or "").strip().lower()
        if is_rejected_secret_type(text):
            raise ValueError(f"Unsupported secret field type {text!r}: use type='secret' with secret_name and secret_scope")
        return text if text in FIELD_TYPES else "text"

    @model_validator(mode="after")
    def _validate_secret_declaration(self) -> FieldSpec:
        if (self.secret_name not in (None, "") or self.secret_scope not in (None, "")) and self.type != "secret":
            raise ValueError("secret_name and secret_scope require type='secret'")
        if self.type == "secret":
            if self.options:
                raise ValueError("Secret fields cannot declare options")
            self.secret_name = validate_secret_name(self.secret_name)
            self.secret_scope = validate_secret_scope(self.secret_scope)
        return self


class Recommendation(BaseModel):
    model_config = ConfigDict(extra="ignore")
    value: str = Field(default="", description="Recommended selection or text.")
    reason: str = Field(default="", description="Optional reason for the recommendation.")


def _decode_json_text(value: Any) -> Any:
    if isinstance(value, str) and (text := value.strip()) and text[0] in "[{":
        try:
            return json.loads(text)
        except json.JSONDecodeError:
            pass
    return value


class HumanInputArgs(BaseModel):
    model_config = ConfigDict(extra="ignore")
    reason: str = Field(description="Brief necessary context; do not repeat title or question.")
    question: str = Field(description="Short direct question in the conversation language (for secrets, name service and operation). Do not list options.")
    interaction_type: InteractionType = Field(default="clarification", description="Interaction type.")
    title: str = Field(default="", description="Optional short heading; do not repeat question.")
    fields: list[FieldSpec] = Field(default_factory=list, description="Fields for the user. Empty means one free-text reply.")
    recommendation: Recommendation | None = Field(default=None, description="Recommended choice and optional brief reason shown beside that option.")
    impact: list[str] = Field(default_factory=list, description="Actual effects of this decision, one short sentence each. Optional.")

    @field_validator("interaction_type", mode="before")
    @classmethod
    def _lenient_interaction_type(cls, value: Any) -> str:
        text = str(value or "").strip().lower()
        return text if text in INTERACTION_TYPES else "clarification"

    @field_validator("fields", "recommendation", "impact", mode="before")
    @classmethod
    def _decode_json_text(cls, value: Any) -> Any:
        return _decode_json_text(value)


_REQUEST_DESCRIPTION = (
    "Request user input only when missing information or a genuine user decision "
    "prevents meaningful progress. Never use for tool permission approvals. "
    "Write concise, natural wording in the current conversation language without repeating "
    "the same content across title, reason, question, label, and description, and never repeat "
    "field options inside question. "
    "Use objective action, choice, or outcome labels for options (e.g. 'Automatic configuration', "
    "'Manual configuration', 'Keep existing settings', '自动安装依赖', '跳过安装'); "
    "never use first- or second-person phrasing ('I will...', 'You...', 'Let me...', '我来...', '你去...'). "
    "For sensitive credentials, always use type='secret' with secret_name and secret_scope, "
    "and clearly state what credential is needed, which service it is for, and what operation it enables. "
    "Only the reference name is returned, never the secret value. "
    "Sandbox-scoped credentials are not injected automatically; pass secret_refs=['NAME'] to execute only for commands that genuinely need them. "
    "Never ask the user to provide credentials as plain text. "
    "Pass nested arguments as native JSON values, not serialized strings."
)


def build_human_input_tools() -> list[BaseTool]:
    def request_human_input(
        reason: str, question: str, interaction_type: InteractionType = "clarification", title: str = "",
        fields: list[FieldSpec] | None = None, recommendation: Recommendation | None = None, impact: list[str] | None = None,
    ) -> str:
        plain = lambda v: v.model_dump() if isinstance(v, BaseModel) else v
        payload = normalize_interaction_request(
            reason=reason, question=question, interaction_type=interaction_type, title=title,
            fields=[plain(f) for f in fields] if fields is not None else None,
            recommendation=plain(recommendation), impact=list(impact) if impact is not None else None,
            interaction_id=str(uuid4()),
        )
        return json.dumps(resume_values(interrupt(payload)), ensure_ascii=False)

    return [StructuredTool.from_function(func=request_human_input, name=REQUEST_TOOL_NAME, description=_REQUEST_DESCRIPTION, args_schema=HumanInputArgs)]
