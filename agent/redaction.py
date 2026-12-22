"""Compiled trie-regex single-pass named credential replacement and display-text sanitization (Layer 0)."""

from __future__ import annotations

from bisect import bisect_left
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass, field
from functools import lru_cache
import re
from typing import Any

REDACTED = "[REDACTED]"
REDACTION_MARKERS = (REDACTED,)
PRIVATE_KEY_HEADER = r"-----BEGIN [A-Z0-9 ]*PRIVATE KEY-----"

# Covers OSC/DCS/CSI and other C0 ESC forms used by untrusted tool/MCP text.
_CONTROL_SEQUENCE = re.compile(
    r"(?:\x1b\]|\x9d).*?(?:\x07|\x1b\\|\x9c|$)"
    r"|\x1b[P^_].*?(?:\x1b\\|$)"
    r"|(?:\x1b\[|\x9b)[0-?]*[ -/]*[@-~]|\x1b[@-_]",
    re.DOTALL,
)
_NON_PRINTABLE_KEEP_NL = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f-\x9f]+")
_NON_PRINTABLE_STRIP_NL = re.compile(r"[\x00-\x1f\x7f-\x9f]+")


@dataclass(frozen=True)
class SecretRef:
    """A credential value and the display name used as its placeholder.

    ``value`` is excluded from ``repr`` so plaintext secrets never leak in logs or tracebacks.
    """

    name: str
    value: str = field(repr=False)
    raw: bool = False

    @property
    def placeholder(self) -> str:
        if self.raw or self.name.startswith("$"):
            return self.name
        return f"${self.name}"


def _build_trie_regex(words: Iterable[str]) -> str:
    """Compile literal words into a compact prefix-factored regex (longest branches first)."""
    root: dict[str, Any] = {}
    for word in words:
        node = root
        for ch in word:
            node = node.setdefault(ch, {})
        node[""] = True

    def emit(node: dict[str, Any]) -> str:
        # Compress single-child non-terminal chains to keep regex compact and fast.
        prefix: list[str] = []
        while len(node) == 1 and "" not in node:
            ch, nxt = next(iter(node.items()))
            prefix.append(re.escape(ch))
            node = nxt
        head = "".join(prefix)
        has_end = "" in node
        children = [(ch, child) for ch, child in node.items() if ch != ""]
        if not children:
            return head
        if len(children) == 1 and not has_end:
            return head + re.escape(children[0][0]) + emit(children[0][1])
        # Emit longer sub-branches before terminal match so longest-match wins inside the trie.
        alts = [re.escape(ch) + emit(child) for ch, child in children]
        if all(len(a) == 1 for a in alts) and not has_end:
            body = f"[{''.join(alts)}]"
        else:
            body = f"(?:{'|'.join(alts)})"
        if has_end:
            body = f"(?:{body})?"
        return head + body

    return emit(root)


def _has_priority_overlap(ordered: list[str]) -> bool:
    """O(sum(len)) check: True when an earlier-starting lower-priority value could shadow a higher-priority one."""
    if len(ordered) < 2:
        return False
    first1 = frozenset(w[0] for w in ordered if w)
    if not any(any(ch in first1 for ch in w[1:]) for w in ordered if len(w) > 1):
        return False
    seen_prefixes: set[str] = set()
    for word in ordered:
        wlen = len(word)
        if wlen > 256:
            return True
        if seen_prefixes:
            for k in range(1, wlen):
                if word[wlen - k :] in seen_prefixes:
                    return True
        for k in range(1, wlen):
            seen_prefixes.add(word[:k])
    return False


class _CompiledRedactor:
    """Pre-compiled trie-regex matcher + O(1)-filtered streaming holdback engine."""

    __slots__ = (
        "ordered",
        "sorted_vals",
        "pattern",
        "mapping",
        "first1",
        "first2_literal",
        "first2_re",
        "tail_re",
        "min_len",
        "max_len",
        "has_overlap",
        "_sub_fn",
    )

    def __init__(self, pairs: tuple[tuple[str, str], ...]) -> None:
        self.mapping: dict[str, str] = dict(pairs)
        ordered = sorted(self.mapping, key=len, reverse=True)
        self.ordered: tuple[str, ...] = tuple(ordered)
        self.sorted_vals: tuple[str, ...] = tuple(sorted(ordered))
        self.max_len = len(ordered[0]) if ordered else 0
        self.min_len = len(ordered[-1]) if ordered else 0
        self.pattern = re.compile(_build_trie_regex(ordered)) if ordered else None
        self.has_overlap = _has_priority_overlap(ordered)
        self.first1: frozenset[str] = frozenset(v[0] for v in ordered if len(v) > 1)
        first2_all = sorted({v[:2] for v in ordered if len(v) >= 2})
        self.first2_literal: str | None = first2_all[0] if len(first2_all) == 1 else None
        self.first2_re = re.compile(_build_trie_regex(first2_all)) if len(first2_all) > 1 else None
        first2 = sorted({v[:2] for v in ordered if len(v) > 2})
        self.tail_re = re.compile(_build_trie_regex(first2)) if first2 else None
        mapping = self.mapping
        self._sub_fn = lambda match: mapping[match.group(0)]

    def redact(self, text: str) -> str:
        if not text or self.pattern is None:
            return text
        if self.min_len >= 2:
            if self.first2_literal is not None:
                if self.first2_literal not in text:
                    return text
            elif self.first2_re is not None and self.first2_re.search(text) is None:
                return text
        if not self.has_overlap:
            return self.pattern.sub(self._sub_fn, text)
        if self.pattern.search(text) is None:
            return text
        spans: list[tuple[int, int, str]] = []
        for val in self.ordered:
            placeholder = self.mapping[val]
            step = len(val)
            pos = text.find(val)
            while pos != -1:
                end = pos + step
                if not any(s < end and pos < e for s, e, _ in spans):
                    spans.append((pos, end, placeholder))
                pos = text.find(val, end)
        if not spans:
            return text
        spans.sort(key=lambda item: item[0])
        out: list[str] = []
        cursor = 0
        for start, end, placeholder in spans:
            out.append(text[cursor:start])
            out.append(placeholder)
            cursor = end
        out.append(text[cursor:])
        return "".join(out)

    def stream_split(self, text: str) -> tuple[str, str]:
        """Split ``text`` into ``(redacted_emit, raw_carry)`` without leaking longer-secret suffixes."""
        if not text or self.pattern is None:
            return text, ""
        if self.min_len >= 2:
            if self.first2_literal is not None:
                has_p2 = self.first2_literal in text
            else:
                has_p2 = self.first2_re is not None and self.first2_re.search(text) is not None
            if not has_p2:
                if text[-1] in self.first1:
                    return text[:-1], text[-1]
                return text, ""
        n = len(text)
        hold_start = self._earliest_prefix_start(text, 0, n)
        if hold_start == n:
            return self.redact(text), ""
        if self.has_overlap:
            # Pull hold_start backward across any match straddling the holdback boundary
            # so a lower-priority earlier secret cannot shadow a pending longer secret.
            while hold_start > 0:
                new_hold = hold_start
                for val in self.ordered:
                    wlen = len(val)
                    if wlen < 2:
                        continue
                    lo = max(0, hold_start - wlen + 1)
                    hi = min(n, hold_start + wlen - 1)
                    pos = text.find(val, lo, hi)
                    if pos != -1 and pos < new_hold and pos + wlen > hold_start:
                        new_hold = pos
                if new_hold == hold_start:
                    break
                hold_start = new_hold
            return self.redact(text[:hold_start]), text[hold_start:]

        out_parts: list[str] = []
        cursor = 0
        mapping = self.mapping
        while True:
            match = self.pattern.search(text, cursor)
            if match is None or match.start() >= hold_start:
                out_parts.append(text[cursor:hold_start])
                return "".join(out_parts), text[hold_start:]
            out_parts.append(text[cursor:match.start()])
            out_parts.append(mapping[match.group(0)])
            cursor = match.end()
            if cursor > hold_start:
                hold_start = self._earliest_prefix_start(text, cursor, n)
                if hold_start == n:
                    out_parts.append(self.pattern.sub(self._sub_fn, text[cursor:]))
                    return "".join(out_parts), ""

    def _earliest_prefix_start(self, text: str, floor: int, end: int) -> int:
        if self.max_len <= 1 or floor >= end:
            return end
        start = max(floor, end - (self.max_len - 1))
        last = end - 1
        tail_re = self.tail_re
        if tail_re is not None and start < last:
            sorted_vals = self.sorted_vals
            nv = len(sorted_vals)
            scan = start
            while scan < last:
                hit = tail_re.search(text, scan, end)
                if hit is None:
                    break
                idx = hit.start()
                suffix = text[idx:end]
                pos = bisect_left(sorted_vals, suffix)
                if pos < nv:
                    cand = sorted_vals[pos]
                    if len(cand) > len(suffix) and cand.startswith(suffix):
                        return idx
                    if cand == suffix and pos + 1 < nv and sorted_vals[pos + 1].startswith(suffix):
                        return idx
                scan = idx + 1
        if text[last] in self.first1:
            return last
        return end


@lru_cache(maxsize=64)
def _compile_pairs(pairs: tuple[tuple[str, str], ...]) -> _CompiledRedactor:
    return _CompiledRedactor(pairs)


def _normalize_pairs(secrets: Iterable[SecretRef] | Mapping[str, str]) -> tuple[tuple[str, str], ...]:
    chosen: dict[str, str] = {}
    if isinstance(secrets, Mapping):
        for value, name in secrets.items():
            if value and name:
                sval = str(value)
                if sval not in chosen:
                    chosen[sval] = str(name)
    else:
        for item in secrets:
            if isinstance(item, SecretRef) and item.value and item.name:
                if item.value not in chosen:
                    chosen[item.value] = item.placeholder
    return tuple(chosen.items())


def _profile_api_key_name(profile: Any) -> str:
    source = str(getattr(profile, "source", "") or "").strip()
    if source == "deepseek":
        return "llm.models.deepseek.api_key"
    profile_id = str(getattr(profile, "id", "") or "")
    _, _, model_key = profile_id.partition("/")
    if source and model_key:
        return f"llm.models.{source}.models.{model_key}.api_key"
    if source:
        return f"llm.models.{source}.api_key"
    return "llm.api_key"


def _register(
    refs: list[SecretRef],
    name: str,
    value: Any,
    *,
    min_length: int = 1,
    raw: bool = False,
) -> None:
    if value is None:
        return
    text = str(value).strip()
    if len(text) < max(min_length, 1) or not name:
        return
    cleaned = name if raw else name.lstrip("$")
    refs.append(SecretRef(name=cleaned, value=text, raw=raw))


def known_secret_refs(
    settings: Any | None,
    deepseek_api_key: str | None = None,
    *,
    min_length: int = 1,
) -> tuple[SecretRef, ...]:
    """Collect named refs from config API keys and ``redaction.replacements``."""
    refs: list[SecretRef] = []
    if settings is not None:
        for profile in settings.llm_profiles:
            _register(refs, _profile_api_key_name(profile), profile.api_key, min_length=min_length)
        _register(
            refs, "llm.models.deepseek.api_key", settings.resolved_deepseek_api_key,
            min_length=min_length,
        )
        for literal, display in getattr(settings, "redaction_replacements", ()) or ():
            _register(refs, display, literal, min_length=1, raw=True)
    _register(refs, "llm.models.deepseek.api_key", deepseek_api_key, min_length=min_length)
    return tuple(refs)


def known_secrets(
    settings: Any | None,
    deepseek_api_key: str | None = None,
    *,
    min_length: int = 1,
) -> tuple[str, ...]:
    """Credential values only (for containment checks)."""
    return tuple(dict.fromkeys(
        ref.value for ref in known_secret_refs(settings, deepseek_api_key, min_length=min_length)
    ))


def secret_values(secrets: Iterable[SecretRef] | Mapping[str, str] | Iterable[str]) -> tuple[str, ...]:
    """Extract credential values from refs, a value→name map, or a bare value list."""
    if isinstance(secrets, Mapping):
        return tuple(dict.fromkeys(str(value) for value in secrets if value))
    values: list[str] = []
    for item in secrets:
        if isinstance(item, SecretRef):
            if item.value:
                values.append(item.value)
        elif item:
            values.append(str(item))
    return tuple(dict.fromkeys(values))


def replace_known_secrets(
    text: str,
    secrets: Iterable[SecretRef] | Mapping[str, str] = (),
) -> str:
    """Single-pass longest-match replacement of known credential values."""
    if not text or not secrets:
        return text
    pairs = _normalize_pairs(secrets)
    if not pairs:
        return text
    return _compile_pairs(pairs).redact(text)


class StreamingSecretRedactor:
    """Exact-match streaming redactor preventing cross-chunk splits and longer-secret suffix leaks."""

    __slots__ = ("_provider", "_carry", "_cached_raw", "_cached_compiled", "_cached_split")

    def __init__(self, provider: Callable[[], Iterable[SecretRef]]) -> None:
        self._provider = provider
        self._carry = ""
        self._cached_raw: tuple[SecretRef, ...] | None = None
        self._cached_compiled: _CompiledRedactor | None = None
        self._cached_split: Callable[[str], tuple[str, str]] | None = None

    def _compiled(self) -> _CompiledRedactor | None:
        provided = self._provider()
        if not provided:
            self._cached_raw = ()
            self._cached_compiled = None
            self._cached_split = None
            return None
        if isinstance(provided, tuple) and provided is self._cached_raw:
            return self._cached_compiled
        refs = provided if isinstance(provided, tuple) else tuple(provided)
        if refs == self._cached_raw:
            return self._cached_compiled
        pairs = _normalize_pairs(refs)
        compiled = _compile_pairs(pairs) if pairs else None
        self._cached_raw = refs
        self._cached_compiled = compiled
        self._cached_split = compiled.stream_split if compiled is not None else None
        return compiled

    def feed(self, chunk: str) -> str:
        if not chunk:
            return ""
        combined = self._carry + chunk if self._carry else chunk
        self._carry = ""
        compiled = self._compiled()
        if compiled is None:
            return combined
        split = self._cached_split
        emitted, carry = split(combined) if split is not None else compiled.stream_split(combined)
        self._carry = carry
        return emitted

    def flush(self) -> str:
        if not self._carry:
            return ""
        pending = self._carry
        self._carry = ""
        compiled = self._compiled()
        return compiled.redact(pending) if compiled is not None else pending


def strip_control_sequences(text: str) -> str:
    """Remove ANSI/OSC/DCS control sequences from untrusted display text."""
    if "\x1b" not in text and "\x9b" not in text and "\x9d" not in text:
        return text
    return _CONTROL_SEQUENCE.sub("", text)


def sanitize_display_text(text: str, *, keep_newlines: bool = True) -> str:
    """Strip control sequences and non-printable characters for terminal display."""
    text = strip_control_sequences(text)
    if text.isascii():
        pattern = _NON_PRINTABLE_KEEP_NL if keep_newlines else _NON_PRINTABLE_STRIP_NL
        return pattern.sub("", text)
    allowed = "\n\r\t" if keep_newlines else ""
    return "".join(c for c in text if c.isprintable() or c in allowed)


def redact_diagnostic_text(text: str, secrets: Iterable[SecretRef] | Mapping[str, str] = ()) -> str:
    """Strip terminal control sequences and replace known named secrets."""
    return replace_known_secrets(strip_control_sequences(text), secrets)


def contains_redaction_marker(text: str) -> bool:
    return REDACTED in text


def strip_redaction_markers(text: str) -> str:
    return text.replace(REDACTED, "")


__all__ = [
    "PRIVATE_KEY_HEADER",
    "REDACTED",
    "REDACTION_MARKERS",
    "SecretRef",
    "StreamingSecretRedactor",
    "contains_redaction_marker",
    "known_secret_refs",
    "known_secrets",
    "redact_diagnostic_text",
    "replace_known_secrets",
    "sanitize_display_text",
    "secret_values",
    "strip_control_sequences",
    "strip_redaction_markers",
]
