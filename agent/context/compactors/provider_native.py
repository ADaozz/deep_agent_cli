"""Provider-native compaction adapter seam (e.g., server-side context compaction APIs).

Providers that expose a custom compaction callable on the chat model adapter
(`compact_messages` / `acompact_messages`) are supported through this adapter
without coupling core compaction orchestration to any single vendor protocol.
"""

from __future__ import annotations

import asyncio
from collections.abc import Sequence

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AnyMessage

from agent.context.compactors.base import CompactionDraft


class ProviderNativeCompactor:
    """Optional adapter delegating compaction to a provider-native model hook when available."""

    name = "provider_native"

    def __init__(self, model: BaseChatModel) -> None:
        self.model = model

    @classmethod
    def is_supported(cls, model: BaseChatModel) -> bool:
        return callable(getattr(model, "compact_messages", None)) or callable(
            getattr(model, "acompact_messages", None)
        )

    @property
    def _model_label(self) -> str:
        return str(
            getattr(self.model, "_deep_agent_model_id", None)
            or getattr(self.model, "model_name", None)
            or type(self.model).__name__
        )

    def summarize(
        self,
        messages: Sequence[AnyMessage],
        *,
        file_path: str | None,
        instructions: str | None = None,
        has_task_state: bool = False,
    ) -> CompactionDraft:
        del file_path, has_task_state
        fn = getattr(self.model, "compact_messages", None)
        if not callable(fn):
            raise NotImplementedError("Model does not implement synchronous native compaction")
        text = str(fn(list(messages), instructions=instructions) or "").strip()
        return CompactionDraft(
            summary=text or "Conversation compacted.",
            compactor_name=self.name,
            model_name=self._model_label,
        )

    async def asummarize(
        self,
        messages: Sequence[AnyMessage],
        *,
        file_path: str | None,
        instructions: str | None = None,
        has_task_state: bool = False,
    ) -> CompactionDraft:
        del file_path, has_task_state
        afn = getattr(self.model, "acompact_messages", None)
        if callable(afn):
            text = str(await afn(list(messages), instructions=instructions) or "").strip()
            return CompactionDraft(
                summary=text or "Conversation compacted.",
                compactor_name=self.name,
                model_name=self._model_label,
            )
        fn = getattr(self.model, "compact_messages", None)
        if not callable(fn):
            raise NotImplementedError("Model does not implement async native compaction")
        text = str(await asyncio.to_thread(fn, list(messages), instructions=instructions) or "").strip()
        return CompactionDraft(
            summary=text or "Conversation compacted.",
            compactor_name=self.name,
            model_name=self._model_label,
        )


__all__ = ["ProviderNativeCompactor"]
