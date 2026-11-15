"""Thin wrapper around the OpenAI-compatible API.

Everything that talks to the network goes through `LLMClient`, so tests can swap in a
fake with the same two methods (`embed`, `chat`).
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Protocol, Sequence

import openai

from .config import Settings


@dataclass
class ChatCompletion:
    text: str
    prompt_tokens: int = 0
    completion_tokens: int = 0

    @property
    def total_tokens(self) -> int:
        return self.prompt_tokens + self.completion_tokens


class LLMBackend(Protocol):
    def embed(self, texts: Sequence[str]) -> list[list[float]]: ...

    def chat(
        self, messages: list[dict], *, temperature: float = 0.0, json_mode: bool = False,
        model: str | None = None,
    ) -> ChatCompletion: ...


RETRYABLE = (openai.RateLimitError, openai.APIConnectionError, openai.APITimeoutError,
             openai.InternalServerError)


class LLMClient:
    def __init__(self, settings: Settings, max_retries: int = 4):
        self.settings = settings
        self.max_retries = max_retries
        self._client = openai.OpenAI(
            api_key=settings.require_api_key(),
            base_url=settings.base_url,
            max_retries=0,  # retries handled here so batching can back off cleanly
            timeout=60,
        )

    def _with_retry(self, fn):
        delay = 2.0
        for attempt in range(self.max_retries + 1):
            try:
                return fn()
            except RETRYABLE:
                if attempt == self.max_retries:
                    raise
                time.sleep(delay)
                delay *= 2

    def embed(self, texts: Sequence[str]) -> list[list[float]]:
        out: list[list[float]] = []
        bs = self.settings.embed_batch_size
        for i in range(0, len(texts), bs):
            batch = list(texts[i : i + bs])
            resp = self._with_retry(
                lambda: self._client.embeddings.create(
                    model=self.settings.embedding_model, input=batch
                )
            )
            out.extend(d.embedding for d in sorted(resp.data, key=lambda d: d.index))
        return out

    def chat(
        self, messages: list[dict], *, temperature: float = 0.0, json_mode: bool = False,
        model: str | None = None,
    ) -> ChatCompletion:
        kwargs = {"response_format": {"type": "json_object"}} if json_mode else {}
        resp = self._with_retry(
            lambda: self._client.chat.completions.create(
                model=model or self.settings.chat_model,
                messages=messages,
                temperature=temperature,
                **kwargs,
            )
        )
        usage = resp.usage
        return ChatCompletion(
            text=(resp.choices[0].message.content or "").strip(),
            prompt_tokens=getattr(usage, "prompt_tokens", 0) or 0,
            completion_tokens=getattr(usage, "completion_tokens", 0) or 0,
        )
