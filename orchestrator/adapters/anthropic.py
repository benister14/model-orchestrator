from __future__ import annotations

import os
import anthropic as _sdk
from .base import Adapter, content_blocks_text, messages_usage, split_prefix, thinking_params


class AnthropicAdapter(Adapter):
    def __init__(self) -> None:
        self._client = None

    def _client_(self):
        # Lazy: constructing an adapter must not require credentials, only calling it.
        if self._client is None:
            self._client = _sdk.Anthropic(api_key=os.environ.get("ANTHROPIC_API_KEY"))
        return self._client

    def complete(self, prompt: str, model: str, **kwargs) -> str:
        max_tokens: int = kwargs.get("max_tokens", 1024)
        content: str | list = prompt
        split = split_prefix(prompt, kwargs.get("cache_prefix"))
        if split:
            # The shared prefix is one block marked for the prompt cache (5-minute life, renewed by
            # each read); the rest of the prompt follows in a second block. An empty block is a 400.
            head, tail = split
            content = [{"type": "text", "text": head, "cache_control": {"type": "ephemeral"}}]
            if tail:
                content.append({"type": "text", "text": tail})
        create_kwargs: dict = dict(
            model=model,
            max_tokens=max_tokens,
            messages=[{"role": "user", "content": content}],
            **thinking_params("anthropic", kwargs.get("thinking"), model),
        )
        if kwargs.get("system"):
            create_kwargs["system"] = kwargs["system"]
        msg = self._client_().messages.create(**create_kwargs)
        self.usage = messages_usage(msg)
        return content_blocks_text(msg)
