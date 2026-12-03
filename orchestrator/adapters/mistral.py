import os

from openai import OpenAI

from .base import Adapter, answer_text, cache_key, chat_usage, split_prefix

_BASE_URL = "https://api.mistral.ai/v1"


class MistralAdapter(Adapter):
    def __init__(self) -> None:
        self._client: OpenAI | None = None

    def _client_(self) -> OpenAI:
        # Lazy: constructing an adapter must not require credentials, only calling it.
        if self._client is None:
            self._client = OpenAI(
                api_key=os.environ.get("MISTRAL_API_KEY"),
                base_url=_BASE_URL,
            )
        return self._client

    def complete(self, prompt: str, model: str, **kwargs) -> str:
        max_tokens: int = kwargs.get("max_tokens", 1024)
        messages = []
        if kwargs.get("system"):
            messages.append({"role": "system", "content": kwargs["system"]})
        messages.append({"role": "user", "content": prompt})
        extra = {}
        split = split_prefix(prompt, kwargs.get("cache_prefix"))
        if split:
            # Mistral caches a repeated prompt prefix by itself; calls that carry the same
            # prompt_cache_key are more likely to land where that prefix is already cached.
            extra["prompt_cache_key"] = cache_key(split[0])
        response = self._client_().chat.completions.create(
            model=model,
            max_tokens=max_tokens,
            messages=messages,
            **({"extra_body": extra} if extra else {}),
        )
        self.usage = chat_usage(response)
        return answer_text(response)
