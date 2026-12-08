"""Provider-agnostic LLM access: completion, streaming, and JSON utilities.

The old code inlined three provider SDKs inside the ``/ask`` route handler, so
adding streaming or a utility call meant editing request-handling logic. Here
each provider implements the same small interface and the pipeline never knows
which one it is talking to.

All calls are async. Blocking HTTP inside a FastAPI handler stalls the whole
event loop, which the original TogetherAI path got right and the OpenAI and
Cohere paths got wrong.
"""

import asyncio
import json
import logging
import re
from dataclasses import dataclass, field
from typing import AsyncIterator, Optional

import httpx

from app.config import Config

logger = logging.getLogger("rag.llm")


class LLMError(Exception):
    """Provider call failed. The message is safe to show a user."""


class ProviderNotConfigured(LLMError):
    """The requested provider has no API key."""


def _provider_error(provider: str, operation: str, exc: BaseException) -> LLMError:
    """Log the full provider error, return a sanitized one for the client.

    Provider SDKs put the upstream response body in the exception message, and
    those bodies contain request IDs, account hints, and partial key echoes.
    Forwarding that to the browser is an information leak, so the detail is
    logged server-side and the caller gets a status-shaped summary.
    """
    logger.warning("%s %s failed: %s: %s", provider, operation, type(exc).__name__, exc)

    status = getattr(exc, "status_code", None) or getattr(exc, "status", None)
    if status is None:
        response = getattr(exc, "response", None)
        status = getattr(response, "status_code", None) if response is not None else None

    if status == 401 or status == 403:
        return LLMError(
            f"{provider} rejected the configured API key. Check the server's "
            f"credentials."
        )
    if status == 429:
        return LLMError(f"{provider} rate limit reached. Try again shortly.")
    if status is not None and 500 <= int(status) < 600:
        return LLMError(f"{provider} is temporarily unavailable.")
    if isinstance(exc, (httpx.TimeoutException, asyncio.TimeoutError)):
        return LLMError(f"{provider} request timed out.")

    return LLMError(f"{provider} request failed ({type(exc).__name__}).")


@dataclass
class Message:
    role: str  # "system" | "user" | "assistant"
    content: str


@dataclass
class LLMResult:
    text: str
    model: str
    provider: str
    input_tokens: int = 0
    output_tokens: int = 0
    raw_usage: dict = field(default_factory=dict)


def _estimate_tokens(text: str) -> int:
    """Used only when a provider does not report usage."""
    return max(1, len(text) // 4)


# --------------------------------------------------------------------- base


class BaseProvider:
    name = "base"
    default_model = ""

    async def complete(
        self,
        messages: list[Message],
        model: Optional[str] = None,
        temperature: float = 0.2,
        max_tokens: int = 900,
    ) -> LLMResult:
        raise NotImplementedError

    async def stream(
        self,
        messages: list[Message],
        model: Optional[str] = None,
        temperature: float = 0.2,
        max_tokens: int = 900,
    ) -> AsyncIterator[str]:
        """Default streaming: fall back to a single completion.

        Subclasses override with real token streaming.
        """
        result = await self.complete(messages, model, temperature, max_tokens)
        yield result.text


# ------------------------------------------------------------------- OpenAI


class OpenAIProvider(BaseProvider):
    name = "openai"

    def __init__(self):
        self.default_model = Config.OPENAI_MODEL
        self._client = None

    def _get_client(self):
        if not Config.OPENAI_API_KEY:
            raise ProviderNotConfigured("OPENAI_API_KEY is not configured")
        if self._client is None:
            import openai

            self._client = openai.AsyncOpenAI(
                api_key=Config.OPENAI_API_KEY,
                timeout=Config.LLM_TIMEOUT_SECONDS,
            )
        return self._client

    @staticmethod
    def _to_payload(messages: list[Message]) -> list[dict]:
        return [{"role": m.role, "content": m.content} for m in messages]

    async def complete(self, messages, model=None, temperature=0.2, max_tokens=900):
        client = self._get_client()
        model = model or self.default_model
        try:
            response = await client.chat.completions.create(
                model=model,
                messages=self._to_payload(messages),
                temperature=temperature,
                max_tokens=max_tokens,
            )
        except Exception as exc:
            raise _provider_error("OpenAI", "completion", exc) from exc

        usage = getattr(response, "usage", None)
        return LLMResult(
            text=(response.choices[0].message.content or "").strip(),
            model=model,
            provider=self.name,
            input_tokens=getattr(usage, "prompt_tokens", 0) or 0,
            output_tokens=getattr(usage, "completion_tokens", 0) or 0,
        )

    async def stream(self, messages, model=None, temperature=0.2, max_tokens=900):
        client = self._get_client()
        model = model or self.default_model
        try:
            stream = await client.chat.completions.create(
                model=model,
                messages=self._to_payload(messages),
                temperature=temperature,
                max_tokens=max_tokens,
                stream=True,
            )
            async for chunk in stream:
                if not chunk.choices:
                    continue
                delta = chunk.choices[0].delta
                piece = getattr(delta, "content", None)
                if piece:
                    yield piece
        except Exception as exc:
            raise _provider_error("OpenAI", "stream", exc) from exc


# ------------------------------------------------------------------- Cohere


class CohereProvider(BaseProvider):
    """Cohere v2 SDK. Also the provider used for embeddings and reranking."""

    name = "cohere"

    def __init__(self):
        self.default_model = Config.COHERE_MODEL
        self._client = None

    def _get_client(self):
        if not Config.COHERE_API_KEY:
            raise ProviderNotConfigured("COHERE_API_KEY is not configured")
        if self._client is None:
            import cohere

            self._client = cohere.AsyncClientV2(
                api_key=Config.COHERE_API_KEY,
                timeout=Config.LLM_TIMEOUT_SECONDS,
            )
        return self._client

    @staticmethod
    def _to_payload(messages: list[Message]) -> list[dict]:
        return [{"role": m.role, "content": m.content} for m in messages]

    @staticmethod
    def _extract_text(response) -> str:
        """Pull assistant text out of a v2 chat response.

        The content field is a list of typed blocks; we concatenate the text
        ones and ignore anything else the API may add later.
        """
        message = getattr(response, "message", None)
        if message is None:
            return ""
        content = getattr(message, "content", None) or []
        parts = []
        for block in content:
            text = getattr(block, "text", None)
            if text:
                parts.append(text)
            elif isinstance(block, dict) and block.get("text"):
                parts.append(block["text"])
        return "".join(parts).strip()

    @staticmethod
    def _extract_usage(response) -> tuple[int, int]:
        usage = getattr(response, "usage", None)
        tokens = getattr(usage, "tokens", None) if usage else None
        if tokens is None:
            return 0, 0
        return (
            int(getattr(tokens, "input_tokens", 0) or 0),
            int(getattr(tokens, "output_tokens", 0) or 0),
        )

    async def complete(self, messages, model=None, temperature=0.2, max_tokens=900):
        client = self._get_client()
        model = model or self.default_model
        try:
            response = await client.chat(
                model=model,
                messages=self._to_payload(messages),
                temperature=temperature,
                max_tokens=max_tokens,
            )
        except Exception as exc:
            raise _provider_error("Cohere", "completion", exc) from exc

        input_tokens, output_tokens = self._extract_usage(response)
        return LLMResult(
            text=self._extract_text(response),
            model=model,
            provider=self.name,
            input_tokens=input_tokens,
            output_tokens=output_tokens,
        )

    async def stream(self, messages, model=None, temperature=0.2, max_tokens=900):
        client = self._get_client()
        model = model or self.default_model
        try:
            stream = client.chat_stream(
                model=model,
                messages=self._to_payload(messages),
                temperature=temperature,
                max_tokens=max_tokens,
            )
            async for event in stream:
                if getattr(event, "type", None) != "content-delta":
                    continue
                delta = getattr(event, "delta", None)
                message = getattr(delta, "message", None) if delta else None
                content = getattr(message, "content", None) if message else None
                piece = getattr(content, "text", None) if content else None
                if piece:
                    yield piece
        except Exception as exc:
            raise _provider_error("Cohere", "stream", exc) from exc


# -------------------------------------------------------------- TogetherAI


class TogetherAIProvider(BaseProvider):
    """OpenAI-compatible HTTP API, called directly to avoid another SDK."""

    name = "togetherai"
    endpoint = "https://api.together.xyz/v1/chat/completions"

    def __init__(self):
        self.default_model = Config.TOGETHERAI_MODEL

    def _headers(self) -> dict:
        if not Config.TOGETHERAI_API_KEY:
            raise ProviderNotConfigured("TOGETHERAI_API_KEY is not configured")
        return {
            "Authorization": f"Bearer {Config.TOGETHERAI_API_KEY}",
            "Content-Type": "application/json",
        }

    def _body(self, messages, model, temperature, max_tokens, stream=False) -> dict:
        return {
            "model": model or self.default_model,
            "messages": [{"role": m.role, "content": m.content} for m in messages],
            "temperature": temperature,
            "max_tokens": max_tokens,
            "stream": stream,
        }

    async def complete(self, messages, model=None, temperature=0.2, max_tokens=900):
        headers = self._headers()
        model = model or self.default_model
        try:
            async with httpx.AsyncClient(timeout=Config.LLM_TIMEOUT_SECONDS) as client:
                response = await client.post(
                    self.endpoint,
                    headers=headers,
                    json=self._body(messages, model, temperature, max_tokens),
                )
        except httpx.HTTPError as exc:
            raise _provider_error("TogetherAI", "completion", exc) from exc

        if response.status_code != 200:
            # Do not echo the raw body: it can contain request details.
            raise LLMError(
                f"TogetherAI returned HTTP {response.status_code}"
            )

        try:
            payload = response.json()
            text = payload["choices"][0]["message"]["content"] or ""
        except (KeyError, IndexError, ValueError, TypeError) as exc:
            raise LLMError("TogetherAI returned an unexpected response shape") from exc

        usage = payload.get("usage") or {}
        return LLMResult(
            text=text.strip(),
            model=model,
            provider=self.name,
            input_tokens=int(usage.get("prompt_tokens", 0) or 0),
            output_tokens=int(usage.get("completion_tokens", 0) or 0),
        )

    async def stream(self, messages, model=None, temperature=0.2, max_tokens=900):
        headers = self._headers()
        model = model or self.default_model
        body = self._body(messages, model, temperature, max_tokens, stream=True)
        try:
            async with httpx.AsyncClient(timeout=Config.LLM_TIMEOUT_SECONDS) as client:
                async with client.stream(
                    "POST", self.endpoint, headers=headers, json=body
                ) as response:
                    if response.status_code != 200:
                        raise LLMError(
                            f"TogetherAI returned HTTP {response.status_code}"
                        )
                    async for line in response.aiter_lines():
                        if not line or not line.startswith("data:"):
                            continue
                        data = line[len("data:") :].strip()
                        if not data or data == "[DONE]":
                            continue
                        try:
                            chunk = json.loads(data)
                            piece = chunk["choices"][0]["delta"].get("content")
                        except (ValueError, KeyError, IndexError, TypeError):
                            continue
                        if piece:
                            yield piece
        except httpx.HTTPError as exc:
            raise _provider_error("TogetherAI", "stream", exc) from exc


# ------------------------------------------------------------------ registry

_PROVIDERS: dict[str, BaseProvider] = {}
_PROVIDER_CLASSES = {
    "openai": OpenAIProvider,
    "cohere": CohereProvider,
    "togetherai": TogetherAIProvider,
}


def get_provider(name: str) -> BaseProvider:
    key = (name or Config.DEFAULT_PROVIDER).strip().lower()
    if key not in _PROVIDER_CLASSES:
        raise LLMError(
            f"Unsupported provider {name!r}. Available: "
            + ", ".join(sorted(_PROVIDER_CLASSES))
        )
    if key not in _PROVIDERS:
        _PROVIDERS[key] = _PROVIDER_CLASSES[key]()
    return _PROVIDERS[key]


def available_providers() -> list[str]:
    """Providers that actually have a key configured."""
    configured = []
    if Config.OPENAI_API_KEY:
        configured.append("openai")
    if Config.COHERE_API_KEY:
        configured.append("cohere")
    if Config.TOGETHERAI_API_KEY:
        configured.append("togetherai")
    return configured


# ------------------------------------------------------------------ helpers


async def complete(
    messages: list[Message],
    provider: Optional[str] = None,
    model: Optional[str] = None,
    temperature: Optional[float] = None,
    max_tokens: Optional[int] = None,
) -> LLMResult:
    impl = get_provider(provider or Config.DEFAULT_PROVIDER)
    return await impl.complete(
        messages,
        model=model,
        temperature=(
            Config.GENERATION_TEMPERATURE if temperature is None else temperature
        ),
        max_tokens=max_tokens or Config.GENERATION_MAX_TOKENS,
    )


async def utility_complete(
    prompt: str,
    system: str = "",
    max_tokens: int = 300,
    temperature: float = 0.0,
) -> LLMResult:
    """Cheap, deterministic call for query rewriting, grading, chunk context."""
    messages = []
    if system:
        messages.append(Message(role="system", content=system))
    messages.append(Message(role="user", content=prompt))
    impl = get_provider(Config.UTILITY_PROVIDER)
    return await impl.complete(
        messages,
        model=Config.UTILITY_MODEL,
        temperature=temperature,
        max_tokens=max_tokens,
    )


_JSON_BLOCK_RE = re.compile(r"```(?:json)?\s*(.*?)```", re.DOTALL)


def parse_json_loosely(text: str):
    """Best-effort JSON extraction from an LLM response.

    Models wrap JSON in prose or fences often enough that strict parsing is a
    reliability bug. Returns ``None`` if nothing parses -- callers decide the
    fallback rather than getting an exception mid-pipeline.
    """
    if not text:
        return None

    candidates = [text.strip()]

    fenced = _JSON_BLOCK_RE.search(text)
    if fenced:
        candidates.insert(0, fenced.group(1).strip())

    # First balanced-looking object or array in the response.
    for opener, closer in (("{", "}"), ("[", "]")):
        start = text.find(opener)
        end = text.rfind(closer)
        if start != -1 and end > start:
            candidates.append(text[start : end + 1])

    for candidate in candidates:
        try:
            return json.loads(candidate)
        except (ValueError, TypeError):
            continue
    return None


async def gather_limited(coros, limit: int = 4):
    """Run coroutines with bounded concurrency, returning results in order.

    Exceptions are returned in place of results so one failed variant (e.g. a
    single query rewrite) cannot sink the whole retrieval step.
    """
    semaphore = asyncio.Semaphore(limit)

    async def guarded(coro):
        async with semaphore:
            return await coro

    return await asyncio.gather(
        *(guarded(c) for c in coros), return_exceptions=True
    )
