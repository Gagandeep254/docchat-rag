"""Provider-agnostic LLM layer.

The RAG pipeline only needs two operations — ``generate`` (full answer) and
``stream`` (token stream) — so everything depends on the small :class:`LLM`
protocol. Two backends implement it:

* :class:`ClaudeLLM` — the Anthropic SDK (paid, best quality).
* :class:`OpenAICompatLLM` — any OpenAI-compatible endpoint: Google Gemini and
  Groq (free tiers), OpenRouter, or a local Ollama server.

| provider          | cost                     | key env var        |
|-------------------|--------------------------|--------------------|
| gemini (default)  | free tier                | GEMINI_API_KEY     |
| groq              | free tier                | GROQ_API_KEY       |
| openrouter        | free models available    | OPENROUTER_API_KEY |
| ollama            | free, runs locally       | (none)             |
| anthropic         | paid, best quality       | ANTHROPIC_API_KEY  |
| openai_compatible | any other endpoint       | OPENAI_API_KEY     |
"""

from __future__ import annotations

import json
import logging
import os
import re
import threading
import time
from collections.abc import Iterator
from dataclasses import dataclass
from typing import Protocol, TypeVar

from pydantic import BaseModel, ValidationError

from docchat.config import Settings

log = logging.getLogger(__name__)

T = TypeVar("T", bound=BaseModel)


class LLMError(RuntimeError):
    """The model could not produce a usable response."""


class SetupError(LLMError):
    """The provider is not configured (missing key, model or URL)."""


@dataclass
class Usage:
    calls: int = 0
    input_tokens: int = 0
    output_tokens: int = 0

    def add(self, input_tokens: int | None, output_tokens: int | None) -> None:
        self.calls += 1
        self.input_tokens += input_tokens or 0
        self.output_tokens += output_tokens or 0

    def snapshot(self) -> dict[str, int]:
        return {"calls": self.calls, "input_tokens": self.input_tokens,
                "output_tokens": self.output_tokens}


class LLM(Protocol):
    model: str
    usage: Usage

    def generate(self, *, system: str, messages: list[dict]) -> str: ...

    def stream(self, *, system: str, messages: list[dict]) -> Iterator[str]: ...


# --------------------------------------------------------------------------- presets


@dataclass(frozen=True)
class Preset:
    base_url: str | None
    key_env: str | None
    default_model: str | None
    min_interval_s: float  # spacing between calls, to stay under free-tier RPM limits
    key_url: str


PRESETS: dict[str, Preset] = {
    "gemini": Preset("https://generativelanguage.googleapis.com/v1beta/openai/",
                     "GEMINI_API_KEY", "gemini-flash-latest", 4.0,
                     "https://aistudio.google.com/apikey"),
    "groq": Preset("https://api.groq.com/openai/v1", "GROQ_API_KEY",
                   "openai/gpt-oss-120b", 2.0, "https://console.groq.com/keys"),
    "openrouter": Preset("https://openrouter.ai/api/v1", "OPENROUTER_API_KEY", None, 3.0,
                         "https://openrouter.ai/keys"),
    "ollama": Preset("http://localhost:11434/v1", None, "qwen2.5:1.5b", 0.0,
                     "https://ollama.com/download"),
    "anthropic": Preset(None, "ANTHROPIC_API_KEY", "claude-opus-5-5", 0.0,
                        "https://console.anthropic.com"),
    "openai_compatible": Preset(None, "OPENAI_API_KEY", None, 0.0, ""),
}


def resolved_model(settings: Settings, judge: bool = False) -> str | None:
    if judge and settings.judge_model:
        return settings.judge_model
    return settings.model or PRESETS[settings.provider].default_model


def provider_key(env_name: str) -> str:
    """The API key from the environment, without the stray spaces a paste can bring."""
    return os.environ.get(env_name, "").strip().strip("'\"")


def missing_setup(settings: Settings) -> str | None:
    """A human-readable setup problem, or None when the provider is ready."""
    preset = PRESETS[settings.provider]
    key = provider_key(preset.key_env) if preset.key_env else "-"
    if not key or key.startswith("your-"):  # unset, or the .env.example placeholder
        where = f" Get a key at {preset.key_url}" if preset.key_url else ""
        return f"{preset.key_env} is not set for provider '{settings.provider}'.{where}"
    if not resolved_model(settings):
        return f"Provider '{settings.provider}' needs DOCCHAT_MODEL to be set."
    if settings.provider == "openai_compatible" and not settings.base_url:
        return "Provider 'openai_compatible' needs DOCCHAT_BASE_URL."
    return None


def make_llm(settings: Settings, judge: bool = False) -> LLM:
    if problem := missing_setup(settings):
        raise SetupError(problem)
    model = resolved_model(settings, judge=judge)
    if settings.provider == "anthropic":
        return ClaudeLLM(model=model, max_tokens=settings.max_tokens, effort=settings.effort)
    preset = PRESETS[settings.provider]
    interval = (settings.min_seconds_between_calls
                if settings.min_seconds_between_calls is not None else preset.min_interval_s)
    return OpenAICompatLLM(
        model=model,
        base_url=settings.base_url or preset.base_url,
        api_key=provider_key(preset.key_env) if preset.key_env else "ollama",
        max_tokens=settings.max_tokens,
        min_interval_s=interval,
    )


# --------------------------------------------------------------------------- Claude

# Models that accept the server-side refusal fallback (`fallbacks: "default"`).
FALLBACK_MODELS = {"claude-opus-5-5", "claude-sonnet-5-5", "claude-opus-5",
                   "claude-fable-5-1", "claude-fable-5-2"}
FALLBACK_BETA = "server-side-fallback-2026-07-01"


class ClaudeLLM:
    def __init__(self, model: str, max_tokens: int = 4096, effort: str = "low",
                 client: object | None = None):
        import anthropic

        self.model = model
        self.max_tokens = max_tokens
        self.effort = effort
        self.client = client or anthropic.Anthropic(max_retries=4)
        self.usage = Usage()

    def _kwargs(self, system: str, messages: list[dict]) -> dict:
        kwargs: dict = {
            "model": self.model,
            "max_tokens": self.max_tokens,
            # The system prompt is identical on every call, so cache it.
            "system": [{"type": "text", "text": system, "cache_control": {"type": "ephemeral"}}],
            "messages": messages,
            "output_config": {"effort": self.effort},
            "betas": [],
        }
        if self.model in FALLBACK_MODELS:
            kwargs["betas"] = [FALLBACK_BETA]
            kwargs["fallbacks"] = "default"
        return kwargs

    def _check(self, message: object) -> str:
        usage = getattr(message, "usage", None)
        self.usage.add(getattr(usage, "input_tokens", 0), getattr(usage, "output_tokens", 0))
        if getattr(message, "stop_reason", None) == "refusal":
            raise LLMError(f"Model declined the request: {getattr(message, 'stop_details', '')}")
        return "".join(b.text for b in message.content if b.type == "text").strip()

    def generate(self, *, system: str, messages: list[dict]) -> str:
        return self._check(self.client.beta.messages.create(**self._kwargs(system, messages)))

    def stream(self, *, system: str, messages: list[dict]) -> Iterator[str]:
        with self.client.beta.messages.stream(**self._kwargs(system, messages)) as s:
            yield from s.text_stream
            final = s.get_final_message()
        self._check(final)


# --------------------------------------------------------------------------- OpenAI-compatible

_THINK_RE = re.compile(r"<think>.*?</think>", re.DOTALL)


def provider_message(error: Exception) -> str:
    """The provider's own reason for an error. Gemini sends it inside a list, which the
    OpenAI SDK doesn't unpack, so its str() is only "Error code: 400"."""
    body = getattr(error, "body", None)
    if isinstance(body, list) and body:
        body = body[0]
    if isinstance(body, dict):
        inner = body.get("error", body)
        if isinstance(inner, dict) and inner.get("message"):
            return str(inner["message"])
    return str(error)


class OpenAICompatLLM:
    def __init__(self, model: str, base_url: str | None, api_key: str, max_tokens: int = 4096,
                 min_interval_s: float = 0.0, max_retries: int = 6, client: object | None = None):
        import openai

        self.model = model
        self.max_tokens = max_tokens
        self.min_interval_s = min_interval_s
        self.client = client or openai.OpenAI(base_url=base_url, api_key=api_key,
                                              max_retries=max_retries)
        self.usage = Usage()
        self._lock = threading.Lock()
        self._last_call = 0.0

    def _wait_turn(self) -> None:
        """Space calls out so free-tier requests-per-minute limits are not hit."""
        with self._lock:
            delay = self._last_call + self.min_interval_s - time.monotonic()
            if delay > 0:
                time.sleep(delay)
            self._last_call = time.monotonic()

    def _messages(self, system: str, messages: list[dict]) -> list[dict]:
        return [{"role": "system", "content": system}, *messages]

    def _create(self, system: str, messages: list[dict], **kwargs):
        import openai

        try:
            return self.client.chat.completions.create(
                model=self.model, messages=self._messages(system, messages),
                max_tokens=self.max_tokens, **kwargs)
        except (openai.AuthenticationError, openai.PermissionDeniedError,
                openai.BadRequestError, openai.NotFoundError) as e:
            # Gemini answers a wrong key with a bare "Error code: 400"; say what to check.
            raise LLMError(f"The model provider rejected the request (HTTP {e.status_code}): "
                           f"{provider_message(e)}. Check that the API key is correct and that "
                           f"the model '{self.model}' exists.") from e

    def generate(self, *, system: str, messages: list[dict]) -> str:
        self._wait_turn()
        resp = self._create(system, messages)
        usage = getattr(resp, "usage", None)
        self.usage.add(getattr(usage, "prompt_tokens", 0), getattr(usage, "completion_tokens", 0))
        if not resp.choices:
            raise LLMError("Provider returned no choices")
        text = resp.choices[0].message.content or ""
        # Local reasoning models (qwen3, deepseek-r1) may inline their thinking.
        return _THINK_RE.sub("", text).strip()

    def stream(self, *, system: str, messages: list[dict]) -> Iterator[str]:
        self._wait_turn()
        stream = self._create(system, messages, stream=True)
        in_think = False
        n_out = 0
        for chunk in stream:
            if not chunk.choices:
                continue
            delta = chunk.choices[0].delta.content or ""
            # Drop inline <think>...</think> sections while streaming.
            if "<think>" in delta:
                in_think = True
                delta = delta.split("<think>", 1)[0]
            if in_think:
                if "</think>" not in delta:
                    continue
                in_think = False
                delta = delta.split("</think>", 1)[1]
            if delta:
                n_out += len(delta) // 4
                yield delta
        self.usage.add(None, n_out)  # streamed usage is an estimate (~4 chars/token)


# --------------------------------------------------------------------------- JSON output


def _json_objects(text: str) -> list[dict]:
    """Every top-level JSON object in ``text``, in order.

    Models may wrap JSON in prose or a code fence, or emit several objects in a
    row; each one is decoded on its own instead of spanning first "{" to last "}".
    """
    decoder = json.JSONDecoder()
    found: list[dict] = []
    pos = text.find("{")
    while pos != -1:
        try:
            obj, end = decoder.raw_decode(text, pos)
        except json.JSONDecodeError:
            pos = text.find("{", pos + 1)
            continue
        if isinstance(obj, dict):
            found.append(obj)
        pos = text.find("{", end)
    return found


def parse_json_as(text: str, schema: type[T]) -> T:
    """The first JSON object in ``text`` that validates against ``schema``."""
    objects = _json_objects(text)
    if not objects:
        raise ValueError("no JSON object in response")
    first_error: ValidationError | None = None
    for obj in objects:
        try:
            return schema.model_validate(obj)
        except ValidationError as e:
            first_error = first_error or e
    raise first_error


def generate_json(llm: LLM, *, system: str, prompt: str, schema: type[T],
                  attempts: int = 3) -> T:
    """Ask for a JSON object matching ``schema``; validate, and retry with the error.

    Plain prompting + validation works the same on every provider (some
    OpenAI-compatible servers do not support constrained JSON output).
    """
    schema_json = json.dumps(schema.model_json_schema(), separators=(",", ":"))
    full_system = (f"{system}\n\nRespond with ONLY one JSON object (no prose, no code fence) "
                   f"that validates against this JSON schema:\n{schema_json}")
    messages = [{"role": "user", "content": prompt}]
    last_error: Exception | None = None
    for _ in range(attempts):
        text = llm.generate(system=full_system, messages=messages)
        try:
            return parse_json_as(text, schema)
        except (ValueError, ValidationError) as e:
            last_error = e
            messages = [*messages, {"role": "assistant", "content": text},
                        {"role": "user", "content": f"That was not valid: {e}. "
                                                    "Return only the corrected JSON object."}]
    raise LLMError(f"Model did not return a valid {schema.__name__}: {last_error}")
