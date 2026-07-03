"""LLM client implementations."""

from __future__ import annotations

import copy
import json
import os
import re
from typing import Any, Protocol, runtime_checkable

_FENCE_RE = re.compile(r"^```(?:json)?\s*|\s*```$", re.MULTILINE)


class LLMUnavailable(RuntimeError):
    """Raised when a live client is requested but no provider/key/SDK is available."""


@runtime_checkable
class LLMClient(Protocol):
    """The whole surface the engine depends on. ``task`` is an opaque label the mock keys on and
    the live client ignores; ``system`` and ``prompt`` are the real content."""

    def json(self, *, task: str, system: str, prompt: str, schema: dict | None = None) -> Any: ...

    def text(self, *, task: str, system: str, prompt: str) -> str: ...

    @property
    def name(self) -> str: ...


# --------------------------------------------------------------------------- #
# Mock
# --------------------------------------------------------------------------- #


class MockLLMClient:
    """Returns canned output from a ``script`` mapping ``task`` -> value. Deterministic.

    ``json`` returns a deep copy so callers can mutate results without corrupting the script.
    A missing task raises loudly — a silent empty result would hide a broken demo.
    """

    def __init__(self, script: dict[str, Any] | None = None) -> None:
        self._script = script or {}

    @property
    def name(self) -> str:
        return "mock"

    def json(self, *, task: str, system: str, prompt: str, schema: dict | None = None) -> Any:
        if task not in self._script:
            raise KeyError(f"MockLLMClient has no scripted response for task {task!r}")
        return copy.deepcopy(self._script[task])

    def text(self, *, task: str, system: str, prompt: str) -> str:
        val = self._script.get(task, "")
        return val if isinstance(val, str) else json.dumps(val)


# --------------------------------------------------------------------------- #
# Live (OpenAI-compatible; OpenAI or Gemini)
# --------------------------------------------------------------------------- #

_GEMINI_BASE = "https://generativelanguage.googleapis.com/v1beta/openai/"


class LiveLLMClient:
    """Thin OpenAI-SDK wrapper. Provider inferred from env unless overridden.

    Env:
      MEDREASON_PROVIDER = openai | gemini  (else inferred from which key is set)
      MEDREASON_MODEL    = model id         (else a sensible per-provider default)
      OPENAI_API_KEY / GEMINI_API_KEY
    """

    def __init__(self, provider: str | None = None, model: str | None = None) -> None:
        provider = (provider or os.getenv("MEDREASON_PROVIDER") or "").lower()
        if not provider:
            # Claude is the preferred reasoning substrate; fall back to OpenAI/Gemini if that's what's set.
            if os.getenv("ANTHROPIC_API_KEY"):
                provider = "anthropic"
            elif os.getenv("OPENAI_API_KEY"):
                provider = "openai"
            elif os.getenv("GEMINI_API_KEY"):
                provider = "gemini"
            else:
                raise LLMUnavailable(
                    "No LLM provider configured. Set ANTHROPIC_API_KEY (recommended), OPENAI_API_KEY, "
                    "or GEMINI_API_KEY (or run with --demo for the offline mock)."
                )
        self._provider = provider

        if provider == "anthropic":
            try:
                from anthropic import Anthropic  # lazy: demo/tests don't need this installed
            except ImportError as exc:  # pragma: no cover - environment dependent
                raise LLMUnavailable("The 'anthropic' package is not installed. `pip install anthropic` or use --demo.") from exc
            key = os.getenv("ANTHROPIC_API_KEY")
            if not key:
                raise LLMUnavailable("MEDREASON_PROVIDER=anthropic but ANTHROPIC_API_KEY is unset.")
            self._client = Anthropic(api_key=key)
            # Sonnet 5 is a strong, fast default; switch to claude-opus-4-8 via MEDREASON_MODEL for
            # the hardest reasoning (differential hypothesis tracking, challenger, calibration).
            self._model = model or os.getenv("MEDREASON_MODEL") or "claude-sonnet-5"
            return

        try:
            from openai import OpenAI  # lazy: demo/tests don't need this installed
        except ImportError as exc:  # pragma: no cover - environment dependent
            raise LLMUnavailable("The 'openai' package is not installed. `pip install openai` or use --demo.") from exc

        if provider == "gemini":
            key = os.getenv("GEMINI_API_KEY")
            if not key:
                raise LLMUnavailable("MEDREASON_PROVIDER=gemini but GEMINI_API_KEY is unset.")
            self._client = OpenAI(api_key=key, base_url=_GEMINI_BASE)
            self._model = model or os.getenv("MEDREASON_MODEL") or "gemini-2.5-flash"
        elif provider == "openai":
            key = os.getenv("OPENAI_API_KEY")
            if not key:
                raise LLMUnavailable("MEDREASON_PROVIDER=openai but OPENAI_API_KEY is unset.")
            self._client = OpenAI(api_key=key)
            self._model = model or os.getenv("MEDREASON_MODEL") or "gpt-4o-mini"
        else:
            raise LLMUnavailable(f"Unknown provider {provider!r} (expected 'anthropic', 'openai', or 'gemini').")

    @property
    def name(self) -> str:
        return f"{self._provider}:{self._model}"

    def _chat(self, system: str, prompt: str) -> str:
        if self._provider == "anthropic":
            resp = self._client.messages.create(
                model=self._model,
                max_tokens=4096,
                system=system,
                messages=[{"role": "user", "content": prompt}],
            )
            return "".join(getattr(b, "text", "") for b in resp.content).strip()
        resp = self._client.chat.completions.create(
            model=self._model,
            messages=[{"role": "system", "content": system}, {"role": "user", "content": prompt}],
        )
        return (resp.choices[0].message.content or "").strip()

    def text(self, *, task: str, system: str, prompt: str) -> str:
        return self._chat(system, prompt)

    def json(self, *, task: str, system: str, prompt: str, schema: dict | None = None) -> Any:
        sys = system + "\n\nReturn ONLY valid JSON. No prose, no markdown fences."
        raw = self._chat(sys, prompt)
        try:
            return _loads(raw)
        except ValueError:
            # one corrective retry
            raw2 = self._chat(sys, prompt + "\n\nYour previous reply was not valid JSON. Return ONLY the JSON.")
            return _loads(raw2)


def _loads(raw: str) -> Any:
    cleaned = _FENCE_RE.sub("", raw).strip()
    try:
        return json.loads(cleaned)
    except json.JSONDecodeError as exc:
        # best-effort: grab the outermost JSON object/array
        m = re.search(r"[\{\[].*[\}\]]", cleaned, re.DOTALL)
        if m:
            return json.loads(m.group(0))
        raise ValueError(f"could not parse JSON from model output: {raw[:200]!r}") from exc


def get_default_client(prefer_mock: bool = False) -> LLMClient:
    """Return a live client if a provider is configured, else raise. ``prefer_mock`` short-circuits
    to an (empty) mock, used only when the caller supplies its own script."""
    if prefer_mock:
        return MockLLMClient()
    return LiveLLMClient()
