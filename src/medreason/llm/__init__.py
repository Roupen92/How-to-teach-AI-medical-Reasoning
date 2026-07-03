"""Provider-agnostic LLM access for MEDREASON.

The engine talks to an ``LLMClient`` and never to a vendor SDK directly. Two implementations:
- ``MockLLMClient`` — pure Python, returns canned structured output keyed by ``task``. Powers the
  offline ``--demo`` and the tests; no network, no API key, no extra dependency.
- ``LiveLLMClient`` — OpenAI-compatible (works against OpenAI or Gemini's OpenAI-compat endpoint,
  matching the AI Tumor Board's wrapper). Imported lazily so the demo runs without ``openai``.
"""

from __future__ import annotations

from .client import LiveLLMClient, LLMClient, MockLLMClient, get_default_client

__all__ = ["LLMClient", "MockLLMClient", "LiveLLMClient", "get_default_client"]
