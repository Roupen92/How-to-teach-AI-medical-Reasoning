"""In-memory retriever for the offline demo and tests.

Preloaded with a fixed source list; ``search`` returns them all (optionally capped). The point of
the demo is to exercise the grounding/verification machinery, so the passages here deliberately
*contain* the facts the demo draft cites — a verifier that works will pass them, and a fabricated
citation will still be rejected because it is not in the ledger's label set.
"""

from __future__ import annotations

from .base import RetrievedSource, Retriever


class MockRetriever(Retriever):
    def __init__(self, sources: list[RetrievedSource]) -> None:
        self._sources = list(sources)

    @property
    def name(self) -> str:
        return "mock"

    def search(self, query: str, *, top_k: int = 5) -> list[RetrievedSource]:
        return list(self._sources)[:top_k]
