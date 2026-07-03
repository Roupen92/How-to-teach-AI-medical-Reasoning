"""Retriever protocol and the source value object."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Protocol, runtime_checkable

from ..core import GroundingStrength, SourceKind


@dataclass
class RetrievedSource:
    """One evidence item. ``passage`` is the text a claim is verified against — for abstract-level
    sources it is the abstract; for full text it is the specific span (and ``grounding_strength``
    should then be SPAN with ``passage_span`` set)."""

    source_kind: SourceKind
    source_id: str
    title: str = ""
    journal: str = ""
    year: str = ""
    url: str = ""
    passage: str = ""
    article_type: str = ""
    grounding_strength: GroundingStrength = GroundingStrength.DOCUMENT
    passage_span: tuple[int, int] | None = None
    full_text_available: bool = False
    article_type_raw: list[str] = field(default_factory=list)


@runtime_checkable
class Retriever(Protocol):
    def search(self, query: str, *, top_k: int = 5) -> list[RetrievedSource]: ...

    @property
    def name(self) -> str: ...
