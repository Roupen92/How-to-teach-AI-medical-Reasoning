"""Retrieval layer — turns a query into grounded sources the engine can cite.

A ``Retriever`` returns ``RetrievedSource`` objects; the session registers each in the
``EvidenceLedger`` (assigning the ``[N]`` label) and mirrors it into the ``EvidenceGraph`` as a
``Source`` with an honest ``grounding_strength``. Two implementations ship:
- ``MockRetriever`` — canned sources for the offline demo and tests.
- ``PubMedRetriever`` — a minimal, dependency-free NCBI E-utilities client (used in live mode).
"""

from __future__ import annotations

from .base import RetrievedSource, Retriever
from .mock import MockRetriever
from .pubmed import PubMedRetriever

__all__ = ["RetrievedSource", "Retriever", "MockRetriever", "PubMedRetriever"]
