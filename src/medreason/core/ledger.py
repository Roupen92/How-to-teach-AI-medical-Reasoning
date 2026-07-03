"""EvidenceLedger — the per-session dedup registry of retrieved sources.

Ported from the AI Tumor Board's ``app/evidence.py`` and extended for MEDREASON:
- adds an integer ``id`` (the ``label`` stays ``str(id)`` so existing ``[N]`` citation rendering
  keeps working);
- adds ``locus`` and ``grounding_strength`` so the honesty of every citation is explicit;
- adds ``valid_labels()`` to drive citation-valid-by-construction (the synthesis JSON schema's
  ``citations`` field is an enum of these labels, so a fabricated ``[N]`` is unrepresentable).

Retained behaviour:
- dedup by ``(source_kind, source_id)``;
- ``retrieved_by`` vs ``cited_by`` split — only *cited* entries surface in the final references;
- ``count_for`` powers the retrieve-or-abstain gate (counts retrievals, not citations).
"""

from __future__ import annotations

import re
import threading
from dataclasses import asdict, dataclass, field

from .enums import GroundingStrength

_HTML_TAG_RE = re.compile(r"<[^>]+>")


def _strip_html(s: str) -> str:
    """PubMed and others embed <sup>/<i>/<b> in titles and abstracts; render as plain text."""
    if not s:
        return s
    return _HTML_TAG_RE.sub("", s)


@dataclass
class EvidenceEntry:
    id: int
    label: str                    # str(id) — the [N] citation token
    source_kind: str              # SourceKind value: "pubmed" | "clinical_trial" | "guideline_node" | ...
    source_id: str                # PMID, NCT id, node_id, RxCUI pair, ...
    locus: str = ""               # human-readable pointer, e.g. "pubmed:PMID12345" or "pmc_fulltext"
    grounding_strength: GroundingStrength = GroundingStrength.DOCUMENT
    title: str = ""
    journal: str = ""
    year: str = ""
    url: str = ""
    summary: str = ""             # short excerpt for the LLM (abstract or key facts)
    full_text_available: bool = False
    article_type: str = ""
    article_type_raw: list[str] = field(default_factory=list)
    retrieved_by: set[str] = field(default_factory=set)
    cited_by: set[str] = field(default_factory=set)

    def public(self) -> dict:
        d = asdict(self)
        d["grounding_strength"] = self.grounding_strength.value
        d["retrieved_by"] = sorted(self.retrieved_by)
        d["cited_by"] = sorted(self.cited_by)
        return d


class EvidenceLedger:
    """Thread-safe in-memory ledger. One per reasoning session (lives in medreason-core)."""

    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._by_key: dict[tuple[str, str], EvidenceEntry] = {}
        self._by_label: dict[str, EvidenceEntry] = {}
        self._order: list[str] = []

    @staticmethod
    def _key(kind: str, sid: str) -> tuple[str, str]:
        return (kind, str(sid).strip())

    def add(
        self,
        *,
        source_kind: str,
        source_id: str,
        locus: str = "",
        grounding_strength: GroundingStrength = GroundingStrength.DOCUMENT,
        title: str = "",
        journal: str = "",
        year: str = "",
        url: str = "",
        summary: str = "",
        full_text_available: bool = False,
        article_type: str = "",
        article_type_raw: list[str] | None = None,
        retrieved_by: str | None = None,
    ) -> EvidenceEntry:
        title = _strip_html(title)
        summary = _strip_html(summary)
        journal = _strip_html(journal)
        with self._lock:
            key = self._key(source_kind, source_id)
            entry = self._by_key.get(key)
            if entry is None:
                new_id = len(self._order) + 1
                label = str(new_id)
                entry = EvidenceEntry(
                    id=new_id,
                    label=label,
                    source_kind=source_kind,
                    source_id=str(source_id).strip(),
                    locus=locus or f"{source_kind}:{str(source_id).strip()}",
                    grounding_strength=grounding_strength,
                    title=title,
                    journal=journal,
                    year=year,
                    url=url,
                    summary=summary,
                    full_text_available=full_text_available,
                    article_type=article_type,
                    article_type_raw=list(article_type_raw or []),
                )
                self._by_key[key] = entry
                self._by_label[label] = entry
                self._order.append(label)
            else:
                # Upgrade an existing entry if richer data arrived.
                if title and not entry.title:
                    entry.title = title
                if journal and not entry.journal:
                    entry.journal = journal
                if year and not entry.year:
                    entry.year = year
                if url and not entry.url:
                    entry.url = url
                if summary and len(summary) > len(entry.summary):
                    entry.summary = summary
                if full_text_available:
                    entry.full_text_available = True
                if article_type and not entry.article_type:
                    entry.article_type = article_type
                if article_type_raw and not entry.article_type_raw:
                    entry.article_type_raw = list(article_type_raw)
                # Grounding may only be UPGRADED (never silently downgraded).
                if _grounding_rank(grounding_strength) > _grounding_rank(entry.grounding_strength):
                    entry.grounding_strength = grounding_strength
                    if locus:
                        entry.locus = locus
            if retrieved_by:
                entry.retrieved_by.add(retrieved_by)
            return entry

    def mark_cited(self, label: str, specialist_id: str) -> bool:
        """Called AFTER a draft's [N] citations are verified against the ledger. Returns whether
        the label existed (only marked entries surface in the final references panel)."""
        with self._lock:
            entry = self._by_label.get(str(label))
            if entry is None:
                return False
            entry.cited_by.add(specialist_id)
            return True

    def get_by_label(self, label: str) -> EvidenceEntry | None:
        with self._lock:
            return self._by_label.get(str(label))

    def get_by_id(self, entry_id: int) -> EvidenceEntry | None:
        return self.get_by_label(str(entry_id))

    def all(self) -> list[EvidenceEntry]:
        with self._lock:
            return [self._by_label[lbl] for lbl in self._order]

    def valid_labels(self) -> list[str]:
        """The exact set of citation tokens that exist this session — the enum domain for
        citation-valid-by-construction synthesis."""
        with self._lock:
            return list(self._order)

    def count_for(self, specialist_id: str) -> int:
        """'Did this agent retrieve anything?' — the retrieve-or-abstain gate. Counts retrievals,
        not citations: searched-but-not-yet-cited is not the same as never-searched."""
        with self._lock:
            return sum(1 for e in self._by_label.values() if specialist_id in e.retrieved_by)

    def public_list(self) -> list[dict]:
        """Only entries some agent actually cited make it into the references panel."""
        with self._lock:
            return [e.public() for e in self.all() if e.cited_by]


def _grounding_rank(g: GroundingStrength) -> int:
    """Ordering for 'upgrade only' merges: a pinned span is the strongest visible support."""
    return {
        GroundingStrength.CURATED_NODE: 0,
        GroundingStrength.DOCUMENT: 1,
        GroundingStrength.SPAN: 2,
    }[g]
