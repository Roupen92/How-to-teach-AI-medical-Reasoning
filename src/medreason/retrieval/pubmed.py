"""Minimal, dependency-free PubMed retriever via NCBI E-utilities.

Deliberately small: ``esearch`` -> ``efetch`` (XML) -> abstract text, using only the standard
library (``urllib`` + ``xml.etree``). This avoids a biopython dependency for the runnable slice;
the richer strength-ranked retriever from the AI Tumor Board can be ported in later. Abstract-level
results are grounded as DOCUMENT (no verified span). Network failures degrade to an empty list so a
transient outage never crashes a reasoning session.
"""

from __future__ import annotations

import os
import time
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET

from ..core import GroundingStrength, SourceKind
from .base import RetrievedSource, Retriever

_EUTILS = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils"
_UA = "medreason/0.0.1 (research; contact via NCBI_EMAIL)"


class PubMedRetriever(Retriever):
    def __init__(self, api_key: str | None = None, email: str | None = None, min_interval: float = 0.35) -> None:
        self._api_key = api_key or os.getenv("NCBI_API_KEY")
        self._email = email or os.getenv("NCBI_EMAIL")
        self._min_interval = min_interval
        self._last = 0.0

    @property
    def name(self) -> str:
        return "pubmed"

    def _throttle(self) -> None:
        wait = self._min_interval - (time.monotonic() - self._last)
        if wait > 0:
            time.sleep(wait)
        self._last = time.monotonic()

    def _get(self, path: str, params: dict[str, str]) -> bytes:
        if self._api_key:
            params["api_key"] = self._api_key
        if self._email:
            params["email"] = self._email
        url = f"{_EUTILS}/{path}?{urllib.parse.urlencode(params)}"
        req = urllib.request.Request(url, headers={"User-Agent": _UA})
        self._throttle()
        with urllib.request.urlopen(req, timeout=20) as resp:  # noqa: S310 (trusted host)
            return resp.read()

    def search(self, query: str, *, top_k: int = 5) -> list[RetrievedSource]:
        try:
            ids = self._esearch(query, top_k)
            if not ids:
                return []
            return self._efetch(ids)
        except Exception:  # noqa: BLE001 - never let retrieval crash a session
            return []

    def _esearch(self, query: str, top_k: int) -> list[str]:
        raw = self._get("esearch.fcgi", {"db": "pubmed", "term": query, "retmax": str(top_k), "retmode": "xml"})
        root = ET.fromstring(raw)
        return [el.text for el in root.findall(".//IdList/Id") if el.text]

    def _efetch(self, ids: list[str]) -> list[RetrievedSource]:
        raw = self._get("efetch.fcgi", {"db": "pubmed", "id": ",".join(ids), "retmode": "xml"})
        root = ET.fromstring(raw)
        out: list[RetrievedSource] = []
        for art in root.findall(".//PubmedArticle"):
            pmid = _text(art.find(".//PMID"))
            title = _text(art.find(".//ArticleTitle"))
            abstract = " ".join(_text(a) for a in art.findall(".//Abstract/AbstractText")).strip()
            journal = _text(art.find(".//Journal/Title"))
            year = _text(art.find(".//JournalIssue/PubDate/Year")) or _text(art.find(".//PubDate/Year"))
            ptypes = [_text(p) for p in art.findall(".//PublicationType") if _text(p)]
            if not pmid:
                continue
            out.append(
                RetrievedSource(
                    source_kind=SourceKind.PUBMED,
                    source_id=pmid,
                    title=title,
                    journal=journal,
                    year=year,
                    url=f"https://pubmed.ncbi.nlm.nih.gov/{pmid}/",
                    passage=abstract or title,
                    article_type=ptypes[0] if ptypes else "",
                    article_type_raw=ptypes,
                    grounding_strength=GroundingStrength.DOCUMENT,
                )
            )
        return out


def _text(el: ET.Element | None) -> str:
    if el is None:
        return ""
    return "".join(el.itertext()).strip()
