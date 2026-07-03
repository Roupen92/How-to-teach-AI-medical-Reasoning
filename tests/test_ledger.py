"""Tests for the EvidenceLedger — dedup, citation gating, retrieve-or-abstain, grounding upgrades."""

import pytest

from medreason.core import EvidenceLedger, GroundingStrength


def test_labels_are_sequential_and_dedup_by_source() -> None:
    led = EvidenceLedger()
    e1 = led.add(source_kind="pubmed", source_id="111", title="A", retrieved_by="med_onc")
    e2 = led.add(source_kind="pubmed", source_id="222", title="B", retrieved_by="med_onc")
    # same source again -> dedup, same label, no new id
    e1b = led.add(source_kind="pubmed", source_id="111", retrieved_by="rad_onc")

    assert (e1.id, e1.label) == (1, "1")
    assert (e2.id, e2.label) == (2, "2")
    assert e1b.label == "1"
    assert led.valid_labels() == ["1", "2"]
    # retrieved_by accumulates across agents
    assert e1.retrieved_by == {"med_onc", "rad_onc"}


def test_only_cited_entries_are_public() -> None:
    led = EvidenceLedger()
    led.add(source_kind="pubmed", source_id="111", title="A", retrieved_by="med_onc")
    led.add(source_kind="pubmed", source_id="222", title="B", retrieved_by="med_onc")

    assert led.public_list() == []  # retrieved but nothing cited yet
    assert led.mark_cited("1", "med_onc") is True
    pub = led.public_list()
    assert [p["label"] for p in pub] == ["1"]
    assert pub[0]["cited_by"] == ["med_onc"]


def test_mark_cited_unknown_label_returns_false() -> None:
    led = EvidenceLedger()
    led.add(source_kind="pubmed", source_id="111")
    assert led.mark_cited("99", "med_onc") is False


def test_count_for_powers_retrieve_or_abstain_gate() -> None:
    led = EvidenceLedger()
    assert led.count_for("molecular") == 0  # never searched -> must abstain
    led.add(source_kind="civic", source_id="BRAF-V600E", retrieved_by="molecular")
    assert led.count_for("molecular") == 1
    assert led.count_for("pharm") == 0


def test_grounding_is_upgrade_only() -> None:
    led = EvidenceLedger()
    # first seen as a document-level abstract
    led.add(source_kind="pubmed", source_id="111", grounding_strength=GroundingStrength.DOCUMENT)
    # later the full text arrives -> upgrade to span-level
    e = led.add(
        source_kind="pubmed",
        source_id="111",
        grounding_strength=GroundingStrength.SPAN,
        locus="pmc_fulltext:PMC1",
    )
    assert e.grounding_strength is GroundingStrength.SPAN
    # a weaker curated-node claim must NOT downgrade an existing span
    e2 = led.add(source_kind="pubmed", source_id="111", grounding_strength=GroundingStrength.CURATED_NODE)
    assert e2.grounding_strength is GroundingStrength.SPAN


def test_html_is_stripped_from_titles_and_abstracts() -> None:
    led = EvidenceLedger()
    e = led.add(source_kind="pubmed", source_id="111", title="Effect of <i>BRAF</i>", summary="<sup>1</sup>result")
    assert e.title == "Effect of BRAF"
    assert e.summary == "1result"


def test_get_by_id_and_label_agree() -> None:
    led = EvidenceLedger()
    e = led.add(source_kind="fda", source_id="NDA-1")
    assert led.get_by_label("1") is e
    assert led.get_by_id(1) is e
    assert led.get_by_label("nope") is None
