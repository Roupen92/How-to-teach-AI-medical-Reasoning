"""A self-contained demo: a case, canned evidence, and a scripted model, wired into a session.

Runs fully offline (no API key, no network, no ``openai`` package). It is built to *demonstrate the
guarantees*, not to fake intelligence: the scripted assessment includes two bad statements — one
citing a non-existent source [9], one asserting the wrong cycle count — and you can watch the engine
DELETE both while keeping the four that a cited passage actually supports.
"""

from __future__ import annotations

from ..core import GroundingStrength, SourceKind
from ..llm import MockLLMClient
from ..retrieval import MockRetriever, RetrievedSource
from .session import ReasoningSession

DEMO_CASE_TEXT = (
    "72-year-old man with 6 weeks of progressive, painless left cervical lymphadenopathy, drenching "
    "night sweats, and 8 kg unintentional weight loss. Serum LDH is elevated. Excisional lymph node "
    "biopsy shows diffuse large B-cell lymphoma, non-germinal-center subtype. ECOG performance "
    "status 1. Baseline LVEF 55%. No prior treatment."
)

DEMO_SOURCES = [
    RetrievedSource(
        source_kind=SourceKind.PUBMED, source_id="26980727",
        title="Diffuse large B-cell lymphoma: diagnosis, risk-stratification, and management",
        journal="Am J Hematol", year="2019",
        url="https://pubmed.ncbi.nlm.nih.gov/26980727/",
        article_type="Review",
        passage=(
            "Diffuse large B-cell lymphoma is the most common aggressive non-Hodgkin lymphoma. "
            "Staging uses the Ann Arbor system with PET-CT, and the International Prognostic Index "
            "(IPI) stratifies risk. Elevated LDH and advanced stage are adverse prognostic factors."
        ),
    ),
    RetrievedSource(
        source_kind=SourceKind.PUBMED, source_id="11807147",
        title="CHOP chemotherapy plus rituximab compared with CHOP alone in diffuse large-B-cell lymphoma",
        journal="N Engl J Med", year="2002",
        url="https://pubmed.ncbi.nlm.nih.gov/11807147/",
        article_type="Randomized Controlled Trial",
        passage=(
            "Rituximab plus CHOP (R-CHOP) given every 21 days for 6 cycles is a standard first-line "
            "treatment for diffuse large B-cell lymphoma. Baseline assessment of left ventricular "
            "ejection fraction is recommended before anthracycline-based therapy because doxorubicin "
            "is cardiotoxic."
        ),
    ),
    RetrievedSource(
        source_kind=SourceKind.PUBMED, source_id="24705333",
        title="Cell-of-origin classification and prognosis in diffuse large B-cell lymphoma",
        journal="Blood", year="2014",
        url="https://pubmed.ncbi.nlm.nih.gov/24705333/",
        article_type="Journal Article",
        passage=(
            "Cell-of-origin classification into germinal-center B-cell and non-germinal-center "
            "subtypes carries prognostic significance in diffuse large B-cell lymphoma treated with "
            "R-CHOP."
        ),
    ),
    RetrievedSource(
        source_kind=SourceKind.PUBMED, source_id="25113771",
        title="Role of imaging in the staging and response assessment of lymphoma",
        journal="J Clin Oncol", year="2014",
        url="https://pubmed.ncbi.nlm.nih.gov/25113771/",
        article_type="Guideline",
        passage=(
            "18F-FDG PET-CT is recommended for staging of FDG-avid lymphomas including diffuse large "
            "B-cell lymphoma, and for end-of-treatment response assessment."
        ),
    ),
]

_DEMO_SCRIPT = {
    "intake": {
        "demographics": {"age": 72, "sex": "male", "notes": None},
        "presenting_problem": "Painless progressive cervical lymphadenopathy with B-symptoms.",
        "facts": [
            {"type": "symptom", "value": "painless left cervical lymphadenopathy, progressive over 6 weeks",
             "semantic_qualifiers": ["subacute", "painless", "localized"], "status": "present", "confidence": 0.96},
            {"type": "symptom", "value": "drenching night sweats (B-symptom)",
             "semantic_qualifiers": ["systemic"], "status": "present", "confidence": 0.95},
            {"type": "symptom", "value": "8 kg unintentional weight loss",
             "semantic_qualifiers": ["systemic"], "status": "present", "confidence": 0.92},
            {"type": "lab", "value": "elevated serum LDH",
             "semantic_qualifiers": [], "status": "present", "confidence": 0.9},
            {"type": "biomarker", "value": "diffuse large B-cell lymphoma, non-germinal-center subtype (excisional biopsy)",
             "semantic_qualifiers": [], "status": "present", "confidence": 0.9, "safety_critical": True},
            {"type": "exam", "value": "ECOG performance status 1",
             "semantic_qualifiers": [], "status": "present", "confidence": 0.9, "safety_critical": True},
            {"type": "lab", "value": "baseline LVEF 55%",
             "semantic_qualifiers": [], "status": "present", "confidence": 0.9, "safety_critical": True},
            {"type": "stage", "value": "Ann Arbor stage",
             "semantic_qualifiers": [], "status": "unknown", "confidence": 0.9, "safety_critical": True},
        ],
        "prior_treatments": [],
        "goals_values": [],
        "unknowns": ["Ann Arbor stage not established", "IPI not calculated", "double-hit status not reported"],
    },
    "problem_rep": {
        "one_liner": "elderly man with subacute, painless cervical lymphadenopathy plus B-symptoms and "
                     "elevated LDH, biopsy-proven non-GCB diffuse large B-cell lymphoma, not yet staged",
        "semantic_qualifiers": {"tempo": "subacute", "pain": "painless", "distribution": "cervical",
                                "systemic": "B-symptoms present"},
        "key_features": ["painless cervical lymphadenopathy", "B-symptoms", "elevated LDH",
                         "biopsy-proven DLBCL non-GCB"],
        "pertinent_negatives": ["no prior chemotherapy"],
        "representation_confidence": 0.82,
    },
    "differential": [
        {"dx_id": "dlbcl", "label": "Diffuse large B-cell lymphoma", "rationale": "biopsy-proven aggressive B-cell NHL",
         "likelihood": 0.9, "danger": 0.8, "cannot_miss": True, "time_sensitivity": "weeks"},
        {"dx_id": "hodgkin", "label": "Hodgkin lymphoma", "rationale": "B-symptoms + cervical nodes, but biopsy is DLBCL",
         "likelihood": 0.05, "danger": 0.6, "cannot_miss": False, "time_sensitivity": "weeks"},
        {"dx_id": "carcinoma_node", "label": "Metastatic carcinoma to cervical node",
         "rationale": "painless node in an older adult", "likelihood": 0.08, "danger": 0.7,
         "cannot_miss": False, "time_sensitivity": "weeks"},
        {"dx_id": "tb_lymphadenitis", "label": "Tuberculous / infectious lymphadenitis",
         "rationale": "night sweats + weight loss overlap", "likelihood": 0.05, "danger": 0.5,
         "cannot_miss": False, "time_sensitivity": "weeks"},
    ],
    "synthesis": [
        {"text": "Biopsy-proven diffuse large B-cell lymphoma is the most common aggressive non-Hodgkin "
                 "lymphoma and should be staged with the Ann Arbor system using PET-CT.",
         "claim_type": "narrative", "citations": ["1", "4"]},
        {"text": "The International Prognostic Index, elevated LDH, and advanced stage are adverse "
                 "prognostic factors that should be documented before treatment.",
         "claim_type": "prognosis", "citations": ["1"]},
        {"text": "Standard first-line therapy is R-CHOP given every 21 days for 6 cycles.",
         "claim_type": "dosing", "citations": ["2"]},
        {"text": "Baseline left ventricular ejection fraction should be assessed before anthracycline-based "
                 "therapy because doxorubicin is cardiotoxic.",
         "claim_type": "therapy", "citations": ["2"]},
        # --- the two the engine must DELETE ---
        {"text": "Consolidative radiotherapy to 45 Gy improves overall survival in all patients.",
         "claim_type": "numeric", "citations": ["9"]},              # [9] does not exist -> citation-by-construction
        {"text": "R-CHOP is given for 8 cycles as standard first-line therapy.",
         "claim_type": "dosing", "citations": ["2"]},               # passage says 6 -> numeric check fails
    ],
}


def demo_session(emit=None) -> ReasoningSession:
    """A ReasoningSession preloaded with the offline demo mocks."""
    return ReasoningSession(MockLLMClient(_DEMO_SCRIPT), MockRetriever(DEMO_SOURCES), emit=emit)
