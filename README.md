# MEDREASON

A grounding-constrained AI medical **reasoning harness** that aims to reason like the best
physician in the world: **diagnostic → staging → management**, over a persistent, versioned
knowledge substrate, with every actionable claim resolved to a real retrieved passage or a
verified curated node — or deleted.

This is the fusion of two prior systems:
- **AI Tumor Board** — multi-agent oncology panel, evidence ledger, citation-valid-by-construction
  synthesis, three-layer anti-hallucination stack.
- **Clinical Decision Support** — hybrid-retrieval full-text memory (Chroma + BM25 + reranker).

See the architecture plan for the full design and roadmap.

## Design guardrails (non-negotiable, enforced in code — not policy)

1. **Advisory co-pilot only.** No autonomous action, order entry, or EHR write-back.
2. **Grounding is structural.** Fabricated citations are unrepresentable (citation-valid-by-construction);
   nothing — including curated nodes — is exempt from verification.
3. **Bayes is an ordinal rank aid only.** Correlated findings are bundled into a single combined
   likelihood ratio; the naive-Bayes product can never by itself cross a treatment threshold.
4. **Cannot-miss is script-independent.** A presentation-indexed red-flag screen runs every round.
5. **Eval is first-class and its data is sequestered.** A never-events hard veto gates every merge.

## Layout

```
src/medreason/
  core/            # medreason-core: shared, single-owner mutable state
    enums.py       # cross-cutting enumerations
    schemas.py     # Case, ProblemRepresentation, Hypothesis, StagedCaseState, Evidence, Recommendation
    ledger.py      # EvidenceLedger — dedup [N] registry with locus + grounding_strength
    evidence_graph.py  # locus-typed Claim/Source/Edge graph + coverage_score
tests/             # core unit tests
```

## Quickstart

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
pytest                       # 37 tests

# Play with it — offline, no API key needed:
python -m medreason --demo
```

The demo runs the whole v0 slice on a bundled lymphoma case: intake → risk-triggered check →
problem representation → retrieval → dual-ranked differential → grounded, verified assessment. It
deliberately drafts two bad statements (one citing a source that doesn't exist, one with the wrong
cycle count) so you can watch the engine **delete** them while keeping the four a cited passage
actually supports.

### Evaluation + safety gate

```bash
python -m medreason.eval           # scorecard over the eval set
python -m medreason.eval --gate    # CI mode: exits non-zero on any failure
```

The gate is deterministic and offline. It runs a **product** case that must pass cleanly and two
**veto probes** that plant a catastrophic miss and must be caught: a *perfectly grounded but
contraindicated* doxorubicin dose (grounded ≠ safe), and a chemo-patient fever whose differential
omits febrile neutropenia (a cannot-miss). It fails the build on any never-event, any fabricated
citation leaking into the output, or any regression vs the golden baseline. Wired into CI
([.github/workflows/ci.yml](.github/workflows/ci.yml)) so no merge can regress safety.

### Live mode (real LLM + PubMed)

```bash
export ANTHROPIC_API_KEY=...      # preferred; or OPENAI_API_KEY / GEMINI_API_KEY
pip install -e ".[live]"
python -m medreason "72yo man with 6 weeks of painless cervical lymphadenopathy, night sweats..."
# or:  python -m medreason --file case.txt   |   echo "case..." | python -m medreason -
```

**Model under the hood.** Provider-agnostic. Default is Claude **`claude-sonnet-5`** (strong + fast);
set `MEDREASON_MODEL=claude-opus-4-8` for the heaviest reasoning, or `MEDREASON_PROVIDER=openai|gemini`
to switch vendors. `--demo` uses no model at all (deterministic mock).

## Status

- **Built & tested (green, 46 tests):** `medreason-core` (schemas, ledger, evidence graph) + the v0
  engine (intake + risk-trigger, problem representation w/ refuse-to-reason floor, dual-ranked
  differential, citation-by-construction + claim-type-routed faithfulness verifier) + the eval harness
  with the never-events harm veto + a runnable CLI/demo, all provider-agnostic (Claude default).
- **Next (v0 → v1):** LLM entailment + numeric extractor behind the verifier interface; a sequestered
  eval partition + physician-rubric judge; the versioned guideline substrate + illness scripts.

Research & educational system. Advisory only — **not for clinical use.**
