# Test fixtures

Recorded inputs for the offline tests. Most API responses are trimmed live captures, and most of those files name their
source and date. The biomedical records date from before Tribos became STEM-only: they still test identifiers,
citations and grounding.

| Path | Contents | Used by |
|---|---|---|
| `citations/` | Records from Europe PMC, ClinicalTrials.gov and ChEMBL, mixed live samples, and identifier-syntax cases (`scan_parity.json`) | `tests/test_citations.py` |
| `ctgov/` | An abstract excerpt from PubMed and trial references from ClinicalTrials.gov | `tests/test_integration.py`, `tests/test_citations.py` |
| `export/` | Version responses from upstream services | `tests/test_export_and_manifest.py` |
| `foundation/` | Tool results, the exact evidence blocks they must render to (`evidence_block_golden*.txt`), and a trial search | `tests/test_foundation_hooks.py` |
| `math/` | Answers to a mass-spring question (captured, corrected and four live ones) and one to a number-theory question | `tests/test_math_claims.py`, `tests/test_execution_reporting.py`, `tests/test_feat_scientific_claims.py` |
| `primary/` | The Europe PMC record of PMID 39369609 and three answers about it | `tests/test_verifier_grounding.py` |
| `routing/` | Labelled questions for the Auto router: `benchmark.json` (60) and `holdout.json` (24, never used for tuning) | `tests/test_auto_router.py`, `scripts/eval_router.py` |
| `literature/` | Europe PMC and Crossref records for evidence grading | `tests/test_evidence_grading.py`, skipped: it needs the retired `tribos.papersearch` |
| `datasets/` | The SBML model BIOMD0000000010 | The `offline_biomd10` fixture in `tests/conftest.py`; the tests that ask for it are skipped: they need the retired `tribos.oderun` |
| `test_atlas.h5ad` | Synthetic table of 40 cells × 10 genes, not biological data | No test reads it: `tests/test_sandbox.py` names it but builds its own CSV |

The golden files are compared as exact text; only CRLF line ends are tolerated.
