# Handoff note

For someone (and their Claude Code session) picking up this project. Written 2026-12-07, after
commit `891e866`.

## Read first, in this order
1. `CLAUDE.md`: working rules.
2. `PLAN.md`: the 8-phase research plan.
3. `PROGRESS.md`: what has been done and why.
4. This file: current state, next step, open questions.

Prompt to start a session:

> Read CLAUDE.md, PLAN.md, PROGRESS.md and HANDOFF.md. Tell me the current state and your plan for
> Phase 3 before writing any code.

## Current state
- Phases 0, 1 and 2 are done, with the gaps listed under "Open items".
- A side project, the text-search app (`app/`), works locally in embedded Qdrant mode. It is paused.
  Work now returns to the research track.
- Last local run (2026-11-24): 126 tests passed, ruff clean.

## Next step: Phase 3 (Qdrant hybrid search)
Per `PLAN.md`: named vectors (image dense, text dense) plus a sparse vector for attributes/BM25,
payload filters, RRF fusion, and FAISS flat as the exact baseline to measure HNSW recall loss.

- HNSW needs a Qdrant **server** (Docker). Embedded mode searches exactly and has not been compared
  with anything else. Server mode has never been run in this project.
- `app/backend/qdrant_store.py` is a starting point only: one dense vector per item.
- Text embeddings of the items do not exist yet. Only image embeddings have been extracted.
- The attribute signal uses the same labels as the proxy relevance, so its score on the proxy is
  circular. Judge it on the gold set (Phase 4).
- Before writing a new module, add its 5-10 lines to `LEARNING_LOG.md` (`CLAUDE.md` rule 1).

## Open questions (decide before Phase 5)
- **What counts as a positive pair in training?** Suggested: same product type, colour group and
  graphical appearance (grade 3). `PLAN.md` does not pin this down.
- **How many such groups in `train` have two or more items?** Not counted yet.
- Gold set: the fine-tuned model's results must be rated too, or its unrated items count as wrong.

## Open items from earlier phases
- Phase 2 text-only baseline (listed in `PLAN.md`) has not been run.
- Optional: bootstrap by product instead of by item (current intervals are likely too narrow).
- Interview questions for Phases 0-2 need the owner's own answers. Claude must not write them.
- Check that CI is green on GitHub.
- Read the competition rules for any clause on redistributing data or derived data.
- Text-search app: no quality evaluation; `min_score: 0.275` is a hand-tuned demo value.

## Where `PLAN.md` and reality differ
| Topic | Plan | Actual |
|---|---|---|
| Near-duplicate threshold | about 0.97 | 0.98: 0.97 chained look-alike basics into huge groups |
| nDCG gain | not stated | linear (the grade itself) |
| Relevant for binary metrics | not stated | grade >= 2 |
| Demo UI | Streamlit | plain HTML page served by FastAPI |

## Not in git
| What | Why | How to get it |
|---|---|---|
| `DECISIONS.md`, `LEARNING_LOG.md` | gitignored | ask the owner |
| H&M data and images | licence, size | join the Kaggle competition and accept its rules yourself |
| Embeddings (`artifacts/`) | derived from H&M data | regenerate on a Kaggle GPU (below); check the licence before sharing copies |
| App thumbnails and vectors (`app_data/`) | derived from H&M data | `app/tools/export_assets.py`, see `app/README.md` |
| MLflow database (`mlflow.db`) | local file | rerun the evaluation (new run ids); `results/baselines_phase2.csv` is the record |

## Setup
Local development and tests (no GPU or data needed):

```
uv sync --locked --group app
uv run ruff check .
uv run pytest
```

Rebuild data and baselines in a Kaggle notebook (competition data attached, GPU on), from the repo
root after `pip install -e .`. Paths in `configs/` are written for Kaggle.

```
python -m lookalike.data.subset --config configs/data/subset.yaml
python -m lookalike.embed.extract --config configs/embed/baselines.yaml --model clip
python -m lookalike.embed.extract --config configs/embed/baselines.yaml --model resnet50
python -m lookalike.embed.extract --config configs/embed/baselines.yaml --model dinov2
python -m lookalike.embed.extract --config configs/embed/baselines.yaml --model fashionclip
python -m lookalike.data.dedupe --config configs/data/subset.yaml
python -m lookalike.data.splits --config configs/data/subset.yaml
python -m lookalike.eval.run_baselines --config configs/eval/baselines.yaml
```

`splits/splits_v1.csv` is committed. `splits` rewrites it, so check with `git diff` that it did not
change; a changed split makes new results incomparable with the old ones. MLflow logging needs the
`tracking` dependency group or an installed `mlflow`.

## Rules that are easy to miss
- Never commit data, images, embeddings, weights or keys.
- Never report a number that did not come from a logged run.
- Split by `product_code`, never by `article_id`.
- The gold set is evaluation only, never training.
- Dataset use is non-commercial / academic: publish no H&M images or derived files.
- Ask before any paid API call.
- The owner preferred to make git commits and pushes themselves. Agree your own rule for this.
