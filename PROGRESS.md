# Progress report

What has been done so far, in order, with the reasoning behind each step. Numbers come from real
runs on the H&M data; where something was not measured, this file says so. Decisions and their
alternatives are in `DECISIONS.md` (D-numbers are referenced below).

Contents: [Phase 0](#phase-0-project-skeleton) · [Phase 1](#phase-1-data-subset-and-leakage-safe-splits) ·
[Phase 2](#phase-2-frozen-baselines-and-evaluation-harness) ·
[Phase 3](#phase-3-hybrid-search-and-hnsw-recall) · [Text-search app](#text-search-app-side-project) ·
[Open items](#open-items)

---

## Phase 0: project skeleton

**Goal.** A repository where every later step is reproducible and checked automatically.

- Package `lookalike` under `src/` (repo folder is `StyleMatch`, D3), Python 3.11 pinned with `uv` (D1),
  dependencies locked in `uv.lock`. `requires-python` was later relaxed to `>=3.11` because Kaggle
  runs Python 3.13 (D7).
- `ruff` (lint + format) and `pytest`, run locally and in GitHub Actions on every push.
- Heavy dependencies are optional groups (`tracking` for MLflow, `ml` for torch, `app` for the web
  app), so CI stays fast (D2).
- Working rules in `CLAUDE.md`: seeds and YAML configs instead of hard-coded paths, tests for every
  module, no data or secrets in git, decisions written down.

**Why it matters.** Without a locked environment and automatic checks, results cannot be
reproduced and small breakages go unnoticed.

---

## Phase 1: data subset and leakage-safe splits

**Goal.** A manageable, clean set of fashion items, split so that test results cannot be inflated
by near-copies of training items.

### 1. Subset (`src/lookalike/data/subset.py`, `configs/data/subset.yaml`)
- The H&M catalogue has 105,542 articles and 131 product types.
- Non-fashion groups (cosmetics, furniture, stationery, soft toys, ...) were excluded (D8), because
  a clothing look-alike search should not return toys.
- Product types with fewer than 30 items were dropped (cannot be split), and each type was capped at
  300 items so a few huge types (like trousers) do not dominate.
- Result: **18,123 items**. Items without an image were removed.

### 2. Graded relevance (`relevance.py`)
Image-to-image "is this similar?" has no ground truth in the dataset, so a proxy is built from
catalogue attributes: grade 3 = same product type, colour group and graphical appearance; 2 = same
type plus one of the other two; 1 = same type; 0 = otherwise. This is a **proxy**, not human
judgement, and every result table says so.

### 3. Near-duplicate detection (`dedupe.py`)
- Colour variants of one product share a `product_code`, but different products can also look almost
  identical. If one of them is in train and its twin in test, the test is too easy ("leakage").
- Items whose CLIP image embeddings have cosine similarity above a threshold are linked, and linked
  items are grouped (union-find) so a group never straddles two splits.
- First threshold 0.97 chained generic look-alike basics into giant groups (largest group 1,328
  items, 23% of items dropped). A sweep over 0.97-0.995 on the real data led to **0.98**: 3,055 linked
  pairs, largest group 231, 742 items dropped (D16). The threshold is a judgement call; I did not
  inspect pairs visually.

### 4. Splits (`splits.py`, `splits/splits_v1.csv`)
- Split by `product_code`, never by `article_id`, so colour variants stay together.
- About 20% of product types are held out entirely as `test_unseen`, to test generalisation to
  clothing types never seen in training. Groups that mix held-out and seen types are dropped (D4).
- Final sizes (17,381 items kept of 18,123): **train 9,414 · val 1,345 · test 2,689 · test_unseen 3,933**.
- Two guards run on the real data before the file is written: no `product_code` in two splits, and
  no near-duplicate pair (> 0.98) straddling splits (`check_near_duplicates_together`).

---

## Phase 2: frozen baselines and evaluation harness

**Goal.** Measure how good off-the-shelf models already are, with an evaluation setup that can be
trusted, so later improvements have something honest to be compared against.

### 1. Metrics (`src/lookalike/eval/metrics.py`)
nDCG@10 (linear gain, D9), hit@k, recall@k, MRR, mAP@10, bootstrap confidence intervals and a paired
bootstrap for model differences. Each is tested on tiny hand-computed examples. Binary metrics treat
grade >= 2 as relevant (D10).

### 2. Harness (`harness.py`)
For each query item, rank the gallery by cosine similarity and score the ranking against the proxy
relevance. A query's own colour variants are removed from the results **and** from the ideal ranking
(D11); otherwise scores would be capped below 1 by unreachable items.

### 3. Embedding extraction (`src/lookalike/embed/`)
- Four frozen models, each pinned to an exact Hugging Face commit in `configs/embed/baselines.yaml`:
  ResNet-50 (supervised ImageNet), CLIP ViT-B/16, DINOv2-base (self-supervised), FashionCLIP.
- Run on a Kaggle GPU in resumable shards (a crash resumes where it stopped). fp16 inference,
  float32 storage (D14).
- Bug found and fixed on the real setup: the library no longer exposed the model's commit hash, so
  it was recorded as null. Fix: resolve it from the Hub API and load the model at that revision
  (D15).
- Because these models are frozen, embedding the whole subset before splitting does not leak. Fine-tuned
  models (Phase 5) will need re-extraction.

### 4. Baseline runner (`run_baselines.py`)
Evaluates random, an attribute-based reference, and the four models on `test` and `test_unseen`,
writes `results/baselines_phase2.csv`, and logs one MLflow run per model and split.
Problems met: MLflow 3 rejects a file store (use SQLite) and `@` in metric names (logged as
`ndcg_at_10`). My MLflow test had been skipped locally so I missed the first; installing the
tracking group locally fixed that.

### 5. Results (full tables with intervals and MLflow run ids are in `README.md`)
- FashionCLIP had the highest nDCG@10 of the four real models on both splits; the confidence
  intervals do not overlap with CLIP or ResNet-50 on either split, and DINOv2 is second on `test`.
- The attribute row is **circular** (it encodes the labels the proxy is built from), so it is a
  reference, not a competitor.
- Random scores differ per split (0.012 vs 0.038), so models can be compared **within** a split only.
- Intervals are bootstrap over items and likely understate uncertainty, since colour variants are
  correlated.

---

## Phase 3: hybrid search and HNSW recall

**Goal.** Find out whether adding the product description (as a dense text vector and as BM25
keywords) to the image vector improves look-alike search, and whether Qdrant's approximate
(HNSW) search loses good results compared with exact search.

### What was built
- `embed/text.py`: FashionCLIP **text** vectors of `detail_desc`, same pinned model as the image
  vectors (D20).
- `index/sparse.py`: BM25 written in the repo, checked against the textbook formula (D21).
- `eval/fusion.py`: Reciprocal Rank Fusion, k = 60 (D22). `eval/run_hybrid.py` evaluates every
  signal and combination exactly, with the Phase 2 metrics and paired bootstrap (D23).
- `index/qdrant_store.py`: one collection with named vectors `image`, `text`, sparse `bm25`,
  payload filters and Qdrant-native RRF. `index/faiss_baseline.py` + `index/hnsw_recall.py`:
  HNSW recall against exact FAISS (D24).

### Bug found and fixed (D26)
89 items have no description. Their empty captions all embed to the same vector, so the text
signal treated them as perfect matches of each other. The text signal now skips them; a test
reproduces the bug on the old code.

### Run on Kaggle (2026-12-07, commit `13aa235`)
- The subset was rebuilt and checked identical to Phase 2 (18,123 items, 0 split ids missing).
- The image-only row reproduces Phase 2 FashionCLIP (nDCG@10 0.515 on `test`, 0.653 on
  `test_unseen`), so the new pipeline scores the same way as the old one.
- Problem met: the Qdrant gnu build needs a newer C library than Kaggle has
  (`GLIBC_2.43 not found`). The static musl build works (D27).
- One big `%%bash` cell hid which step failed and buffered all output. The run was split into
  one cell per step, with `python -u`.

### Results (full tables with intervals and run ids in `README.md`)
- **Seen types:** image+text beats image alone by +0.091 nDCG@10 [0.084, 0.097].
- **Held-out types:** every text combination is slightly *worse* than image alone (image+text
  −0.011 [−0.015, −0.007]). Text is not a uniform improvement.
- The text gain on seen types may partly come from descriptions naming the garment type, which
  the proxy rewards (D23). Not analysed yet; the gold set (Phase 4) is the independent check.
- **HNSW:** recall@10 ≥ 0.99 from ef = 8 and 1.000 from ef = 64, at about half the latency of a
  full scan (18,123 vectors). Not logged to MLflow; the CSV is the record.

### Follow-up: type-name ablation (D28)
- Question: is the text gain on `test` real, or does the text just read the garment type name,
  which the proxy rewards? 15,940 of 18,123 descriptions name a type.
- Method: rerun the text signals with the type words removed, paired bootstrap with vs without.
- Result: image+text over image fell from +0.091 to +0.035 nDCG@10 (about 62% of the gain gone);
  text alone fell below image. On `test_unseen` the type words mattered much less.
- Caveat: the word list missed some type words (briefs, sweatshirt, pyjamas, ...), so 62% is a
  lower bound.
- Conclusion: most of the measured text gain was the label. Image-only remains the honest
  default until the gold set says otherwise.

### Not done
- The 20 worst queries per system (`PLAN.md` section 10) have not been inspected.
- HNSW at 100k-1M vectors (Phase 6). Qdrant version not pinned (D27).
- Phase 3 interview questions in `LEARNING_LOG.md`.

---

## Phase 4: gold set (in progress)

### Pilot (20 queries, `test` split)
- Pool: 20 queries, top 10 of 8 systems merged, 910 candidates (`gold/pool_v1.csv`, made on Kaggle).
- Claude graded all 910 with rubric v1 (`gold/labels/claude_rubric_v1_pilot.jsonl`):
  0 = 207, 1 = 497, 2 = 198, 3 = 5, null = 3. A transcription slip (query 724088001, tiles 21-40
  shifted by one) was found and fixed before the agreement was read.
- The human judge graded queries 1, 4 and 9 blind (148 candidates; query 8 skipped as unreadable).
- Agreement (`python -m lookalike.eval.agreement`): raw 0.561, Cohen's kappa 0.295, quadratic
  kappa 0.394, binary kappa at grade >= 2 0.226. Mean grade Claude 0.97, human 1.41.
- Most disagreements are Claude 1 vs human 2 (47 of 65).
- **Not a valid check:** the human judge said afterwards that the sample was rushed, without
  care for the 1-vs-2 boundary. These kappas measure the rush, not Claude's label quality.
- Decision (D32): no human check. The rushed file is kept as
  `gold/labels/human_rubric_v1_pilot_rushed.csv`; gold results are reported as Claude-judged and
  unverified.

### Gold scoring of all systems (Kaggle, 2026-12-07)
- The Kaggle session was lost, so the pool was rebuilt from scratch. It matched: same 910
  candidates and tile sets (checked in code), and three re-drawn sheets (q001, q008, q015)
  were identical to the ones graded. `gold/pool_v1.csv` is now committed.
- Results (README "Phase 4"): image+text 0.835 > fashionclip 0.752 > ... > attributes 0.461.
  The proxy ranked attributes first (0.618) and text well above the image; on the gold set
  attributes is last and text alone equals the image. image+text vs fashionclip +0.083
  [0.006, 0.167].
- Not done: scale to 150 queries; a human check (optional, D32).

---

## Phase 5: LoRA fine-tuning (in progress)

### Built (E1, DECISIONS.md D33-D34)
- `train/groups.py` (grade-3 attribute groups), `train/sampler.py` (P x K batches),
  `train/losses.py` (multi-positive SupCon), `train/lora_clip.py` (training CLI: LoRA on
  FashionCLIP's vision tower, fp16 on GPU, val proxy nDCG every epoch, best adapter kept,
  resumable from `out_dir/last/`).
- `embed/models.py` kind `clip_lora` (base + merged adapter) so the standard extractor embeds
  the fine-tuned model; configs `configs/train/e1.yaml`, `configs/embed/lora.yaml`,
  `configs/eval/lora.yaml`.
- Tests: hand-computed SupCon value, sampler properties, and a CPU end-to-end smoke test on a tiny
  random CLIP (train, resume, extract; a fresh adapter reproduces the base model exactly).

### E1 result on Kaggle (2026-12-07, MLflow run `767e69e622a14102a0e35fe6b8a18d5b`): negative
| epoch | train loss | val proxy nDCG@10 |
|---|---|---|
| 0 (frozen FashionCLIP) | n/a | **0.4741** |
| 1 | 2.204 | 0.4436 |
| 2 | 1.772 | 0.4465 |
| 3 | 1.691 | 0.4477 |
| 4 | 1.650 | 0.4531 |
| 5 | 1.622 | 0.4596 |
| 6 | 1.594 | 0.4564 |
| 7 | 1.573 | 0.4566 |
| 8 | 1.587 | 0.4571 |

- The training loss fell, so the model learned the training task, but no epoch beat the frozen
  model on val. Epoch 1 lost 0.03, and later epochs recovered only part of it.
- Model selection therefore kept epoch 0, i.e. an untrained adapter, which is exactly FashionCLIP.
  The `fashionclip_lora_e1` rows in `lora_e1.csv` are identical to `fashionclip` and are **not**
  a result of training. Test sets were not used to make this call.
- The smoke run (24 steps, first 256 val items) improved 0.554 to 0.601, so small updates helped
  and the full schedule hurt.
- Likely causes (not yet tested):
  1. The learning rate of 1e-4 is too high, so the model forgets what it knew.
  2. SupCon treats a same-type, different-colour item (proxy grade 2) as a full negative, which
     undoes the ranking that graded nDCG rewards.

### E1b result on Kaggle (2026-12-07, training run `01dd98f36495485c8c557d472afc5868`): positive on the proxy
E1b is E1 with lr 1e-5 (D35).

| epoch | train loss | val proxy nDCG@10 |
|---|---|---|
| 0 (frozen) | n/a | 0.4741 |
| 1 | 2.540 | 0.4951 |
| **2 (kept)** | 2.367 | **0.5065** |
| 3 | 2.205 | 0.4969 |
| 4 | 2.075 | 0.4729 |
| 5 | 1.996 | 0.4611 |
| 6 | 1.954 | 0.4546 |
| 7 | 1.928 | 0.4529 |
| 8 | 1.937 | 0.4527 |

Proxy nDCG@10 for E1b (epoch 2 adapter) vs FashionCLIP, with paired bootstrap 95% CIs (eval runs:
test `f5959b5a`, test_unseen `bcd37a57`; full ids in `results/lora_e1b.csv`):

| split | FashionCLIP | E1b | diff [95% CI] |
|---|---|---|---|
| test | 0.5151 | 0.5445 | +0.0293 [0.0259, 0.0325] |
| test_unseen | 0.6525 | 0.6794 | +0.0269 [0.0249, 0.0289] |

- This is the first fine-tuned model that beats FashionCLIP. It wins on every metric, on both
  splits, including product types never seen in training.
- **Caveats:**
  1. The proxy uses the same attribute rule that training optimises (D34), so a gain is partly
     expected by construction.
  2. Bootstrap over items probably makes the CIs too narrow.
  3. Val peaks at epoch 2 and then falls, so forgetting is still present, only slower.
- The honest check is the gold set, which still needs E1b's new candidates judged.

### Gold-set check of E1b (D36)
- The pilot pool was extended with E1b: 910 judged + 16 new candidates (`gold/pool_v2.csv`).
  Claude graded the 16 new ones with rubric v1.
- Gold nDCG@10 over 20 queries:
  - image+text: 0.830
  - **E1b: 0.825**
  - FashionCLIP: 0.747
  - E1b vs FashionCLIP, paired: **+0.078 [0.030, 0.137]**
- Unlike the proxy, the gold set does not reward the training rule. So the gain is not only
  circularity, at least for these 20 queries and this judge.
- `unjudged@10` = 0.05 for some systems means 1 result in 200 is a tile graded `null` in
  round 1 (an unreadable close-up). It is not a missing grade.

- Gold MLflow runs (experiment `phase5_gold`): E1b `2bff9dd9`, FashionCLIP `5a727ead`; all in
  `results/gold_e1b.csv`.
- Checked locally: `gold/pool_v2.csv` fits both label files (926 tiles), and all 910 round-1
  candidates kept their tile numbers.

### Not done (Phase 5 exit criteria, PLAN.md section 9)
- E2 (hard-negative mining), E3 (image-text contrastive), E4 (VLM attributes).
- Ablations A1-A3 (LoRA rank, sampler, crop augmentation).
- Interview answers for Phases 4 and 5 (Anas, in his own words).

---

## Text-search app (side project)

**Goal.** A small, finished software project on the same data: type a description, get matching
catalogue photos. Built separately from the research track so it could be completed quickly.

### Design (D17, D18)
1. **Model.** FashionCLIP text tower at the same pinned revision that produced the image vectors.
   If text and image vectors came from different checkpoints they would live in different spaces and
   similarity would be meaningless.
2. **Images.** The API returns image *URLs*, not image bytes. Thumbnails (256 px JPEG) are static files
   served by FastAPI at `/thumbs/...`, so browsers can cache them. The URL scheme lives in one
   function (`thumbnail_url`), so moving images to object storage later changes one place. MinIO was
   rejected: an extra service with no benefit on one machine.
3. **Data preparation on Kaggle** (`app/tools/export_assets.py`), because the original images are
   there and the laptop is short on disk. It checks the item ids match the vectors, writes
   `metadata.csv`, makes the thumbnails, and bundles everything. It is a CPU job (image decoding and
   resizing); no neural network runs in it. It is resumable.
4. **Vector database: Qdrant** (`qdrant_store.py`). Cosine distance, point id = article id, payload =
   name / type / colour / description. Type and colour filters run *inside* the search. FAISS was
   rejected because it has no payload or filtering. Two modes behind one client API: embedded storage
   in a folder (used here, no Docker) or a Qdrant server. An exact NumPy `BruteForceStore` is kept as
   the reference to test against.
5. **Backend** (`api.py`, FastAPI). `POST /search`, `GET /facets` (feeds the dropdowns), `GET /health`.
   The app is built by a factory function that receives the store and encoder, so tests can use a
   fake encoder and swap vector stores. Input is validated (empty query, `k < 1` give HTTP 422).
6. **Frontend** (`app/frontend/index.html`). One plain HTML/JS page: search box, type and colour
   dropdowns, card grid. It builds cards with `textContent`, not `innerHTML`, so catalogue text
   cannot inject HTML.
7. **Environment.** Uses the existing conda `pytorch` environment so torch is not installed twice
   into the project environment (disk space).

### Later changes
- **One-command start.** `python -m app --data-dir ... --hf-home ...` (`app/__main__.py`) replaces
  the long `uvicorn app.backend.main:build_app --factory --port 8000` command. The factory exists so
  that importing the module does not load a 600 MB model.
- **Minimum score** (D19). Nearest-neighbour search always returns k items, so "laptop" returned the
  least-bad bags. I measured the best-result score for 30 fashion and 30 non-fashion queries of my own
  on the real index: fashion 0.270-0.384 (median 0.339), non-fashion 0.193-0.340 (median 0.264). The
  groups overlap, so no threshold is clean. I proposed 0.30; after using the app, Anas lowered it to
  **0.275** because 0.30 cut relevant items. On my 60 queries that keeps 29/30 fashion queries and lets
  10/30 non-fashion ones through (several of those match real catalogue items such as a takeaway mug
  or banana-print socks). It is a demo setting, not a validated optimum.

### What was verified
- Qdrant returns the same ranking and scores as exact brute force on 300 random vectors, with and
  without filters. Changing the distance from cosine to dot product made 4 of these tests fail, which
  shows the tests really check it.
- The API tests run against both stores. The full suite passed at the last run (126 tests) and ruff is
  clean.
- The real app was run on the real 18,123-item index: "laptop", "the capital of france" and
  "asdfghjkl" returned nothing at 0.30, while "red floral summer dress" and "black leather boots"
  returned items. Anas also ran the app himself and reported that it works.

### "More like this" with E1b (D37, branch `phase-6-app-lookalike`)
- `GET /similar/{article_id}` + a button on every result card: photo-to-photo search on the
  fine-tuned E1b vectors, in a second Qdrant collection `fashion_items_e1b`. Text search is
  unchanged (original FashionCLIP vectors), because E1b changed only the image tower.
- Export writes `lookalike_embeddings.npy` after checking its ids match the subset in order;
  ingest loads it if present; the app hides the button if the collection is missing.
- Verified: unit tests (both stores, the item itself left out, filters, k cap, 404/422/503,
  export order check). NOT yet verified: a run on the real data, because the E1b embeddings
  are on Kaggle and `app_data` must be re-exported first.

### What was NOT verified
- Search quality. There is no labelled text-query set, so no accuracy number exists; only hand-tried
  examples.
- Qdrant in Docker server mode (the Docker daemon was not running when I tried).
- Speed under load.

---

## Open items

- Phase 0-2 interview questions are waiting for Anas's own answers in `LEARNING_LOG.md`.
- Check that CI is green on GitHub after the latest pushes.
- Re-read the competition rules for any clause on redistributing derived data (D6).
- Optional Phase 2 extras: product-level (cluster) bootstrap, text-only baseline.
- App: small labelled query set to measure text-search quality; try the Docker server mode.
- Research track: Phase 4 (gold set) through Phase 8 per `PLAN.md`. Phase 3 is done (see above).
