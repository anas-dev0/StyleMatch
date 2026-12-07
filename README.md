# LookAlike

Fashion search on the [H&M Personalized Fashion Recommendations](https://www.kaggle.com/competitions/h-and-m-personalized-fashion-recommendations)
catalogue, built around CLIP-family image and text embeddings. The repository has two parts:

| Part | What it is | Status |
|---|---|---|
| **Text-search app** (`app/`) | Type a description such as "black leather boots" and get the closest catalogue photos. FashionCLIP text encoder, Qdrant vector database, FastAPI backend, plain HTML page. | Working locally |
| **Visual look-alike research** (`src/lookalike/`) | Image-to-image look-alike search with frozen baselines, a leakage-safe evaluation harness, hybrid (image + text + BM25) search with Qdrant, an AI-judged gold set, and LoRA fine-tuning. See `PLAN.md`. | Phases 0-3 done; Phase 4 pilot (20 queries) done; Phase 5: E1/E1b done, rest of the experiment matrix to do |

Data licence: the H&M data is for non-commercial / academic use. No images, thumbnails,
embeddings or model weights are published in this repository, and the app is meant to run on
your own machine only. See `DECISIONS.md` D6 if you have the local copy.

## Text-search app

```
 browser  --POST /search {"query": "red floral dress"}-->  FastAPI (app/backend/api.py)
                                                              |
                          FashionCLIP text tower  <-----------+  turns the text into a 512-number vector
                                                              |
                          Qdrant (cosine similarity)  <-------+  nearest image vectors, optional type/colour filter
                                                              |
 browser  <--JSON: rank, score, name, type, colour, image_url--+
 browser  --GET /thumbs/0108775015.jpg-->  FastAPI static files (256 px thumbnails)
```

CLIP-style models put text and images in the same vector space, so the vector of a sentence lands
near the vectors of photos that match it. The photos were embedded once, offline, on Kaggle; at
query time only the (small) text tower runs. Results below `min_score` (in `configs/app/app.yaml`)
are dropped, so an unrelated query such as "laptop" returns nothing.

### Run it

1. **Prepare the data once, on Kaggle** (the images live there): run
   `python -m app.tools.export_assets --config configs/app/app.yaml --out /kaggle/working/app_data`,
   zip the result, download it and extract it to a folder outside OneDrive, for example
   `C:\lookalike_data\app_data`. It contains the FashionCLIP vectors, `metadata.csv` and `thumbs/`.
2. **Load the vectors into Qdrant** (embedded mode, no Docker needed):
   `python -m app.tools.ingest` with `LOOKALIKE_DATA_DIR` pointing at that folder.
3. **Start the app**, in an environment that has PyTorch, transformers and the `app` dependency group:
   ```
   python -m app --data-dir C:\lookalike_data\app_data --hf-home C:\lookalike_data\hf_cache
   ```
   Then open http://127.0.0.1:8000. Interactive API docs are at `/docs`.

More detail (Docker Qdrant server, options): `app/README.md`.

### Honest limits

- Text-search quality has **not** been evaluated with a labelled query set, so this README
  reports no accuracy number for it. It has only been tried by hand.
- `min_score` is a hand-chosen demo setting: fashion and non-fashion query scores overlap
  (`DECISIONS.md` D19).
- Embedded Qdrant allows one process per storage folder and is meant for development.
  The Docker server mode is implemented but has not been run end to end.
- Only 18,123 catalogue items (the project subset) are searchable, not the full 105,542 articles.

## Repository layout

```
app/                text-search app (backend/, frontend/, tools/ for data export and ingest)
src/lookalike/      research code: data/ (subset, dedupe, splits, relevance), embed/, eval/,
                    labeling/ (gold-set contact sheets), train/ (LoRA fine-tuning)
configs/            YAML settings for every script (no hard-coded paths)
tests/              pytest tests (metrics are checked on small hand-computed examples)
splits/             product-level train/val/test splits (ids only)
gold/               gold-set candidate pools (ids only) and labels with labeler, date, rubric
results/            result CSVs (baselines, hybrid, HNSW, gold set, LoRA runs)
PLAN.md             8-phase research plan
PROGRESS.md         what has been done so far, step by step
```

## Development

```
uv sync --locked --group app        # project environment
uv run ruff check . && uv run ruff format --check .
uv run pytest
```

CI (GitHub Actions) runs ruff and pytest. Splits are made by `product_code`, never by
`article_id`, and a test asserts that no product appears in two splits.

## Phase 2: frozen baselines

Queries and gallery are the items of one split; a query's own product (colour variants) is
removed from its results. Relevance is a **proxy** graded 0-3 from product type, colour group
and graphical appearance (not human judgement). hit@k counts grade >= 2 as relevant. Intervals
are 95% bootstrap over queries (items), which likely understates uncertainty because colour
variants of a product are correlated. Compare models **within** a split only: the two splits
have different base rates (random scores 0.012 vs 0.038 nDCG@10).

**Seen product types (`test`), 2689 queries**

| Model | nDCG@10 [95% CI] | hit@1 | hit@10 | MLflow run id |
|---|---|---|---|---|
| random (floor) | 0.012 [0.011, 0.013] | 0.007 | 0.079 | `f5e9d28a9f464b9caf8f99878fe95d41` |
| ResNet-50 | 0.392 [0.381, 0.403] | 0.447 | 0.766 | `3e2670e8827142d39ef40ec9b14dcce4` |
| CLIP ViT-B/16 | 0.457 [0.446, 0.468] | 0.506 | 0.828 | `527334079ad44a0aa1fd12b6ee71a102` |
| DINOv2-base | 0.488 [0.477, 0.499] | 0.500 | 0.807 | `39ac70c949cb42319cb45aef79a1832d` |
| FashionCLIP | 0.515 [0.504, 0.525] | 0.550 | 0.868 | `aaabd5dba27c46a098b03d4856e92bd1` |
| attributes (circular reference) | 0.678 [0.668, 0.687] | 0.809 | 0.976 | `d24cc3c367844580adae0f741c112770` |

**Held-out product types (`test_unseen`), 3933 queries**

| Model | nDCG@10 [95% CI] | hit@1 | hit@10 | MLflow run id |
|---|---|---|---|---|
| random (floor) | 0.038 [0.036, 0.040] | 0.025 | 0.245 | `5bdf80785ec544ada815f75d9bc772f8` |
| ResNet-50 | 0.564 [0.556, 0.570] | 0.613 | 0.894 | `dba1a23982e845e1a23ccdeaf1db1a89` |
| CLIP ViT-B/16 | 0.632 [0.625, 0.640] | 0.674 | 0.920 | `6edcaa7ee4f24aa58ed6d59744533682` |
| DINOv2-base | 0.606 [0.599, 0.612] | 0.631 | 0.911 | `eb85d364bfb74dde823b27bd4d0ce8a8` |
| FashionCLIP | 0.653 [0.645, 0.660] | 0.689 | 0.939 | `7cc03f50f6294958a3f064792d6aad0f` |
| attributes (circular reference) | 0.926 [0.922, 0.930] | 0.968 | 0.998 | `9a0918c73605425d94dd72552a070a55` |

Raw results: `results/baselines_phase2.csv`. The `attributes` row one-hot encodes the same
labels the proxy is built from, so it is a reference, not a competitor. Embeddings are from the
exact model commits pinned in `configs/embed/baselines.yaml` (fp16, default preprocessing).
Run ids refer to a local MLflow SQLite store that is not committed; the CSV is the record.

## Phase 3: hybrid search and HNSW recall

Run on Kaggle (T4) on 2026-12-07, code at commit `13aa235`. Same subset (18,123 items, checked
identical to Phase 2), same splits, same metrics and proxy relevance as Phase 2.

**Signals.** `image` = FashionCLIP image vector (the Phase 2 baseline). `text` = FashionCLIP
*text* vector of the product description `detail_desc` (D20; the 89 items with an empty
description are skipped by this signal, D26). `bm25` = keyword matching on `detail_desc` (D21).
Combinations are fused with Reciprocal Rank Fusion, k = 60 (D22). Each signal is ranked exactly,
so these numbers contain no approximate-search error (D23).

**Seen product types (`test`), 2689 queries**

| System | nDCG@10 [95% CI] | Δ vs image [95% CI] | hit@1 | hit@10 | MLflow run id |
|---|---|---|---|---|---|
| image (Phase 2 FashionCLIP) | 0.515 [0.504, 0.525] | | 0.550 | 0.868 | `fc36fe0a6a174ea2b2ff98dc91b8fc8c` |
| text | 0.585 [0.576, 0.594] | +0.070 [+0.061, +0.079] | 0.510 | 0.877 | `b816d7a82e304c799b75162aa0968607` |
| bm25 | 0.527 [0.518, 0.537] | +0.012 [+0.004, +0.022] | 0.466 | 0.847 | `04a674f453944aaea981d78df01d1499` |
| image+text | 0.606 [0.596, 0.615] | +0.091 [+0.084, +0.097] | 0.571 | 0.899 | `7bd8a455f5ce4554b5980a58e00dba68` |
| image+bm25 | 0.584 [0.575, 0.594] | +0.069 [+0.062, +0.076] | 0.573 | 0.896 | `ff9464d3abc44e11a313650230e2d7ed` |
| image+text+bm25 | 0.608 [0.599, 0.617] | +0.093 [+0.085, +0.100] | 0.560 | 0.903 | `1b9c3c6125d0440387e46f8f77f6619f` |
| image+attr_bm25 (circular reference) | 0.797 [0.789, 0.804] | +0.282 [+0.274, +0.289] | 0.869 | 0.981 | `ce4ca45de1e2486ca52cfd4cac2d19b0` |

**Held-out product types (`test_unseen`), 3933 queries**

| System | nDCG@10 [95% CI] | Δ vs image [95% CI] | hit@1 | hit@10 | MLflow run id |
|---|---|---|---|---|---|
| image (Phase 2 FashionCLIP) | 0.653 [0.645, 0.659] | | 0.689 | 0.939 | `bd1320e2836d4b44a41f968401151ad0` |
| text | 0.587 [0.581, 0.593] | −0.065 [−0.071, −0.060] | 0.530 | 0.900 | `e39a2b4f1c134ced8dd8ae92f44612ba` |
| bm25 | 0.565 [0.559, 0.572] | −0.087 [−0.093, −0.082] | 0.524 | 0.893 | `d925c1c1e5c84441a2f3449f749e6ff7` |
| image+text | 0.641 [0.635, 0.648] | −0.011 [−0.015, −0.007] | 0.647 | 0.939 | `e8e86b3cd0e84bc3bb7a922cc19b83e8` |
| image+bm25 | 0.636 [0.629, 0.642] | −0.017 [−0.021, −0.013] | 0.636 | 0.943 | `d658b230649a4998bf50e72fa68c41b4` |
| image+text+bm25 | 0.629 [0.623, 0.635] | −0.023 [−0.028, −0.019] | 0.629 | 0.934 | `b6c4fbfe26be4d38897d543755a3bcb8` |
| image+attr_bm25 (circular reference) | 0.881 [0.876, 0.885] | +0.228 [+0.223, +0.234] | 0.960 | 0.997 | `1c75b81f1123487aa078a624f70932da` |

Δ is the paired bootstrap difference in nDCG@10 against image-only (1000 resamples).

**What this shows, and what it does not.**
- The `image` rows reproduce the Phase 2 FashionCLIP numbers (0.515 and 0.653), so the new
  pipeline scores the same way as the old one.
- On seen types, adding the description helps: image+text is +0.091 nDCG@10 over image alone,
  and the interval is well above zero. Adding BM25 on top changes little.
- On held-out types, every system that adds text is *worse* than image alone (all intervals
  below zero). Text is therefore not a uniform improvement.
- Caution: descriptions often name the garment type ("Jersey top with ..."), and the proxy grades
  on product type, so part of the text gain on `test` may be the text reading the label rather
  than seeing the look (D23). The type-name ablation below measures this: about 62% of the gain
  goes away without the type words. The Phase 4 gold set is the independent check.
- `image+attr_bm25` uses the same attributes the proxy is built from; it is a ceiling reference,
  not a competitor.

**Type-name ablation: how much of the text gain is the text reading the type name?** (D28)
The text signals were rerun on descriptions with the garment-type words removed ("Jersey top
with ..." -> "Jersey with ..."). 15,940 of 18,123 descriptions contained such a word. Same run
(Kaggle, 2026-12-07, code at `f73cc20`, `configs/eval/hybrid_notype.yaml`).

| System | `test` nDCG@10 [95% CI] | MLflow run id | `test_unseen` nDCG@10 [95% CI] | MLflow run id |
|---|---|---|---|---|
| image | 0.515 [0.504, 0.525] | `0ccf35d3941a477091b823b8b50abcc0` | 0.653 [0.645, 0.659] | `66008e65982944d1a0d47f9534e932d0` |
| text | 0.585 [0.576, 0.594] | `f3b5eb38679140acbed8132fda57064c` | 0.587 [0.581, 0.593] | `67d20b79ac7943d28d60b97e0e902a96` |
| text, type words removed | 0.469 [0.460, 0.479] | `871a75841ce3448c8a574daa9a84a4a5` | 0.561 [0.554, 0.567] | `4dfca7fec4ec4c888deb21a9a3383a9f` |
| bm25 | 0.527 [0.518, 0.537] | `2a9321b2d05e411a831671e8801c9a4d` | 0.565 [0.559, 0.572] | `8f0b417dec2b43649ca4bd7d4d2a5690` |
| bm25, type words removed | 0.459 [0.449, 0.470] | `14ab04ee26b64d2bbe412c8a6ba880f7` | 0.552 [0.546, 0.558] | `614cedcdedb1420b9c99e8e05183a5d2` |
| image+text | 0.606 [0.596, 0.615] | `e7bc9cea6adb46e9aea00455b2f09b1a` | 0.641 [0.635, 0.648] | `bc575bef95b94e4ab71f56f8fb805095` |
| image+text, type words removed | 0.550 [0.540, 0.559] | `fa41f90fbb924487ab1bb9eb9febf1e8` | 0.631 [0.625, 0.638] | `e7403b4700dc4b9cb95c5dc929296026` |

Paired nDCG@10 differences [95% CI]:

| Comparison | `test` | `test_unseen` |
|---|---|---|
| text without vs with type words | −0.116 [−0.123, −0.109] | −0.026 [−0.030, −0.023] |
| bm25 without vs with type words | −0.068 [−0.072, −0.064] | −0.013 [−0.015, −0.011] |
| image+text without vs with type words | −0.056 [−0.061, −0.051] | −0.010 [−0.012, −0.008] |
| image+text (type words removed) vs image | +0.035 [+0.028, +0.041] | −0.021 [−0.025, −0.017] |

- On `test`, the gain of image+text over image falls from +0.091 to +0.035 when the type words
  are removed: about 62% of the gain came from the description naming the garment type, which
  the proxy rewards. Text alone drops below image (0.469 vs 0.515).
- A smaller gain (+0.035) remains, so the description adds some information the image vector
  lacks, *as measured by the proxy*.
- This is a lower bound on the label effect. The word list (D28) misses some type words (for
  example briefs, sweatshirt, pyjamas, bikini, polo, tunic, trunks, and the "T" left from
  "T-shirt"), so part of the remaining +0.035 may still be type leakage. It also removes a few
  look words by accident (cap sleeves, ties, top as a position).
- On `test_unseen` the type words matter much less, and image alone stays best.
- No model is trained in Phase 3, so `test` and `test_unseen` are simply two different groups of
  product types; the difference between them comes from those types, not from learning.
  The gold set (Phase 4) is still the independent check of what text adds.

**HNSW recall vs exact search** (Qdrant server, FashionCLIP image vectors of all 18,123 items,
m = 16, ef_construct = 100, 1000 random queries, top-10; exact top-10 from FAISS `IndexFlatIP`;
D24). All 18,123 vectors were HNSW-indexed (`indexed_vectors_count`); build took 13.5 s.

| hnsw_ef | recall@10 [95% CI] | latency p50 / p95 (ms) |
|---|---|---|
| exact (Qdrant full scan) | 1.000 | 5.9 / 6.5 |
| 8 | 0.990 [0.988, 0.992] | 2.7 / 3.2 |
| 16 | 0.996 [0.994, 0.997] | 2.7 / 3.0 |
| 32 | 1.000 [0.999, 1.000] | 2.7 / 3.1 |
| 64 | 1.000 | 3.0 / 3.7 |
| 128 | 1.000 | 3.3 / 3.8 |
| 256 | 1.000 | 3.8 / 4.3 |

At this size, HNSW loses almost nothing (recall ≥ 0.99 from ef = 8) and is about twice as fast as
a full scan. Latency is measured from Python over HTTP on the same Kaggle machine, one query at a
time. This benchmark is **not logged to MLflow**; `results/hnsw_phase3.csv` is its record. Larger
collections (100k to 1M vectors) are Phase 6.

Raw results: `results/hybrid_phase3.csv`, `results/hybrid_phase3_paired.csv`,
`results/hybrid_notype.csv`, `results/hybrid_notype_paired.csv`, `results/hnsw_phase3.csv`.

## Phase 4: gold set (in progress)

The proxy grades a match by catalogue labels (type, colour, pattern). The gold set grades it by
**how it looks**, from the photos, with a fixed rubric (`configs/labeling/rubric_v1.md`).

- **Pooling:** for each query, the top 10 of 8 systems are merged, so every system is judged on
  the same candidates (D29).
- **Blind sheets:** candidates are shown with random numbers; the judge cannot see which system
  found them (D30).
- **Judge:** every grade is given by Claude (claude-opus-5-5) following rubric v1. **The labels
  are not verified by a human** (D32). Gold-set numbers therefore show what Claude, applying the
  rubric, judges as similar; they are not proof of what shoppers see as similar.
- **Pilot:** 20 queries, 910 graded candidates (0: 207, 1: 497, 2: 198, 3: 5, unreadable: 3).

**Pilot results** (`test` split, 20 queries, top 10; `python -m lookalike.eval.gold`, MLflow
experiment `phase4_gold`). "Gold" uses Claude's grades; "proxy" is the catalogue-label score on
the same 20 queries. 95% bootstrap CIs over queries.

| system | gold nDCG@10 [95% CI] | gold precision@10 | proxy nDCG@10 | MLflow run |
|---|---|---|---|---|
| image+text | **0.835** [0.776, 0.883] | 0.475 | 0.544 | `46b1b391` |
| fashionclip | 0.752 [0.650, 0.838] | 0.410 | 0.406 | `8a438e27` |
| dinov2 | 0.735 [0.652, 0.816] | 0.350 | 0.437 | `b5a68240` |
| text | 0.730 [0.663, 0.799] | 0.315 | 0.557 | `1ffe6713` |
| clip | 0.692 [0.586, 0.785] | 0.370 | 0.338 | `ef5bddef` |
| bm25 | 0.690 [0.596, 0.769] | 0.310 | 0.486 | `610a6f35` |
| resnet50 | 0.686 [0.605, 0.765] | 0.315 | 0.351 | `b2da1a54` |
| attributes (circular) | 0.461 [0.353, 0.556] | 0.185 | **0.618** | `f11495b6` |

Paired difference vs FashionCLIP, nDCG@10 (mean [95% CI]):

| system | gold | proxy |
|---|---|---|
| image+text | +0.083 [0.006, 0.167] | +0.138 [0.058, 0.219] |
| text | −0.022 [−0.122, 0.086] | +0.151 [0.051, 0.252] |
| attributes | −0.291 [−0.429, −0.152] | +0.211 [0.036, 0.368] |
| clip | −0.060 [−0.114, −0.005] | −0.068 [−0.140, −0.004] |

What it shows:
- **The proxy is misleading for label-based systems.** It ranks `attributes` first; judged by
  look it is last. Text alone looks clearly better than the image on the proxy (+0.151) but is
  no different on the gold set (−0.022, CI across 0), matching the type-name ablation (D28).
- **Image + text fusion still helps on look** (+0.083), but the interval nearly touches 0.
- FashionCLIP beats generic CLIP on both scales.

Limits: 20 queries only (wide intervals); one AI judge with no human check (D32); one in 200
top-10 results is a candidate graded `null` (unreadable close-up) and counts as 0.

Raw results: `results/gold_pilot.csv`, `results/gold_pilot_paired.csv`; pool `gold/pool_v1.csv`;
labels `gold/labels/claude_rubric_v1_pilot.jsonl`.

## Phase 5: LoRA fine-tuning (in progress)

FashionCLIP's vision tower is fine-tuned with LoRA (1.3% of its weights trainable). Items with the
same type + colour + pattern in the `train` split count as matches, and the loss is SupCon (D33,
D34). The epoch is chosen by proxy nDCG@10 on `val`; `test` and `test_unseen` are used only after
that choice.

- **E1** (lr 1e-4, training run `767e69e6`) did not beat the frozen model on `val` at any epoch, so
  nothing was tested (D35).
- **E1b** (lr 1e-5, training run `01dd98f3`) peaked at epoch 2 (val 0.5065 vs 0.4741 frozen).

Proxy nDCG@10 [95% CI] (`python -m lookalike.eval.run_baselines --config configs/eval/lora_e1b.yaml`):

| split | FashionCLIP | E1b | paired diff [95% CI] | MLflow runs (FashionCLIP / E1b) |
|---|---|---|---|---|
| test | 0.515 [0.504, 0.525] | **0.544** [0.534, 0.556] | +0.029 [0.026, 0.033] | `664bcd4f` / `f5959b5a` |
| test_unseen | 0.653 [0.645, 0.660] | **0.679** [0.672, 0.687] | +0.027 [0.025, 0.029] | `7bcc31da` / `bcd37a57` |

Limits:
- The proxy scores the same attribute rule that E1b was trained on, so part of the gain is
  expected by construction.
- The CIs are bootstrapped over items and probably too narrow, because colour variants are
  correlated.
- The gold-set check (below) uses Claude's grades, which no human has checked.

**Gold-set check** (20 pilot queries, top 10; `python -m lookalike.eval.gold --config
configs/eval/gold_e1b.yaml`, MLflow experiment `phase5_gold`; 95% bootstrap CIs over queries):
- The judged pool was extended with E1b's results (D36). Only 16 of E1b's 200 top-10 results
  were new, and they were graded in round 2. The other 184 were graded in Phase 4, before E1b
  existed.
- Every gold score moves slightly from the Phase 4 table, because the new grades enter each
  query's ideal list.

| system | gold nDCG@10 [95% CI] | gold precision@10 | proxy nDCG@10 (same 20 queries) | MLflow run |
|---|---|---|---|---|
| image+text | 0.830 [0.768, 0.880] | 0.475 | 0.544 | `fcb90dc5` |
| **E1b (fine-tuned image)** | **0.825** [0.764, 0.881] | **0.480** | 0.469 | `2bff9dd9` |
| fashionclip (frozen image) | 0.747 [0.646, 0.832] | 0.410 | 0.406 | `5a727ead` |
| dinov2 | 0.731 [0.646, 0.814] | 0.350 | 0.437 | `68aabc66` |
| clip | 0.688 [0.586, 0.780] | 0.370 | 0.338 | `30786f72` |

All nine systems: `results/gold_e1b.csv`; paired differences: `results/gold_e1b_paired.csv`;
pool `gold/pool_v2.csv`; labels `gold/labels/claude_rubric_v1_pilot.jsonl` (round 1) and
`gold/labels/claude_rubric_v1_e1b.jsonl` (round 2).

E1b vs FashionCLIP, paired, nDCG@10: gold **+0.078 [0.030, 0.137]**, proxy +0.062
[0.014, 0.125]. The fine-tuned image model alone matches image+text fusion on the gold set.
Limits: only 20 queries, one AI judge with no human check, and round 2 was less blind (D36).

Not done yet (PLAN.md section 9): E2 (hard negatives), E3 (image-text loss), E4 (VLM attributes),
ablations A1-A3, the full 150-query gold set, and a human check of the AI labels.

**Running on Kaggle.** Training is a resumable CLI:
`python -m lookalike.train.lora_clip --config configs/train/e1b.yaml`; add `--smoke` for a
3-step-per-epoch test. Kaggle's preinstalled `torchao` is too old for current `peft` and stops
the import, so run `pip uninstall -y torchao` first (it is not used). The "UNEXPECTED
text_model..." load report is normal, because only the vision tower is loaded.

Raw results: `results/lora_e1b.csv`, `results/history_e1b.csv`.
