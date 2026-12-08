# Decisions

Format: what was decided, why, and the alternatives considered.

## About this file

The original `DECISIONS.md` was never committed (it was gitignored) and could not
be recovered. On 2026-11-23 it was rebuilt from the code, configs, README and git
history. Three kinds of entry:

- **[RECONSTRUCTED]**: the decision is visible in the code or configs. The "why" is
  quoted only when the repo itself records it; otherwise it says *not recorded*.
- **[LOST]**: the number is cited in the repo but its text is gone.
- **[NEW]**: written on 2026-11-23 for Phase 3, not yet reviewed by Anas.

Numbers D1-D8 and D12-D15 existed (the numbering reaches D16), but nothing in the
repo cites them and their content is unknown. They are left empty and are **not
reused**. D17-D19 are the text-search app's decisions (see below). Phase 3
entries were first numbered D17-D22 and were moved to D20-D25 on 2026-11-24, before they
were ever committed, to avoid clashing with the app. New entries continue from D26.

---

## Numbered decisions recovered from citations

### D9 [LOST, partially recoverable]: metric conventions
Cited with D10 in `src/lookalike/eval/metrics.py` ("Conventions (see DECISIONS.md
D9-D10)"). It is not known which of the conventions below D9 covered, or why.
What the code implements:
- A query with no relevant item gets NaN for binary metrics (undefined, not zero), so
  those queries are skipped when averaging.
- nDCG uses linear gain: `DCG = sum(grade_i / log2(i + 1))`.
- AP@k divides by `min(R, k)`.
Why / alternatives: not recorded.

### D10 [RECONSTRUCTED]: binary relevance threshold
Grade >= 2 counts as "relevant" for hit, recall, MRR and AP
(`configs/eval/baselines.yaml: relevance_threshold: 2`). nDCG uses the graded 0-3
values directly. Why / alternatives: not recorded.

### D11 [RECONSTRUCTED]: exclude the query's own product
Gallery items sharing the query's `product_code` (its colour variants) can never be
returned. They are also removed from the "all relevant items" set used by the ideal
ranking and by recall. Why (recorded in `eval/harness.py`): "Otherwise scores would be
inflated or capped below 1." Alternatives: not recorded.

### D16 [RECONSTRUCTED]: near-duplicate threshold 0.98
Cosine similarity above 0.98 on frozen CLIP embeddings marks a near-duplicate pair.
Each pair is merged into one split group. Recorded in `configs/data/subset.yaml`:
"swept 0.97-0.995 on real data". Commit `ab67e18` changed it from PLAN's ~0.97 to
0.98. The sweep's results and why 0.98 was picked: not recorded.

---

## Unnumbered decisions recovered from code (original numbers unknown)

**R1 [RECONSTRUCTED]: subset filtering.** Exclude non-fashion product groups (Unknown,
Cosmetic, Items, Furniture, Garment and Shoe care, Stationery, Interior textile, Fun)
and the type Soft Toys. Why (config): "a look-alike search for clothes should not return
toys". Cap 300 items per type, "chosen from the real distribution (105,542 articles, 131
types); target ~20k". Drop types with fewer than 30 items: "types with fewer items cannot
be split sensibly". Items without an image, or with a missing or "unknown" key
attribute, are dropped.

**R2 [RECONSTRUCTED]: split construction.** Union-find groups items by
`product_code`, plus near-duplicate edges (D16). 20% of product types are held out as
`test_unseen`. Groups that mix held-out and seen types are dropped, "so `test_unseen`
stays clean" (`data/splits.py`). The remaining groups are assigned whole to train/val/test
70/10/20 in seeded random order. Output is `splits/splits_v1.csv` (ids only).

**R3 [RECONSTRUCTED]: pinned model revisions.** Each baseline encoder is loaded at a
fixed Hub commit (`configs/embed/baselines.yaml`, commit `ec320ae`), "the commit that
produced the Phase 2 embeddings". Without a pin, the resolved hash is written to
`meta.json`.

**R4 [RECONSTRUCTED]: embedding definitions.** resnet = global-average-pooled final
feature map (2048-d); clip = `get_image_features` projection (512-d); dinov2 = pooled CLS
token (768-d) (`embed/models.py`). Default Hugging Face preprocessing. fp16 on GPU because
"T4 has no bf16".

**R5 [RECONSTRUCTED]: heavy dependencies are optional.** torch, transformers, pillow
and mlflow live in optional dependency groups and are imported inside functions, "so CI
stays fast" (`pyproject.toml`) and the test suite runs without them.

**R6 [RECONSTRUCTED]: experiment tracking.** MLflow logs to a local SQLite file
because "MLflow 3.x no longer accepts the plain-folder backend"
(`configs/eval/baselines.yaml`). The store is not committed, so the committed CSV in
`results/` is the record (README).

**R7 [RECONSTRUCTED]: data licence.** The H&M data is non-commercial / academic only,
so no images, embeddings or weights are published (README).

**R8 [RECONSTRUCTED]: evaluation reporting.**
- Queries = gallery = one split.
- Mean with a 95% percentile bootstrap over queries (1000 resamples, seed 42), and a
  paired bootstrap against a reference model (CLIP).
- A random floor, plus an `attributes` one-hot row that is "a reference, not a
  competitor" because it is circular with the proxy.
- Compare within a split only, because base rates differ.
- The README states that the item-level bootstrap likely understates uncertainty.

---

## Text-search app decisions (D17-D19)

These were written by Anas while building `app/` and were never committed. They are cited in
`PROGRESS.md`, `README.md` and `configs/app/app.yaml`. The text below is only what
`PROGRESS.md` records.

### D17, D18 [LOST, partially recoverable]: text-search app design
**What (from `PROGRESS.md`, "Design (D17, D18)"):** FashionCLIP text tower at the same pinned
revision as the image vectors. The API returns thumbnail URLs served as static files (MinIO
rejected). Data is prepared on Kaggle (`app/tools/export_assets.py`). Qdrant vector store with
cosine distance and payload filters (FAISS rejected: no payload or filtering), embedded or server
mode, checked against an exact NumPy `BruteForceStore`. FastAPI backend built by a factory;
plain HTML/JS frontend using `textContent`.
**Not recorded:** which of these points is D17 and which is D18.

### D19 [LOST, partially recoverable]: app minimum score 0.275
**What (from `PROGRESS.md`):** results below `min_score` are dropped. Best-result scores on 30
fashion and 30 non-fashion hand-written queries overlapped (fashion median 0.339, non-fashion
median 0.264). 0.30 was proposed; Anas lowered it to 0.275 after using the app. It is a demo
setting, not a validated optimum.

---

## Phase 3 decisions

### D20 [NEW]: text signal = FashionCLIP text tower on the product description
**What:** A dense text vector per item from FashionCLIP's text encoder
(`get_text_features`), loaded at the **same pinned revision** as the FashionCLIP image
encoder (`7e3ba62...`). The input is `detail_desc` only, truncated to CLIP's 77 tokens.
A second variant prefixes type, colour and graphical appearance. It is a circular
reference only, like the `attributes` row.
**Why:** FashionCLIP is the strongest frozen image baseline (README, Phase 2). Using its
text tower keeps one model and one pinned revision, and image and text share an embedding
space (which allows cross-modal search later). `detail_desc` is free text written for
customers, not the three attributes the proxy is built from, so it does not grade itself.
**Alternatives:**
- Generic CLIP text: weaker domain fit.
- A sentence-transformer: a second model to pin and justify.
- Attribute captions as the main signal: circular with the proxy.

### D21 [NEW]: sparse signal = BM25 computed in the repo
**What:** Tokenise (lowercase `[a-z0-9]+`, small English stopword list, no stemming), with
k1 = 1.2 and b = 0.75. IDF `ln((N - n + 0.5) / (n + 0.5) + 1)` is fitted on the
gallery being searched. Document weights include the IDF. The query vector is 1 per
distinct known term, so a dot product equals the BM25 score. Default field:
`detail_desc`. A BM25 vector over the attribute words is a circular reference only.
**Why:** It is deterministic and testable. The same weights are uploaded to Qdrant
(no server-side IDF modifier), so offline and Qdrant scores are identical.
**Alternatives:**
- fastembed `Qdrant/bm25`: an extra dependency and model download, and a different
  tokeniser.
- SPLADE: a learned sparse model, heavier and another model to justify.

### D22 [NEW]: fusion = Reciprocal Rank Fusion, k = 60, top-100 per signal
**What:** Each signal returns its top 100 candidates (after D11 exclusion).
`score = sum over signals of 1 / (k + rank)` with 1-based rank and k = 60, the value from
Cormack et al. 2009. Ties go to the item with the better best rank, then the lower index.
Offline fusion is what gets evaluated. Qdrant's native RRF is used for serving.
Observed in Qdrant local mode (qdrant-client 1.20.0): the top item gets 1/k, so Qdrant
counts ranks from 0. Passing `k - 1` to Qdrant reproduces the offline formula, and this
is asserted in `tests/test_qdrant_store.py`.
**Why:** RRF uses ranks only, so the cosine scores of the dense signals and the unbounded
BM25 scores need no normalisation. It has no trained weights, so it cannot overfit the
proxy labels.
**Alternatives:**
- Weighted score sum: needs score calibration across signals.
- Learned fusion: needs labels. The only labels are the proxy, so it would learn the
  attributes.

### D23 [NEW]: hybrid evaluation uses exact retrieval per signal
**What:** For the hybrid-vs-single-signal table, each signal is ranked exactly (cosine
or BM25 over the whole split), then fused offline. Queries = gallery = one split.
Own-product exclusion (D11) is applied per signal before fusion. Metrics, threshold
(D10), bootstrap and paired bootstrap follow Phase 2. The reference system is image-only
FashionCLIP.
**Why:** It keeps the fusion comparison free of ANN error and does not need a Qdrant
server on Kaggle. ANN error is measured separately (D24). Caution: `detail_desc` often
names the garment type ("Jersey top with ..."), so the text signals are partly aligned with
the proxy too. A text or hybrid gain on the proxy is only provisional until the gold set. Systems that use the attribute
signal, or a payload filter on product type, are circular and are labelled as references
until the Phase 4 gold set.
**Alternatives:** Evaluate through Qdrant end to end. That mixes two error sources and
makes CI depend on a server.

### D24 [NEW]: HNSW recall measured on a Qdrant server against FAISS flat
**What:**
- Gallery = FashionCLIP image vectors of the whole subset. Queries = 1000 random gallery
  items (seed 42), with no exclusion.
- Exact top-10 from FAISS `IndexFlatIP` on L2-normalised vectors. Approximate top-10
  from Qdrant HNSW (m = 16, ef_construct = 100).
- Sweep `hnsw_ef`, and report recall@10 plus p50/p95 latency per value.
- `indexing_threshold` and `full_scan_threshold` are lowered so the HNSW graph is
  really used, and `indexed_vectors_count` is reported as proof.
**Why:** Qdrant's local (embedded) mode does a brute-force scan, so it cannot show HNSW
loss. A small collection can also silently fall back to full scan. 10k-1M vectors are
Phase 6.
**Alternatives:** hnswlib or FAISS HNSW alone: they don't measure the engine actually
served.

### D25 [NEW]: `index` dependency group
**What:** `faiss-cpu` and `qdrant-client` go in a new optional `index` group (locked in
`uv.lock`), imported lazily. Their tests use `pytest.importorskip`.
**Why:** Same reasoning as R5.
**Open:** CI installs only the base group, so these tests are skipped there. Adding
`--group index` to the CI sync step would run them; it needs Anas's agreement.

### D26 [NEW]: the text signal skips items with an empty description
**What:** In the hybrid evaluation, an item whose caption (`detail_desc`) is empty is never
returned by the dense text signal, and gets no text results as a query. The image signal
still covers it, so fused systems still rank it. The text signal in `configs/eval/hybrid.yaml`
lists the caption `fields`; a test checks they match `configs/embed/text.yaml`.
**Why:** Every empty caption embeds to the same vector, so all such items had cosine 1 with
each other and became each other's top text matches: a fake signal. BM25 already skipped them
(`min_score=0`); this makes the dense text signal consistent with it.
**Alternatives:**
- Fill empty captions with attribute words: circular with the proxy (D20).
- Drop these items from the subset: changes the splits and makes Phase 2 results incomparable.
**Not yet done:** the Qdrant collection (`index/qdrant_store.py`) still stores a text vector
for these items. That only matters for serving (Phase 6).

### D27 [NEW]: on Kaggle, run the Qdrant server from the static (musl) binary
**What:** The HNSW benchmark (D24) starts a Qdrant server inside the Kaggle notebook from the
release asset `qdrant-x86_64-unknown-linux-musl.tar.gz`.
**Why:** On 2026-12-07 the `...-linux-gnu` build crashed at start on Kaggle:
`GLIBC_2.43 not found`. Kaggle's system C library is older than the one that build needs. The
musl build is statically linked, so it does not depend on the system library. It started and
the benchmark ran.
**Alternatives:**
- Docker: not available inside a Kaggle notebook.
- An older gnu release: would work, but it means hunting for a compatible version and is
  likely to break again.
**Open:** `releases/latest` is not pinned, so a later run may use another Qdrant version. Pin
a release tag when the benchmark is rerun (Phase 6).

### D28 [NEW]: "type-name" ablation for the text signal
**What:** The text signals (FashionCLIP text and BM25) are run a second time on descriptions
with the garment-type words removed (`configs/eval/hybrid_notype.yaml`). The word list is the
last word of every `product_type_name` in the subset ("Vest top" -> "top"; "Hat/beanie" ->
"hat", "beanie"), plus +s/+es plurals, plus a short hand-picked synonym list (jeans, jumper,
joggers, chinos, tee, trainers, vest). Words are removed as whole words, case-insensitive.
Paired bootstrap compares each text system with and without the words.
**Why:** On `test`, image+text beat image by +0.091 nDCG@10 (README). The proxy grades on
product type, and descriptions often name it ("Jersey top with ..."), so the gain might come
from the text reading the label (D23). If the gain mostly disappears without the type words,
it was mostly the label.
**Limits:** The list is approximate. Synonyms not on the list still leak the type, so the test
can underestimate the label effect. Head words also remove some non-type uses (for example
"ties" from "Hair ties" also removes "ties at the waist").
**Alternatives:**
- Removing every word of the type name: also removes describing words such as "long" or "flat"
  that carry look information, which would unfairly weaken the text.
- Judging text on the gold set only: needed anyway (Phase 4), but this ablation is cheap and
  answers a narrower question now.
**Result (2026-12-07, README):** on `test`, image+text over image fell from +0.091 to +0.035
nDCG@10 without the type words (about 62% of the gain). The printed word list showed misses
(briefs, sweatshirt, pyjamas, bikini, polo, tunic, trunks, the "T" of "T-shirt"), so 62% is a
lower bound. A refined list was not run; the gold set is the better next check.

---

## Phase 4 decisions

### D29 [NEW]: gold-set queries and pooling
**What:** Queries come from the `test` split, one item per product, cycling through product
types in a seeded random order (seed 42), so the first queries cover different types. For each
query, the top 10 of eight systems are pooled (FashionCLIP, CLIP, DINOv2, ResNet-50, FashionCLIP
text, BM25, image+text RRF, attributes), with the query's own product excluded (D11). The gallery
is the `test` split, as in Phases 2-3. A 20-query **pilot** comes first. The selection is
prefix-stable, so the pilot is exactly the first 20 queries of the full 150-query set and its
labels are reused. Output `gold/pool_v1.csv` holds ids only.
**Why:** TREC-style pooling judges every system on candidates found by all of them, so no system
is graded only on another system's picks. The attributes system is in the pool even though it is
circular with the proxy: on the gold set it becomes a fair competitor. The pilot tests the whole
pipeline (sheets, judging, agreement) cheaply before the full labelling effort.
**Alternatives:**
- Random gallery items as candidates: almost all would be grade 0, which wastes judgements.
- Queries from `test_unseen` too: more coverage, but twice the labelling. Can be added later as
  a second pool.
**Open:** systems added later (the Phase 5 LoRA model) must add their top 10 to the pool, and the
new candidates must be judged. Otherwise their unjudged results count as non-relevant.

### D30 [NEW]: blind contact sheets
**What:** One JPEG per query and part: the query photo (double size, blue frame) and up to 20
candidates in a 5-column grid, numbered by tile. Tile numbers are a random permutation seeded by
(seed, query id). The sheet shows no system names, ranks or catalogue text. Sheets are made on
Kaggle and never committed.
**Why:** A judge who can see the rank or the system could favour it, even without meaning to.
Twenty tiles keep each photo large enough to judge pattern and cut. Seeding per query keeps a
query's tiles the same whatever other queries are in the run.
**Alternatives:** One candidate per image pair: easier to judge, but about 20 times more images
to handle.

### D31 [NEW]: rubric v1 and who labels
**What:** Grades 0-3 by visual look only (`configs/labeling/rubric_v1.md`); when unsure, the
lower grade. Claude (the model running this Claude Code session) labels every pooled candidate.
Each label records the model id, date and rubric file (CLAUDE.md rule 9). A human (the project
owner doing Phase 4) labels a random sample of about 15-20% of the queries **independently**,
without seeing Claude's labels. Agreement is reported as Cohen's kappa (weighted and binary at
grade >= 2).
**Why:** AI labels make 150 queries feasible; the human sample checks them. The rubric avoids
catalogue words, so the gold set does not repeat the circular proxy. The gold set is
evaluation-only and never used for training.
**Alternatives:**
- Human-only labelling: about 6,000 judgements is too slow.
- A paid vision API: costs money (CLAUDE.md rule 7) and adds nothing over this session.

### D32 [NEW]: no human check of the gold labels (supersedes the human-sample part of D31)
**What:** The gold set is labelled by Claude only. The one human sample (pilot queries 1, 4, 9)
was rushed by the judge's own account, so its kappa (0.30) is not reported as a result; the file
is kept as `gold/labels/human_rubric_v1_pilot_rushed.csv` for the record only. Every gold-set
number is reported as "judged by Claude (claude-opus-5-5) with rubric v1, not verified by a human".
**Why:** A careful human sample was judged not worth the time for a personal project. Reporting
the rushed kappa, or presenting the labels as checked, would be misleading.
**Alternatives:** A careful human sample of 1-2 queries (about 15-40 minutes) would give a real
kappa; it can still be added later with `python -m lookalike.eval.agreement`.
**Consequence:** Gold-set results show what Claude-under-rubric-v1 prefers. They are an
independent check of the catalogue proxy, but not proof of what shoppers see as similar.

## Phase 5: LoRA fine-tuning

### D33 [NEW]: E1 fine-tunes FashionCLIP's vision tower with LoRA
**What:** Base = `patrickjohncyh/fashion-clip` at the pinned revision (ViT-B/32), loaded as
`CLIPVisionModelWithProjection` (image tower + projection; the text tower is not loaded). LoRA
r=16, alpha=32, dropout 0.05 on `q_proj`, `k_proj`, `v_proj`, `out_proj` of every vision layer
(PLAN.md section 8). The embedding is `image_embeds`, the same 512-d vector the frozen baseline
uses, so the gain is measured like-for-like.
**Why:** FashionCLIP is the strongest frozen image model on the proxy and on the gold pilot. The
question worth answering is whether H&M-specific fine-tuning beats the best off-the-shelf model.
**Alternatives:** LoRA on generic CLIP ViT-B/16: answers "can LoRA close the gap to a fashion
model?", a weaker claim; can be a later ablation. Full fine-tuning: more memory, overfits 9k
training images easily.

### D34 [NEW]: training positives, sampler, loss and model selection
**What:**
- Positives: same `product_type_name` + `colour_group_name` + `graphical_appearance_name`
  (proxy grade 3), train split only. Items with a missing attribute and single-item groups are
  not anchors.
- Batches: P groups x K items (default 32 x 4), seeded by (seed, epoch).
- Loss: multi-positive supervised contrastive (SupCon), fixed temperature 0.07.
- Augmentation: random resized crop (scale 0.6-1.0) and horizontal flip; no colour jitter
  (colour is part of the label).
- Model selection: the epoch with the best proxy nDCG@10 on `val`. `test`, `test_unseen` and the
  gold set are never looked at during training.
**Why:** Attributes give group labels for free (PLAN.md section 6). Grade 3 is the tightest
definition that still has many multi-item groups.
**Risk stated up front:** training on the proxy's own grade-3 rule will raise the proxy score
almost by construction. The unseen-type split and the gold set are the honest checks.
**Alternatives:** product_code as the group (teaches colour blindness); a learned temperature
(one more thing to tune on a small dataset).

### D35 [NEW]: E1 is a negative result; E1b retries with a 10x smaller learning rate
**What:**
- E1 (MLflow run `767e69e622a14102a0e35fe6b8a18d5b`): train loss fell from 2.20 to 1.59. Val proxy
  nDCG@10, however, dropped from 0.474 (frozen) to 0.444 after epoch 1 and only reached 0.457 by
  epoch 8. Model selection kept epoch 0, so E1's evaluated model is FashionCLIP unchanged; its
  test rows are not reported as a fine-tuning result.
- E1b changes one thing, lr 1e-4 to 1e-5. It is still selected on `val` only.
**Why:** a 24-step smoke run improved val, which points at the size of the updates (forgetting)
rather than at the data or the code. Changing one setting at a time keeps the cause readable.
**Alternatives (next if E1b also fails):** treat grade-2 pairs (same type, different colour) as
weak positives, since SupCon currently treats them as full negatives while graded nDCG gives them
credit; fewer trainable modules (q/v only); fewer epochs.
**Outcome (2026-12-07, run `01dd98f36495485c8c557d472afc5868`):** E1b worked. Val peaked at
epoch 2 (0.5065 vs 0.4741 frozen). On test, proxy nDCG@10 was +0.029 [0.026, 0.033] over
FashionCLIP, and on test_unseen +0.027 [0.025, 0.029]. The gold-set check is pending (PROGRESS.md).

### D36 [NEW]: the gold pool grows in rounds; judged tiles never move
**What:**
- To score E1b on the gold set, the pilot pool is rebuilt with E1b added as a ninth system
  (`configs/eval/gold_e1b.yaml`). Every candidate judged in round 1 keeps its tile number.
  E1b's new candidates get the next tile numbers per query, in a seeded random order, marked
  `round = 2` in `gold/pool_v2.csv`.
- Sheets are drawn for round 2 only. They are judged with rubric v1 into
  `gold/labels/claude_rubric_v1_e1b.jsonl`, and scoring reads both label files.
- The extension refuses to run if any judged candidate is missing from the rebuilt pool,
  because that would mean the old rankings changed.
**Why:** labels are keyed by (query, tile). Re-numbering would throw away 910 judgements, and
leaving E1b's new results ungraded would count them as misses and bias E1b downward.
**Cost to blindness (stated):** every round-2 tile was found by E1b, and none of the other
systems found it. The judge cannot see which system ranked which tile, but does know that this
round only holds candidates new to E1b. Round 1 had no such signal.
**Alternatives:** re-judge a fully re-shuffled pool (blind, but about 1,000 judgements again);
score E1b with its unjudged results counted as 0 (biased against the new model).
**Outcome (2026-12-07):** 16 new candidates (seven 2s, six 1s, three 0s;
`gold/labels/claude_rubric_v1_e1b.jsonl`). E1b's gold nDCG@10 is 0.825 vs FashionCLIP 0.747,
paired +0.078 [0.030, 0.137] over 20 queries. 184 of its 200 top-10 results were graded before
E1b existed, so the less-blind round 2 has limited room to bias the result.

### D37 [NEW]: the app uses E1b for "More like this", not for text search
**What:** The app gets a second search, `GET /similar/{article_id}` (a "More like this" button on
each result). It compares the item's E1b image vector with every other E1b vector, in a second
Qdrant collection (`fashion_items_e1b`). Text search (`POST /search`) is unchanged: FashionCLIP's
text tower against the original FashionCLIP image vectors. The item itself is left out of its
own results. Its colour variants are kept (the app has no `product_code`), unlike evaluation (D11).
`min_score` is not applied to `/similar`: it was set on text-to-image scores (D19).
**Why:** E1b fine-tuned only the image tower, with an image-to-image loss (D33-D34), and every
E1b number (proxy and gold) measures photo-to-photo search. The text tower was not trained with
it, so pairing it with E1b image vectors is an untested combination. It could be better or
worse, and no number says which. "More like this" is exactly the task E1b was measured on.
**Alternatives:** replace the app's image vectors with E1b's (text search on an unmeasured
pairing); one collection with two named vectors (cleaner in Qdrant, but changes the existing
collection schema and needs a full re-ingest; two collections leave text search untouched);
image upload (needs the adapter and a GPU-or-slow-CPU model on the laptop; later, Phase 6).
