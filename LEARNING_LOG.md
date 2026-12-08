# Learning log

One entry per module: what it does, why this approach, alternatives rejected. At the end of
each phase Anas answers the interview questions **in his own words**. Claude never writes the
answers.

## About this file

The original was never committed and could not be recovered. Rebuilt on 2026-11-23.
- **[RECONSTRUCTED]** notes for Phases 0-2 describe what the code does. "Why" appears only
  where the repo records it (see `DECISIONS.md`), otherwise it says *not recorded*.
- Anas's original interview answers are **lost**. The questions are listed again with empty
  answers. They are not rewritten.
- **[NEW]** notes are for Phase 3 modules, written when the module was built.

---

## Phase 0: setup [RECONSTRUCTED]

- `pyproject.toml` / `uv.lock` / CI: Python 3.11, uv, ruff, pytest, pre-commit. Heavy packages
  are optional groups so CI stays fast (R5).
- `config.py`: loads YAML; every path and hyper-parameter lives in `configs/`.

**Interview questions** (answers: Anas)
- Why group-aware splits?
  > _answer lost; to be rewritten by Anas_
- What does MLflow track here?
  > _answer lost; to be rewritten by Anas_

## Phase 1: subset and splits [RECONSTRUCTED]

- `data/subset.py`: cleans attributes and drops non-fashion groups, items without an image,
  and types under 30 items. Caps 300 per type (R1).
- `data/relevance.py`: proxy grade 0-3 from type, colour group and graphical appearance.
  Missing values never match.
- `data/dedupe.py`: pairs with cosine > threshold on frozen CLIP. The similarity matrix is
  computed one block of rows at a time to bound memory. Threshold 0.98 (D16).
- `data/splits.py`: union-find over `product_code` plus near-duplicate edges. 20% of types
  held out; mixed groups dropped; 70/10/20 (R2). Leakage checks run before writing.
- Alternatives rejected: *not recorded*.

**Interview questions** (answers: Anas)
- What leaks if you split by `article_id`?
  > _answer lost; to be rewritten by Anas_
- Why is relevance only a proxy?
  > _answer lost; to be rewritten by Anas_

## Phase 2: baselines and harness [RECONSTRUCTED]

- `embed/models.py`: one wrapper for ResNet-50, CLIP, DINOv2 and FashionCLIP. Pinned commit,
  fp16 on GPU (R3, R4).
- `embed/extract.py`: resumable sharded extraction. Each shard is written to a temp file and
  then renamed, so a crash never leaves a half-written shard. The encoder is injected, so
  it is testable without torch.
- `eval/metrics.py`: hit, recall, MRR, AP, nDCG (linear gain), bootstrap and paired
  bootstrap (D9, D10).
- `eval/harness.py`: cosine ranking with the own product excluded from results and from the
  ideal (D11).
- `eval/run_baselines.py`: per model and split, CSV plus MLflow, with a random floor and an
  attributes reference (R8).
- Alternatives rejected: *not recorded*.

**Interview questions** (answers: Anas)
- What is an embedding?
  > _pending_
- Why cosine similarity?
  > _pending_
- What does nDCG add over precision@k?
  > _pending_

---

## Phase 3: Qdrant and hybrid search [NEW]

**`embed/text.py`**: one caption per item (default `detail_desc`), embedded with FashionCLIP's
*text* tower at the same pinned revision as the image tower. Image and text vectors therefore
share a space. Captions are cut at CLIP's 77 tokens. It reuses `run_extraction`, so shards and
resume work the same way as for images. Rejected: an attribute caption as the main signal,
because it contains the three labels the proxy grades on and would grade itself (D20).

**`index/sparse.py`**: BM25 implemented in about 60 lines. The document vector holds
`idf * saturated tf`; the query vector is 1 per distinct term; their dot product is exactly
the BM25 score. Because the full weight is stored, Qdrant's sparse dot product returns the
same number, and a test checks it. k1 controls how fast repeated words stop adding score;
b controls how much long descriptions are penalised. Rejected: fastembed BM25 (a different
tokeniser, an extra download) and SPLADE (a learned model) (D21).

**`index/faiss_baseline.py`**: `IndexFlatIP` on unit vectors means exact cosine search,
the ground truth for approximate search. FAISS cannot filter, so `search_excluding` fetches
extra results and drops the query's own product.

**`eval/fusion.py`**: Reciprocal Rank Fusion, `sum 1/(60 + rank)`. It uses ranks, not scores,
so a cosine in [-1, 1] and an unbounded BM25 score can be combined without calibration.
Rejected: a weighted score sum (needs normalisation) and learned weights (the only labels are
the proxy) (D22). Qdrant counts ranks from 0, so it is sent `k - 1`. A test checks that both
give the same list.

**`eval/rankings.py`**: scores a ranking computed elsewhere with the Phase 2 metrics, and
refuses any ranking that returns the query's own product (D11). A test checks it agrees
exactly with `harness.evaluate_embeddings`.

**`index/qdrant_store.py`**: one point per article with named vectors `image`, `text` and
`bm25`, plus a payload for filters. Hybrid search runs one prefetch per signal, then RRF.
Local mode (`url=None`) is a full scan: fine for tests, useless for measuring HNSW.

**`eval/run_hybrid.py`**: exact ranking per signal over each split, fused offline, scored
like Phase 2, with a paired bootstrap vs image-only. Systems that use attribute words are
flagged `circular` (D23).

**Fix in `eval/run_hybrid.py` (D26)**: some items have no description. All the empty texts
became the same vector, so the text search said these items were perfect matches for each
other, which is wrong. Now the text signal ignores items with an empty description; the image
signal still handles them. A test with 4 tiny items checks it, and it fails on the old code.

**Type-name test (D28, `embed/text.py` + `configs/eval/hybrid_notype.yaml`)**: text search
beat photo search on familiar types. But descriptions often say the type ("Jersey **top**"), and
our score rewards "same type". So we remove the type words from the descriptions and run text
search again. If the gain disappears, the text was mostly reading the label, not seeing the
look. Only the last word of each type name is removed ("Long John" -> "john"), so describing
words like "long" stay. A few synonyms (jeans, jumper, ...) are added by hand; the list is not
perfect, so some type information can still leak.

**`index/hnsw_recall.py`**: HNSW recall@10 vs exact FAISS for several `ef` values, with
latency. `ef` is how many candidates HNSW keeps while walking the graph: higher means better
recall and slower queries. Thresholds are lowered so the graph is really built and used, and
`indexed_vectors_count` proves it (D24).

**Interview questions** (answers: Anas)
- Exact vs approximate search?
  > _pending_
- What is RRF and why use it?
  > _pending_

---

## Phase 4: gold set [NEW]

**`configs/labeling/rubric_v1.md`**: the rulebook every judge (Claude or a human) follows. Grades
0-3 for "how good a look-alike suggestion is this?", judged from the photo only. When unsure,
pick the lower grade. It is frozen once labelling starts (a change means a v2 file), so every
label can say which rules it used (CLAUDE.md rule 9). Rejected: a yes/no label (loses the
difference between "near-identical" and "same kind of item"), and catalogue words in the rubric
(that would bring back the circular proxy).

**`eval/pooling.py`**: picks the example items ("queries") and collects their candidates. Queries
are one per product, cycling through product types so no type dominates. For each query, the top
10 of every system (FashionCLIP, CLIP, DINOv2, ResNet-50, text, BM25, image+text, attributes) are
merged into one list without duplicates: the "pool". This is how TREC search competitions build
test sets: every system is judged on items that every system found, not only on one system's
picks. The candidates get random tile numbers, so the judge cannot tell which system found what
(blind judging). The query order does not depend on how many queries we ask for, so the 20-query
pilot is exactly the first 20 of the full 150. Rejected: judging only one system's top 10 (the
others' results would be unjudged and count as wrong).

**`labeling/contact_sheets.py`**: draws one image per query: the query photo big on the left and
up to 20 numbered candidate photos on the right. Long pools get several sheets. The sheets
contain H&M images, so they stay out of git.

**`eval/agreement.py`**: measures how much two judges (Claude and a human) agree on the same
candidates. Raw agreement (how often the grade is identical) looks good even by luck, because
most candidates are 1s. Cohen's kappa removes that luck: 1 = perfect, 0 = no better than chance.
The *quadratic-weighted* kappa punishes a 0-vs-3 disagreement more than a 1-vs-2 one, because
grades are ordered. The *binary* kappa at grade >= 2 checks the cut the metrics actually use.
Rejected: raw agreement alone (inflated by chance); Krippendorff's alpha (needed only with more
than two judges or missing data patterns we do not have).

**`eval/gold.py`**: grades every search system with the gold labels instead of the catalogue
proxy. It rebuilds each system's top 10 exactly as pooling did, looks up each result's gold grade
(via the pool's tile numbers), and computes nDCG@10, precision@10 (share of results graded 2+)
and the mean grade. It also computes the old proxy nDCG on the same queries, so we can see if the
two "rulers" rank the systems the same way. A result missing from the pool counts as 0 and is
reported as "unjudged"; with the same rankings this must be 0, and it proves the pool is complete.
Rejected: scoring only the judged results and skipping the rest (that rewards systems whose
results were not judged).

**Interview questions** (answer in your own words)
- Why pooling?
  > _pending_
- Why is the gold set kept separate from training labels?
  > _pending_

---

## Phase 5: LoRA fine-tuning [NEW]

**`train/groups.py`**: turns catalogue attributes into training "groups". Two training items are
a positive pair if they share product type, colour group and pattern (graphical appearance): the
same rule as proxy grade 3. Only `train`-split items are used; groups with a single item are
dropped because they have nobody to be pulled towards. Rejected: grouping by `product_code`
(colour variants of one product would be "the same", which teaches colour blindness), and
grade-2 groups (too loose: "same type and same colour" puts a plain and a striped top together).

**`train/sampler.py`**: builds batches as P groups x K items (e.g. 32 x 4 = 128). With random
batches, most items would have no partner from their group in the batch, so the loss would have
nothing to pull together. Seeded by (seed, epoch), so a resumed run sees the same batches.
Rejected: plain random batches (few positives); one group per batch (no useful negatives).

**`train/losses.py`**: multi-positive contrastive loss (SupCon, Khosla et al. 2020). For each
image: make its similarity to same-group images high and to other-group images low, using a
softmax over the batch. "Multi-positive" means all same-group images count as correct answers,
so they are never pushed apart as if they were negatives. Temperature sets how sharp the softmax
is. Rejected: triplet loss (one negative at a time, needs careful mining); CLIP's image-text loss
(that is experiment E3, not the first run).

**`train/lora_clip.py`**: the training script. LoRA freezes the original FashionCLIP weights and
adds small trainable matrices (rank r) next to the attention projections q/k/v/out of the vision
tower: about 1% of the parameters. Benefits: little memory, fast, hard to destroy what the model
already knows, and the "adapter" file is a few MB. fp16 with a gradient scaler on the T4 (no
bf16). Every epoch: embed the `val` split and score it; keep the best epoch; save a checkpoint
that can resume. Rejected: full fine-tuning (more memory, overfits 9k images easily); training
only a new linear head (cannot change what the image tower looks at).

### Gold pool, round 2 (`pooling.extend_pool`) [NEW]
- **What:** adds a new model's top-10 results to the already-judged pool. Old candidates keep
  their tile numbers; only new ones get new numbers and new sheets.
- **Why:** grades are stored as "query X, tile N". If tiles moved, every old grade would point
  at the wrong photo. If the new model's unseen results were left ungraded, they would count
  as misses and make it look worse than it is.
- **Price:** the judge knows that round-2 tiles are new to the fine-tuned model, so round 2 is
  less blind than round 1 (D36).
- **Rejected:** re-shuffling and re-judging the whole pool, which is fully blind but means about
  1,000 judgements again.

### What E1 vs E1b taught (results, not opinions; D35)
- **E1** (lr 1e-4): the training loss fell, but val nDCG dropped below the untouched model. The
  model got better at the training task and worse at the real one, which is a sign of
  forgetting.
- **E1b** (lr 1e-5): val rose for two epochs and then slid back. Choosing the epoch on val (not
  test) caught the peak.
- **Lesson:** a falling training loss does not mean the model is improving; only the held-out
  score says that.

**Interview questions** (answer in your own words)
- What does LoRA change and why use it?
  > _pending_
- How does the loss work?
  > _pending_
- What would overfitting look like here?
  > _pending_

## App: "More like this" with E1b [NEW]
- **What:** each result in the app gets a "More like this" button. It calls
  `GET /similar/{article_id}`, which takes that item's E1b vector from Qdrant and returns the
  closest other E1b vectors. No model runs for this: all vectors were computed on Kaggle.
- **Why only there:** E1b changed only the *image* tower, and it was scored only on
  photo-to-photo search. Text search pairs the text tower with image vectors; that pairing was
  trained together in the original FashionCLIP, not with E1b. So text search keeps the original
  vectors (D37).
- **Two collections:** `fashion_items` (original, for text) and `fashion_items_e1b` (E1b, for
  look-alikes). Same ids, same item fields, different vectors.
- **Rejected:** swapping E1b into text search (untested), named vectors in one collection
  (needs rebuilding the existing collection), photo upload (needs the model on the laptop).
