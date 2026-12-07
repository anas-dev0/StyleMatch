"""Score every system on the gold set (PLAN.md section 7, DECISIONS.md D29-D32).

    python -m lookalike.eval.gold --config configs/eval/gold_pool.yaml

Rankings are recomputed exactly as for pooling (`pooling.compute_rankings`); the pool CSV maps
(query, tile) to the candidate; the label file gives each tile's grade. Per query and system:
- the top `depth` candidates get their gold grade. A candidate that is not in the pool, or
  that has a null grade, counts as 0 and is reported as "unjudged" (it should be 0 if the pool
  was built from the same rankings);
- the ideal list for nDCG is the best `depth` grades among everything judged for that query;
- the proxy nDCG (catalogue labels, Phase 2/3) is computed on the same queries, for comparison.

Gold grades are Claude's, not checked by a human (D32): report them that way.
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from lookalike.config import load_config
from lookalike.eval import metrics as M
from lookalike.eval.agreement import load_labels
from lookalike.eval.harness import summarise
from lookalike.eval.pooling import compute_rankings
from lookalike.eval.rankings import evaluate_rankings
from lookalike.eval.run_baselines import log_to_mlflow, paired_table


def gold_grades(pool: pd.DataFrame, labels: pd.DataFrame) -> dict[int, dict[int, float]]:
    """{query_id: {candidate_id: grade}}; NaN for a pooled candidate without a usable grade."""
    keys = ["query_id", "tile"]
    if labels.duplicated(keys).any():
        raise ValueError("a (query_id, tile) is graded twice")
    merged = pool.merge(labels, on=keys, how="left")
    out: dict[int, dict[int, float]] = {}
    for row in merged.itertuples(index=False):
        out.setdefault(int(row.query_id), {})[int(row.candidate_id)] = float(row.grade)
    return out


def check_pool_matches_labels(pool: pd.DataFrame, labels: pd.DataFrame) -> None:
    """Labels are keyed by tile number, so they are only valid for the exact pool that drew the
    sheets. A rebuilt pool must have the same queries and the same tiles per query (labels read
    with nulls kept). Raises with the first queries that differ."""
    pool_tiles = pool.groupby("query_id")["tile"].apply(frozenset)
    label_tiles = labels.groupby("query_id")["tile"].apply(frozenset)
    bad = [
        int(q)
        for q in pool_tiles.index.union(label_tiles.index)
        if pool_tiles.get(q) != label_tiles.get(q)
    ]
    if bad:
        raise ValueError(
            f"pool and labels differ for queries {bad[:5]}: labels do not fit this pool"
        )


def load_all_labels(paths, keep_null: bool = False) -> pd.DataFrame:
    """One label file or a list of them (an extended pool is judged in rounds, D36)."""
    paths = [paths] if isinstance(paths, str) else list(paths)
    return pd.concat([load_labels(p, keep_null=keep_null) for p in paths], ignore_index=True)


def score_lists(
    ranked: dict[int, list[int]],
    grades: dict[int, dict[int, float]],
    k: int,
    threshold: int = 2,
) -> dict[str, np.ndarray]:
    """Per-query gold metrics for `ranked[query_id]` = candidate ids, best first."""
    qids = list(ranked)
    width = max(k, max(len(g) for g in grades.values()))
    ranked_rels = np.zeros((len(qids), k))
    all_rels = np.zeros((len(qids), width))
    unjudged = np.zeros(len(qids))
    for i, qid in enumerate(qids):
        judged = grades[qid]
        for r, cid in enumerate(ranked[qid][:k]):
            g = judged.get(cid, np.nan)
            if np.isnan(g):
                unjudged[i] += 1
            else:
                ranked_rels[i, r] = g
        known = np.array([g for g in judged.values() if not np.isnan(g)])
        all_rels[i, : len(known)] = known
    top = ranked_rels >= threshold
    return {
        f"ndcg@{k}": M.ndcg_at_k(ranked_rels, all_rels, k),
        f"precision@{k}": top.mean(axis=1),
        f"hit@{k}": M.hit_at_k(ranked_rels, all_rels, k, threshold),
        "mrr": M.mrr(ranked_rels, all_rels, k, threshold),
        f"mean_grade@{k}": ranked_rels.mean(axis=1),
        f"unjudged@{k}": unjudged,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Score systems on the gold set.")
    parser.add_argument("--config", required=True)
    cfg = load_config(parser.parse_args().config)
    k, threshold = cfg["depth"], cfg["relevance_threshold"]

    pool = pd.read_csv(cfg["pool_path"])
    check_pool_matches_labels(pool, load_all_labels(cfg["labels_path"], keep_null=True))
    grades = gold_grades(pool, load_all_labels(cfg["labels_path"]))
    items, rankings = compute_rankings(cfg)
    article_ids = items["article_id"].to_numpy()
    row_of = {int(a): i for i, a in enumerate(article_ids)}
    qids = list(grades)
    q_rows = [row_of[q] for q in qids]
    print(f"{len(qids)} judged queries, {sum(len(g) for g in grades.values())} judged candidates")

    frames, per_query = [], {}
    for name, ranked_idx in rankings.items():
        top = ranked_idx[q_rows, :k]
        lists = {
            q: [int(article_ids[g]) for g in row if g >= 0]
            for q, row in zip(qids, top, strict=True)
        }
        values = score_lists(lists, grades, k, threshold)
        proxy = evaluate_rankings(top, items.iloc[q_rows], items, ks=(k,), ndcg_k=k, map_k=k,
                                  threshold=threshold)[f"ndcg@{k}"]  # fmt: skip
        values[f"proxy_ndcg@{k}"] = proxy
        per_query[name] = values
        summary = summarise(values, n_boot=cfg["n_boot"], seed=cfg["seed"])
        summary.insert(0, "system", name)
        summary["labeler"] = cfg["labeler"]
        meta = {"hf_id": ",".join(cfg["signals"][s].get("model", s) for s in cfg["systems"][name])}
        summary["mlflow_run_id"] = log_to_mlflow(
            summary.rename(columns={"system": "model"}), name, f"gold-{cfg['split']}", meta, cfg
        )
        frames.append(summary)

    results = pd.concat(frames, ignore_index=True)
    paired = pd.concat(
        [paired_table(per_query, cfg["reference_system"], m, cfg)
         for m in (f"ndcg@{k}", f"proxy_ndcg@{k}")],
        ignore_index=True,
    )  # fmt: skip
    out = Path(cfg["results_path"])
    out.parent.mkdir(parents=True, exist_ok=True)
    results.to_csv(out, index=False)
    paired.to_csv(out.with_name(out.stem + "_paired.csv"), index=False)

    wide = results.pivot(index="system", columns="metric", values="mean")
    cols = [f"ndcg@{k}", f"proxy_ndcg@{k}", f"precision@{k}", f"mean_grade@{k}", f"unjudged@{k}"]
    print(f"\nGold (labeler {cfg['labeler']}, not human-checked) vs proxy, {len(qids)} queries:")
    print(wide[cols].sort_values(f"ndcg@{k}", ascending=False).round(3).to_string())
    print(f"\nPaired differences vs {cfg['reference_system']} (mean [95% CI]):")
    print(paired.round(3).to_string(index=False))
    print(f"\nWrote {out}")


if __name__ == "__main__":
    main()
