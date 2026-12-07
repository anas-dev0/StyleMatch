"""TREC-style pooling for the gold set (PLAN.md section 7, DECISIONS.md D29).

    python -m lookalike.eval.pooling --config configs/eval/gold_pool.yaml

1. Pick query items from one split, spread over product types (round-robin, one item per
   product). The order does not depend on how many queries are asked for, so the 20-query
   pilot is exactly the first 20 queries of the full set.
2. For each query, take the top `depth` results of every system (own product excluded, D11)
   and merge them into one deduplicated candidate list: the pool.
3. Give the candidates random tile numbers (seeded per query), so a judge cannot tell from the
   order which system found an item or how high it ranked.

The output CSV holds ids only (no images): query_id, candidate_id, tile, best_rank, systems.
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from lookalike.config import load_config
from lookalike.eval.harness import same_product_mask
from lookalike.eval.run_hybrid import signal_ranking, split_items_with_text, system_ranking


def select_queries(items: pd.DataFrame, n: int, seed: int) -> list[int]:
    """`n` article ids, one per product, cycling through product types in a seeded order.

    Prefix-stable: select_queries(items, 20, s) == select_queries(items, 150, s)[:20].
    """
    rng = np.random.default_rng(seed)
    one_per_product = items.groupby("product_code", sort=True).sample(n=1, random_state=seed)
    types = sorted(one_per_product["product_type_name"].unique())
    order = [types[i] for i in rng.permutation(len(types))]
    queues = {}
    for t in order:
        ids = np.sort(one_per_product.loc[one_per_product.product_type_name == t, "article_id"])
        queues[t] = list(ids[rng.permutation(len(ids))])

    out: list[int] = []
    while len(out) < n and any(queues.values()):
        for t in order:
            if queues[t] and len(out) < n:
                out.append(int(queues[t].pop(0)))
    return out


def build_pool(
    rankings: dict[str, np.ndarray],
    items: pd.DataFrame,
    query_ids: list[int],
    depth: int,
    seed: int,
) -> pd.DataFrame:
    """One row per (query, candidate) in the union of every system's top `depth`.

    `rankings[system]` is (n_items, >= depth) gallery row indices, best first, -1 = padding.
    """
    article_ids = items["article_id"].to_numpy()
    row_of = {int(a): i for i, a in enumerate(article_ids)}
    rows = []
    for q_index, qid in enumerate(query_ids, start=1):
        q = row_of[qid]
        found: dict[int, dict] = {}
        for system, ranked in rankings.items():
            for rank, g in enumerate(ranked[q, :depth], start=1):
                if g < 0:
                    continue
                entry = found.setdefault(int(article_ids[g]), {"best_rank": rank, "systems": []})
                entry["best_rank"] = min(entry["best_rank"], rank)
                entry["systems"].append(system)
        candidates = sorted(found)  # fixed order before shuffling, so tiles are reproducible
        tiles = np.random.default_rng([seed, qid]).permutation(len(candidates)) + 1
        for cid, tile in zip(candidates, tiles, strict=True):
            rows.append(
                {
                    "query_index": q_index,  # selection order: the pilot is query_index <= 20
                    "query_id": qid,
                    "candidate_id": cid,
                    "tile": int(tile),
                    "best_rank": found[cid]["best_rank"],
                    "systems": ";".join(sorted(found[cid]["systems"])),
                }
            )
    return pd.DataFrame(rows).sort_values(["query_index", "tile"], ignore_index=True)


def compute_rankings(cfg: dict) -> tuple[pd.DataFrame, dict[str, np.ndarray]]:
    """Items of `cfg['split']` and every system's top-`depth` ranking over them (own product
    excluded). Shared by pooling and by gold-set scoring, so both see the same lists."""
    subset = pd.read_parquet(cfg["subset_path"])
    splits = pd.read_csv(cfg["splits_path"])
    fields = sorted({f for s in cfg["signals"].values() for f in s.get("fields", [])})
    items = split_items_with_text(subset, splits, cfg["split"], fields)
    exclude = same_product_mask(items, items)

    needed = {s for signals in cfg["systems"].values() for s in signals}
    per_signal = {
        s: signal_ranking(cfg["signals"][s], items, exclude, cfg["candidates"], cfg) for s in needed
    }
    rankings = {
        name: system_ranking(signals, per_signal, cfg["depth"], cfg["rrf_k"])
        for name, signals in cfg["systems"].items()
    }
    return items, rankings


def main() -> None:
    parser = argparse.ArgumentParser(description="Build the gold-set candidate pool.")
    parser.add_argument("--config", required=True)
    cfg = load_config(parser.parse_args().config)

    items, rankings = compute_rankings(cfg)
    query_ids = select_queries(items, cfg["n_queries"], cfg["seed"])
    pool = build_pool(rankings, items, query_ids, cfg["depth"], cfg["seed"])

    out = Path(cfg["pool_path"])
    out.parent.mkdir(parents=True, exist_ok=True)
    pool.to_csv(out, index=False)
    sizes = pool.groupby("query_id").size()
    n_types = items.set_index("article_id").loc[query_ids, "product_type_name"].nunique()
    print(f"{len(query_ids)} queries from '{cfg['split']}' ({n_types} product types)")
    print(f"pool: {len(pool)} candidates, {sizes.mean():.1f} per query (min {sizes.min()}, "
          f"max {sizes.max()})")  # fmt: skip
    for system in cfg["systems"]:
        only = (pool.systems == system).sum()
        print(f"  {system:12s} found only by this system: {only}")
    print(f"Wrote {out}")


if __name__ == "__main__":
    main()
