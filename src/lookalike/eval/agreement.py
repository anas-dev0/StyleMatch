"""Agreement between two judges on the gold set (DECISIONS.md D31).

    python -m lookalike.eval.agreement --a gold/labels/claude_rubric_v1_pilot.jsonl \
        --b gold/labels/human_rubric_v1_pilot.csv

Only candidates graded by both judges (no null, no blank) are compared. Reports:
- raw agreement (same grade);
- Cohen's kappa: agreement corrected for what two judges would reach by chance;
- quadratic-weighted kappa: a 1-vs-2 disagreement costs less than 0-vs-3 (grades are ordered);
- binary kappa at grade >= 2, the "relevant" cut used by the metrics (D10);
- the confusion matrix.
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

GRADES = (0, 1, 2, 3)


def load_labels(path, keep_null: bool = False) -> pd.DataFrame:
    """query_id, tile, grade from a .jsonl or .csv label file; ungraded rows dropped unless
    `keep_null` (then grade is float with NaN)."""
    path = Path(path)
    df = pd.read_json(path, lines=True) if path.suffix == ".jsonl" else pd.read_csv(path)
    df = df[["query_id", "tile", "grade"]].astype({"query_id": int, "tile": int})
    if keep_null:
        return df.astype({"grade": float})
    return df.dropna(subset=["grade"]).astype({"grade": int})


def confusion(a, b, labels=GRADES) -> np.ndarray:
    """Counts: row = judge a's grade, column = judge b's grade."""
    index = {g: i for i, g in enumerate(labels)}
    m = np.zeros((len(labels), len(labels)), dtype=int)
    for x, y in zip(a, b, strict=True):
        m[index[x], index[y]] += 1
    return m


def cohen_kappa(a, b, labels=GRADES, weights: str | None = None) -> float:
    """Cohen's kappa; weights None (exact match), "linear" or "quadratic"."""
    m = confusion(a, b, labels).astype(float)
    n = m.sum()
    if n == 0:
        raise ValueError("no items to compare")
    k = len(labels)
    i, j = np.meshgrid(np.arange(k), np.arange(k), indexing="ij")
    if weights is None:
        w = (i != j).astype(float)
    elif weights == "linear":
        w = np.abs(i - j) / (k - 1)
    elif weights == "quadratic":
        w = ((i - j) / (k - 1)) ** 2
    else:
        raise ValueError(f"unknown weights: {weights}")
    expected = np.outer(m.sum(axis=1), m.sum(axis=0)) / n
    denom = (w * expected).sum()
    if denom == 0:  # both judges used one single, identical grade
        return 1.0
    return float(1 - (w * m).sum() / denom)


def compare(a: pd.DataFrame, b: pd.DataFrame) -> dict:
    both = a.merge(b, on=["query_id", "tile"], suffixes=("_a", "_b"))
    ga, gb = both.grade_a.to_numpy(), both.grade_b.to_numpy()
    return {
        "n": len(both),
        "queries": both.query_id.nunique(),
        "raw_agreement": float((ga == gb).mean()),
        "kappa": cohen_kappa(ga, gb),
        "kappa_quadratic": cohen_kappa(ga, gb, weights="quadratic"),
        "kappa_binary_ge2": cohen_kappa(ga >= 2, gb >= 2, labels=(False, True)),
        "mean_grade_a": float(ga.mean()),
        "mean_grade_b": float(gb.mean()),
        "confusion": confusion(ga, gb),
        "per_query": both.groupby("query_id")
        .apply(lambda g: (g.grade_a == g.grade_b).mean(), include_groups=False)
        .rename("raw_agreement"),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Agreement between two gold-set judges.")
    parser.add_argument("--a", required=True, help="first label file (rows of the matrix)")
    parser.add_argument("--b", required=True, help="second label file (columns)")
    args = parser.parse_args()
    r = compare(load_labels(args.a), load_labels(args.b))
    print(f"compared {r['n']} candidates over {r['queries']} queries")
    for key in ("raw_agreement", "kappa", "kappa_quadratic", "kappa_binary_ge2"):
        print(f"  {key:18s} {r[key]:.3f}")
    print(f"  mean grade  a={r['mean_grade_a']:.2f}  b={r['mean_grade_b']:.2f}")
    print("confusion (rows a, columns b, grades 0-3):")
    print(r["confusion"])
    print("raw agreement per query:")
    print(r["per_query"].round(3).to_string())


if __name__ == "__main__":
    main()
