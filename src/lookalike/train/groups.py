"""Training groups from catalogue attributes (DECISIONS.md D34).

Two training items are positives if they share product type, colour group and graphical
appearance (the proxy's grade-3 rule). Items with a missing attribute, and groups with a single
item, cannot be anchors and are dropped.
"""

import numpy as np
import pandas as pd

from lookalike.data.relevance import APPEARANCE_COL, COLOUR_COL, TYPE_COL

GROUP_COLS = (TYPE_COL, COLOUR_COL, APPEARANCE_COL)


def training_groups(
    items: pd.DataFrame, cols=GROUP_COLS, min_size: int = 2
) -> tuple[pd.DataFrame, np.ndarray]:
    """Items that belong to a group of at least `min_size`, and their integer group labels.

    Labels are 0..n_groups-1 in sorted order of the attribute tuple, so they are stable across
    runs. Returns (kept items with a fresh index, labels aligned to them).
    """
    cols = list(cols)
    complete = items.dropna(subset=cols)
    sizes = complete.groupby(cols)[cols[0]].transform("size")
    kept = complete[sizes >= min_size].reset_index(drop=True)
    labels = kept.groupby(cols, sort=True).ngroup().to_numpy()
    return kept, labels


def group_summary(labels: np.ndarray) -> dict:
    """Counts printed at the start of training (for the log and MLflow)."""
    sizes = np.bincount(labels)
    return {
        "n_items": int(len(labels)),
        "n_groups": int(len(sizes)),
        "median_group_size": float(np.median(sizes)),
        "max_group_size": int(sizes.max()),
    }
