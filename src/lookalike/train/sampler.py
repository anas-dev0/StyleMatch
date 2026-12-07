"""Class-aware batches: P groups x K items per batch (DECISIONS.md D34).

Pure numpy, so it is testable without torch. A torch DataLoader accepts the returned list of
batches directly as `batch_sampler`.
"""

import numpy as np


def pk_batches(labels: np.ndarray, p: int, k: int, seed: int, epoch: int = 0) -> list[list[int]]:
    """One epoch of batches; every batch has `p` distinct groups with `k` items each.

    - Each group is shuffled and cut into chunks of `k` (a group smaller than `k`, or a short
      last chunk, is topped up by resampling that group's items, so K is always exact).
    - Chunks are shuffled and packed into batches, never two chunks of the same group in one
      batch. Leftover chunks that cannot fill a batch are dropped for this epoch.
    - Seeded by (seed, epoch): a resumed run sees exactly the same batches.
    """
    labels = np.asarray(labels)
    rng = np.random.default_rng([seed, epoch])
    groups = [np.flatnonzero(labels == g) for g in np.unique(labels)]
    if len(groups) < p:
        raise ValueError(f"need at least p={p} groups, got {len(groups)}")

    chunks: list[tuple[int, list[int]]] = []
    for g, members in enumerate(groups):
        members = rng.permutation(members)
        for start in range(0, len(members), k):
            chunk = list(members[start : start + k])
            if len(chunk) < k:
                chunk += list(rng.choice(members, size=k - len(chunk), replace=True))
            chunks.append((g, [int(i) for i in chunk]))
    remaining = [chunks[i] for i in rng.permutation(len(chunks))]

    batches: list[list[int]] = []
    while True:
        # Walk the shuffled list, taking the first chunk of each group not yet in this batch.
        taken, seen = [], set()
        for pos, (g, _) in enumerate(remaining):
            if g not in seen:
                taken.append(pos)
                seen.add(g)
                if len(taken) == p:
                    break
        if len(taken) < p:
            return batches  # not enough distinct groups left for a full batch
        batches.append([i for pos in taken for i in remaining[pos][1]])
        taken_set = set(taken)
        remaining = [c for pos, c in enumerate(remaining) if pos not in taken_set]
