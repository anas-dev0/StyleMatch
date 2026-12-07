"""Multi-positive supervised contrastive loss (SupCon; Khosla et al. 2020), DECISIONS.md D34.

For anchor i with positives P(i) (same label, not i itself) and all other batch items A(i):

    loss_i = - mean_{p in P(i)} log( exp(s_ip / t) / sum_{a in A(i)} exp(s_ia / t) )

where s is cosine similarity. Same-label items are never treated as negatives of each other in
the sense that each one is a correct answer; anchors without any positive are skipped.
"""

import torch
import torch.nn.functional as F


def supcon_loss(embeddings: torch.Tensor, labels: torch.Tensor, temperature: float = 0.07):
    """Mean SupCon loss over anchors that have at least one positive in the batch."""
    z = F.normalize(embeddings.float(), dim=1)
    logits = z @ z.T / temperature
    n = len(labels)
    self_mask = torch.eye(n, dtype=torch.bool, device=z.device)
    logits = logits.masked_fill(self_mask, float("-inf"))  # an item is not its own candidate
    log_prob = logits - torch.logsumexp(logits, dim=1, keepdim=True)

    positives = (labels[:, None] == labels[None, :]) & ~self_mask
    n_pos = positives.sum(dim=1)
    has_pos = n_pos > 0
    if not has_pos.any():
        raise ValueError("no anchor in the batch has a positive: check the sampler")
    pos_log_prob = log_prob.masked_fill(~positives, 0.0).sum(dim=1)
    return -(pos_log_prob[has_pos] / n_pos[has_pos]).mean()
