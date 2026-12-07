import math

import pytest

torch = pytest.importorskip("torch")
from lookalike.train.losses import supcon_loss  # noqa: E402


def test_supcon_hand_computed():
    # Three unit vectors: a and b identical (same label), c orthogonal (other label).
    z = torch.tensor([[1.0, 0.0], [1.0, 0.0], [0.0, 1.0]])
    labels = torch.tensor([0, 0, 1])
    t = 0.5
    # Anchor a: candidates b (sim 1) and c (sim 0). loss_a = -log(e^2 / (e^2 + e^0)); same for b.
    # Anchor c has no positive and is skipped.
    expected = -math.log(math.exp(2) / (math.exp(2) + 1))
    assert supcon_loss(z, labels, t).item() == pytest.approx(expected, rel=1e-5)


def test_supcon_lower_when_groups_are_separated():
    labels = torch.tensor([0, 0, 1, 1])
    good = torch.tensor([[1.0, 0.0], [0.9, 0.1], [0.0, 1.0], [0.1, 0.9]])
    bad = torch.tensor([[1.0, 0.0], [0.0, 1.0], [0.9, 0.1], [0.1, 0.9]])
    assert supcon_loss(good, labels) < supcon_loss(bad, labels)


def test_supcon_gradients_flow_and_no_positive_fails():
    z = torch.randn(6, 8, requires_grad=True)
    supcon_loss(z, torch.tensor([0, 0, 1, 1, 2, 2])).backward()
    assert torch.isfinite(z.grad).all() and z.grad.abs().sum() > 0
    with pytest.raises(ValueError):
        supcon_loss(torch.randn(3, 4), torch.tensor([0, 1, 2]))
