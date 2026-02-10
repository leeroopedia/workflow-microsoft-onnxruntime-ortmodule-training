"""Tests for the SimpleTransformer model."""

import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.models.transformer import SimpleTransformer


def test_forward_shape():
    """Output logits should have shape (batch, num_classes)."""
    model = SimpleTransformer(
        vocab_size=100, hidden_size=64, num_layers=2, num_heads=4,
        max_seq_length=32, num_classes=3, dropout=0.0,
    )
    model.eval()

    input_ids = torch.randint(0, 100, (4, 16))
    attention_mask = torch.ones(4, 16, dtype=torch.long)

    with torch.no_grad():
        logits = model(input_ids, attention_mask=attention_mask)

    assert logits.shape == (4, 3), f"Expected (4, 3), got {logits.shape}"


def test_forward_no_mask():
    """Model should work without attention_mask."""
    model = SimpleTransformer(
        vocab_size=100, hidden_size=64, num_layers=2, num_heads=4,
        max_seq_length=32, dropout=0.0,
    )
    model.eval()

    input_ids = torch.randint(0, 100, (2, 10))

    with torch.no_grad():
        logits = model(input_ids)

    assert logits.shape == (2, 2)


def test_backward():
    """Gradients should flow through the model."""
    model = SimpleTransformer(
        vocab_size=100, hidden_size=64, num_layers=2, num_heads=4,
        max_seq_length=32, dropout=0.0,
    )

    input_ids = torch.randint(0, 100, (2, 10))
    labels = torch.randint(0, 2, (2,))

    logits = model(input_ids)
    loss = torch.nn.functional.cross_entropy(logits, labels)
    loss.backward()

    has_grad = any(p.grad is not None and p.grad.abs().sum() > 0 for p in model.parameters())
    assert has_grad, "No gradients computed"


if __name__ == "__main__":
    test_forward_shape()
    test_forward_no_mask()
    test_backward()
    print("All tests passed.")
