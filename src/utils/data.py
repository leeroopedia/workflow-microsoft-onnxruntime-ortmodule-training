"""Data utilities for demo and testing purposes.

Provides a synthetic dataset so the training script can be run without
external data dependencies.
"""

import logging

import torch
from torch.utils.data import DataLoader, TensorDataset

logger = logging.getLogger(__name__)


def create_dummy_dataloader(
    num_samples: int = 1000,
    seq_length: int = 128,
    vocab_size: int = 30522,
    num_classes: int = 2,
    batch_size: int = 16,
) -> DataLoader:
    """Create a DataLoader with random synthetic data.

    Useful for smoke-testing the training pipeline without real data.

    Args:
        num_samples: Number of samples to generate.
        seq_length: Sequence length for input_ids.
        vocab_size: Upper bound for random token IDs.
        num_classes: Number of classification labels.
        batch_size: Batch size for the DataLoader.

    Returns:
        A DataLoader yielding (input_ids, attention_mask, labels) tuples.
    """
    input_ids = torch.randint(0, vocab_size, (num_samples, seq_length))
    attention_mask = torch.ones(num_samples, seq_length, dtype=torch.long)
    labels = torch.randint(0, num_classes, (num_samples,))

    dataset = TensorDataset(input_ids, attention_mask, labels)
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=True)
    logger.info(
        "Created dummy dataloader: %d samples, seq_length=%d, batch_size=%d",
        num_samples,
        seq_length,
        batch_size,
    )
    return loader
