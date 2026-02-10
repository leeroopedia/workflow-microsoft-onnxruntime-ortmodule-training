#!/usr/bin/env python3
"""Evaluate a trained model checkpoint.

Usage:
    python scripts/evaluate.py --checkpoint checkpoints/checkpoint_epoch3_step1000.pt \\
                               --config config/default.yaml
    python scripts/evaluate.py --help
"""

import argparse
import logging
import sys
from pathlib import Path

import torch
import torch.nn as nn

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.models.transformer import SimpleTransformer
from src.utils.config import load_config
from src.utils.data import create_dummy_dataloader

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger(__name__)


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--checkpoint",
        type=str,
        required=True,
        help="Path to model checkpoint (.pt file)",
    )
    parser.add_argument(
        "--config",
        type=str,
        default="config/default.yaml",
        help="Path to YAML config (default: config/default.yaml)",
    )
    parser.add_argument(
        "--device",
        type=str,
        default=None,
        help="Device for evaluation (default: auto-detect)",
    )
    parser.add_argument(
        "--num-samples",
        type=int,
        default=500,
        help="Number of evaluation samples (default: 500)",
    )
    args = parser.parse_args()

    config = load_config(args.config)
    device = torch.device(
        args.device if args.device else ("cuda" if torch.cuda.is_available() else "cpu")
    )

    # Build model and load checkpoint
    model_cfg = config.get("model", {})
    model = SimpleTransformer(
        vocab_size=model_cfg.get("vocab_size", 30522),
        hidden_size=model_cfg.get("hidden_size", 768),
        num_layers=model_cfg.get("num_layers", 6),
        num_heads=model_cfg.get("num_heads", 12),
        max_seq_length=model_cfg.get("max_seq_length", 512),
        dropout=model_cfg.get("dropout", 0.1),
    )

    checkpoint = torch.load(args.checkpoint, map_location=device, weights_only=True)
    model.load_state_dict(checkpoint["model_state_dict"])
    model = model.to(device)
    model.eval()
    logger.info(
        "Loaded checkpoint from step %d (epoch %d)",
        checkpoint.get("global_step", -1),
        checkpoint.get("epoch", -1),
    )

    # Create evaluation data
    eval_loader = create_dummy_dataloader(
        num_samples=args.num_samples,
        seq_length=min(model_cfg.get("max_seq_length", 512), 128),
        vocab_size=model_cfg.get("vocab_size", 30522),
        batch_size=config.get("training", {}).get("batch_size", 16),
    )

    # Evaluate
    loss_fn = nn.CrossEntropyLoss()
    total_loss = 0.0
    total_correct = 0
    total_samples = 0

    with torch.no_grad():
        for batch in eval_loader:
            input_ids = batch[0].to(device)
            attention_mask = batch[1].to(device)
            labels = batch[2].to(device)

            logits = model(input_ids, attention_mask=attention_mask)
            loss = loss_fn(logits, labels)

            total_loss += loss.item() * labels.size(0)
            preds = logits.argmax(dim=-1)
            total_correct += (preds == labels).sum().item()
            total_samples += labels.size(0)

    avg_loss = total_loss / total_samples
    accuracy = total_correct / total_samples
    logger.info("Evaluation results:")
    logger.info("  Average Loss: %.4f", avg_loss)
    logger.info("  Accuracy:     %.4f (%.1f%%)", accuracy, accuracy * 100)


if __name__ == "__main__":
    main()
