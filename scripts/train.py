#!/usr/bin/env python3
"""Train a model using ORTModule-accelerated PyTorch training.

Usage:
    python scripts/train.py --config config/default.yaml
    python scripts/train.py --config config/default.yaml --device cuda
    python scripts/train.py --help

This is the main entry point for the ORTModule training workflow.
It loads the configuration, builds the model, wraps it with ORTModule,
and runs the training loop.
"""

import argparse
import logging
import sys
from pathlib import Path

import torch

# Add project root to path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.models.transformer import SimpleTransformer
from src.monitoring.debug import setup_monitoring
from src.training.trainer import ORTModuleTrainer
from src.utils.config import load_config
from src.utils.data import create_dummy_dataloader

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger(__name__)


def build_model(config: dict) -> torch.nn.Module:
    """Construct the model from configuration.

    Args:
        config: Full configuration dictionary.

    Returns:
        A torch.nn.Module instance.
    """
    model_cfg = config.get("model", {})
    model = SimpleTransformer(
        vocab_size=model_cfg.get("vocab_size", 30522),
        hidden_size=model_cfg.get("hidden_size", 768),
        num_layers=model_cfg.get("num_layers", 6),
        num_heads=model_cfg.get("num_heads", 12),
        max_seq_length=model_cfg.get("max_seq_length", 512),
        dropout=model_cfg.get("dropout", 0.1),
    )
    return model


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--config",
        type=str,
        default="config/default.yaml",
        help="Path to YAML configuration file (default: config/default.yaml)",
    )
    parser.add_argument(
        "--device",
        type=str,
        default=None,
        help="Device to train on, e.g. 'cuda' or 'cpu' (default: auto-detect)",
    )
    parser.add_argument(
        "--num-epochs",
        type=int,
        default=None,
        help="Override number of training epochs",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=None,
        help="Override training batch size",
    )
    parser.add_argument(
        "--lr",
        type=float,
        default=None,
        help="Override learning rate",
    )
    parser.add_argument(
        "--no-ortmodule",
        action="store_true",
        help="Disable ORTModule wrapping (baseline PyTorch mode)",
    )
    args = parser.parse_args()

    # Load configuration
    config = load_config(args.config)

    # Apply CLI overrides
    if args.num_epochs is not None:
        config.setdefault("training", {})["num_epochs"] = args.num_epochs
    if args.batch_size is not None:
        config.setdefault("training", {})["batch_size"] = args.batch_size
    if args.lr is not None:
        config.setdefault("training", {})["learning_rate"] = args.lr
    if args.no_ortmodule:
        config.setdefault("ortmodule", {})["enabled"] = False

    device = torch.device(
        args.device if args.device else ("cuda" if torch.cuda.is_available() else "cpu")
    )
    logger.info("Using device: %s", device)

    # Set random seed
    seed = config.get("training", {}).get("seed", 42)
    torch.manual_seed(seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(seed)

    # Step 1: Build model
    logger.info("Step 1: Building PyTorch model...")
    model = build_model(config)
    param_count = sum(p.numel() for p in model.parameters())
    logger.info("Model parameters: %s", f"{param_count:,}")

    # Steps 2-4: Create trainer (wraps with ORTModule, builds optimizer, sets memory opts)
    logger.info("Steps 2-4: Initializing ORTModule trainer...")
    trainer = ORTModuleTrainer(model, config, device=device)

    # Optional: Step 6 monitoring (attach before training)
    mon_cfg = config.get("monitoring", {})
    if mon_cfg.get("enabled", False):
        logger.info("Step 6: Attaching activation monitoring...")
        setup_monitoring(
            trainer.model,
            output_dir=mon_cfg.get("output_dir", "activation_stats"),
            start_step=mon_cfg.get("start_step", 0),
            end_step=mon_cfg.get("end_step", -1),
            run_on_cpu=mon_cfg.get("run_on_cpu", False),
        )

    # Create data loader (synthetic for demo)
    batch_size = config.get("training", {}).get("batch_size", 16)
    seq_length = config.get("model", {}).get("max_seq_length", 512)
    vocab_size = config.get("model", {}).get("vocab_size", 30522)
    train_loader = create_dummy_dataloader(
        num_samples=1000,
        seq_length=min(seq_length, 128),  # shorter for demo speed
        vocab_size=vocab_size,
        batch_size=batch_size,
    )

    # Step 5: Execute training loop
    logger.info("Step 5: Starting training loop...")
    loss_history = trainer.train(train_loader)
    logger.info("Training finished. Recorded %d loss values.", len(loss_history))


if __name__ == "__main__":
    main()
