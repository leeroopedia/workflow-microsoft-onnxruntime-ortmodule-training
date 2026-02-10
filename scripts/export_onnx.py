#!/usr/bin/env python3
"""Export a trained model checkpoint to ONNX format for inference.

Usage:
    python scripts/export_onnx.py --checkpoint checkpoints/checkpoint_epoch3_step1000.pt \\
                                  --output model.onnx
    python scripts/export_onnx.py --help
"""

import argparse
import logging
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.models.transformer import SimpleTransformer
from src.utils.config import load_config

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
        "--output",
        type=str,
        default="model.onnx",
        help="Output ONNX model path (default: model.onnx)",
    )
    parser.add_argument(
        "--seq-length",
        type=int,
        default=128,
        help="Sequence length for the exported model (default: 128)",
    )
    parser.add_argument(
        "--opset",
        type=int,
        default=14,
        help="ONNX opset version (default: 14)",
    )
    args = parser.parse_args()

    config = load_config(args.config)
    model_cfg = config.get("model", {})

    # Build model and load checkpoint
    model = SimpleTransformer(
        vocab_size=model_cfg.get("vocab_size", 30522),
        hidden_size=model_cfg.get("hidden_size", 768),
        num_layers=model_cfg.get("num_layers", 6),
        num_heads=model_cfg.get("num_heads", 12),
        max_seq_length=model_cfg.get("max_seq_length", 512),
        dropout=model_cfg.get("dropout", 0.1),
    )

    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()
    logger.info("Loaded checkpoint from step %d", checkpoint.get("global_step", -1))

    # Create dummy inputs for tracing
    batch_size = 1
    seq_length = args.seq_length
    dummy_input_ids = torch.randint(0, model_cfg.get("vocab_size", 30522), (batch_size, seq_length))
    dummy_attention_mask = torch.ones(batch_size, seq_length, dtype=torch.long)

    # Export to ONNX
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    torch.onnx.export(
        model,
        (dummy_input_ids, dummy_attention_mask),
        str(output_path),
        export_params=True,
        opset_version=args.opset,
        input_names=["input_ids", "attention_mask"],
        output_names=["logits"],
        dynamic_axes={
            "input_ids": {0: "batch_size", 1: "seq_length"},
            "attention_mask": {0: "batch_size", 1: "seq_length"},
            "logits": {0: "batch_size"},
        },
    )
    logger.info("ONNX model exported to %s", output_path)
    logger.info("  Opset version: %d", args.opset)
    logger.info("  Dynamic axes: batch_size, seq_length")


if __name__ == "__main__":
    main()
