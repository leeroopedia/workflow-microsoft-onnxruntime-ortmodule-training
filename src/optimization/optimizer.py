"""Optimizer factory for ORTModule training.

Provides FusedAdam (single fused GPU kernel for Adam updates) and
FP16_Optimizer (automatic loss scaling for mixed-precision stability).
These can also be used independently of the trainer class.
"""

import logging
from typing import Any, Iterator

import torch
import torch.nn as nn

logger = logging.getLogger(__name__)


def build_optimizer(
    params: Iterator[nn.Parameter],
    name: str = "fused_adam",
    lr: float = 5e-5,
    weight_decay: float = 0.01,
    betas: tuple[float, float] = (0.9, 0.999),
    eps: float = 1e-8,
    use_fp16_wrapper: bool = False,
) -> torch.optim.Optimizer:
    """Create an optimizer, optionally with FP16 loss-scaling wrapper.

    Args:
        params: Model parameters to optimize.
        name: Optimizer name -- ``"fused_adam"``, ``"adam"``, or ``"sgd"``.
        lr: Learning rate.
        weight_decay: L2 regularization factor.
        betas: Adam beta coefficients.
        eps: Adam epsilon.
        use_fp16_wrapper: If True, wrap the optimizer with FP16_Optimizer.

    Returns:
        Configured optimizer instance.

    Example::

        from onnxruntime.training.ortmodule import ORTModule

        model = ORTModule(my_model)
        optimizer = build_optimizer(
            model.parameters(),
            name="fused_adam",
            lr=5e-5,
            use_fp16_wrapper=True,
        )
    """
    if name == "fused_adam":
        try:
            from onnxruntime.training.optim import FusedAdam

            optimizer: Any = FusedAdam(
                params, lr=lr, betas=betas, eps=eps, weight_decay=weight_decay
            )
            logger.info("Created FusedAdam optimizer (lr=%s)", lr)
        except ImportError:
            logger.warning("FusedAdam unavailable, falling back to AdamW")
            optimizer = torch.optim.AdamW(
                params, lr=lr, betas=betas, eps=eps, weight_decay=weight_decay
            )
    elif name == "sgd":
        optimizer = torch.optim.SGD(
            params, lr=lr, weight_decay=weight_decay, momentum=0.9
        )
        logger.info("Created SGD optimizer (lr=%s)", lr)
    else:
        optimizer = torch.optim.AdamW(
            params, lr=lr, betas=betas, eps=eps, weight_decay=weight_decay
        )
        logger.info("Created AdamW optimizer (lr=%s)", lr)

    if use_fp16_wrapper:
        try:
            from onnxruntime.training.optim.fp16_optimizer import FP16_Optimizer

            optimizer = FP16_Optimizer(optimizer)
            logger.info("Wrapped optimizer with FP16_Optimizer")
        except ImportError:
            logger.warning("FP16_Optimizer unavailable, skipping wrapper")

    return optimizer
