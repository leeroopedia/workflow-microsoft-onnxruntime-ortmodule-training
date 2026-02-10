"""Monitoring and debugging utilities for ORTModule training.

Provides activation statistics collection via GlobalSubscriberManager,
intermediate tensor inspection, and convergence debugging helpers.

See https://github.com/microsoft/onnxruntime/blob/main/docs/ORTModule_Convergence_Notes.md
"""

import logging
from typing import Any

import torch.nn as nn

logger = logging.getLogger(__name__)


def setup_monitoring(
    model: nn.Module,
    output_dir: str = "activation_stats",
    start_step: int = 0,
    end_step: int = -1,
    override_output_dir: bool = True,
    run_on_cpu: bool = False,
    bucket_size: int = 1024,
) -> None:
    """Attach activation statistics collection to the model.

    Uses ONNX Runtime's GlobalSubscriberManager to hook into forward passes
    and record activation statistics (min, max, mean, std, etc.) for each
    tensor. These statistics can be compared between a baseline PyTorch run
    and an ORTModule run to debug convergence differences.

    Args:
        model: The model (ORTModule or plain PyTorch) to monitor.
        output_dir: Directory for activation statistics output files.
        start_step: First training step to collect statistics.
        end_step: Last training step (exclusive). -1 means collect on all steps.
        override_output_dir: Allow overwriting existing output directory.
        run_on_cpu: Run statistics computation on CPU (reduces GPU memory).
        bucket_size: Bucket size for statistics calculation.

    Example::

        from onnxruntime.training.ortmodule import ORTModule

        model = ORTModule(model)
        setup_monitoring(model, output_dir="ort_out")
        # Run training loop...
        # Then compare:
        #   python -m onnxruntime.training.utils.hooks.merge_activation_summary \\
        #       --pt_dir pt_out --ort_dir ort_out --output_dir /tmp/comparison
    """
    try:
        from onnxruntime.training.utils.hooks import (
            GlobalSubscriberManager,
            StatisticsSubscriber,
        )
    except ImportError:
        logger.warning(
            "onnxruntime.training.utils.hooks not available; "
            "monitoring will be disabled."
        )
        return

    subscriber_kwargs: dict[str, Any] = {
        "output_dir": output_dir,
        "override_output_dir": override_output_dir,
        "run_on_cpu": run_on_cpu,
        "bucket_size": bucket_size,
    }
    if start_step > 0:
        subscriber_kwargs["start_step"] = start_step
    if end_step > 0:
        subscriber_kwargs["end_step"] = end_step

    subscriber = StatisticsSubscriber(**subscriber_kwargs)
    GlobalSubscriberManager.subscribe(model, [subscriber])
    logger.info(
        "Monitoring attached: output_dir=%s, steps=[%d, %s)",
        output_dir,
        start_step,
        end_step if end_step > 0 else "inf",
    )
