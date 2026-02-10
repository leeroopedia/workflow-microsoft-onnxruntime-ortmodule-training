"""Memory optimization configuration for ORTModule training.

Controls activation recomputation strategies via environment variables:
  - Level 0: Disabled (default)
  - Level 1: Transformer layer-wise recompute (automatic gradient checkpointing)
  - Level 2: User-specified subgraph recompute via a JSON config file

See https://github.com/microsoft/onnxruntime/blob/main/docs/Memory_Optimizer.md
"""

import json
import logging
import os
from pathlib import Path

logger = logging.getLogger(__name__)


def configure_memory_optimization(
    level: int = 0,
    config_path: str | None = None,
) -> None:
    """Set ORTMODULE_MEMORY_OPT_LEVEL and related environment variables.

    Args:
        level: Memory optimization level (0, 1, or 2).
        config_path: Path to JSON config file for level-2 optimization.
            The file should contain a list of recompute directives, e.g.::

                ["BiasGelu+:1:1", "Dropout+:1:-1"]

    Raises:
        ValueError: If level is not 0, 1, or 2.
        FileNotFoundError: If config_path is specified but does not exist.
    """
    if level not in (0, 1, 2):
        raise ValueError(f"Memory optimization level must be 0, 1, or 2; got {level}")

    os.environ["ORTMODULE_MEMORY_OPT_LEVEL"] = str(level)
    logger.info("ORTMODULE_MEMORY_OPT_LEVEL=%d", level)

    if level == 2 and config_path:
        config_file = Path(config_path)
        if not config_file.exists():
            raise FileNotFoundError(
                f"Memory optimization config not found: {config_path}"
            )
        os.environ["ORTMODULE_MEMORY_OPT_CONFIG"] = str(config_file)
        logger.info("ORTMODULE_MEMORY_OPT_CONFIG=%s", config_file)


def create_memory_config_template(output_path: str = "mem_opt.json") -> Path:
    """Write a template memory optimization config file.

    The generated file can be customized and passed via
    ``ORTMODULE_MEMORY_OPT_CONFIG`` when using level-2 optimization.

    Args:
        output_path: File path for the template.

    Returns:
        Path to the created file.
    """
    template = [
        "# Each entry: '<ClusterID>:<Strategy>:<Count>'",
        "# Strategy: 0=none, 1=recompute, 2=compromised recompute",
        "# Count:   -1=all occurrences, N=first N occurrences",
        "BiasGelu+:1:-1",
        "Dropout+:1:-1",
    ]
    path = Path(output_path)
    # Write only the actual directives (skip comments) as valid JSON
    directives = [line for line in template if not line.startswith("#")]
    path.write_text(json.dumps(directives, indent=2) + "\n")
    logger.info("Memory optimization config template written to %s", path)
    return path
