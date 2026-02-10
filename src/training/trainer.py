"""Training loop that integrates ORTModule with a standard PyTorch workflow.

This module implements the core training loop: wrapping the model with ORTModule,
configuring the optimizer, and running forward/backward passes through the
ONNX Runtime optimized graph.
"""

import logging
import os
import time
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
from torch.utils.data import DataLoader

logger = logging.getLogger(__name__)


class ORTModuleTrainer:
    """Trainer that wraps a PyTorch model with ORTModule and runs training.

    The trainer handles:
    - Wrapping the model with ORTModule for optimized graph execution
    - Configuring FusedAdam / FP16_Optimizer when requested
    - Running the standard train loop with logging and checkpointing

    Args:
        model: A torch.nn.Module to train.
        config: Training configuration dictionary (loaded from YAML).
        device: Device to train on (e.g. "cuda" or "cpu").
    """

    def __init__(
        self,
        model: nn.Module,
        config: dict[str, Any],
        device: torch.device | None = None,
    ) -> None:
        self.config = config
        self.device = device or torch.device(
            "cuda" if torch.cuda.is_available() else "cpu"
        )

        # Step 1: Place the PyTorch model on device
        model = model.to(self.device)

        # Step 2: Wrap model with ORTModule
        if config.get("ortmodule", {}).get("enabled", True):
            model = self._wrap_with_ortmodule(model, config)
        self.model = model

        # Step 3: Configure optimizer
        self.optimizer = self._build_optimizer(model, config)

        # Step 4: Apply memory optimization environment variables
        self._apply_memory_optimization(config)

        self.global_step = 0

    # ------------------------------------------------------------------
    # Step 2: Wrap Model with ORTModule
    # ------------------------------------------------------------------

    @staticmethod
    def _wrap_with_ortmodule(model: nn.Module, config: dict[str, Any]) -> nn.Module:
        """Wrap a torch.nn.Module with ORTModule for accelerated training.

        ORTModule intercepts forward calls, exports the model to ONNX on the
        first invocation, applies graph optimizations (operator fusion, memory
        planning), and routes execution through ONNX Runtime.

        Args:
            model: The PyTorch model to wrap.
            config: Configuration dict with optional ``ortmodule.debug`` section.

        Returns:
            The model wrapped with ORTModule.
        """
        from onnxruntime.training.ortmodule import ORTModule

        debug_cfg = config.get("ortmodule", {}).get("debug", {})

        if debug_cfg.get("save_onnx", False):
            from onnxruntime.training.ortmodule import DebugOptions, LogLevel

            log_level_map = {
                "VERBOSE": LogLevel.VERBOSE,
                "INFO": LogLevel.INFO,
                "WARNING": LogLevel.WARNING,
                "ERROR": LogLevel.ERROR,
                "FATAL": LogLevel.FATAL,
            }
            log_level = log_level_map.get(
                debug_cfg.get("log_level", "WARNING"), LogLevel.WARNING
            )
            debug_options = DebugOptions(
                save_onnx=True,
                log_level=log_level,
                onnx_prefix=debug_cfg.get("onnx_prefix", "ortmodule_debug"),
            )
            model = ORTModule(model, debug_options)
            logger.info(
                "Model wrapped with ORTModule (debug mode, saving ONNX graphs)"
            )
        else:
            model = ORTModule(model)
            logger.info("Model wrapped with ORTModule")

        return model

    # ------------------------------------------------------------------
    # Step 3: Configure Optimized Optimizer
    # ------------------------------------------------------------------

    @staticmethod
    def _build_optimizer(
        model: nn.Module, config: dict[str, Any]
    ) -> torch.optim.Optimizer:
        """Create the optimizer, optionally using FusedAdam and FP16_Optimizer.

        FusedAdam performs the entire Adam update in a single fused GPU kernel,
        removing multiple kernel launches per parameter group. FP16_Optimizer
        adds automatic loss scaling for mixed-precision stability.

        Args:
            model: The (possibly ORTModule-wrapped) model.
            config: Configuration dict with ``optimizer`` and ``mixed_precision``
                sections.

        Returns:
            Configured optimizer instance.
        """
        opt_cfg = config.get("optimizer", {})
        opt_name = opt_cfg.get("name", "adam").lower()
        lr = config.get("training", {}).get("learning_rate", 5e-5)
        weight_decay = config.get("training", {}).get("weight_decay", 0.01)
        betas = tuple(opt_cfg.get("betas", [0.9, 0.999]))
        eps = opt_cfg.get("eps", 1e-8)

        params = model.parameters()

        if opt_name == "fused_adam":
            try:
                from onnxruntime.training.optim import FusedAdam

                optimizer = FusedAdam(
                    params, lr=lr, betas=betas, eps=eps, weight_decay=weight_decay
                )
                logger.info("Using FusedAdam optimizer")
            except ImportError:
                logger.warning(
                    "FusedAdam not available, falling back to torch.optim.AdamW"
                )
                optimizer = torch.optim.AdamW(
                    params, lr=lr, betas=betas, eps=eps, weight_decay=weight_decay
                )
        elif opt_name == "sgd":
            optimizer = torch.optim.SGD(
                params, lr=lr, weight_decay=weight_decay, momentum=0.9
            )
            logger.info("Using SGD optimizer")
        else:
            optimizer = torch.optim.AdamW(
                params, lr=lr, betas=betas, eps=eps, weight_decay=weight_decay
            )
            logger.info("Using AdamW optimizer")

        # Wrap with FP16_Optimizer for mixed precision
        if config.get("mixed_precision", {}).get("enabled", False):
            try:
                from onnxruntime.training.optim.fp16_optimizer import FP16_Optimizer

                optimizer = FP16_Optimizer(optimizer)
                logger.info("Optimizer wrapped with FP16_Optimizer for mixed precision")
            except ImportError:
                logger.warning("FP16_Optimizer not available, skipping mixed precision")

        return optimizer

    # ------------------------------------------------------------------
    # Step 4: Enable Memory Optimization
    # ------------------------------------------------------------------

    @staticmethod
    def _apply_memory_optimization(config: dict[str, Any]) -> None:
        """Set memory optimization environment variables.

        ORTMODULE_MEMORY_OPT_LEVEL controls activation recomputation:
          - 0: Disabled (default)
          - 1: Transformer layer-wise recompute (equivalent to gradient checkpointing)
          - 2: User-specified subgraph recompute via config file

        Args:
            config: Configuration dict with ``memory_optimization`` section.
        """
        mem_cfg = config.get("memory_optimization", {})
        level = mem_cfg.get("level", 0)

        os.environ["ORTMODULE_MEMORY_OPT_LEVEL"] = str(level)
        logger.info("ORTMODULE_MEMORY_OPT_LEVEL set to %d", level)

        config_path = mem_cfg.get("config_path")
        if config_path and level == 2:
            os.environ["ORTMODULE_MEMORY_OPT_CONFIG"] = str(config_path)
            logger.info("ORTMODULE_MEMORY_OPT_CONFIG set to %s", config_path)

    # ------------------------------------------------------------------
    # Step 5: Execute Training Loop
    # ------------------------------------------------------------------

    def train(
        self,
        train_loader: DataLoader,
        num_epochs: int | None = None,
        max_steps: int | None = None,
    ) -> list[float]:
        """Run the training loop.

        The loop follows standard PyTorch conventions -- forward pass, loss
        computation, backward pass, optimizer step -- but ORTModule transparently
        intercepts the forward/backward calls and executes them through the
        ONNX Runtime optimized graph.

        Args:
            train_loader: DataLoader yielding (input_ids, attention_mask, labels)
                tuples or dicts.
            num_epochs: Number of epochs. Defaults to config value.
            max_steps: Maximum training steps (-1 or None for unlimited).

        Returns:
            List of loss values recorded at each logging interval.
        """
        training_cfg = self.config.get("training", {})
        num_epochs = num_epochs or training_cfg.get("num_epochs", 3)
        max_steps = max_steps if max_steps is not None else training_cfg.get("max_steps", -1)
        log_interval = self.config.get("output", {}).get("log_interval", 10)
        save_interval = self.config.get("output", {}).get("save_interval", 500)
        grad_accum_steps = training_cfg.get("gradient_accumulation_steps", 1)
        max_grad_norm = training_cfg.get("max_grad_norm", 1.0)

        checkpoint_dir = Path(
            self.config.get("output", {}).get("checkpoint_dir", "checkpoints")
        )
        checkpoint_dir.mkdir(parents=True, exist_ok=True)

        loss_fn = nn.CrossEntropyLoss()
        loss_history: list[float] = []
        self.model.train()

        logger.info(
            "Starting training: %d epochs, batch_size=%d, lr=%s",
            num_epochs,
            training_cfg.get("batch_size", 16),
            training_cfg.get("learning_rate", 5e-5),
        )

        for epoch in range(num_epochs):
            epoch_loss = 0.0
            epoch_steps = 0
            t0 = time.time()

            for batch in train_loader:
                input_ids, attention_mask, labels = self._unpack_batch(batch)

                # Forward pass (ORTModule intercepts and runs through ORT)
                logits = self.model(input_ids, attention_mask=attention_mask)
                loss = loss_fn(logits, labels)

                if grad_accum_steps > 1:
                    loss = loss / grad_accum_steps

                # Backward pass
                loss.backward()

                if (self.global_step + 1) % grad_accum_steps == 0:
                    if max_grad_norm > 0:
                        torch.nn.utils.clip_grad_norm_(
                            self.model.parameters(), max_grad_norm
                        )
                    self.optimizer.step()
                    self.optimizer.zero_grad()

                step_loss = loss.item() * (
                    grad_accum_steps if grad_accum_steps > 1 else 1
                )
                epoch_loss += step_loss
                epoch_steps += 1
                self.global_step += 1

                if self.global_step % log_interval == 0:
                    avg = epoch_loss / epoch_steps
                    logger.info(
                        "Epoch %d | Step %d | Loss: %.4f | Avg Loss: %.4f",
                        epoch + 1,
                        self.global_step,
                        step_loss,
                        avg,
                    )
                    loss_history.append(step_loss)

                if save_interval > 0 and self.global_step % save_interval == 0:
                    self._save_checkpoint(checkpoint_dir, epoch, self.global_step)

                if 0 < max_steps <= self.global_step:
                    break

            elapsed = time.time() - t0
            avg_epoch_loss = epoch_loss / max(epoch_steps, 1)
            logger.info(
                "Epoch %d complete | Avg Loss: %.4f | Steps: %d | Time: %.1fs",
                epoch + 1,
                avg_epoch_loss,
                epoch_steps,
                elapsed,
            )

            if 0 < max_steps <= self.global_step:
                logger.info("Reached max_steps=%d, stopping.", max_steps)
                break

        self._save_checkpoint(checkpoint_dir, num_epochs, self.global_step)
        logger.info("Training complete. Total steps: %d", self.global_step)
        return loss_history

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    def _unpack_batch(
        self, batch: Any
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Extract input_ids, attention_mask, labels from a batch.

        Supports both tuple/list batches and dict batches.
        """
        if isinstance(batch, dict):
            input_ids = batch["input_ids"].to(self.device)
            attention_mask = batch.get("attention_mask")
            if attention_mask is not None:
                attention_mask = attention_mask.to(self.device)
            labels = batch["labels"].to(self.device)
        else:
            input_ids = batch[0].to(self.device)
            attention_mask = batch[1].to(self.device) if len(batch) > 2 else None
            labels = batch[-1].to(self.device)
        return input_ids, attention_mask, labels

    def _save_checkpoint(
        self, checkpoint_dir: Path, epoch: int, step: int
    ) -> None:
        """Save model and optimizer state."""
        path = checkpoint_dir / f"checkpoint_epoch{epoch}_step{step}.pt"
        # Unwrap ORTModule to get the underlying PyTorch module for saving
        model_to_save = self.model
        if hasattr(model_to_save, "module"):
            model_to_save = model_to_save.module

        torch.save(
            {
                "epoch": epoch,
                "global_step": step,
                "model_state_dict": model_to_save.state_dict(),
                "optimizer_state_dict": self.optimizer.state_dict(),
            },
            path,
        )
        logger.info("Checkpoint saved to %s", path)
