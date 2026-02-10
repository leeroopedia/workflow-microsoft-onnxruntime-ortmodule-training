# ORTModule Training

> Accelerate PyTorch model training with minimal code changes by wrapping `torch.nn.Module` with ONNX Runtime's `ORTModule` for optimized graph execution.

## Overview

### What is this?

ORTModule Training is a workflow that speeds up PyTorch model training by routing computation through ONNX Runtime's optimized execution engine. You keep your existing PyTorch training code -- data loaders, loss functions, training loops -- and add a single line to wrap your model with `ORTModule`. Behind the scenes, the model is exported to ONNX, graph-level optimizations are applied (operator fusion, memory planning), and execution runs through ONNX Runtime instead of the default PyTorch dispatcher.

### Why use this?

Standard PyTorch training leaves performance on the table because it executes operators individually. ORTModule fuses multiple operators into optimized kernels (e.g., bias + softmax + dropout becomes a single GPU kernel) and applies memory-efficient gradient computation. This is especially impactful for transformer-based models where attention blocks contain many fusible operations. The result is faster training without rewriting your training logic.

### When to use this?

Use this workflow when you have an existing PyTorch training script and want better GPU utilization without switching frameworks. It works best for:

- Transformer-based models (BERT, GPT, T5, etc.) where operator fusion provides large speedups
- Training runs that are GPU-bound rather than data-loading-bound
- Situations where you want to keep the PyTorch ecosystem (Hugging Face, custom data pipelines) while gaining ONNX Runtime optimizations

**Example use cases:**
- Fine-tuning a pre-trained language model with 20-40% faster iteration time
- Training large transformer models with activation recomputation to fit bigger batch sizes in GPU memory
- Running mixed-precision training with FusedAdam for maximum throughput

---

## Quick Start

### Prerequisites

- Python 3.10+
- PyTorch 1.13+
- ONNX Runtime Training (`onnxruntime-training` 1.16+)
- CUDA-capable GPU (recommended; CPU mode works but without ORTModule acceleration)

### Installation

```bash
git clone https://github.com/leeroopedia/workflow-microsoft-onnxruntime-ortmodule-training.git
cd workflow-microsoft-onnxruntime-ortmodule-training
pip install -r requirements.txt
```

### Basic Usage

```bash
# Run training with default configuration (uses synthetic data for demo)
python scripts/train.py --config config/default.yaml

# Run without ORTModule for baseline comparison
python scripts/train.py --config config/default.yaml --no-ortmodule

# Override hyperparameters from the command line
python scripts/train.py --config config/default.yaml --lr 1e-4 --num-epochs 5 --batch-size 32
```

---

## Project Structure

```
workflow-microsoft-onnxruntime-ortmodule-training/
├── README.md
├── requirements.txt
├── config/
│   └── default.yaml            # Training hyperparameters and ORTModule settings
├── src/
│   ├── models/
│   │   └── transformer.py      # Example transformer model (replaceable)
│   ├── training/
│   │   └── trainer.py          # ORTModule wrapping + training loop
│   ├── optimization/
│   │   ├── optimizer.py        # FusedAdam / FP16_Optimizer factory
│   │   └── memory.py           # Memory optimization (activation recomputation)
│   ├── monitoring/
│   │   └── debug.py            # Activation statistics and convergence debugging
│   └── utils/
│       ├── config.py           # YAML config loading
│       └── data.py             # Synthetic data loader for demos
├── scripts/
│   ├── train.py                # Main training entry point
│   ├── evaluate.py             # Evaluate a saved checkpoint
│   └── export_onnx.py          # Export trained model to ONNX for inference
└── tests/
    ├── test_model.py           # Model forward/backward tests
    └── test_config.py          # Configuration loading tests
```

**Why this structure?** The code is organized by responsibility: `models/` holds the architecture (swap in your own), `training/` contains the ORTModule integration and training loop, `optimization/` manages optimizer and memory settings, and `monitoring/` provides debugging tools. The `scripts/` directory provides clear entry points that compose these modules.

---

## Configuration

All settings are in `config/default.yaml`. Key sections:

### Key Parameters

| Parameter | Description | Default |
|-----------|-------------|---------|
| `model.hidden_size` | Transformer hidden dimension | `768` |
| `model.num_layers` | Number of encoder layers | `6` |
| `training.learning_rate` | Learning rate | `5e-5` |
| `training.batch_size` | Training batch size | `16` |
| `training.num_epochs` | Number of epochs | `3` |
| `optimizer.name` | Optimizer type: `fused_adam`, `adam`, `sgd` | `fused_adam` |
| `mixed_precision.enabled` | Enable FP16 loss scaling | `false` |
| `memory_optimization.level` | 0=off, 1=layer recompute, 2=custom | `0` |
| `ortmodule.enabled` | Enable ORTModule wrapping | `true` |
| `ortmodule.debug.save_onnx` | Save intermediate ONNX graphs | `false` |
| `monitoring.enabled` | Collect activation statistics | `false` |

---

## Detailed Usage

### Step-by-Step Guide

The workflow follows six steps:

**Step 1: Prepare PyTorch Model**
Start with any `torch.nn.Module`. The included `SimpleTransformer` is a working example; replace it with your own model.

**Step 2: Wrap with ORTModule**
A single-line change in your training setup:
```python
from onnxruntime.training.ortmodule import ORTModule
model = ORTModule(model)
```
This is handled automatically by the trainer when `ortmodule.enabled: true`.

**Step 3: Configure Optimizer**
Use FusedAdam for faster parameter updates on GPU:
```python
from onnxruntime.training.optim import FusedAdam
optimizer = FusedAdam(model.parameters(), lr=5e-5)
```
For mixed precision, wrap with FP16_Optimizer:
```python
from onnxruntime.training.optim.fp16_optimizer import FP16_Optimizer
optimizer = FP16_Optimizer(optimizer)
```

**Step 4: Memory Optimization**
Reduce GPU memory usage via activation recomputation:
```bash
# Automatic transformer layer-wise recompute
export ORTMODULE_MEMORY_OPT_LEVEL=1

# Or user-specified recompute with a config file
export ORTMODULE_MEMORY_OPT_LEVEL=2
export ORTMODULE_MEMORY_OPT_CONFIG=mem_opt.json
```
Set `memory_optimization.level` in the YAML config to apply this automatically.

**Step 5: Training Loop**
The training loop is standard PyTorch -- ORTModule intercepts `forward()` and `backward()` transparently:
```python
for batch in train_loader:
    logits = model(input_ids, attention_mask=mask)  # Runs through ORT
    loss = loss_fn(logits, labels)
    loss.backward()                                  # ORT backward graph
    optimizer.step()
    optimizer.zero_grad()
```

**Step 6: Monitor and Debug**
Attach activation statistics to compare PyTorch vs ORTModule outputs:
```python
from onnxruntime.training.utils.hooks import GlobalSubscriberManager, StatisticsSubscriber
GlobalSubscriberManager.subscribe(model, [StatisticsSubscriber(output_dir="ort_out")])
```
Then compare results:
```bash
python -m onnxruntime.training.utils.hooks.merge_activation_summary \
    --pt_dir pt_out --ort_dir ort_out --output_dir comparison/
```

### Advanced Options

| Environment Variable | Description |
|---------------------|-------------|
| `ORTMODULE_MEMORY_OPT_LEVEL` | Memory optimization level (0/1/2) |
| `ORTMODULE_MEMORY_OPT_CONFIG` | Path to recompute config JSON |
| `ORTMODULE_ENABLE_COMPUTE_OPTIMIZER` | Enable compute optimizer (default: 1) |
| `ORTMODULE_SAVE_ONNX_PATH` | Directory to save exported ONNX models |

### Export to ONNX for Inference

After training, export the model for deployment:
```bash
python scripts/export_onnx.py \
    --checkpoint checkpoints/checkpoint_epoch3_step1000.pt \
    --output model.onnx \
    --seq-length 128
```

---

## Development

### Running Tests

```bash
python -m pytest tests/ -v
```

Or run tests directly:
```bash
python tests/test_model.py
python tests/test_config.py
```

---

## References

- [ONNX Runtime Training Documentation](https://onnxruntime.ai/docs/get-started/training-on-device.html)
- [ORTModule Training Guidelines](https://github.com/microsoft/onnxruntime/blob/main/docs/ORTModule_Training_Guidelines.md)
- [Memory Optimizer Documentation](https://github.com/microsoft/onnxruntime/blob/main/docs/Memory_Optimizer.md)
- [ORTModule Convergence Notes](https://github.com/microsoft/onnxruntime/blob/main/docs/ORTModule_Convergence_Notes.md)
- [ONNX Runtime GitHub Repository](https://github.com/microsoft/onnxruntime)

---

## License

This project is provided as a reference implementation. See the [ONNX Runtime license](https://github.com/microsoft/onnxruntime/blob/main/LICENSE) for the underlying framework.
