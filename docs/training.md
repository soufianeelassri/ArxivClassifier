# Training

## Overview

The training pipeline is managed by the `Trainer` class in `src/training/trainer.py`. It supports gradient accumulation, mixed precision, backbone freezing, callbacks, and hardware-aware parameter adaptation.

## Running Training

```bash
# Default training
arxiv-classifier train

# With config overrides
arxiv-classifier train -o training.epochs=5 -o model.head_type=attention

# Using an experiment config
arxiv-classifier train --config configs/experiment/bilstm_head.yaml
```

## Hardware Detection

Before training, the system detects available hardware and adapts parameters:

```python
from src.training.hardware import HardwareProfiler

profile = HardwareProfiler.detect()
config = HardwareProfiler.apply_profile(config, profile)
```

| Tier | GPU VRAM | Batch Size | Grad Accum | Seq Length | Mixed Precision |
|---|---|---|---|---|---|
| `high_resource` | >= 16 GB | 32 | 1 | 512 | Yes |
| `medium_resource` | 6-16 GB | 16 | 1 | 512 | Yes |
| `low_resource` | < 6 GB GPU | 8 | 2 | 256 | Yes |
| CPU only | N/A | 4 | 4 | 256 | No |

The profile is saved to `outputs/system_profile.json`.

## Optimizer

**AdamW** with differential learning rates:

| Parameter Group | Learning Rate | Weight Decay |
|---|---|---|
| Backbone (decay) | `lr * 0.1` | 0.01 |
| Backbone (no decay: bias, LayerNorm) | `lr * 0.1` | 0.0 |
| Head (decay) | `lr` | 0.01 |
| Head (no decay) | `lr` | 0.0 |

## Learning Rate Schedule

**Linear warmup + cosine decay** using HuggingFace's `get_cosine_schedule_with_warmup`:

- Warmup: first 10% of total steps (configurable via `warmup_ratio`)
- Decay: cosine annealing to 0

## Backbone Freezing

When `model.freeze_backbone_epochs > 0`, the backbone is frozen for the first N epochs, training only the classifier head. This stabilizes head initialization before fine-tuning the full model.

## Callbacks

### EarlyStopping

Stops training when the monitored metric stops improving.

- **Default metric**: `val_f1_micro` (mode: max)
- **Patience**: 3 epochs
- **Min delta**: 0.001

### ModelCheckpoint

Saves model checkpoints when the monitored metric improves.

- **Directory**: `outputs/checkpoints/`
- **Naming**: `epoch_{N}__val_f1_micro_{value}/`
- **Keep top**: 2 best checkpoints
- **Best**: symlinked/copied to `outputs/checkpoints/best/`

### WandbCallback (optional)

Logs metrics to Weights & Biases when `training.use_wandb: true`.

```bash
export WANDB_API_KEY=your_key
arxiv-classifier train -o training.use_wandb=true
```

## Gradient Accumulation

For limited GPU memory, effective batch size = `batch_size * grad_accumulation_steps`.

```yaml
training:
  batch_size: 4
  grad_accumulation_steps: 4  # effective batch size = 16
```

## Mixed Precision

Uses PyTorch AMP (`torch.cuda.amp`) for FP16 training when `training.mixed_precision: true`. Automatically disabled on CPU.

## Training Artifacts

After training, the following are saved:

| Path | Content |
|---|---|
| `outputs/checkpoints/best/` | Best model (model.pt, config.yaml, label_mapping.json) |
| `outputs/logs/training_history.json` | Loss and metric history per epoch |
| `outputs/logs/training.log` | Detailed training log |
| `outputs/system_profile.json` | Detected hardware profile |

## Resuming Training

```yaml
training:
  resume_from: "outputs/checkpoints/epoch_3__val_f1_micro_0.8500"
```

The trainer restores model weights, optimizer state, scheduler state, and training progress.
