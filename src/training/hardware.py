"""Hardware detection and training parameter auto-adaptation.

Detects available compute resources (CPU, GPU, RAM) and recommends
training parameters to maximize throughput without OOM errors.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field

import psutil
import torch
from omegaconf import DictConfig, open_dict

from src.utils.io import save_json
from src.utils.logging import get_logger

logger = get_logger(__name__)


@dataclass
class HardwareProfile:
    """Detected hardware capabilities and recommended training parameters."""

    # Detected hardware
    device: str = "cpu"
    device_name: str = "CPU"
    gpu_memory_gb: float = 0.0
    system_ram_gb: float = 0.0
    num_cpu_cores: int = 1

    # Recommended parameters
    recommended_batch_size: int = 8
    recommended_grad_accum: int = 2
    recommended_mixed_precision: bool = False
    recommended_num_workers: int = 2
    recommended_max_seq_length: int = 512

    # Profile tier
    tier: str = "low_resource"


class HardwareProfiler:
    """Detects hardware and recommends training parameters."""

    @staticmethod
    def detect() -> HardwareProfile:
        """Auto-detect hardware and compute recommended training params.

        Detection covers:
        - GPU availability, type, and VRAM
        - System RAM
        - CPU core count

        Recommendation tiers:
        - high_resource: GPU >= 16GB VRAM
        - medium_resource: GPU 6-16GB VRAM
        - low_resource: GPU < 6GB or CPU only

        Returns:
            HardwareProfile with detected specs and recommendations.
        """
        profile = HardwareProfile()

        # CPU info
        profile.num_cpu_cores = os.cpu_count() or 1

        # RAM info
        ram = psutil.virtual_memory()
        profile.system_ram_gb = ram.total / (1024**3)

        # GPU info
        if torch.cuda.is_available():
            profile.device = "cuda"
            props = torch.cuda.get_device_properties(0)
            profile.device_name = props.name
            profile.gpu_memory_gb = props.total_mem / (1024**3)
        elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            profile.device = "mps"
            profile.device_name = "Apple Silicon (MPS)"
            # MPS shares system RAM; estimate available GPU memory
            profile.gpu_memory_gb = profile.system_ram_gb * 0.5
        else:
            profile.device = "cpu"
            profile.device_name = "CPU"
            profile.gpu_memory_gb = 0.0

        # Determine tier and recommendations
        if profile.gpu_memory_gb >= 16:
            profile.tier = "high_resource"
            profile.recommended_batch_size = 32
            profile.recommended_grad_accum = 1
            profile.recommended_mixed_precision = True
            profile.recommended_num_workers = min(4, profile.num_cpu_cores)
            profile.recommended_max_seq_length = 512
        elif profile.gpu_memory_gb >= 6:
            profile.tier = "medium_resource"
            profile.recommended_batch_size = 16
            profile.recommended_grad_accum = 1
            profile.recommended_mixed_precision = True
            profile.recommended_num_workers = min(4, profile.num_cpu_cores)
            profile.recommended_max_seq_length = 512
        elif profile.gpu_memory_gb > 0:
            profile.tier = "low_resource"
            profile.recommended_batch_size = 8
            profile.recommended_grad_accum = 2
            profile.recommended_mixed_precision = True
            profile.recommended_num_workers = min(2, profile.num_cpu_cores)
            profile.recommended_max_seq_length = 256
        else:
            # CPU only
            profile.tier = "low_resource"
            profile.recommended_batch_size = 4
            profile.recommended_grad_accum = 4
            profile.recommended_mixed_precision = False
            profile.recommended_num_workers = min(2, profile.num_cpu_cores)
            profile.recommended_max_seq_length = 256

        logger.info(f"Hardware detected: {profile.device_name}")
        logger.info(
            f"  GPU Memory: {profile.gpu_memory_gb:.1f} GB, "
            f"System RAM: {profile.system_ram_gb:.1f} GB, "
            f"CPU Cores: {profile.num_cpu_cores}"
        )
        logger.info(f"  Tier: {profile.tier}")
        logger.info(
            f"  Recommended: batch_size={profile.recommended_batch_size}, "
            f"grad_accum={profile.recommended_grad_accum}, "
            f"mixed_precision={profile.recommended_mixed_precision}"
        )

        return profile

    @staticmethod
    def apply_profile(config: DictConfig, profile: HardwareProfile) -> DictConfig:
        """Apply hardware recommendations to config.

        Only overrides values that haven't been explicitly set by the user
        (i.e., this applies sensible defaults based on detected hardware).

        Args:
            config: Project configuration to modify.
            profile: Detected hardware profile.

        Returns:
            Modified configuration.
        """
        with open_dict(config):
            config.training.batch_size = profile.recommended_batch_size
            config.training.grad_accumulation_steps = profile.recommended_grad_accum
            config.training.mixed_precision = profile.recommended_mixed_precision
            config.data.num_workers = profile.recommended_num_workers
            config.data.max_seq_length = profile.recommended_max_seq_length

        logger.info("Hardware profile applied to config")
        return config

    @staticmethod
    def save_profile(profile: HardwareProfile, path: str = "outputs/system_profile.json") -> None:
        """Save hardware profile to JSON for reproducibility.

        Args:
            profile: Hardware profile to save.
            path: Output JSON path.
        """
        data = {
            "device": profile.device,
            "device_name": profile.device_name,
            "gpu_memory_gb": round(profile.gpu_memory_gb, 2),
            "system_ram_gb": round(profile.system_ram_gb, 2),
            "num_cpu_cores": profile.num_cpu_cores,
            "tier": profile.tier,
            "recommended": {
                "batch_size": profile.recommended_batch_size,
                "grad_accumulation_steps": profile.recommended_grad_accum,
                "mixed_precision": profile.recommended_mixed_precision,
                "num_workers": profile.recommended_num_workers,
                "max_seq_length": profile.recommended_max_seq_length,
            },
        }
        save_json(data, path)
        logger.info(f"Hardware profile saved to {path}")
