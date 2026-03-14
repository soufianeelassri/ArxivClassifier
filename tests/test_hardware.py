"""Tests for src.training.hardware — HardwareProfiler and HardwareProfile."""

from __future__ import annotations

from pathlib import Path

import pytest
from omegaconf import OmegaConf

from src.training.hardware import HardwareProfile, HardwareProfiler


class TestHardwareProfile:
    """Tests for the HardwareProfile dataclass."""

    def test_default_values(self) -> None:
        profile = HardwareProfile()
        assert profile.device == "cpu"
        assert profile.tier == "low_resource"
        assert profile.recommended_batch_size == 8
        assert profile.gpu_memory_gb == 0.0

    def test_custom_values(self) -> None:
        profile = HardwareProfile(
            device="cuda",
            device_name="NVIDIA A100",
            gpu_memory_gb=40.0,
            tier="high_resource",
        )
        assert profile.device == "cuda"
        assert profile.gpu_memory_gb == 40.0


class TestHardwareProfilerDetect:
    """Tests for hardware detection."""

    def test_detect_returns_profile(self) -> None:
        profile = HardwareProfiler.detect()
        assert isinstance(profile, HardwareProfile)

    def test_detect_sets_device(self) -> None:
        profile = HardwareProfiler.detect()
        assert profile.device in {"cpu", "cuda", "mps"}

    def test_detect_sets_ram(self) -> None:
        profile = HardwareProfiler.detect()
        assert profile.system_ram_gb > 0

    def test_detect_sets_cpu_cores(self) -> None:
        profile = HardwareProfiler.detect()
        assert profile.num_cpu_cores >= 1

    def test_detect_sets_valid_tier(self) -> None:
        profile = HardwareProfiler.detect()
        assert profile.tier in {"low_resource", "medium_resource", "high_resource"}

    def test_detect_recommendations_positive(self) -> None:
        profile = HardwareProfiler.detect()
        assert profile.recommended_batch_size > 0
        assert profile.recommended_grad_accum > 0
        assert profile.recommended_num_workers >= 0
        assert profile.recommended_max_seq_length > 0


class TestHardwareProfilerApply:
    """Tests for applying profile to config."""

    def test_apply_modifies_config(self) -> None:
        config = OmegaConf.create({
            "training": {
                "batch_size": 16,
                "grad_accumulation_steps": 1,
                "mixed_precision": True,
            },
            "data": {
                "num_workers": 4,
                "max_seq_length": 512,
            },
        })
        profile = HardwareProfile(
            recommended_batch_size=4,
            recommended_grad_accum=4,
            recommended_mixed_precision=False,
            recommended_num_workers=1,
            recommended_max_seq_length=256,
        )
        result = HardwareProfiler.apply_profile(config, profile)
        assert result.training.batch_size == 4
        assert result.training.grad_accumulation_steps == 4
        assert result.training.mixed_precision is False
        assert result.data.num_workers == 1
        assert result.data.max_seq_length == 256


class TestHardwareProfilerSave:
    """Tests for saving profile to JSON."""

    def test_save_creates_file(self, tmp_dir: Path) -> None:
        profile = HardwareProfiler.detect()
        path = str(tmp_dir / "system_profile.json")
        HardwareProfiler.save_profile(profile, path)
        assert Path(path).exists()

    def test_save_valid_json(self, tmp_dir: Path) -> None:
        profile = HardwareProfiler.detect()
        path = str(tmp_dir / "system_profile.json")
        HardwareProfiler.save_profile(profile, path)

        import json
        with open(path) as f:
            data = json.load(f)
        assert "device" in data
        assert "tier" in data
        assert "recommended" in data
        assert "batch_size" in data["recommended"]
