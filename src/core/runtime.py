"""Unified compute runtime detection for Apple Silicon M4 Pro (MPS) and Google Colab (CUDA)."""

from __future__ import annotations

import importlib.util
import os
import platform
import sys
from dataclasses import asdict, dataclass
from typing import Any


@dataclass(frozen=True)
class RuntimeInfo:
    """Standardized hardware & PyTorch runtime profile across local M4 Pro and Colab GPUs."""

    environment: str  # "google_colab" | "local_macos" | "local_linux"
    is_colab: bool
    device: str  # "cuda" | "mps" | "cpu"
    accelerator_name: str
    vram_or_unified_gb: float | None
    cpu_cores: int
    amp_dtype: str  # "bfloat16" | "float16" | "float32"
    recommended_num_workers: int
    pin_memory: bool
    torch_installed: bool

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def is_running_in_colab() -> bool:
    """Detect whether execution is inside a Google Colab runtime (browser or VS Code kernel)."""
    return (
        "google.colab" in sys.modules
        or importlib.util.find_spec("google.colab") is not None
        or "COLAB_GPU" in os.environ
        or "COLAB_RELEASE_TAG" in os.environ
    )


def detect_runtime() -> RuntimeInfo:
    """Inspect active hardware and return optimal PyTorch device & DataLoader settings."""
    colab = is_running_in_colab()
    sys_name = platform.system().lower()
    env_name = "google_colab" if colab else (f"local_{'macos' if sys_name == 'darwin' else sys_name}")
    cpu_cores = os.cpu_count() or 2

    try:
        import torch  # type: ignore[import-not-found]

        torch_ok = True
    except ImportError:
        torch = None
        torch_ok = False

    if torch_ok and torch is not None and torch.cuda.is_available():
        name = str(torch.cuda.get_device_name(0))
        props = torch.cuda.get_device_properties(0)
        vram_gb = round(props.total_memory / (1024**3), 1)
        # L4 / A100 / H100 (compute capability >= 8.0) natively accelerate bfloat16; T4 uses float16
        amp_dtype = "bfloat16" if props.major >= 8 else "float16"
        return RuntimeInfo(
            environment=env_name,
            is_colab=colab,
            device="cuda",
            accelerator_name=name,
            vram_or_unified_gb=vram_gb,
            cpu_cores=cpu_cores,
            amp_dtype=amp_dtype,
            recommended_num_workers=min(4, max(2, cpu_cores // 2)),
            pin_memory=True,
            torch_installed=True,
        )

    if torch_ok and torch is not None and hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        mem_gb = _get_system_ram_gb()
        return RuntimeInfo(
            environment=env_name,
            is_colab=colab,
            device="mps",
            accelerator_name="Apple Silicon GPU (MPS)",
            vram_or_unified_gb=mem_gb,
            cpu_cores=cpu_cores,
            amp_dtype="float16",
            recommended_num_workers=0,  # Avoids macOS spawn overhead on small/medium local runs
            pin_memory=False,
            torch_installed=True,
        )

    return RuntimeInfo(
        environment=env_name,
        is_colab=colab,
        device="cpu",
        accelerator_name=platform.processor() or platform.machine(),
        vram_or_unified_gb=_get_system_ram_gb(),
        cpu_cores=cpu_cores,
        amp_dtype="float32",
        recommended_num_workers=0 if sys_name == "darwin" else min(4, max(0, cpu_cores // 2)),
        pin_memory=False,
        torch_installed=torch_ok,
    )


def _get_system_ram_gb() -> float | None:
    try:
        pages = os.sysconf("SC_PHYS_PAGES")
        page_size = os.sysconf("SC_PAGE_SIZE")
        if pages > 0 and page_size > 0:
            return round((pages * page_size) / (1024**3), 1)
    except (AttributeError, OSError, ValueError):
        pass
    return None
