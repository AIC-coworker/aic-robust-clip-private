from __future__ import annotations

import platform
import sys
import time

import torch
import torchvision


def main() -> None:
    print(f"python_executable={sys.executable}")
    print(f"python_version={platform.python_version()}")
    print(f"torch={torch.__version__}")
    print(f"torchvision={torchvision.__version__}")
    print(f"cuda_build={torch.version.cuda}")
    print(f"cuda_available={torch.cuda.is_available()}")
    if not torch.cuda.is_available():
        raise SystemExit("CUDA is unavailable in the project environment")

    device = torch.device("cuda:0")
    print(f"gpu={torch.cuda.get_device_name(device)}")
    print(f"compute_capability={torch.cuda.get_device_capability(device)}")
    print(f"bf16_supported={torch.cuda.is_bf16_supported()}")

    torch.cuda.reset_peak_memory_stats(device)
    left = torch.randn((4096, 4096), device=device, dtype=torch.float16)
    right = torch.randn((4096, 4096), device=device, dtype=torch.float16)
    torch.cuda.synchronize(device)
    started = time.perf_counter()
    result = left @ right
    torch.cuda.synchronize(device)
    elapsed_ms = (time.perf_counter() - started) * 1000

    print(f"matmul_ms={elapsed_ms:.2f}")
    print(f"result_finite={bool(torch.isfinite(result).all())}")
    print(f"peak_vram_mib={torch.cuda.max_memory_allocated(device) / 2**20:.1f}")


if __name__ == "__main__":
    main()

