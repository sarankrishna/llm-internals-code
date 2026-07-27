"""
model_memory_footprint.py

Estimate how much memory a model's weights need at different numeric
precisions - the same back-of-envelope calculation you'd do before
deciding whether a model fits on a given GPU.

Usage:
    python model_memory_footprint.py --params 32
    python model_memory_footprint.py --params 32 --vram 24
"""

from __future__ import annotations

import argparse

# Bytes per parameter for storage formats used by common inference engines
# (Ollama, llama.cpp, vLLM, ...). Quantized formats are approximate: real
# GGUF quantization also stores small per-block scale factors, which add
# a few percent overhead not modeled here.
BYTES_PER_PARAM = {
    "fp32": 4.0,
    "fp16": 2.0,
    "bf16": 2.0,
    "int8": 1.0,
    "q6": 0.75,  # ~6 bits/parameter
    "q4": 0.5,  # ~4 bits/parameter
}


def footprint_gb(num_params_billion: float, bytes_per_param: float) -> float:
    return num_params_billion * 1e9 * bytes_per_param / 1e9


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--params",
        type=float,
        required=True,
        help="Model size in billions of parameters, e.g. 32 for a 32B model.",
    )
    parser.add_argument(
        "--vram",
        type=float,
        default=None,
        help="Optional: your GPU's VRAM in GB, to check which formats fit.",
    )
    args = parser.parse_args()

    print(f"Model size: {args.params}B parameters\n")
    header = f"{'Format':<8}{'Bytes/param':<14}{'Approx. size (GB)':<20}"
    if args.vram is not None:
        header += f"Fits in {args.vram:.0f} GB?"
    print(header)

    for fmt, bytes_per_param in BYTES_PER_PARAM.items():
        size_gb = footprint_gb(args.params, bytes_per_param)
        row = f"{fmt:<8}{bytes_per_param:<14}{size_gb:<20.1f}"
        if args.vram is not None:
            row += "yes" if size_gb <= args.vram else "no"
        print(row)


if __name__ == "__main__":
    main()
