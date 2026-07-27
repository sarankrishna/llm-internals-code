"""
compute_optimal_scaling.py

Check a model's training recipe against the Chinchilla compute-optimal
rule of thumb: roughly 20 training tokens per parameter (Hoffmann et
al., 2022). Real scaling laws fit a continuous curve across many
training runs; 20:1 is the widely-cited heuristic from that paper,
useful as a quick sanity check, not a precise law.

Usage:
    python compute_optimal_scaling.py --params 70 --tokens 1400
    python compute_optimal_scaling.py --params 175 --tokens 300
"""

from __future__ import annotations

import argparse

CHINCHILLA_RATIO = 20.0  # tokens per parameter, compute-optimal rule of thumb


def recommended_tokens_billion(params_billion: float) -> float:
    return params_billion * CHINCHILLA_RATIO


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--params", type=float, required=True,
        help="Model size in billions of parameters, e.g. 70 for a 70B model.",
    )
    parser.add_argument(
        "--tokens", type=float, required=True,
        help="Actual training tokens in billions, e.g. 1400 for 1.4T tokens.",
    )
    args = parser.parse_args()

    ratio = args.tokens / args.params
    recommended = recommended_tokens_billion(args.params)

    print(f"Model size: {args.params}B parameters")
    print(f"Actual training tokens: {args.tokens}B")
    print(f"Actual ratio: {ratio:.1f} tokens/parameter")
    print(f"Chinchilla compute-optimal recommendation: ~{recommended:.0f}B tokens (~{CHINCHILLA_RATIO:.0f} tokens/parameter)")

    if ratio < CHINCHILLA_RATIO * 0.5:
        print("-> Likely undertrained for its size relative to the compute-optimal rule of thumb.")
    elif ratio > CHINCHILLA_RATIO * 2:
        print("-> Trained well beyond compute-optimal - likely deliberate, to cheapen inference later.")
    else:
        print("-> Roughly in line with the compute-optimal rule of thumb.")


if __name__ == "__main__":
    main()
