#!/usr/bin/env python3
from __future__ import annotations

import argparse
from pathlib import Path

from mppi.case_studies import run_case_studies


def main():
    parser = argparse.ArgumentParser(description="Run Gridworld case studies for policy VSMC.")
    parser.add_argument("--output-dir", type=str, default="outputs", help="Directory for JSON results.")
    parser.add_argument("--seed", type=int, default=0, help="Random seed.")
    args = parser.parse_args()

    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)

    results = run_case_studies(str(out), seed=args.seed)
    print(f"Wrote results to: {out / 'gridworld_case_studies.json'}")
    print("Case studies:", ", ".join(results.keys()))


if __name__ == "__main__":
    main()
