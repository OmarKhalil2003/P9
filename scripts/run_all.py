"""Run the entire Project 9 pipeline sequentially (low-GPU / CPU-safe)."""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    parser = argparse.ArgumentParser(description="Run all Project 9 pipeline stages")
    parser.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"])
    args = parser.parse_args()

    scripts = [
        ROOT / "scripts" / "01_prepare_data.py",
        ROOT / "scripts" / "02_run_alignment_and_baselines.py",
        ROOT / "scripts" / "03_run_pseudo_and_debiasing.py",
        ROOT / "scripts" / "04_run_error_analysis_and_figures.py",
    ]
    for s in scripts:
        print(f"\n{'=' * 72}\nRunning {s.name} (--device {args.device})\n{'=' * 72}")
        cmd = [sys.executable, str(s), "--device", args.device]
        res = subprocess.run(cmd, check=False)
        if res.returncode != 0:
            sys.exit(res.returncode)
    print("\nAll stages completed successfully!")


if __name__ == "__main__":
    main()
