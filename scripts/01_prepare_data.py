"""Stage 1: Download/curate FakeHealth and translate target splits to Swahili."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from cross_lingual_health.config import PROCESSED_DATA_DIR, ProjectConfig, resolve_device, set_seed
from cross_lingual_health.data.fakehealth_loader import FakeHealthCurator
from cross_lingual_health.data.translator import SwahiliTranslator


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare FakeHealth EN + Swahili target splits")
    parser.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"])
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--force-translate", action="store_true")
    args = parser.parse_args()

    cfg = ProjectConfig()
    set_seed(cfg.split_seed)
    device = resolve_device(args.device)
    print(f"[Stage 1] Running on device: {device}")

    curator = FakeHealthCurator(config=cfg)
    df = curator.load_curated_dataframe()
    _, data_manifest = curator.create_disjoint_splits(df)
    print("[Stage 1] Dataset manifest:")
    print(json.dumps(data_manifest["splits"], indent=2))

    translator = SwahiliTranslator(device=device, batch_size=args.batch_size)
    trans_manifest = translator.translate_splits(
        processed_dir=PROCESSED_DATA_DIR, force=args.force_translate
    )
    print("[Stage 1] Translation manifest:")
    print(json.dumps(trans_manifest, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
