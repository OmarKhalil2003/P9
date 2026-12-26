"""Fast resumable parallel downloader for HF Hub models (bypasses hf_xet stalls)."""

from __future__ import annotations

import os
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT_ROOT = ROOT / "checkpoints" / "hf_models"

MODELS = {
    "mbert": {
        "repo": "bert-base-multilingual-cased",
        "files": [
            "config.json",
            "tokenizer.json",
            "tokenizer_config.json",
            "vocab.txt",
            "model.safetensors",
        ],
    },
    "xlmr": {
        "repo": "xlm-roberta-base",
        "files": [
            "config.json",
            "sentencepiece.bpe.model",
            "tokenizer.json",
            "tokenizer_config.json",
            "model.safetensors",
        ],
    },
    "labse": {
        "repo": "sentence-transformers/LaBSE",
        "files": [
            "config.json",
            "config_sentence_transformers.json",
            "modules.json",
            "sentence_bert_config.json",
            "special_tokens_map.json",
            "tokenizer.json",
            "tokenizer_config.json",
            "vocab.txt",
            "1_Pooling/config.json",
            "2_Dense/config.json",
            "2_Dense/model.safetensors",
            "model.safetensors",
        ],
    },
}


def get_remote_size(url: str) -> int:
    res = subprocess.run(
        ["curl.exe", "-sIL", url],
        capture_output=True,
        text=True,
        check=False,
    )
    size = 0
    for line in res.stdout.splitlines():
        if line.lower().startswith("content-length:"):
            try:
                size = int(line.split(":", 1)[1].strip())
            except ValueError:
                pass
    return size


def download_small(url: str, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists() and dst.stat().st_size > 0:
        return
    subprocess.run(
        ["curl.exe", "-sSL", "--retry", "4", "--retry-delay", "2", "-o", str(dst), url],
        check=True,
    )


def download_segmented(url: str, dst: Path, total_size: int, n_parts: int = 4) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists() and dst.stat().st_size == total_size:
        print(f"  [Cached] {dst.name} ({total_size/1e6:.1f} MB)")
        return

    chunk = (total_size + n_parts - 1) // n_parts
    part_paths = [dst.with_suffix(dst.suffix + f".part{i}") for i in range(n_parts)]

    def _fetch_part(idx: int) -> None:
        start = idx * chunk
        end = min(total_size - 1, start + chunk - 1)
        expected = end - start + 1
        p = part_paths[idx]
        for attempt in range(1, 6):
            cur = p.stat().st_size if p.exists() else 0
            if cur == expected:
                return
            if cur > expected:
                p.unlink(missing_ok=True)
                cur = 0
            rng = f"{start + cur}-{end}"
            cmd = [
                "curl.exe",
                "-sSL",
                "--retry",
                "3",
                "--retry-delay",
                "2",
                "--connect-timeout",
                "20",
                "--speed-limit",
                "1024",
                "--speed-time",
                "25",
                "-r",
                rng,
                "-o",
                str(p),
                url,
            ]
            # Append if resuming a partial segment
            if cur > 0:
                tmp = p.with_suffix(p.suffix + ".add")
                cmd[-2] = str(tmp)
                subprocess.run(cmd, check=False)
                if tmp.exists():
                    with p.open("ab") as fout, tmp.open("rb") as fin:
                        fout.write(fin.read())
                    tmp.unlink(missing_ok=True)
            else:
                subprocess.run(cmd, check=False)
            if p.exists() and p.stat().st_size == expected:
                return
            time.sleep(2 * attempt)
        raise RuntimeError(f"Failed downloading part {idx} of {url}")

    t0 = time.time()
    print(f"  [Downloading] {dst.parent.name}/{dst.name} ({total_size/1e6:.1f} MB in {n_parts} parts)...")
    with ThreadPoolExecutor(max_workers=n_parts) as ex:
        futs = [ex.submit(_fetch_part, i) for i in range(n_parts)]
        for f in as_completed(futs):
            f.result()

    with dst.open("wb") as fout:
        for p in part_paths:
            with p.open("rb") as fin:
                while True:
                    buf = fin.read(4 * 1024 * 1024)
                    if not buf:
                        break
                    fout.write(buf)
            p.unlink(missing_ok=True)

    dt = time.time() - t0
    assert dst.stat().st_size == total_size, f"Size mismatch for {dst}"
    print(f"  [Done] {dst.parent.name}/{dst.name} in {dt:.1f}s ({(total_size/1e6)/max(dt,0.1):.2f} MB/s)")


def main() -> None:
    targets = sys.argv[1:] if len(sys.argv) > 1 else ["mbert", "xlmr", "labse"]
    for key in targets:
        spec = MODELS[key]
        repo = spec["repo"]
        model_dir = OUT_ROOT / key
        print(f"\n=== Fetching {key} ({repo}) -> {model_dir} ===")
        for fname in spec["files"]:
            url = f"https://huggingface.co/{repo}/resolve/main/{fname}"
            dst = model_dir / fname
            if fname == "model.safetensors":
                sz = get_remote_size(url)
                if sz <= 0:
                    raise RuntimeError(f"Could not get size for {url}")
                download_segmented(url, dst, sz, n_parts=4)
            else:
                download_small(url, dst)
        print(f"=== Ready: {key} ===")


if __name__ == "__main__":
    main()
