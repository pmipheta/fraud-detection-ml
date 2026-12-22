"""Download the IEEE-CIS transaction table from the public Hugging Face mirror."""
from __future__ import annotations

import os
from pathlib import Path

from huggingface_hub import hf_hub_download

REPO = "aliceczr/ieee-fraud-detection"
FILENAME = "train_transaction.csv"


def main() -> int:
    root = Path(__file__).resolve().parents[1]
    target = root / "data" / "ieee" / FILENAME
    if target.exists() and target.stat().st_size > 600_000_000:
        print("already present", target.stat().st_size)
        return 0
    path = hf_hub_download(repo_id=REPO, filename=FILENAME, repo_type="dataset", local_dir=root / "data" / "ieee")
    print(path, os.path.getsize(path))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
