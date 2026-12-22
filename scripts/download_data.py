"""Download the public ULB credit-card fraud dataset (150 MB CSV)."""
from __future__ import annotations

from pathlib import Path

import httpx

URL = "https://storage.googleapis.com/download.tensorflow.org/data/creditcard.csv"
ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "data" / "raw" / "creditcard.csv"

def main() -> int:
    OUT.parent.mkdir(parents=True, exist_ok=True)
    if OUT.exists() and OUT.stat().st_size > 100_000_000:
        print("already present", OUT.stat().st_size)
        return 0
    tmp = OUT.with_suffix(".csv.part")
    with httpx.stream("GET", URL, timeout=120.0, follow_redirects=True) as response:
        response.raise_for_status()
        total = int(response.headers.get("content-length", 0))
        with tmp.open("wb") as fh:
            for chunk in response.iter_bytes(chunk_size=1024 * 1024):
                fh.write(chunk)
    tmp.replace(OUT)
    print("downloaded", OUT, OUT.stat().st_size, "expected", total)
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
