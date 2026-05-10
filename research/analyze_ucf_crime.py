#!/usr/bin/env python3
"""
UCF-Crime (or any CSV manifest) class distribution helper.

CSV format (header required):
  path,label

Example:
  /data/UCF-Crime/Assault/xxx.mp4,Assault

Outputs:
  - prints counts + imbalance metrics
  - saves research/figures/class_distribution.png (if matplotlib available)
"""

from __future__ import annotations

import argparse
import csv
from collections import Counter
from pathlib import Path


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--csv", required=True, help="CSV with columns path,label")
    p.add_argument("--out-dir", default=str(Path(__file__).resolve().parent / "figures"))
    args = p.parse_args()

    rows = []
    with open(args.csv, newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for r in reader:
            rows.append(r.get("label", "").strip())

    counts = Counter([x for x in rows if x])
    total = sum(counts.values())
    if total == 0:
        raise SystemExit("No labels found — check CSV columns (expected 'label').")

    max_c = max(counts.values())
    min_c = min(counts.values())
    imbalance = max_c / max(min_c, 1)

    print(f"samples={total} classes={len(counts)} imbalance_ratio(max/min)={imbalance:.3f}")
    for lab, c in counts.most_common():
        print(f"  {lab}: {c} ({100.0 * c / total:.2f}%)")

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    try:
        import matplotlib.pyplot as plt

        labels = [k for k, _ in counts.most_common()]
        vals = [counts[k] for k in labels]
        plt.figure(figsize=(12, 6))
        plt.bar(labels, vals)
        plt.xticks(rotation=60, ha="right")
        plt.ylabel("count")
        plt.title("Class distribution")
        plt.tight_layout()
        plt.savefig(out_dir / "class_distribution.png", dpi=160)
        print(f"wrote {out_dir / 'class_distribution.png'}")
    except Exception as e:
        print(f"(matplotlib skipped: {e})")


if __name__ == "__main__":
    main()
