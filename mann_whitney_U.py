#!/usr/bin/env python3
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

try:
    from scipy.stats import mannwhitneyu
except Exception as e:
    raise SystemExit(
        "SciPy is required. Install with `pip install scipy` (or conda install scipy)."
    ) from e


def clean_numeric(series: pd.Series) -> np.ndarray:
    x = pd.to_numeric(series, errors="coerce").to_numpy(dtype=float)
    return x[np.isfinite(x)]


def rank_biserial_from_u(u: float, n1: int, n2: int) -> float:
    return (2.0 * u) / (n1 * n2) - 1.0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("csv", nargs="?", default="meandFF.csv", help="Path to meandFF.csv")
    ap.add_argument("--group1", default="Male", help="Group 1 label (default: Male)")
    ap.add_argument("--group2", default="Hermaphrodite", help="Group 2 label (default: Hermaphrodite)")
    ap.add_argument(
        "--alternative",
        default="two-sided",
        choices=["two-sided", "less", "greater"],
        help="MWU alternative hypothesis (default: two-sided)",
    )
    ap.add_argument("--no-bonferroni", action="store_true", help="Disable Bonferroni p adjustment")
    args = ap.parse_args()

    csv_path = Path(args.csv)
    if not csv_path.exists():
        print(f"ERROR: file not found: {csv_path}", file=sys.stderr)
        return 2

    df = pd.read_csv(csv_path)
    required = {"sex", "AVA_mean_dFF", "AVB_mean_dFF"}
    missing = sorted(required - set(df.columns))
    if missing:
        print(f"ERROR: missing columns: {', '.join(missing)}", file=sys.stderr)
        return 2

    df["sex"] = df["sex"].astype(str).str.strip()
    g1 = df[df["sex"].str.casefold() == args.group1.casefold()]
    g2 = df[df["sex"].str.casefold() == args.group2.casefold()]

    print(f"Input: {csv_path} (rows={len(df)})")
    print(f"Group1={args.group1} n={len(g1)}; Group2={args.group2} n={len(g2)}")
    if len(g1) == 0 or len(g2) == 0:
        print("ERROR: one group has zero rows (check sex labels in CSV).", file=sys.stderr)
        return 2

    tests = [("AVA_mean_dFF", "AVA mean ΔF/F"), ("AVB_mean_dFF", "AVB mean ΔF/F")]
    pvals: list[tuple[str, float]] = []

    for col, label in tests:
        x = clean_numeric(g1[col])
        y = clean_numeric(g2[col])
        n1, n2 = len(x), len(y)

        print(f"\n{label} ({args.group1} vs {args.group2})")
        print(f"  {args.group1}: n={n1}, median={np.median(x):.6g}, mean={np.mean(x):.6g}")
        print(f"  {args.group2}: n={n2}, median={np.median(y):.6g}, mean={np.mean(y):.6g}")

        u, p = mannwhitneyu(x, y, alternative=args.alternative, method="auto")
        r = rank_biserial_from_u(float(u), n1, n2)

        print(f"  Mann–Whitney U: U={u:.6g}, p={p:.6g} (alternative={args.alternative})")
        print(f"  Effect size (rank-biserial r): r={r:.6g} (positive => {args.group1} higher)")
        pvals.append((label, float(p)))

    if (not args.no_bonferroni) and len(pvals) == 2:
        print("\nBonferroni correction (m=2 tests):")
        for label, p in pvals:
            print(f"  {label}: p_adj={min(p * 2.0, 1.0):.6g}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
