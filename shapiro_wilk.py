"""Run Shapiro–Wilk normality tests on per-worm mean ΔF/F values.

Applies Shapiro–Wilk to:
- AVA mean ΔF/F (per sex)
- AVB mean ΔF/F (per sex)

Input
- meandFF.csv produced by process DFF.py (default: ./meandFF.csv)
    Expected columns: filename, sex, AVA_mean_dFF, AVB_mean_dFF

Output
- Prints results to stdout
- Optionally writes a CSV summary (see --out)

Run
- python shapiro_wilk.py
- python shapiro_wilk.py meandFF.csv
- python shapiro_wilk.py meandFF.csv --out shapiro_wilk_results.csv
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

try:
    from scipy.stats import shapiro
except Exception as e:
    raise SystemExit(
        "SciPy is required for Shapiro–Wilk. Install with `pip install scipy` (or conda)."
    ) from e


def _as_clean_float_array(series: pd.Series) -> np.ndarray:
    vals = pd.to_numeric(series, errors="coerce").to_numpy(dtype=float)
    return vals[np.isfinite(vals)]


def _run_shapiro(values: np.ndarray) -> tuple[float, float, float, float, int] | None:
    n = int(values.size)
    if n < 3:
        return None

    stat, p = shapiro(values)
    mean = float(np.mean(values))
    std = float(np.std(values, ddof=1)) if n > 1 else float("nan")
    return float(stat), float(p), mean, std, n


def main(argv: list[str]) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("csv", nargs="?", default="meandFF.csv", help="Path to meandFF.csv")
    ap.add_argument(
        "--out",
        default=None,
        help="Optional output CSV path (e.g., shapiro_wilk_results.csv)",
    )
    args = ap.parse_args(argv[1:])

    csv_path = Path(args.csv)
    if not csv_path.exists():
        print(f"ERROR: CSV not found: {csv_path}", file=sys.stderr)
        return 2

    df = pd.read_csv(csv_path)
    required_cols = {"sex", "AVA_mean_dFF", "AVB_mean_dFF"}
    missing = sorted(required_cols - set(df.columns))
    if missing:
        print(
            f"ERROR: Missing column(s) in {csv_path.name}: {', '.join(missing)}",
            file=sys.stderr,
        )
        return 2

    df["sex"] = df["sex"].astype(str).str.strip()

    print(f"Input: {csv_path} (rows={len(df)})")

    rows: list[dict[str, object]] = []

    for sex in ["Hermaphrodite", "Male"]:
        sub = df[df["sex"].str.casefold() == sex.casefold()]
        if sub.empty:
            print(f"\nSex: {sex} (no rows)")
            continue

        ava = _as_clean_float_array(sub["AVA_mean_dFF"])
        avb = _as_clean_float_array(sub["AVB_mean_dFF"])

        print(f"\nSex: {sex}")

        for neuron, values in [("AVA", ava), ("AVB", avb)]:
            result = _run_shapiro(values)
            if result is None:
                n = int(values.size)
                print(f"  {neuron} mean ΔF/F: n={n} (need n>=3 for Shapiro–Wilk)")
                continue

            stat, p, mean, sd, n = result
            print(
                f"  {neuron} mean ΔF/F: n={n}, mean={mean:.6g}, sd={sd:.6g}, "
                f"W={stat:.6g}, p={p:.6g}"
            )
            rows.append(
                {
                    "neuron": neuron,
                    "sex": sex,
                    "n": n,
                    "mean_dff": mean,
                    "sd_dff": sd,
                    "W": stat,
                    "p_value": p,
                    "normal_p_gt_0_05": bool(p > 0.05),
                }
            )

    if args.out is not None:
        out_path = Path(args.out)
        out_df = pd.DataFrame(
            rows,
            columns=[
                "neuron",
                "sex",
                "n",
                "mean_dff",
                "sd_dff",
                "W",
                "p_value",
                "normal_p_gt_0_05",
            ],
        )
        out_df.to_csv(out_path, index=False)
        print(f"\nWrote {out_path} (rows={len(out_df)})")

    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
