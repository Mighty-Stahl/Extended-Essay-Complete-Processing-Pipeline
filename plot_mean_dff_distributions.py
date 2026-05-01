"""Plot per-worm mean ΔF/F distributions by sex for AVA and AVB.

Reads:
- meandFF.csv (default) with columns: sex, AVA_mean_dFF, AVB_mean_dFF

Writes (default in current directory):
- AVA_mean_dFF_by_sex.png
- AVB_mean_dFF_by_sex.png
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd


def _clean_numeric(series: pd.Series) -> np.ndarray:
    x = pd.to_numeric(series, errors="coerce").to_numpy(dtype=float)
    return x[np.isfinite(x)]


def _plot_one(
    *,
    title: str,
    y_label: str,
    group_labels: list[str],
    group_values: list[np.ndarray],
    group_colors: list[str],
    out_path: Path,
) -> None:
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(5.5, 4.2))

    positions = np.arange(1, len(group_labels) + 1)

    bp = ax.boxplot(
        group_values,
        positions=positions,
        widths=0.5,
        patch_artist=True,
        showfliers=False,
        boxprops={"facecolor": "white", "edgecolor": "black", "linewidth": 1.2},
        medianprops={"color": "black", "linewidth": 1.2},
        whiskerprops={"color": "black", "linewidth": 1.0},
        capprops={"color": "black", "linewidth": 1.0},
    )
    for box, color in zip(bp["boxes"], group_colors, strict=True):
        box.set_facecolor(color)
        box.set_alpha(0.35)
    rng = np.random.default_rng(0)
    for x_pos, values, color in zip(positions, group_values, group_colors, strict=True):
        if values.size == 0:
            continue
        jitter = rng.uniform(-0.12, 0.12, size=values.size)
        ax.scatter(
            np.full(values.size, x_pos) + jitter,
            values,
            s=18,
            alpha=0.85,
            color=color,
            linewidths=0,
        )

    ax.set_xticks(positions)
    ax.set_xticklabels(group_labels)
    ax.set_title(title)
    ax.set_ylabel(y_label)
    ax.grid(True, axis="y", linestyle=":", linewidth=0.8)

    fig.tight_layout()
    fig.savefig(out_path, dpi=300)
    plt.close(fig)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("csv", nargs="?", default="meandFF.csv", help="Path to meandFF.csv")
    ap.add_argument("--outdir", default=".", help="Output directory")
    args = ap.parse_args(argv)

    in_path = Path(args.csv)
    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(in_path)
    df["sex"] = df["sex"].astype(str).str.strip()
    sexes = ["Hermaphrodite", "Male"]
    sex_colors = {
        "Hermaphrodite": "tab:red",
        "Male": "tab:blue",
    }

    for neuron, col in [("AVA", "AVA_mean_dFF"), ("AVB", "AVB_mean_dFF")]:
        group_labels: list[str] = []
        group_values: list[np.ndarray] = []
        group_colors: list[str] = []

        for sex in sexes:
            sub = df[df["sex"].str.casefold() == sex.casefold()]
            group_labels.append(f"{sex}\n(n={len(sub)})")
            group_values.append(_clean_numeric(sub[col]))
            group_colors.append(sex_colors[sex])

        out_path = outdir / f"{neuron}_mean_dFF_by_sex.png"
        _plot_one(
            title=f"{neuron} mean ΔF/F by sex",
            y_label="Per-worm mean ΔF/F (0–15 s)",
            group_labels=group_labels,
            group_values=group_values,
            group_colors=group_colors,
            out_path=out_path,
        )

        print(f"Wrote {out_path}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
