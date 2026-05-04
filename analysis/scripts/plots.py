# plots.py
# -*- coding: utf-8 -*-

import argparse
from pathlib import Path
import math
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from pandas.api.types import CategoricalDtype

# The order used to group/sort the rows
PARAM_ORDER = ["n", "m", "X", "arrival_rate", "nb_f", "nb_e"]


def parse_args():
    p = argparse.ArgumentParser(description="Plot PPO vs best static rule (values and percentage).")
    p.add_argument("--in", dest="inp", required=True, help="Path to full_summary.csv")
    p.add_argument("--outdir", default=".", help="Output directory for PNGs")
    p.add_argument("--dpi", type=int, default=140, help="Output image DPI")
    p.add_argument(
        "--vertical-annotations",
        action="store_true",
        help="Rotate 'RCF=..., SCD=...' annotations vertically (90°) and split on two lines.",
    )
    return p.parse_args()


def combined_label(param, value):
    # Show clean integers on the x-axis (e.g., 50 instead of 50.0)
    if isinstance(value, float) and value.is_integer():
        value = int(value)
    return f"{param}={value}"


def main():
    args = parse_args()
    inp = Path(args.inp)
    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)

    # ---- Load & basic checks
    df = pd.read_csv(inp)
    required = {"param", "value", "RCF", "SCD", "PPO", "RuleBased"}
    missing = required - set(df.columns)
    if missing:
        raise SystemExit(f"Missing columns in {inp}: {missing}")

    # Cast value to numeric when possible
    df["value"] = pd.to_numeric(df["value"], errors="coerce")

    # Compute percentage delta (negative => PPO better)
    df["DeltaPct"] = np.where(
        df["RuleBased"] == 0,
        np.nan,
        ((df["PPO"] - df["RuleBased"]) / df["RuleBased"]) * 100.0,
    )

    # Sort by param (categorical order) then by value
    order = CategoricalDtype(categories=PARAM_ORDER, ordered=True)
    df["param"] = df["param"].astype(order)
    df = df.sort_values(["param", "value"]).reset_index(drop=True)

    # X axis
    x = np.arange(len(df))
    labels = [combined_label(row.param, row.value) for row in df.itertuples(index=False)]

    # Prepare annotation style
    is_vert = args.vertical_annotations
    def build_annot_text(row):
        return (f"RCF={row['RCF']}\nSCD={row['SCD']}") if is_vert else (f"RCF={row['RCF']}, SCD={row['SCD']}")
    rotation = 90 if is_vert else 0
    y_offset_points = 8  # tweak if you need more spacing

    # ------------------ FIGURE 1: Values (PPO vs Best Rule) ------------------
    plt.figure(figsize=(max(10, len(df) * 0.5), 6))
    plt.plot(x, df["PPO"].values, marker="o", label="PPO")
    plt.plot(x, df["RuleBased"].values, marker="s", label="Best Rule")

    # Annotate best static rules near the Best Rule point
    rb = df["RuleBased"].values
    if np.isfinite(rb).any():
        ymin = np.nanmin(rb)
        ymax = np.nanmax(rb)
        span = (ymax - ymin) if (ymax > ymin) else 1.0
    else:
        span = 1.0

    for i, row in df.iterrows():
        y = row["RuleBased"]
        if pd.notna(y) and not math.isinf(y):
            plt.annotate(
                build_annot_text(row),
                (x[i], y),
                xytext=(0, y_offset_points),  # small upward offset in points
                textcoords="offset points",
                ha="center",
                va="bottom",
                fontsize=8,
                rotation=rotation,
            )

    plt.xticks(x, labels, rotation=60, ha="right")
    plt.xlabel("Fixed parameter")
    plt.ylabel("Average tardiness cost")
    plt.legend()
    plt.grid(True, axis="y", alpha=0.3)
    out1 = outdir / "ppo_vs_rule_values.png"
    plt.tight_layout()
    plt.savefig(out1, dpi=args.dpi)
    plt.close()

    # ------------------ FIGURE 2: Percentage Delta ------------------
    plt.figure(figsize=(max(10, len(df) * 0.5), 6))
    plt.plot(
        x,
        df["DeltaPct"].values,
        marker="o",
        label="Delta% = 100 * (PPO - Best Rule) / Best Rule",
    )
    plt.axhline(0, linestyle="--")

    yvals = df["DeltaPct"].values
    finite = [v for v in yvals if isinstance(v, (int, float)) and np.isfinite(v)]
    span = (max(finite) - min(finite)) if finite and (max(finite) > min(finite)) else 1.0

    for i, row in df.iterrows():
        yp = row["DeltaPct"]
        if pd.isna(yp) or not np.isfinite(yp):
            continue
        plt.annotate(
            build_annot_text(row),
            (x[i], yp),
            xytext=(0, y_offset_points),
            textcoords="offset points",
            ha="center",
            va="bottom",
            fontsize=8,
            rotation=rotation,
        )

    plt.xticks(x, labels, rotation=60, ha="right")
    plt.xlabel("Fixed parameter")
    plt.ylabel("Delta %")
    plt.legend()
    plt.grid(True, axis="y", alpha=0.3)
    out2 = outdir / "ppo_vs_rule_delta_pct.png"
    plt.tight_layout()
    plt.savefig(out2, dpi=args.dpi)
    plt.close()

    print(f"Saved figures:\n - {out1}\n - {out2}")


if __name__ == "__main__":
    main()
