# plot_seen_vs_unseen_nbe_nbf_two_figs.py
# -*- coding: utf-8 -*-
"""
Crée 4 images :
- nbe_* : boxplots + histogrammes
- nbf_* : boxplots + histogrammes

--regroup 1 : 8 sous-ensembles (m/X et n/Δt) AVEC REMISE
--regroup 2 : 16 sous-ensembles disjoints (n,m,X,Δt)

Usage:
  python plot_seen_vs_unseen_nbe_nbf_two_figs.py \
    --in_dir results_seen_vs_unseen \
    --out_prefix results_seen_vs_unseen/plots/all \
    --ncols 2 \
    --regroup 1
"""

import argparse
from pathlib import Path
import math
import re
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

# ----------------- Binning & helpers -----------------

def bin_param_groups(n, m, X, arrival_rate):
    def bin_n(v):  return "n{50,80}" if v in (50, 80) else "n{100,120,150}"
    def bin_m(v):  return "m{3,4}"   if v in (3, 4)  else "m{6,8}"
    def bin_X(v):  return "X{3,4}"   if v in (3, 4)  else "X{6,8}"
    def bin_dt(v): return "Δt{25,35,45}" if v in (25, 35, 45) else "Δt{60,100}"
    return f"{bin_n(n)} | {bin_m(m)} | {bin_X(X)} | {bin_dt(arrival_rate)}"

def ordered_group_labels_16():
    labels = []
    for n_lbl in ["n{50,80}", "n{100,120,150}"]:
        for m_lbl in ["m{3,4}", "m{6,8}"]:
            for X_lbl in ["X{3,4}", "X{6,8}"]:
                for dt_lbl in ["Δt{25,35,45}", "Δt{60,100}"]:
                    labels.append(f"{n_lbl} | {m_lbl} | {X_lbl} | {dt_lbl}")
    return labels  # 16 labels fixes

GROUP_DEFS_8 = [
    # 4 groupes m/X
    {"label": "m{3,4} | X{3,4}", "kind": "mx", "m_set": {3, 4}, "x_set": {3, 4}},
    {"label": "m{3,4} | X{6,8}", "kind": "mx", "m_set": {3, 4}, "x_set": {6, 8}},
    {"label": "m{6,8} | X{3,4}", "kind": "mx", "m_set": {6, 8}, "x_set": {3, 4}},
    {"label": "m{6,8} | X{6,8}", "kind": "mx", "m_set": {6, 8}, "x_set": {6, 8}},
    # 4 groupes n/Δt
    {"label": "n{50,80} | Δt{25,35,45}", "kind": "n_dt", "n_set": {50, 80}, "dt_set": {25, 35, 45}},
    {"label": "n{50,80} | Δt{60,100}", "kind": "n_dt", "n_set": {50, 80}, "dt_set": {60, 100}},
    {"label": "n{100,120,150} | Δt{25,35,45}", "kind": "n_dt", "n_set": {100, 120, 150}, "dt_set": {25, 35, 45}},
    {"label": "n{100,120,150} | Δt{60,100}", "kind": "n_dt", "n_set": {100, 120, 150}, "dt_set": {60, 100}},
]

def prepare_groups(df: pd.DataFrame):
    need_cols = {"m", "n_jobs", "n_modes", "arrival_rate"}
    missing = sorted(list(need_cols - set(df.columns)))
    if missing:
        raise ValueError(f"CSV manquant colonnes: {missing}")

    df = df.copy()
    df["m"]            = pd.to_numeric(df["m"], errors="coerce").astype("Int64")
    df["n_jobs"]       = pd.to_numeric(df["n_jobs"], errors="coerce").astype("Int64")
    df["n_modes"]      = pd.to_numeric(df["n_modes"], errors="coerce").astype("Int64")
    df["arrival_rate"] = pd.to_numeric(df["arrival_rate"], errors="coerce").round().astype("Int64")

    if "diff_seen_minus_unseen" not in df.columns:
        if {"seen_model_cost", "unseen_model_cost"}.issubset(df.columns):
            df["diff_seen_minus_unseen"] = df["seen_model_cost"] - df["unseen_model_cost"]
        else:
            raise ValueError("Besoin de diff_seen_minus_unseen ou (seen_model_cost, unseen_model_cost).")

    # étiquette 16-groupes
    df["group16"] = df.apply(
        lambda r: bin_param_groups(int(r["n_jobs"]), int(r["m"]), int(r["n_modes"]), int(r["arrival_rate"])),
        axis=1
    )
    return df

def build_groups_16(df_prepped: pd.DataFrame):
    labels = ordered_group_labels_16()
    by = df_prepped.groupby("group16")["diff_seen_minus_unseen"]
    groups = {g: by.get_group(g).dropna().values.tolist() if g in by.groups else [] for g in labels}
    return labels, groups

def build_groups_8(df_prepped: pd.DataFrame):
    labels = [g["label"] for g in GROUP_DEFS_8]
    groups = {}
    for g in GROUP_DEFS_8:
        if g["kind"] == "mx":
            sub = df_prepped[(df_prepped["m"].isin(g["m_set"])) & (df_prepped["n_modes"].isin(g["x_set"]))]
        else:
            sub = df_prepped[(df_prepped["n_jobs"].isin(g["n_set"])) & (df_prepped["arrival_rate"].isin(g["dt_set"]))]
        groups[g["label"]] = sub["diff_seen_minus_unseen"].dropna().values.tolist()
    return labels, groups

def draw_boxplots_on_ax(ax, groups: dict, labels_all, title: str = None, y_label=None):
    positions = np.arange(1, len(labels_all) + 1)
    colors = plt.cm.tab20.colors
    for i, (lbl, x) in enumerate(zip(labels_all, positions)):
        vals = groups.get(lbl, [])
        if not vals:
            continue
        vals2 = [-v for v in vals]   # on trace Unseen - Seen
        bp = ax.boxplot(vals2, positions=[x], widths=0.6, patch_artist=True)
        color = colors[i % len(colors)]
        for patch in bp['boxes']:
            patch.set_facecolor(color)
        for part in ('whiskers', 'caps'):
            for art in bp[part]:
                art.set_color(color)
        for median in bp['medians']:
            median.set_color("black")

    ax.axhline(0, color="gray", linestyle="--", linewidth=1)
    if title:   ax.set_title(title, fontsize=10)
    if y_label: ax.set_ylabel(y_label, fontsize=10)
    ax.set_xlim(0.5, len(labels_all) + 0.5)

def draw_hist_on_ax(ax, df: pd.DataFrame, labels_all, title: str = None, y_label=None, regroup: int = 2):
    rows = []
    if regroup == 2:
        # 16 groupes disjoints via group16
        for g, sub in df.groupby("group16"):
            d = sub["diff_seen_minus_unseen"].dropna()
            rows.append({"group": g, "seen_better": int((d < 0).sum()), "unseen_better": int((d > 0).sum())})
    else:
        # 8 groupes avec remise via critères
        for g in GROUP_DEFS_8:
            if g["kind"] == "mx":
                sub = df[(df["m"].isin(g["m_set"])) & (df["n_modes"].isin(g["x_set"]))]
            else:
                sub = df[(df["n_jobs"].isin(g["n_set"])) & (df["arrival_rate"].isin(g["dt_set"]))]

            d = sub["diff_seen_minus_unseen"].dropna()
            rows.append({"group": g["label"], "seen_better": int((d < 0).sum()), "unseen_better": int((d > 0).sum())})

    counts = pd.DataFrame(rows).set_index("group").reindex(labels_all).fillna(0)
    counts["seen_better"]   = counts["seen_better"].astype(int)
    counts["unseen_better"] = counts["unseen_better"].astype(int)
    counts["total_no_ties"] = counts["seen_better"] + counts["unseen_better"]

    x = np.arange(1, len(labels_all) + 1)
    width = 0.38
    b1 = ax.bar(x - width/2, counts["seen_better"],   width, label="Seen better")
    b2 = ax.bar(x + width/2, counts["unseen_better"], width, label="Unseen better")

    def _annotate(bars, col):
        ymax = max(1, counts[col].max())
        for rect, (_, row) in zip(bars, counts.iterrows()):
            val = int(row[col])
            denom = int(row["total_no_ties"])
            pct = (val / denom * 100.0) if denom > 0 else 0.0
            ax.text(
                rect.get_x() + rect.get_width()/2.0,
                rect.get_height() + max(0.02 * ymax, 3),
                f"{val}\n({pct:.0f}%)",
                ha="center", va="bottom", fontsize=9
            )

    _annotate(b1, "seen_better")
    _annotate(b2, "unseen_better")

    if title:   ax.set_title(title, fontsize=10)
    if y_label: ax.set_ylabel(y_label, fontsize=10)
    ax.set_xlim(0.5, len(labels_all) + 0.5)

# ----------------- Génération d'une figure grille 2 colonnes -----------------

NA_RE = re.compile(r"_(nbe|nbf)(\d)_")  # capte "_nbe3_" ou "_nbf2_"

def _make_panel_title(csv_path: Path) -> str:
    m = NA_RE.search(csv_path.name)
    if m:
        kind, idx = m.group(1), m.group(2)
        suffix = "nb_e" if kind == "nbe" else "nb_f"
        return f"{suffix} = {idx}               "
    return csv_path.stem

def make_grid_figure(files, out_path: Path, kind: str, ncols: int, suptitle: str,
                     regroup: int):
    """
    kind: 'box' ou 'hist'
    regroup: 1 => 8 groupes, 2 => 16 groupes
    """
    N = len(files)
    if N == 0:
        print(f"[INFO] Aucun fichier pour {out_path.name}, skip.")
        return

    ncols = max(1, ncols)
    nrows = math.ceil(N / ncols)

    fig, axes = plt.subplots(nrows=nrows, ncols=ncols,
                             figsize=(16, 3.8 * nrows),
                             sharex=True)
    if nrows == 1 and ncols == 1:
        axes = np.array([[axes]])
    elif nrows == 1:
        axes = np.array([axes])
    elif ncols == 1:
        axes = axes.reshape(-1, 1)

    legend_done = False

    for idx, csv_path in enumerate(files):
        r, c = divmod(idx, ncols)
        df = pd.read_csv(csv_path)
        if "instance_id" not in df.columns and "episode" in df.columns:
            df = df.rename(columns={"episode": "instance_id"})
        df_prepped = prepare_groups(df)

        title = _make_panel_title(csv_path)

        # construire labels + groupes selon regroup
        if regroup == 1:
            labels_all, groups = build_groups_8(df_prepped)
        else:
            labels_all, groups = build_groups_16(df_prepped)

        if kind == "box":
            draw_boxplots_on_ax(
                axes[r, c], groups, labels_all,
                title=title, y_label="Unseen - Seen" if c == 0 else None
            )
        else:  # hist
            draw_hist_on_ax(
                axes[r, c], df_prepped, labels_all,
                title=title, y_label="# instances" if c == 0 else None,
                regroup=regroup
            )
            if not legend_done:
                axes[r, c].legend(loc="upper right", fontsize=9)
                legend_done = True

    # supprimer axes vides
    for k in range(N, nrows * ncols):
        r, c = divmod(k, ncols)
        fig.delaxes(axes[r, c])

    # xticks jolis sur la dernière rangée
    for c in range(ncols):
        ax_bottom = axes[nrows - 1, c]
        if regroup == 1:
            labels_all = [g["label"] for g in GROUP_DEFS_8]
        else:
            labels_all = ordered_group_labels_16()
        positions = np.arange(1, len(labels_all) + 1)
        labels_pretty = [_pretty_label(lbl) for lbl in labels_all]
        ax_bottom.set_xticks(positions)
        ax_bottom.set_xticklabels(labels_pretty, rotation=0, ha="center",
                                  fontsize=9, fontweight="bold")

    for r in range(nrows - 1):
        for c in range(ncols):
            axes[r, c].tick_params(axis='x', which='both', labelbottom=False)

    if suptitle:
        fig.suptitle(suptitle, fontsize=12, y=0.995)
    fig.tight_layout(rect=[0, 0.08, 1, 0.98])

    fig.savefig(out_path, dpi=180)
    print(f"Saved: {out_path}")

# ----------------- Main -----------------
def _pretty_label(lbl: str) -> str:
    parts = [s.strip() for s in lbl.split("|")]

    def fmt_set(symbol: str, set_text: str) -> str:
        inside = set_text[set_text.find("{")+1 : set_text.rfind("}")]
        items = [t.strip() for t in inside.split(",")]
        if symbol == "n" and items == ["100", "120", "150"]:
            inside_fmt = f"{items[0]},\n{items[1]},{items[2]}"
        elif symbol == "Δt" and items == ["25", "35", "45"]:
            inside_fmt = f"{items[0]},\n{items[1]},{items[2]}"
        else:
            inside_fmt = ", ".join(items)
        return f"{symbol} ∈ {{{inside_fmt}}}"

    out = []
    for p in parts:
        if   p.startswith("n{"):   out.append(fmt_set("n", p))
        elif p.startswith("m{"):   out.append(fmt_set("m", p))
        elif p.startswith("X{"):   out.append(fmt_set("X", p))
        elif p.startswith("Δt{"):  out.append(fmt_set("Δt", p))
        else:                      out.append(p)
    return "\n".join(out)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--in_dir", type=str, required=True)
    ap.add_argument("--out_prefix", type=str, required=True)
    ap.add_argument("--ncols", type=int, default=2)
    ap.add_argument("--regroup", type=int, choices=[1,2], required=True,
                    help="1 = 8 subsets (m/X et n/Δt, avec remise). 2 = 16 subsets disjoints (n,m,X,Δt).")
    args = ap.parse_args()

    in_dir = Path(args.in_dir)
    out_prefix = Path(args.out_prefix)
    out_prefix.parent.mkdir(parents=True, exist_ok=True)

    # Séparer fichiers nbe* et nbf*
    all_files = sorted(in_dir.glob("per_instance_seen_vs_unseen_*.csv"))
    nbe_files = [f for f in all_files if "_nbe" in f.name]
    nbf_files = [f for f in all_files if "_nbf" in f.name]

    # NBE
    make_grid_figure(
        nbe_files,
        out_path=out_prefix.with_name(out_prefix.name + "_nbe_BOX8.png"),
        kind="box", ncols=args.ncols, suptitle="", regroup=args.regroup
    )
    make_grid_figure(
        nbe_files,
        out_path=out_prefix.with_name(out_prefix.name + "_nbe_HIST8.png"),
        kind="hist", ncols=args.ncols, suptitle="", regroup=args.regroup
    )

    # NBF
    make_grid_figure(
        nbf_files,
        out_path=out_prefix.with_name(out_prefix.name + "_nbf_BOX8.png"),
        kind="box", ncols=args.ncols, suptitle="", regroup=args.regroup
    )
    make_grid_figure(
        nbf_files,
        out_path=out_prefix.with_name(out_prefix.name + "_nbf_HIST8.png"),
        kind="hist", ncols=args.ncols, suptitle="", regroup=args.regroup
    )

if __name__ == "__main__":
    main()
