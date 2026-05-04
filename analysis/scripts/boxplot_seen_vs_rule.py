# boxplot_per_type_8groups_rule_minus_seen.py
# -*- coding: utf-8 -*-

import argparse
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# ---------------------------------------------------------------------------
# 1) Définition des groupes
# ---------------------------------------------------------------------------

GROUP_DEFS_8 = [
    {"label": "m{3,4} | X{3,4}", "kind": "mx",   "m_set": {3, 4},        "x_set": {3, 4}},
    {"label": "m{3,4} | X{6,8}", "kind": "mx",   "m_set": {3, 4},        "x_set": {6, 8}},
    {"label": "m{6,8} | X{3,4}", "kind": "mx",   "m_set": {6, 8},        "x_set": {3, 4}},
    {"label": "m{6,8} | X{6,8}", "kind": "mx",   "m_set": {6, 8},        "x_set": {6, 8}},
    {"label": "n{50,80} | Δt{25,35,45}",       "kind": "n_dt", "n_set": {50, 80},        "dt_set": {25, 35, 45}},
    {"label": "n{50,80} | Δt{60,100}",         "kind": "n_dt", "n_set": {50, 80},        "dt_set": {60, 100}},
    {"label": "n{100,120,150} | Δt{25,35,45}", "kind": "n_dt", "n_set": {100, 120, 150}, "dt_set": {25, 35, 45}},
    {"label": "n{100,120,150} | Δt{60,100}",   "kind": "n_dt", "n_set": {100, 120, 150}, "dt_set": {60, 100}},
]

def ordered_group_labels_8():
    return [g["label"] for g in GROUP_DEFS_8]

def bin_param_groups_16(n, m, X, arrival_rate):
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
    return labels

# ---------------------------------------------------------------------------
# 2) Helpers d’affichage
# ---------------------------------------------------------------------------
def pretty_label(lbl: str) -> str:
    """
    Gère automatiquement 8 groupes (2 parties m/X ou n/Δt) et 16 groupes (4 parties n,m,X,Δt).
    Ajoute '∈' et fait un léger wrap pour {100,120,150} et {25,35,45}.
    """
    parts = [s.strip() for s in lbl.split("|")]
    out_lines = []
    for p in parts:
        if p.startswith("n{"):
            inside = p[p.find("{")+1:p.rfind("}")]
            if inside.replace(" ", "") == "100,120,150":
                out_lines.append("n ∈ {100,120,\n150}")
            else:
                out_lines.append(f"n ∈ {{{inside}}}")
        elif p.startswith("m{"):
            inside = p[p.find("{")+1:p.rfind("}")]
            out_lines.append(f"m ∈ {{{inside}}}")
        elif p.startswith("X{"):
            inside = p[p.find("{")+1:p.rfind("}")]
            out_lines.append(f"X ∈ {{{inside}}}")
        elif p.startswith("Δt{"):
            inside = p[p.find("{")+1:p.rfind("}")]
            if inside.replace(" ", "") == "25,35,45":
                out_lines.append("Δt ∈ {25,35,\n45}")
            else:
                out_lines.append(f"Δt ∈ {{{inside}}}")
        else:
            out_lines.append(p)
    return "\n".join(out_lines)

# ---------------------------------------------------------------------------
# 3) Préparation du DataFrame
# ---------------------------------------------------------------------------
def prepare_df(df: pd.DataFrame) -> pd.DataFrame:
    """
    - convertit m, n_jobs, n_modes, arrival_rate
    - calcule diff = best_rule_cost - seen_model_cost (rule − seen)
    """
    df = df.copy()
    for col in ["m", "n_jobs", "n_modes", "arrival_rate", "best_rule_cost", "seen_model_cost", "instance_id", "type"]:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="ignore")
    df["m"] = pd.to_numeric(df["m"], errors="coerce")
    df["n_jobs"] = pd.to_numeric(df["n_jobs"], errors="coerce")
    df["n_modes"] = pd.to_numeric(df["n_modes"], errors="coerce")
    df["arrival_rate"] = pd.to_numeric(df["arrival_rate"], errors="coerce").round()
    df["best_rule_cost"] = pd.to_numeric(df["best_rule_cost"], errors="coerce")
    df["seen_model_cost"] = pd.to_numeric(df["seen_model_cost"], errors="coerce")
    df = df.dropna(subset=["m", "n_jobs", "n_modes", "arrival_rate"])
    df["diff"] = df["best_rule_cost"] - df["seen_model_cost"]
    return df

# ---------------------------------------------------------------------------
# 4) Récupérer les valeurs d’un type donné (8 ou 16 groupes)
# ---------------------------------------------------------------------------
def collect_groups_for_type(df_type: pd.DataFrame, regroup: int, labels_ordered):
    """
    Retourne une liste d'arrays alignée sur labels_ordered.
    - regroup=1 (8 groupes) : filtres 'avec remise' sur m/X et n/Δt
    - regroup=2 (16 groupes) : groupes disjoints sur n, m, X, Δt
    """
    data = []
    if regroup == 1:
        for g in GROUP_DEFS_8:
            if g["kind"] == "mx":
                sub = df_type[(df_type["m"].isin(g["m_set"])) & (df_type["n_modes"].isin(g["x_set"]))]
            else:
                sub = df_type[(df_type["n_jobs"].isin(g["n_set"])) & (df_type["arrival_rate"].isin(g["dt_set"]))]
            data.append(sub["diff"].dropna().values)
    else:
        # 16 groupes: disjoints
        # on étiquette d'abord chaque ligne
        df_t = df_type.copy()
        df_t["group"] = df_t.apply(
            lambda r: bin_param_groups_16(int(r["n_jobs"]), int(r["m"]), int(r["n_modes"]), int(r["arrival_rate"])),
            axis=1
        )
        for lbl in labels_ordered:
            vals = df_t.loc[df_t["group"] == lbl, "diff"].dropna().values
            data.append(vals)
    return data

# ---------------------------------------------------------------------------
# 5) Plot colonne (4 sousplots) pour une famille de types
# ---------------------------------------------------------------------------
def plot_column_4(df: pd.DataFrame, types, title, out_png: Path, regroup: int):
    labels_all = ordered_group_labels_8() if regroup == 1 else ordered_group_labels_16()
    colors = list(plt.cm.tab20.colors)

    fig, axes = plt.subplots(nrows=4, ncols=1, figsize=(14, 12 if regroup == 1 else 14), sharex=True)
    axes = np.atleast_1d(axes)
    positions = np.arange(1, len(labels_all) + 1)

    for i, t in enumerate(types):
        df_t = df[df["type"].astype(str).str.lower() == t.lower()]
        data_groups = collect_groups_for_type(df_t, regroup=regroup, labels_ordered=labels_all)

        ax = axes[i]
        ax.axhline(0.0, linewidth=1, color="gray", linestyle="--")
        for pos, vals in enumerate(data_groups, start=1):
            if vals.size == 0:
                continue
            bp = ax.boxplot(
                vals,
                positions=[pos],
                widths=0.6,
                showfliers=False,     # on masque les outliers (comme demandé globalement)
                patch_artist=True
            )
            col = colors[(pos - 1) % len(colors)]
            for patch in bp['boxes']:
                patch.set_facecolor(col)
                patch.set_edgecolor(col)
                patch.set_alpha(0.9)
            for whisk in bp['whiskers']:
                whisk.set_color(col)
            for cap in bp['caps']:
                cap.set_color(col)
            for med in bp['medians']:
                med.set_color("black")
                med.set_linewidth(1.6)

        ax.set_xlim(0.5, len(labels_all) + 0.5)
        ax.set_ylabel("rule − seen")
        ax.set_title(t)

    # xlabels seulement sur le dernier
    axes[-1].set_xticks(positions)
    axes[-1].set_xticklabels(
        [pretty_label(lbl) for lbl in labels_all],
        rotation=0,
        ha="center",
        fontsize=9
    )
    for ax in axes[:-1]:
        ax.tick_params(axis='x', which='both', labelbottom=False)

    fig.suptitle(title, fontsize=12, y=0.995)
    fig.tight_layout(rect=[0, 0.04, 1, 0.98])
    fig.savefig(out_png, dpi=200)
    plt.close(fig)
    print(f"Saved: {out_png}")

# ---------------------------------------------------------------------------
# 6) main
# ---------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", required=True, type=Path,
                    help="CSV per-instance: type, m, n_jobs, n_modes, arrival_rate, best_rule_cost, seen_model_cost")
    ap.add_argument("--out-nbe", default="box_nbe_rule_minus_seen.png", type=Path)
    ap.add_argument("--out-nbf", default="box_nbf_rule_minus_seen.png", type=Path)
    ap.add_argument("--regroup", type=int, choices=[1, 2], default=1,
                    help="1=8 groupes (m/X et n/Δt, avec remise). 2=16 groupes (n,m,X,Δt), disjoints.")
    args = ap.parse_args()

    df = pd.read_csv(args.csv)
    df = prepare_df(df)

    nbe_types = ["nbe1", "nbe2", "nbe3", "nbe4"]
    nbf_types = ["nbf1", "nbf2", "nbf3", "nbf4"]

    title_nbe = f"NBE — rule − seen ({'8' if args.regroup==1 else '16'} groups)"
    title_nbf = f"NBF — rule − seen ({'8' if args.regroup==1 else '16'} groups)"

    plot_column_4(df, nbe_types, title_nbe, args.out_nbe, regroup=args.regroup)
    plot_column_4(df, nbf_types, title_nbf, args.out_nbf, regroup=args.regroup)

if __name__ == "__main__":
    main()
