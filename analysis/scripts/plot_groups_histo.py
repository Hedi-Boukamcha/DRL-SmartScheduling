# plot_groups_histogram.py
# -*- coding: utf-8 -*-
"""
Histogramme 'PPO better' vs 'Rule better' avec regroupement paramétrable.
--regroup 1 : 8 sous-ensembles (m/X et n/Δt) AVEC REMISE
--regroup 2 : 16 sous-ensembles disjoints (n, m, X, Δt)
"""

import argparse
from pathlib import Path
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

# ---------- helpers communs ----------

def _norm_nb(x):
    if pd.isna(x):
        return "-"
    if isinstance(x, str) and x.strip().lower() in {"-", "dash", "_dash", ""}:
        return "-"
    try:
        return int(x)
    except Exception:
        return str(x).strip()

def load_metadata(meta_path: str) -> pd.DataFrame:
    meta = pd.read_csv(meta_path).copy()
    need = ["instance_id", "n", "m", "X", "arrival_rate", "nb_f", "nb_e", "start", "end"]
    missing = [c for c in need if c not in meta.columns]
    if missing:
        raise ValueError(f"Colonnes manquantes dans le metadata: {missing}")
    meta["nb_f"] = meta["nb_f"].apply(_norm_nb)
    meta["nb_e"] = meta["nb_e"].apply(_norm_nb)
    meta = meta[meta["nb_f"].isin([0, "-"]) & meta["nb_e"].isin([0, "-"])].copy()
    for col in ["instance_id", "n", "m", "X", "arrival_rate", "start", "end"]:
        meta[col] = pd.to_numeric(meta[col], errors="coerce")
    return meta[need]

def load_ppo_per_instance(ppo_dir: str) -> pd.DataFrame:
    p = Path(ppo_dir)
    dfs = []
    for f in p.glob("per_instance_scores_*.csv"):
        df = pd.read_csv(f)
        if not {"episode", "ppo_cost"}.issubset(df.columns):
            continue
        dfs.append(df[["episode", "ppo_cost"]].copy())
    if not dfs:
        raise RuntimeError("Aucun CSV valide trouvé dans --ppo_dir (colonnes 'episode' et 'ppo_cost' requises).")
    big = pd.concat(dfs, ignore_index=True)
    big = big.drop_duplicates(subset=["episode"], keep="first")
    big = big.rename(columns={"episode": "instance_id"})
    big["instance_id"] = pd.to_numeric(big["instance_id"], errors="coerce")
    return big

# ---------- définition des 8 groupes AVEC REMISE ----------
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

# ---------- définition des 16 groupes disjoints ----------
def bin_param_groups(n, m, X, arrival_rate):
    def bin_n(v):  return "n{50,80}" if v in (50, 80) else "n{100,120,150}"
    def bin_m(v):  return "m{3,4}"   if v in (3, 4)  else "m{6,8}"
    def bin_X(v):  return "X{3,4}"   if v in (3, 4)  else "X{6,8}"
    def bin_dt(v): return "Δt{25,35,45}" if v in (25, 35, 45) else "Δt{60,100}"
    return f"{bin_n(n)} | {bin_m(m)} | {bin_X(X)} | {bin_dt(arrival_rate)}"

def all_16_labels():
    labels = []
    for n_lbl in ["n{50,80}", "n{100,120,150}"]:
        for m_lbl in ["m{3,4}", "m{6,8}"]:
            for X_lbl in ["X{3,4}", "X{6,8}"]:
                for dt_lbl in ["Δt{25,35,45}", "Δt{60,100}"]:
                    labels.append(f"{n_lbl} | {m_lbl} | {X_lbl} | {dt_lbl}")
    return labels

def _pretty_label(lbl: str) -> str:
    parts = [s.strip() for s in lbl.split("|")]
    out = []
    for p in parts:
        if p.startswith("m{"):
            out.append("m ∈ {" + p[p.find("{")+1:p.rfind("}")] + "}")
        elif p.startswith("X{"):
            out.append("X ∈ {" + p[p.find("{")+1:p.rfind("}")] + "}")
        elif p.startswith("n{"):
            inside = p[p.find("{")+1:p.rfind("}")]
            if inside == "100,120,150":
                inside = "100,120,\n150"
            out.append("n ∈ {" + inside + "}")
        elif p.startswith("Δt{"):
            inside = p[p.find("{")+1:p.rfind("}")]
            if inside == "25,35,45":
                inside = "25,35,\n45"
            out.append("Δt ∈ {" + inside + "}")
        else:
            out.append(p)
    return "\n".join(out)

# ---------- main ----------

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ppo_dir", type=str, required=True)
    ap.add_argument("--rule_csv", type=str, required=True)
    ap.add_argument("--instances_meta", type=str, required=True)
    ap.add_argument("--out_png", type=str, required=True)
    ap.add_argument("--regroup", type=int, choices=[1,2], required=True,
                    help="1 = 8 subsets (m/X et n/Δt, avec remise). 2 = 16 subsets disjoints (n,m,X,Δt).")
    args = ap.parse_args()

    # 1) charger
    ppo_df  = load_ppo_per_instance(args.ppo_dir)
    rule_df = pd.read_csv(args.rule_csv).copy()
    meta_df = load_metadata(args.instances_meta)

    if not {"instance_id", "rule_cost"}.issubset(rule_df.columns):
        raise ValueError("Le CSV de règle doit contenir au moins: ['instance_id', 'rule_cost']")
    rule_df["instance_id"] = pd.to_numeric(rule_df["instance_id"], errors="coerce")

    # 2) jointure
    ppo_meta = ppo_df.merge(meta_df, on="instance_id", how="inner")
    full = ppo_meta.merge(rule_df[["instance_id", "rule_cost"]], on="instance_id", how="inner")

    # 3) diff
    full["diff_rule_minus_ppo"] = full["rule_cost"] - full["ppo_cost"]

    # 4) comptage par regroupement
    results = []
    labels_ordered = []
    if args.regroup == 1:
        # 8 groupes AVEC REMISE
        labels_ordered = [g["label"] for g in GROUP_DEFS_8]
        for g in GROUP_DEFS_8:
            if g["kind"] == "mx":
                sub = full[(full["m"].isin(g["m_set"])) & (full["X"].isin(g["x_set"]))]
            else:
                sub = full[(full["n"].isin(g["n_set"])) & (full["arrival_rate"].isin(g["dt_set"]))]

            d = sub["diff_rule_minus_ppo"]
            ppo_better  = int((d > 0).sum())   # PPO meilleur
            rule_better = int((d < 0).sum())   # Règle meilleure
            ties        = int((d == 0).sum())
            total_no_ties = ppo_better + rule_better

            results.append({
                "group": g["label"],
                "ppo_better": ppo_better,
                "rule_better": rule_better,
                "ties": ties,
                "total_no_ties": total_no_ties,
            })
    else:
        # 16 groupes disjoints
        full["group"] = full.apply(
            lambda r: bin_param_groups(int(r["n"]), int(r["m"]), int(r["X"]), int(r["arrival_rate"])),
            axis=1
        )
        labels_ordered = all_16_labels()
        for lbl in labels_ordered:
            sub = full[full["group"] == lbl]
            d = sub["diff_rule_minus_ppo"]
            ppo_better  = int((d > 0).sum())
            rule_better = int((d < 0).sum())
            ties        = int((d == 0).sum())
            total_no_ties = ppo_better + rule_better
            results.append({
                "group": lbl,
                "ppo_better": ppo_better,
                "rule_better": rule_better,
                "ties": ties,
                "total_no_ties": total_no_ties,
            })

    cnt_df = pd.DataFrame(results)

    # 5) plot
    x = np.arange(len(labels_ordered))
    width = 0.38
    fig_w, fig_h = (14, 6) if args.regroup == 1 else (20, 8)
    fig, ax = plt.subplots(figsize=(fig_w, fig_h))

    # ordonner selon labels_ordered
    cnt_df = cnt_df.set_index("group").loc[labels_ordered].reset_index()

    bars1 = ax.bar(x - width/2, cnt_df["ppo_better"], width, label="PPO better")
    bars2 = ax.bar(x + width/2, cnt_df["rule_better"], width, label="Rule better")

    # labels au-dessus
    for bars, col in [(bars1, "ppo_better"), (bars2, "rule_better")]:
        ymax = max(1, cnt_df[col].max())
        for rect, (_, row) in zip(bars, cnt_df.iterrows()):
            val = int(row[col])
            denom = int(row["total_no_ties"]) if int(row["total_no_ties"]) > 0 else 1
            pct = f"{(val / denom * 100):.0f}%"
            ax.text(
                rect.get_x() + rect.get_width() / 2,
                rect.get_height() + max(0.02 * ymax, 1),
                f"{val}\n({pct})",
                ha="center",
                va="bottom",
                fontsize=9,
            )

    ax.set_xticks(x)
    ax.set_xticklabels([_pretty_label(lbl) for lbl in labels_ordered],
                       rotation=0, ha="center", fontsize=9, fontweight="bold")
    ax.set_ylabel("Number of instances")
    ax.legend()
    if args.regroup == 2:
        ax.margins(y=0.15)
        plt.tight_layout(rect=[0, 0.05, 1, 1])
    else:
        plt.tight_layout()

    plt.savefig(args.out_png, dpi=180)
    print(f"Saved plot: {args.out_png}")

if __name__ == "__main__":
    main()
