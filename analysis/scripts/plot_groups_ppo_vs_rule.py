# plot_groups_ppo_vs_rule.py
# -*- coding: utf-8 -*-
"""
Fusionne: PPO per-instance (dossier), coût règle (CSV script 1), metadata (sans déroulage).
Filtre nb_f ∈ {0, '-'} et nb_e ∈ {0, '-'}.

Regroupement paramétrable:
  --regroup 1 : 8 groupes AVEC REMISE (4 groupes m/X + 4 groupes n/Δt)
  --regroup 2 : 16 groupes disjoints (n, m, X, Δt)

Trace un boxplot par groupe (showfliers=False).

Usage:
  python plot_groups_ppo_vs_rule.py \
    --ppo_dir per_instance_scores_folder_PPO_generic_vs_rule \
    --rule_csv rule_costs_A2_A2.csv \
    --instances_meta new_instances/instances_test_for_generic_model_per_type_all_n_m_X_arrival_rate_nb_f_nb_e_metadata.csv \
    --out_png ppo_vs_A2A2_groups.png \
    --regroup 1
"""

import argparse
from pathlib import Path
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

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
    """
    Lit le metadata tel quel (AUCUN déroulage). Jointure par 'instance_id'.
    Filtre nb_f ∈ {0, '-'} et nb_e ∈ {0, '-'}.
    Conserve aussi les colonnes 'start' et 'end'.
    Colonnes requises: instance_id, n, m, X, arrival_rate, nb_f, nb_e, start, end
    """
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
    """
    Concatène tous les per_instance_scores_*.csv, conserve colonnes: episode, ppo_cost.
    Supprime les doublons d'episode (garde le premier) et renomme en instance_id.
    """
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

# ---------------- 16-groupes helpers ----------------
def bin_param_groups(n, m, X, arrival_rate):
    def bin_n(v):  return "n{50,80}" if v in (50, 80) else "n{100,120,150}"
    def bin_m(v):  return "m{3,4}"   if v in (3, 4)  else "m{6,8}"
    def bin_X(v):  return "X{3,4}"   if v in (3, 4)  else "X{6,8}"
    def bin_dt(v): return "Δt{25,35,45}" if v in (25, 35, 45) else "Δt{60,100}"
    return f"{bin_n(n)} | {bin_m(m)} | {bin_X(X)} | {bin_dt(arrival_rate)}"

def enforce_group_order(labels):
    n_order  = ["n{50,80}", "n{100,120,150}"]
    m_order  = ["m{3,4}", "m{6,8}"]
    X_order  = ["X{3,4}", "X{6,8}"]
    dt_order = ["Δt{25,35,45}", "Δt{60,100}"]
    def key(lbl):
        n, m, X, dt = [s.strip() for s in lbl.split("|")]
        return (n_order.index(n), m_order.index(m), X_order.index(X), dt_order.index(dt))
    return sorted(labels, key=key)

def labels_16():
    labs = []
    for n in ["n{50,80}", "n{100,120,150}"]:
        for m in ["m{3,4}", "m{6,8}"]:
            for X in ["X{3,4}", "X{6,8}"]:
                for dt in ["Δt{25,35,45}", "Δt{60,100}"]:
                    labs.append(f"{n} | {m} | {X} | {dt}")
    return enforce_group_order(labs)

# ---------------- 8-groupes (avec remise) ----------------
GROUP_DEFS_8 = [
    # 4 groupes m/X
    {"label": "m{3,4} | X{3,4}", "kind": "mx",   "m_set": {3, 4},        "x_set": {3, 4}},
    {"label": "m{3,4} | X{6,8}", "kind": "mx",   "m_set": {3, 4},        "x_set": {6, 8}},
    {"label": "m{6,8} | X{3,4}", "kind": "mx",   "m_set": {6, 8},        "x_set": {3, 4}},
    {"label": "m{6,8} | X{6,8}", "kind": "mx",   "m_set": {6, 8},        "x_set": {6, 8}},
    # 4 groupes n/Δt
    {"label": "n{50,80} | Δt{25,35,45}",       "kind": "n_dt", "n_set": {50, 80},        "dt_set": {25, 35, 45}},
    {"label": "n{50,80} | Δt{60,100}",         "kind": "n_dt", "n_set": {50, 80},        "dt_set": {60, 100}},
    {"label": "n{100,120,150} | Δt{25,35,45}", "kind": "n_dt", "n_set": {100, 120, 150}, "dt_set": {25, 35, 45}},
    {"label": "n{100,120,150} | Δt{60,100}",   "kind": "n_dt", "n_set": {100, 120, 150}, "dt_set": {60, 100}},
]

def _pretty_label(lbl: str) -> str:
    """
    Turn 'n{50,80} | m{3,4} | X{3,4} | Δt{25,35,45}' into stacked lines with '∈'.
    """
    parts = [s.strip() for s in lbl.split("|")]

    def fmt_set(symbol: str, set_text: str) -> str:
        inside = set_text[set_text.find("{")+1 : set_text.rfind("}")]
        items = [t.strip() for t in inside.split(",")]
        if symbol == "n" and items == ["100", "120", "150"]:
            inside_fmt = f"{items[0]},{items[1]},\n{items[2]}"
        elif symbol == "Δt" and items == ["25", "35", "45"]:
            inside_fmt = f"{items[0]},{items[1]},\n{items[2]}"
        else:
            inside_fmt = ", ".join(items)
        return f"{symbol} ∈ {{{inside_fmt}}}"

    out_lines = []
    for p in parts:
        if   p.startswith("n{"):  out_lines.append(fmt_set("n", p))
        elif p.startswith("m{"):  out_lines.append(fmt_set("m", p))
        elif p.startswith("X{"):  out_lines.append(fmt_set("X", p))
        elif p.startswith("Δt{"): out_lines.append(fmt_set("Δt", p))
        else:                     out_lines.append(p)
    return "\n".join(out_lines)

# ---------------- main ----------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ppo_dir", type=str, required=True)
    ap.add_argument("--rule_csv", type=str, required=True)
    ap.add_argument("--instances_meta", type=str, required=True)
    ap.add_argument("--out_png", type=str, required=True)
    ap.add_argument("--regroup", type=int, choices=[1, 2], default=2,
                    help="1: 8 groupes (m/X & n/Δt, avec remise). 2: 16 groupes (n,m,X,Δt), disjoints.")
    args = ap.parse_args()

    # 1) Charge
    ppo_df  = load_ppo_per_instance(args.ppo_dir)  # [instance_id, ppo_cost]
    rule_df = pd.read_csv(args.rule_csv).copy()    # [instance_id, rule_cost, ...]
    meta_df = load_metadata(args.instances_meta)   # [instance_id, n, m, X, arrival_rate, nb_f, nb_e]
    if not {"instance_id", "rule_cost"}.issubset(rule_df.columns):
        raise ValueError("Le CSV de règle doit contenir au moins: ['instance_id', 'rule_cost']")
    rule_df["instance_id"] = pd.to_numeric(rule_df["instance_id"], errors="coerce")

    # 2) Jointure directe via instance_id
    ppo_meta = ppo_df.merge(meta_df, on="instance_id", how="inner")
    if len(ppo_meta) < len(ppo_df):
        print(f"[WARN] {len(ppo_df) - len(ppo_meta)} instance(s) PPO sans metadata (clé 'instance_id').")
    full = ppo_meta.merge(rule_df[["instance_id", "rule_cost"]], on="instance_id", how="inner")

    # 3) Différence: Rule - PPO (positif => la règle est pire que PPO)
    full["diff_rule_minus_ppo"] = full["rule_cost"] - full["ppo_cost"]

    colors = plt.cm.tab20.colors
    if args.regroup == 2:
        # -------- 16 groupes disjoints --------
        full["group"] = full.apply(
            lambda r: bin_param_groups(int(r["n"]), int(r["m"]), int(r["X"]), int(r["arrival_rate"])),
            axis=1
        )
        groups = {g: sub["diff_rule_minus_ppo"].dropna().values.tolist()
                  for g, sub in full.groupby("group")}
        labels_ordered = labels_16()
        data = [groups.get(lbl, []) for lbl in labels_ordered]

        fig, ax = plt.subplots(figsize=(20, 9))
        positions = list(range(1, len(labels_ordered) + 1))

        for i, (vals, x) in enumerate(zip(data, positions)):
            if not len(vals):
                continue
            bp = ax.boxplot(vals, positions=[x], widths=0.6, patch_artist=True, showfliers=False)
            color = colors[i % len(colors)]
            for patch in bp['boxes']:
                patch.set_facecolor(color)
            for part in ('whiskers', 'caps'):
                for art in bp[part]:
                    art.set_color(color)
            for med in bp['medians']:
                med.set_color("black")

        ax.set_xticks(positions)
        ax.set_xticklabels([_pretty_label(lbl) for lbl in labels_ordered],
                           rotation=0, ha="center", fontsize=9, fontweight="bold")
        ax.set_ylabel("Best Rules − PPO (cost difference)")
        ax.axhline(0, color="gray", linestyle="--", linewidth=1)
        plt.tight_layout(rect=[0, 0.08, 1, 1])
        plt.savefig(args.out_png, dpi=180)
        print(f"Saved plot: {args.out_png}")
        return

    # -------- 8 groupes AVEC REMISE (m/X & n/Δt) --------
    labels_ordered = [g["label"] for g in GROUP_DEFS_8]
    data = []

    # 4a) Calcul des 4 groupes m/X (quel que soit n, Δt)
    for g in GROUP_DEFS_8[:4]:
        sub = full[(full["m"].isin(g["m_set"])) & (full["X"].isin(g["x_set"]))]
        data.append(sub["diff_rule_minus_ppo"].dropna().values)

    # 4b) Calcul des 4 groupes n/Δt (quel que soit m, X)
    for g in GROUP_DEFS_8[4:]:
        sub = full[(full["n"].isin(g["n_set"])) & (full["arrival_rate"].isin(g["dt_set"]))]
        data.append(sub["diff_rule_minus_ppo"].dropna().values)

    fig, ax = plt.subplots(figsize=(14, 7))
    positions = list(range(1, len(labels_ordered) + 1))

    for i, (vals, x) in enumerate(zip(data, positions)):
        if not len(vals):
            continue
        bp = ax.boxplot(vals, positions=[x], widths=0.6, patch_artist=True, showfliers=False)
        color = colors[i % len(colors)]
        for patch in bp['boxes']:
            patch.set_facecolor(color)
        for part in ('whiskers', 'caps'):
            for art in bp[part]:
                art.set_color(color)
        for med in bp['medians']:
            med.set_color("black")

    ax.set_xticks(positions)
    ax.set_xticklabels([_pretty_label(lbl) for lbl in labels_ordered],
                       rotation=0, ha="center", fontsize=9, fontweight="bold")
    ax.set_ylabel("Best Rules − PPO (cost difference)")
    ax.axhline(0, color="gray", linestyle="--", linewidth=1)
    plt.tight_layout()
    plt.savefig(args.out_png, dpi=180)
    print(f"Saved plot: {args.out_png}")

if __name__ == "__main__":
    main()
