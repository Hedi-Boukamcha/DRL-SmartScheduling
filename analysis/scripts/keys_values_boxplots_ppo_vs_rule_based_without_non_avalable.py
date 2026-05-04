# plot_groups_ppo_vs_rule.py
# -*- coding: utf-8 -*-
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


def load_scores_per_instance(scores_dir: str) -> pd.DataFrame:
    p = Path(scores_dir)
    dfs = []

    for f in p.glob("per_instance_scores_*.csv"):
        df = pd.read_csv(f)

        if "episode" not in df.columns or "ppo_cost" not in df.columns:
            continue

        if "best_rule_cost" in df.columns:
            rule_col = "best_rule_cost"
        elif "rule_cost" in df.columns:
            rule_col = "rule_cost"
        else:
            continue

        tmp = df[["episode", "ppo_cost", rule_col]].copy()
        tmp = tmp.rename(columns={"episode": "instance_id", rule_col: "rule_cost"})
        dfs.append(tmp)

    if not dfs:
        raise RuntimeError(
            "Aucun CSV valide trouvé dans --ppo_dir "
            "(colonnes 'episode', 'ppo_cost' et 'best_rule_cost' ou 'rule_cost')."
        )

    big = pd.concat(dfs, ignore_index=True).drop_duplicates(subset=["instance_id"], keep="first")
    big["instance_id"] = pd.to_numeric(big["instance_id"], errors="coerce")
    return big


GROUP_DEFS_8 = [
    {"label": "m{3,4} | X{3,4}", "kind": "mx",   "m_set": {3, 4},         "x_set": {3, 4}},
    {"label": "m{3,4} | X{6,8}", "kind": "mx",   "m_set": {3, 4},         "x_set": {6, 8}},
    {"label": "m{6,8} | X{3,4}", "kind": "mx",   "m_set": {6, 8},         "x_set": {3, 4}},
    {"label": "m{6,8} | X{6,8}", "kind": "mx",   "m_set": {6, 8},         "x_set": {6, 8}},
    {"label": "n{50,80} | Δt{25,35,45}",       "kind": "n_dt", "n_set": {50, 80},         "dt_set": {25, 35, 45}},
    {"label": "n{50,80} | Δt{60,100}",         "kind": "n_dt", "n_set": {50, 80},         "dt_set": {60, 100}},
    {"label": "n{100,120,150} | Δt{25,35,45}", "kind": "n_dt", "n_set": {100, 120, 150}, "dt_set": {25, 35, 45}},
    {"label": "n{100,120,150} | Δt{60,100}",   "kind": "n_dt", "n_set": {100, 120, 150}, "dt_set": {60, 100}},
]


def bin_param_groups(n, m, X, arrival_rate):
    # regroupement par paquets de n
    if n in (50, 80):
        n_lbl = "{50,80}"
    elif n in (100, 120, 150):
        n_lbl = "{100,120,150}"
    elif n in (200, 250):
        n_lbl = "{200, 250}"
    else:
        n_lbl = "{other}"

    m_lbl  = "{3,4}"  if m in (3, 4)  else "{6,8}"
    X_lbl  = "{3,4}"  if X in (3, 4)  else "{6,8}"
    dt_lbl = "{25,35,45}" if arrival_rate in (25, 35, 45) else "{60,100}"

    return f"{n_lbl} | {m_lbl} | {X_lbl} | {dt_lbl}"

def all_labels_regroup2():
    # 4 groupes de n * 2 m * 2 X * 2 Δt = 32 groupes
    n_labels  = ["{50,80}", "{100,120,150}", "{200, 250}"]
    m_labels  = ["{3,4}", "{6,8}"]
    X_labels  = ["{3,4}", "{6,8}"]
    dt_labels = ["{25,35,45}", "{60,100}"]

    labels = []
    for n_lbl in n_labels:
        for m_lbl in m_labels:
            for X_lbl in X_labels:
                for dt_lbl in dt_labels:
                    labels.append(f"{n_lbl} | {m_lbl} | {X_lbl} | {dt_lbl}")
    return labels


def _pretty_label(lbl: str) -> str:
    parts = [s.strip() for s in lbl.split("|")]
    out = []
    for p in parts:
        if p.startswith("m{"):
            out.append("m ∈ {" + p[2:].strip("{}") + "}")
        elif p.startswith("X{"):
            out.append("X ∈ {" + p[2:].strip("{}") + "}")
        elif p.startswith("n{"):
            inside = p[1:].strip("{}")
            if inside == "100,120,150":
                inside = "100,120,\n150"
            out.append("n ∈ {" + inside + "}")
        elif p.startswith("Δt{"):
            inside = p[2:].strip("{}")
            if inside == "25,35,45":
                inside = "25,35,\n45"
            out.append("Δt ∈ {" + inside + "}")
        else:
            out.append(p)
    return "\n".join(out)


def summary_stats(values: np.ndarray) -> dict:
    vals = np.asarray(values, dtype=float)
    vals = vals[~np.isnan(vals)]
    if vals.size == 0:
        return {
            "min": np.nan, "Q1": np.nan, "median": np.nan,
            "Q3": np.nan, "mean": np.nan, "max": np.nan
        }
    q1 = np.percentile(vals, 25)
    med = np.percentile(vals, 50)
    q3 = np.percentile(vals, 75)
    return {
        "min": float(np.min(vals)),
        "Q1": float(q1),
        "median": float(med),
        "Q3": float(q3),
        "mean": float(np.mean(vals)),
        "max": float(np.max(vals)),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ppo_dir", type=str, required=True)
    ap.add_argument("--instances_meta", type=str, required=True)
    ap.add_argument("--out_png", type=str, required=True)
    ap.add_argument("--out_csv", type=str, required=True)
    ap.add_argument(
        "--regroup",
        type=int,
        choices=[1, 2],
        required=True,
        help=(
            "1 = 8 subsets (m/X et n/Δt). "
            "2 = 40 subsets (n individuel ∈ {200,250,300,350,400} avec m,X,Δt)."
        ),
    )
    args = ap.parse_args()

    scores_df = load_scores_per_instance(args.ppo_dir)
    meta_df = load_metadata(args.instances_meta)

    full = scores_df.merge(meta_df, on="instance_id", how="inner")

    full["diff_rule_minus_ppo"] = full["rule_cost"] - full["ppo_cost"]

    data_per_group = []
    label_list = []
    rows = []

    if args.regroup == 1:
        for g in GROUP_DEFS_8:
            if g["kind"] == "mx":
                sub = full[(full["m"].isin(g["m_set"])) & (full["X"].isin(g["x_set"]))]
                n_label = "-"
                dt_label = "-"
                m_label = f"m{{{','.join(map(str, sorted(g['m_set'])))}}}"
                x_label = f"X{{{','.join(map(str, sorted(g['x_set'])))}}}"
            else:
                sub = full[(full["n"].isin(g["n_set"])) & (full["arrival_rate"].isin(g["dt_set"]))]
                m_label = "-"
                x_label = "-"
                n_label = f"n{{{','.join(map(str, sorted(g['n_set'])))}}}"
                dt_label = f"Δt{{{','.join(map(str, sorted(g['dt_set'])))}}}"

            vals = sub["diff_rule_minus_ppo"].dropna().values
            stats = summary_stats(vals)
            rows.append({
                "n_label": n_label,
                "m_label": m_label,
                "X_label": x_label,
                "dt_label": dt_label,
                "min": stats["min"],
                "Q1": stats["Q1"],
                "median": stats["median"],
                "Q3": stats["Q3"],
                "mean": stats["mean"],
                "max": stats["max"],
            })
            data_per_group.append(vals)
            label_list.append(g["label"])
    else:
        valid_n = {50, 80, 100, 120, 150, 200, 250}
        full = full[full["n"].isin(valid_n)].copy()

        full["group"] = full.apply(
            lambda r: bin_param_groups(
                int(r["n"]), int(r["m"]), int(r["X"]), int(r["arrival_rate"])
            ),
            axis=1,
        )

        label_list = all_labels_regroup2()

        for lbl in label_list:
            sub = full[full["group"] == lbl]
            n_part, m_part, X_part, dt_part = [s.strip() for s in lbl.split("|")]
            vals = sub["diff_rule_minus_ppo"].dropna().values
            stats = summary_stats(vals)
            rows.append({
                "n_label": n_part,
                "m_label": m_part,
                "X_label": X_part,
                "dt_label": dt_part,
                "min": stats["min"],
                "Q1": stats["Q1"],
                "median": stats["median"],
                "Q3": stats["Q3"],
                "mean": stats["mean"],
                "max": stats["max"],
            })
            data_per_group.append(vals)

    cols = ["n_label", "m_label", "X_label", "dt_label", "min", "Q1", "median", "Q3", "mean", "max"]
    stats_df = pd.DataFrame(rows)[cols]
    stats_df[["min", "Q1", "median", "Q3", "mean", "max"]] = stats_df[["min", "Q1", "median", "Q3", "mean", "max"]].round(2)
    stats_df.to_csv(args.out_csv, index=False, float_format="%.2f")
    print(f"Saved CSV: {args.out_csv}")

    fig, ax = plt.subplots(
        figsize=(14 if args.regroup == 1 else 22,
                 7 if args.regroup == 1 else 10)
    )
    positions = list(range(1, len(label_list) + 1))
    colors = plt.cm.tab20.colors

    for i, (vals, x) in enumerate(zip(data_per_group, positions)):
        if vals.size == 0:
            continue
        bp = ax.boxplot(vals, positions=[x], widths=0.6, patch_artist=True)
        color = colors[i % len(colors)]
        for patch in bp['boxes']:
            patch.set_facecolor(color)
        for whisker in bp['whiskers']:
            whisker.set_color(color)
        for cap in bp['caps']:
            cap.set_color(color)
        for median in bp['medians']:
            median.set_color("black")

    ax.set_xticks(positions)
    ax.set_xticklabels(
        [_pretty_label(lbl) for lbl in label_list],
        rotation=0,
        ha="center",
        fontsize=8 if args.regroup == 2 else 9,
        fontweight="bold"
    )
    ax.set_ylabel("Best Rules − PPO (cost difference)")
    ax.axhline(0, color="gray", linestyle="--", linewidth=1)
    plt.tight_layout(rect=[0, 0.08, 1, 1] if args.regroup == 2 else None)
    plt.savefig(args.out_png, dpi=180)
    print(f"Saved plot: {args.out_png}")


if __name__ == "__main__":
    main()
