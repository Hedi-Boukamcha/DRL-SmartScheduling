# export_box_only_rule_vs_seen_by_type_v3.py
# -*- coding: utf-8 -*-
"""
Export 2 CSV (un pour nbe, un pour nbf) avec:
- regroupement paramétrable:
    --regroup 1 => 8 groupes AVEC REMISE (m/X et n/Δt)
    --regroup 2 => 16 groupes disjoints (n, m, X, Δt)
- feature = diff_rule_minus_seen = best_rule_cost - seen_model_cost
- colonnes: min, Q1, median, Q3, mean, max
- PAS d'IQR, PAS d'outliers

+ Figures:
- hist_NBE.png : histogramme global pour nbe (seen vs rule)
- hist_NBF.png : histogramme global pour nbf (seen vs rule)
"""

import argparse
from pathlib import Path
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt  # NEW

# ---------------------------------------------------------------------------
# Groupes (8) pour --regroup 1
# ---------------------------------------------------------------------------
GROUP_DEFS_8 = [
    # 4 groupes m/X
    {"label": "m{3,4} | X{3,4}", "kind": "mx",   "m_set": {3, 4},        "x_set": {3, 4}},
    {"label": "m{3,4} | X{6,8}", "kind": "mx",   "m_set": {3, 4},        "x_set": {6, 8}},
    {"label": "m{6,8} | X{3,4}", "kind": "mx",   "m_set": {6, 8},        "x_set": {3, 4}},
    {"label": "m{6,8} | X{6,8}", "kind": "mx",   "m_set": {6, 8},        "x_set": {6, 8}},
    # 4 groupes n / Δt
    {"label": "n{50,80} | Δt{25,35,45}",       "kind": "n_dt", "n_set": {50, 80},        "dt_set": {25, 35, 45}},
    {"label": "n{50,80} | Δt{60,100}",         "kind": "n_dt", "n_set": {50, 80},        "dt_set": {60, 100}},
    {"label": "n{100,120,150} | Δt{25,35,45}", "kind": "n_dt", "n_set": {100, 120, 150}, "dt_set": {25, 35, 45}},
    {"label": "n{100,120,150} | Δt{60,100}",   "kind": "n_dt", "n_set": {100, 120, 150}, "dt_set": {60, 100}},
]

# ---------------------------------------------------------------------------
# Groupes (16) pour --regroup 2
# ---------------------------------------------------------------------------
N_SETS   = [ {50, 80}, {100, 120, 150} ]
M_SETS   = [ {3, 4}, {6, 8} ]
X_SETS   = [ {3, 4}, {6, 8} ]
DT_SETS  = [ {25, 35, 45}, {60, 100} ]

def _fmt_set(s):  # {1,2} -> "{1,2}"
    return "{" + ",".join(str(v) for v in sorted(s)) + "}"

def _inside_braces(s: str) -> str:
    """'m{3,4}' -> '{3,4}' ; 'Δt{25,35,45}' -> '{25,35,45}'."""
    i, j = s.find("{"), s.rfind("}")
    return "{" + s[i+1:j].strip() + "}" if i != -1 and j != -1 else s

def labels_16():
    out = []
    for n in N_SETS:
        for m in M_SETS:
            for X in X_SETS:
                for dt in DT_SETS:
                    out.append(f"n{_fmt_set(n)} | m{_fmt_set(m)} | X{_fmt_set(X)} | Δt{_fmt_set(dt)}")
    return out

# ---------------------------------------------------------------------------
# Statistiques sans IQR/outliers
# ---------------------------------------------------------------------------
def box_stats_no_iqr(values: np.ndarray):
    vals = np.asarray(values, dtype=float)
    vals = vals[~np.isnan(vals)]
    if vals.size == 0:
        return dict(min=np.nan, Q1=np.nan, median=np.nan, Q3=np.nan, mean=np.nan, max=np.nan)
    q1 = np.percentile(vals, 25)
    med = np.percentile(vals, 50)
    q3 = np.percentile(vals, 75)
    return dict(
        min=float(np.min(vals)),
        Q1=float(q1),
        median=float(med),
        Q3=float(q3),
        mean=float(np.mean(vals)),
        max=float(np.max(vals)),
    )

# ---------------------------------------------------------------------------
# Comptage pour l'« histogramme » (2 bins + égalités)
# ---------------------------------------------------------------------------
def hist_counts(values: np.ndarray):
    """
    values = diff_rule_minus_seen = best_rule_cost - seen_model_cost

    - seen_better: diff > 0  (seen_model_cost < best_rule_cost)
    - rule_better: diff < 0  (best_rule_cost  < seen_model_cost)
    - ties:       diff == 0
    """
    vals = np.asarray(values, dtype=float)
    vals = vals[~np.isnan(vals)]
    if vals.size == 0:
        return 0, 0, 0
    seen_better = int(np.sum(vals > 0))
    rule_better = int(np.sum(vals < 0))
    ties = int(np.sum(vals == 0))
    return seen_better, rule_better, ties

# ---------------------------------------------------------------------------
# Préparation des données
# ---------------------------------------------------------------------------
def prepare(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    if "type" not in df.columns:
        df["type"] = pd.Series(dtype="object")

    for col in ["m", "n_jobs", "n_modes", "arrival_rate", "best_rule_cost", "seen_model_cost"]:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    df["arrival_rate"] = df["arrival_rate"].round()
    df["diff_rule_minus_seen"] = df["best_rule_cost"] - df["seen_model_cost"]
    return df

# ---------------------------------------------------------------------------
# Construire les lignes (CSV) pour une famille (nbe ou nbf)
# ---------------------------------------------------------------------------
def build_rows_for_family_8(df: pd.DataFrame, family: str, out_col_name: str):
    rows = []
    levels = [f"{family}{i}" for i in (1, 2, 3, 4)]
    for level in levels:
        sub_level = df[df["type"].astype(str).str.lower() == level]
        for g in GROUP_DEFS_8:
            lbl = g["label"]
            if g["kind"] == "mx":
                sub_g = sub_level[
                    (sub_level["m"].isin(g["m_set"])) &
                    (sub_level["n_modes"].isin(g["x_set"]))
                ]
                n_label  = ""
                m_label  = _inside_braces(lbl.split("|")[0].strip())
                X_label  = _inside_braces(lbl.split("|")[1].strip())
                lambda_l = ""
            else:
                sub_g = sub_level[
                    (sub_level["n_jobs"].isin(g["n_set"])) &
                    (sub_level["arrival_rate"].isin(g["dt_set"]))
                ]
                n_label  = _inside_braces(lbl.split("|")[0].strip())
                m_label  = ""
                X_label  = ""
                lambda_l = "Lambda" + _inside_braces(lbl.split("|")[1].strip())

            vals = sub_g["diff_rule_minus_seen"].dropna().values
            stats = box_stats_no_iqr(vals)
            seen_better, rule_better, ties = hist_counts(vals)

            rows.append({
                out_col_name: f"{family}{{{level[-1]}}}",
                "n": n_label,
                "m": m_label,
                "X": X_label,
                "lambda": lambda_l,
                "min":    round(stats["min"], 2)    if not np.isnan(stats["min"]) else "",
                "Q1":     round(stats["Q1"], 2)     if not np.isnan(stats["Q1"]) else "",
                "median": round(stats["median"], 2) if not np.isnan(stats["median"]) else "",
                "Q3":     round(stats["Q3"], 2)     if not np.isnan(stats["Q3"]) else "",
                "mean":   round(stats["mean"], 2)   if not np.isnan(stats["mean"]) else "",
                "max":    round(stats["max"], 2)    if not np.isnan(stats["max"]) else "",
                "seen_better": seen_better,
                "rule_better": rule_better,
                "ties":        ties,
            })
    return rows

def build_rows_for_family_16(df: pd.DataFrame, family: str, out_col_name: str):
    rows = []
    levels = [f"{family}{i}" for i in (1, 2, 3, 4)]
    lbls16 = labels_16()

    for level in levels:
        sub_level = df[df["type"].astype(str).str.lower() == level]

        for lbl in lbls16:
            parts = [p.strip() for p in lbl.split("|")]
            n_set = set(int(x) for x in _inside_braces(parts[0])[1:-1].split(","))
            m_set = set(int(x) for x in _inside_braces(parts[1])[1:-1].split(","))
            X_set = set(int(x) for x in _inside_braces(parts[2])[1:-1].split(","))
            dt_set= set(int(x) for x in _inside_braces(parts[3])[1:-1].split(","))

            sub_g = sub_level[
                (sub_level["n_jobs"].isin(n_set)) &
                (sub_level["m"].isin(m_set)) &
                (sub_level["n_modes"].isin(X_set)) &
                (sub_level["arrival_rate"].isin(dt_set))
            ]

            vals = sub_g["diff_rule_minus_seen"].dropna().values
            stats = box_stats_no_iqr(vals)
            seen_better, rule_better, ties = hist_counts(vals)

            rows.append({
                out_col_name: f"{family}{{{level[-1]}}}",
                "n": _inside_braces(parts[0]),
                "m": _inside_braces(parts[1]),
                "X": _inside_braces(parts[2]),
                "lambda": "Lambda" + _inside_braces(parts[3]),
                "min":    round(stats["min"], 2)    if not np.isnan(stats["min"]) else "",
                "Q1":     round(stats["Q1"], 2)     if not np.isnan(stats["Q1"]) else "",
                "median": round(stats["median"], 2) if not np.isnan(stats["median"]) else "",
                "Q3":     round(stats["Q3"], 2)     if not np.isnan(stats["Q3"]) else "",
                "mean":   round(stats["mean"], 2)   if not np.isnan(stats["mean"]) else "",
                "max":    round(stats["max"], 2)    if not np.isnan(stats["max"]) else "",
                "seen_better": seen_better,
                "rule_better": rule_better,
                "ties":        ties,
            })
    return rows

# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", required=True, type=Path,
                    help="CSV per-instance: type, m, n_jobs, n_modes, arrival_rate, best_rule_cost, seen_model_cost")
    ap.add_argument("--out-nbe", default="box_NBE.csv", type=Path)
    ap.add_argument("--out-nbf", default="box_NBF.csv", type=Path)
    ap.add_argument("--hist-nbe", default="hist_NBE.png", type=Path)  # NEW
    ap.add_argument("--hist-nbf", default="hist_NBF.png", type=Path)  # NEW
    ap.add_argument("--regroup", type=int, choices=[1, 2], default=1,
                    help="1=8 groupes (m/X et n/Δt, avec remise). 2=16 groupes (n,m,X,Δt), disjoints.")
    args = ap.parse_args()

    df = pd.read_csv(args.csv)
    df = prepare(df)

    if args.regroup == 1:
        rows_nbe = build_rows_for_family_8(df, family="nbe", out_col_name="nbe")
        rows_nbf = build_rows_for_family_8(df, family="nbf", out_col_name="nbf")
    else:
        rows_nbe = build_rows_for_family_16(df, family="nbe", out_col_name="nbe")
        rows_nbf = build_rows_for_family_16(df, family="nbf", out_col_name="nbf")

    # -----------------------------------------------------------------------
    # CSVs
    # -----------------------------------------------------------------------
    df_nbe = pd.DataFrame(rows_nbe)
    df_nbf = pd.DataFrame(rows_nbf)

    df_nbe.to_csv(
        args.out_nbe,
        index=False,
        float_format="%.2f",
        columns=[
            "nbe","n","m","X","lambda",
            "min","Q1","median","Q3","mean","max",
            "seen_better","rule_better","ties",
        ],
    )

    df_nbf.to_csv(
        args.out_nbf,
        index=False,
        float_format="%.2f",
        columns=[
            "nbf","n","m","X","lambda",
            "min","Q1","median","Q3","mean","max",
            "seen_better","rule_better","ties",
        ],
    )

    print(f"Saved: {args.out_nbe}")
    print(f"Saved: {args.out_nbf}")

    # -----------------------------------------------------------------------
    # FIGURES: 2 barres globales pour chaque famille (nbe, nbf)
    # -----------------------------------------------------------------------
    # nbe
    tot_seen_nbe = df_nbe["seen_better"].sum()
    tot_rule_nbe = df_nbe["rule_better"].sum()

    plt.figure(figsize=(4, 4))
    plt.bar(["Seen model better", "Rule-based better"],
            [tot_seen_nbe, tot_rule_nbe])
    plt.ylabel("Number of instances")
    plt.title("Global comparison (nbe)")
    plt.tight_layout()
    plt.savefig(args.hist_nbe, dpi=300)
    plt.close()
    print(f"Saved: {args.hist_nbe}")

    # nbf
    tot_seen_nbf = df_nbf["seen_better"].sum()
    tot_rule_nbf = df_nbf["rule_better"].sum()

    plt.figure(figsize=(4, 4))
    plt.bar(["Seen model better", "Rule-based better"],
            [tot_seen_nbf, tot_rule_nbf])
    plt.ylabel("Number of instances")
    plt.title("Global comparison (nbf)")
    plt.tight_layout()
    plt.savefig(args.hist_nbf, dpi=300)
    plt.close()
    print(f"Saved: {args.hist_nbf}")

if __name__ == "__main__":
    main()
