# export_seen_vs_unseen_csv.py
# -*- coding: utf-8 -*-
"""
Exports two CSV files (no plots):
- <out_prefix>_BOX.csv  : per-group boxplot stats for diff_seen_minus_unseen
- <out_prefix>_HIST.csv : per-group counts & percentages (seen vs unseen)

Usage:
  python export_seen_vs_unseen_csv.py \
    --in_dir results_seen_vs_unseen \
    --out_prefix results_seen_vs_unseen/plots/all \
    --regroup 1 \
    --box_features no_iqr \
    --add_count
"""

import argparse
from pathlib import Path
import re
import pandas as pd
import numpy as np

# ------------------ Grouping helpers ------------------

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
    return labels  # 16 fixed labels

# 8 groupes (avec remise) : 4 m/X + 4 n/Δt
GROUP_DEFS_8 = [
    # 4 groupes m/X
    {"label": "m{3,4} | X{3,4}", "kind": "mx", "m_set": {3, 4}, "x_set": {3, 4}},
    {"label": "m{3,4} | X{6,8}", "kind": "mx", "m_set": {3, 4}, "x_set": {6, 8}},
    {"label": "m{6,8} | X{3,4}", "kind": "mx", "m_set": {6, 8}, "x_set": {3, 4}},
    {"label": "m{6,8} | X{6,8}", "kind": "mx", "m_set": {6, 8}, "x_set": {6, 8}},
    # 4 groupes n/Δt
    {"label": "n{50,80} | Δt{25,35,45}",       "kind": "n_dt", "n_set": {50, 80},        "dt_set": {25, 35, 45}},
    {"label": "n{50,80} | Δt{60,100}",         "kind": "n_dt", "n_set": {50, 80},        "dt_set": {60, 100}},
    {"label": "n{100,120,150} | Δt{25,35,45}", "kind": "n_dt", "n_set": {100,120,150},   "dt_set": {25, 35, 45}},
    {"label": "n{100,120,150} | Δt{60,100}",   "kind": "n_dt", "n_set": {100,120,150},   "dt_set": {60, 100}},
]

def ordered_group_labels_8():
    return [g["label"] for g in GROUP_DEFS_8]

# ------------------ File name parsing ------------------

NA_RE = re.compile(r"_(nbe|nbf)(\d)_", re.IGNORECASE)  # captures "_nbe3_" or "_nbf2_"

def parse_na_from_name(name: str):
    m = NA_RE.search(name)
    if not m:
        return None, None
    kind = m.group(1).lower()      # 'nbe' or 'nbf'
    idx  = int(m.group(2))         # 1..4 etc.
    na_type = "nb_e" if kind == "nbe" else "nb_f"
    return na_type, idx

def _inside_braces(s: str) -> str:
    i, j = s.find("{"), s.rfind("}")
    return "{" + s[i+1:j].strip() + "}" if i != -1 and j != -1 else s

# ------------------ Stats helpers ------------------

def box_stats_with_iqr(values: np.ndarray):
    vals = np.asarray(values, dtype=float)
    vals = vals[~np.isnan(vals)]
    if vals.size == 0:
        return dict(min=np.nan, Q1=np.nan, median=np.nan, Q3=np.nan, IQR=np.nan,
                    max=np.nan, n_outliers_pos=0, n_outliers_neg=0, count=0)

    q1 = np.percentile(vals, 25)
    med = np.percentile(vals, 50)
    q3 = np.percentile(vals, 75)
    iqr = q3 - q1
    low = q1 - 1.5 * iqr
    high = q3 + 1.5 * iqr

    n_out_neg = int(np.sum(vals < low))
    n_out_pos = int(np.sum(vals > high))
    inliers = vals[(vals >= low) & (vals <= high)]
    if inliers.size == 0:
        inliers = vals  # fallback

    return dict(
        min=float(np.min(inliers)),
        Q1=float(q1),
        median=float(med),
        Q3=float(q3),
        IQR=float(iqr),
        max=float(np.max(inliers)),
        n_outliers_pos=int(n_out_pos),
        n_outliers_neg=int(n_out_neg),
        count=int(inliers.size),
    )

def box_stats_no_iqr(values: np.ndarray):
    vals = np.asarray(values, dtype=float)
    vals = vals[~np.isnan(vals)]
    if vals.size == 0:
        return dict(min=np.nan, Q1=np.nan, median=np.nan, Q3=np.nan, mean=np.nan, max=np.nan, count=0)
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
        count=int(vals.size),
    )

# ------------------ Data prep ------------------

def prepare_groups(df: pd.DataFrame):
    need_cols = {"m", "n_jobs", "n_modes", "arrival_rate"}
    missing = sorted(list(need_cols - set(df.columns)))
    if missing:
        raise ValueError(f"CSV missing columns: {missing}")

    df = df.copy()
    df["m"]            = pd.to_numeric(df["m"], errors="coerce").astype("Int64")
    df["n_jobs"]       = pd.to_numeric(df["n_jobs"], errors="coerce").astype("Int64")
    df["n_modes"]      = pd.to_numeric(df["n_modes"], errors="coerce").astype("Int64")
    df["arrival_rate"] = pd.to_numeric(df["arrival_rate"], errors="coerce").round().astype("Int64")

    # Standardiser: diff_seen_minus_unseen = seen - unseen si possible
    if {"seen_model_cost", "unseen_model_cost"}.issubset(df.columns):
        df["diff_seen_minus_unseen"] = (
            pd.to_numeric(df["unseen_model_cost"], errors="coerce")
            - pd.to_numeric(df["seen_model_cost"], errors="coerce")
        )
    elif "diff_seen_minus_unseen" in df.columns:
        df["diff_seen_minus_unseen"] = pd.to_numeric(df["diff_seen_minus_unseen"]*-1, errors="coerce")
    else:
        raise ValueError("Need diff_seen_minus_unseen or (seen_model_cost, unseen_model_cost).")

    return df

# ------------------ Main ------------------

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--in_dir", type=str, required=True)
    ap.add_argument("--out_prefix", type=str, required=True)
    ap.add_argument("--regroup", type=int, choices=[1,2], default=2,
                    help="1=8 groupes (m/X & n/Δt, avec remise), 2=16 groupes (n,m,X,Δt)")
    ap.add_argument("--box_features", type=str, choices=["no_iqr","with_iqr"], default="with_iqr",
                    help="Colonnes de features dans *_BOX.csv")
    ap.add_argument("--add_count", action="store_true",
                    help="Ajoute une colonne 'count' dans *_BOX.csv")
    args = ap.parse_args()

    in_dir = Path(args.in_dir)
    out_prefix = Path(args.out_prefix)
    out_prefix.parent.mkdir(parents=True, exist_ok=True)

    files = sorted(in_dir.glob("per_instance_seen_vs_unseen_*.csv"))
    if not files:
        raise SystemExit(f"No input files in {in_dir}")

    # Choix du schéma de groupes
    if args.regroup == 2:
        labels_all = ordered_group_labels_16()
    else:
        labels_all = ordered_group_labels_8()

    box_rows = []
    hist_rows = []

    for csv_path in files:
        df = pd.read_csv(csv_path)
        if "instance_id" not in df.columns and "episode" in df.columns:
            df = df.rename(columns={"episode": "instance_id"})

        na_type, na_level = parse_na_from_name(csv_path.name)
        df = prepare_groups(df)

        # Créer la clé de groupe
        if args.regroup == 2:
            df["group"] = df.apply(
                lambda r: bin_param_groups_16(int(r["n_jobs"]), int(r["m"]), int(r["n_modes"]), int(r["arrival_rate"])),
                axis=1
            )
            # groups dict simple
            groups = {g: sub["diff_seen_minus_unseen"].dropna().values for g, sub in df.groupby("group")}
        else:
            # 8 groupes avec remise : construire une liste de valeurs par label manuellement
            groups = {g["label"]: np.array([], dtype=float) for g in GROUP_DEFS_8}
            # On remplit groupe par groupe
            for g in GROUP_DEFS_8:
                if g["kind"] == "mx":
                    sub = df[(df["m"].isin(g["m_set"])) & (df["n_modes"].isin(g["x_set"]))]
                else:
                    sub = df[(df["n_jobs"].isin(g["n_set"])) & (df["arrival_rate"].isin(g["dt_set"]))]
                groups[g["label"]] = sub["diff_seen_minus_unseen"].dropna().values

        # ----- BOX rows (stats par groupe) -----
        for lbl in labels_all:
            vals = groups.get(lbl, np.array([]))

            if args.box_features == "no_iqr":
                stats = box_stats_no_iqr(vals)
                base_cols = {
                    "min": stats["min"], "Q1": stats["Q1"], "median": stats["median"],
                    "Q3": stats["Q3"], "mean": stats["mean"], "max": stats["max"]
                }
            else:
                stats = box_stats_with_iqr(vals)
                base_cols = {
                    "min": stats["min"], "Q1": stats["Q1"], "median": stats["median"],
                    "Q3": stats["Q3"], "IQR": stats["IQR"], "max": stats["max"],
                    "n_outliers_pos": stats["n_outliers_pos"], "n_outliers_neg": stats["n_outliers_neg"]
                }

            if args.add_count:
                base_cols["count"] = stats["count"]

            # split label
            parts = [s.strip() for s in lbl.split("|")]
            if args.regroup == 2:
                n_part, m_part, X_part, dt_part = parts
            else:
                # 8 groupes : peut être "m{..} | X{..}" ou "n{..} | Δt{..}"
                if parts[0].startswith("m{"):
                    n_part, m_part, X_part, dt_part = "", parts[0], parts[1], ""
                else:
                    n_part, m_part, X_part, dt_part = parts[0], "", "", parts[1]

            row = {
                "nb_e": f"{na_type}{{{na_level}}}" if (na_type in ("nb_e","nb_f") and na_level is not None) else "",
                "n": _inside_braces(n_part) if n_part else "",
                "m": _inside_braces(m_part) if m_part else "",
                "X": _inside_braces(X_part) if X_part else "",
                "lambda": ("Lambda" + _inside_braces(dt_part)) if dt_part else "",
            }
            # arrondis propres
            for k, v in list(base_cols.items()):
                if isinstance(v, float):
                    base_cols[k] = "" if np.isnan(v) else round(v, 2)

            row.update(base_cols)
            box_rows.append(row)

        # ----- HIST rows (comptes par groupe) -----
        if args.regroup == 2:
            # simple sur la colonne group
            for lbl in labels_all:
                sub = df[df["group"] == lbl]["diff_seen_minus_unseen"].dropna()
                seen_better   = int((sub > 0).sum())  # seen < unseen -> diff>0
                unseen_better = int((sub < 0).sum())
                ties          = int((sub == 0).sum())
                total         = int(len(sub))
                no_ties       = seen_better + unseen_better
                seen_pct      = float(seen_better / no_ties * 100.0) if no_ties > 0 else 0.0
                unseen_pct    = float(unseen_better / no_ties * 100.0) if no_ties > 0 else 0.0

                n_part, m_part, X_part, dt_part = [s.strip() for s in lbl.split("|")]
                hist_rows.append({
                    "na_type": na_type, "na_level": na_level,
                    "n_label": n_part, "m_label": m_part, "X_label": X_part, "dt_label": dt_part,
                    "seen_better": seen_better, "unseen_better": unseen_better, "ties": ties,
                    "total": total, "total_no_ties": no_ties,
                    "seen_pct_no_ties": round(seen_pct, 2), "unseen_pct_no_ties": round(unseen_pct, 2),
                })
        else:
            # 8 groupes : recompter depuis les filtres de définition
            for g in GROUP_DEFS_8:
                if g["kind"] == "mx":
                    sub_vals = df[(df["m"].isin(g["m_set"])) & (df["n_modes"].isin(g["x_set"]))]["diff_seen_minus_unseen"].dropna()
                    n_part, m_part, X_part, dt_part = "", f"m{_inside_braces(str(g['m_set']).replace(' ', '').replace('{','{').replace('}','}')[1:-1])}", \
                                                       f"X{_inside_braces(str(g['x_set']).replace(' ', '').replace('{','{').replace('}','}')[1:-1])}", ""
                else:
                    sub_vals = df[(df["n_jobs"].isin(g["n_set"])) & (df["arrival_rate"].isin(g["dt_set"]))]["diff_seen_minus_unseen"].dropna()
                    n_part, m_part, X_part, dt_part = f"n{_inside_braces(str(g['n_set']).replace(' ', '').replace('{','{').replace('}','}')[1:-1])}", \
                                                       "", "", f"Δt{_inside_braces(str(g['dt_set']).replace(' ', '').replace('{','{').replace('}','}')[1:-1])}"

                seen_better   = int((sub_vals > 0).sum())
                unseen_better = int((sub_vals < 0).sum())
                ties          = int((sub_vals == 0).sum())
                total         = int(len(sub_vals))
                no_ties       = seen_better + unseen_better
                seen_pct      = float(seen_better / no_ties * 100.0) if no_ties > 0 else 0.0
                unseen_pct    = float(unseen_better / no_ties * 100.0) if no_ties > 0 else 0.0

                hist_rows.append({
                    "na_type": na_type, "na_level": na_level,
                    "n_label": n_part or "","m_label": m_part or "","X_label": X_part or "","dt_label": dt_part or "",
                    "seen_better": seen_better, "unseen_better": unseen_better, "ties": ties,
                    "total": total, "total_no_ties": no_ties,
                    "seen_pct_no_ties": round(seen_pct, 2), "unseen_pct_no_ties": round(unseen_pct, 2),
                })

    # ---- Write CSVs ----
    # Colonnes BOX selon features
    if args.box_features == "no_iqr":
        base_cols = ["min","Q1","median","Q3","mean","max"]
    else:
        base_cols = ["min","Q1","median","Q3","IQR","max","n_outliers_pos","n_outliers_neg"]
    if args.add_count:
        base_cols = base_cols + ["count"]

    box_df_cols = ["nb_e","n","m","X","lambda"] + base_cols
    box_df = pd.DataFrame(box_rows, columns=box_df_cols)
    box_df.to_csv(out_prefix.with_name(out_prefix.name + "_BOX8.csv"), index=False)

    hist_df = pd.DataFrame(hist_rows, columns=[
        "na_type","na_level","n_label","m_label","X_label","dt_label",
        "seen_better","unseen_better","ties","total","total_no_ties",
        "seen_pct_no_ties","unseen_pct_no_ties"
    ])
    hist_df.to_csv(out_prefix.with_name(out_prefix.name + "_HIST8.csv"), index=False)

    print(f"Saved: {out_prefix.with_name(out_prefix.name + '_BOX8.csv')}")
    print(f"Saved: {out_prefix.with_name(out_prefix.name + '_HIST8.csv')}")

if __name__ == "__main__":
    main()
