# make_data_generic_filters.py
# -*- coding: utf-8 -*-
"""
Build 28 filtered datasets: for each parameter, generate one dataset per value while leaving the
other parameters unconstrained (ANY). Writes filtered instances + jobs CSVs and a manifest.
"""

import time
from pathlib import Path
from typing import Dict, Tuple, List

import pandas as pd

# ======== USER PATHS (adjust if needed) ========
REPO_ROOT = Path("/home/wael/myprojects/RMSWithRL")
INSTANCES_META_CSV = REPO_ROOT / "new_instances_2/mix_test_instance_per_type_all_n_m_X_arrival_rate_nb_f_nb_e_metadata.csv"
JOBS_CSV          = REPO_ROOT / "new_instances_2/mix_test_instance_per_type_all_n_m_X_arrival_rate_nb_f_nb_e.csv"

WORK_DIR = REPO_ROOT / "comparison_pipeline_work_large_test_instances_generic_filters_2"
WORK_DIR.mkdir(parents=True, exist_ok=True)

# ======== DOMAINS ========
DOMAINS = {
    "n":            [50, 80, 100, 120, 150, 200, 250],
    "m":            [3, 4, 6, 8],
    "X":            [3, 4, 6, 8],
    "arrival_rate": [25, 35, 45, 60, 100],  # lambda
    "nb_f":         ["1", "2", "3", "4"],
    "nb_e":         ["1", "2", "3", "4"],
}

# ----- helpers -----
def _value_label_for_filename(param: str, val) -> str:
    """Pretty value used in filenames (map 0 -> dash for nb_f/nb_e)."""
    if param in ("nb_f", "nb_e") and val == 0:
        return "dash"
    return str(val)

def _apply_mask_for_value(df: pd.DataFrame, key: str, val) -> pd.Series:
    """Return a boolean mask that matches the intended value on `key`.
       Special case: nb_f/nb_e==0 should match rows where the CSV has 0 *or* '-'."""
    col = df[key]
    if key in ("nb_f", "nb_e") and val == 0:
        # allow either 0 or '-'
        return (col == 0) | (col.astype(str).str.strip() == "-")
    else:
        return col == val

def filter_instances(meta_csv: Path, jobs_csv: Path, out_dir: Path, filters: Dict) -> Tuple[Path, Path, pd.DataFrame]:
    df = pd.read_csv(meta_csv)

    # build mask: params with None are ANY
    mask = pd.Series(True, index=df.index)
    for k, v in filters.items():
        if v is None:
            continue
        mask &= _apply_mask_for_value(df, k, v)

    df_f = df[mask].copy()
    if df_f.empty:
        raise ValueError(f"No instances match filters: {filters}")

    jobs_df = pd.read_csv(jobs_csv)
    df_f = df_f.sort_values("start").copy()

    pieces: List[pd.DataFrame] = []
    new_starts, new_ends = [], []
    cursor = 0

    for _, row in df_f.iterrows():
        old_s = int(row["start"])
        old_e = int(row["end"])
        length = old_e - old_s
        if length < 0:
            raise ValueError(f"Negative slice length for instance_id={row['instance_id']}: start={old_s}, end={old_e}")

        piece = jobs_df.iloc[old_s:old_e].copy()
        pieces.append(piece)

        new_starts.append(cursor)
        cursor += length
        new_ends.append(cursor)

    jobs_f = pd.concat(pieces, axis=0, ignore_index=True)

    df_f.loc[:, "start"] = new_starts
    df_f.loc[:, "end"] = new_ends
    df_f = df_f.reset_index(drop=True)

    assert len(jobs_f) == (df_f["end"] - df_f["start"]).sum(), \
        f"Mismatch: jobs rows={len(jobs_f)} vs sum lengths={(df_f['end']-df_f['start']).sum()}"

    stamp = time.strftime("%Y%m%d_%H%M%S")
    # construct suffix from only the fixed key
    fixed_items = [(k, v) for k, v in filters.items() if v is not None]
    assert len(fixed_items) == 1, "Exactly one parameter must be fixed"
    k, v = fixed_items[0]
    label = _value_label_for_filename(k, v)
    suffix = f"{k}{label}"

    instances_out = out_dir / f"instances_filtered_{suffix}_{stamp}.csv"
    jobs_out      = out_dir / f"jobs_filtered_{suffix}_{stamp}.csv"
    df_f.to_csv(instances_out, index=False)
    jobs_f.to_csv(jobs_out, index=False)

    return instances_out, jobs_out, df_f

def main():
    manifest_rows = []
    print("Building 28 filtered datasets (one param at a time)...")

    for param, values in DOMAINS.items():
        for v in values:
            filters = {k: None for k in DOMAINS.keys()}
            filters[param] = v
            try:
                inst_out, jobs_out, df_filtered = filter_instances(
                    INSTANCES_META_CSV, JOBS_CSV, WORK_DIR, filters
                )
                label = _value_label_for_filename(param, v)
                manifest_rows.append({
                    "param": param,
                    "value": v,
                    "value_label": label,
                    "instances_csv": str(inst_out),
                    "jobs_csv": str(jobs_out),
                    "num_instances": len(df_filtered),
                })
                print(f"[OK] {param}={v} -> {inst_out.name}, {jobs_out.name} (n={len(df_filtered)})")
            except Exception as e:
                print(f"[SKIP] {param}={v}: {e}")

    # write manifest
    stamp = time.strftime("%Y%m%d_%H%M%S")
    manifest_csv = WORK_DIR / f"manifest_28_filters_{stamp}.csv"
    pd.DataFrame(manifest_rows).to_csv(manifest_csv, index=False)
    print(f"\nManifest written: {manifest_csv}")

if __name__ == "__main__":
    main()
