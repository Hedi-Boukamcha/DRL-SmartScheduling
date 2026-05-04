#!/usr/bin/env python3
from pathlib import Path
import pandas as pd

BASE = Path("results_seen_vs_unseen_with_metadata_tardiness")

targets = list(BASE.glob("per_instance_seen_vs_unseen_*.csv")) 

for csv_path in sorted(targets):
    df = pd.read_csv(csv_path)
    col = "seen_model_cost"
    if col in df.columns:
        df[col] = df[col] - 1
        df.to_csv(csv_path, index=False)
        print(f"updated: {csv_path.name}")
    else:
        print(f"skip (no '{col}'): {csv_path.name}")
