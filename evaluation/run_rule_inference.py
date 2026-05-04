# run_rule_inference.py
# -*- coding: utf-8 -*-
"""
Exécute une règle déterministe (ex. A2/A2) sur toutes les instances et
sauvegarde un CSV: [instance_id, rcf_rule, scd_rule, rule_cost, n, m, X, arrival_rate, nb_f, nb_e].

Usage:
  python run_rule_inference.py --rcf 2 --scd 2 \
    --instances_meta new_instances/instances_test_for_generic_model_per_type_all_n_m_X_arrival_rate_nb_f_nb_e_metadata.csv \
    --jobs_csv new_instances/instances_test_for_generic_model_per_type_all_n_m_X_arrival_rate_nb_f_nb_e.csv \
    --out rule_costs_A2_A2.csv
"""

import csv
import argparse
import pandas as pd
from tqdm import tqdm
import numpy as np

# ⚠️ Adapte l'import à ton projet
from environment.env import RMS_env

import pandas as pd
from typing import Any

def _normalize_nb(value: Any):
    """
    Normalise nb_f / nb_e :
      - '-', 'dash', '_dash', '', NaN -> '-'
      - nombres sous forme str -> int
      - sinon -> str(value).strip()
    """
    if pd.isna(value):
        return "-"
    if isinstance(value, str):
        v = value.strip().lower()
        if v in {"-", "dash", "_dash", ""}:
            return "-"
        try:
            return int(v)
        except Exception:
            return value.strip()
    try:
        return int(value)
    except Exception:
        return str(value).strip()

def load_instance_meta(meta_path: str) -> pd.DataFrame:
    """
    Charge le metadata SANS dérouler les ranges [start, end).
    Filtre: nb_f ∈ {0, '-'} et nb_e ∈ {0, '-'}.
    Retourne TOUTES les colonnes telles que présentes dans le CSV d'entrée.
    """
    meta = pd.read_csv(meta_path).copy()

    # Normaliser nb_f / nb_e
    meta["nb_f"] = meta["nb_f"].apply(_normalize_nb)
    meta["nb_e"] = meta["nb_e"].apply(_normalize_nb)

    # Filtre demandé
    mask_ok = meta["nb_f"].isin([0, "-"]) & meta["nb_e"].isin([0, "-"])
    meta = meta.loc[mask_ok].reset_index(drop=True)

    # (Optionnel) conversions sûres si ces colonnes existent
    for col in ("n", "m", "X", "arrival_rate", "start", "end"):
        if col in meta.columns:
            meta[col] = pd.to_numeric(meta[col], errors="coerce").astype("Int64")

    return meta


def evaluate_rule_on_instances(meta_df: pd.DataFrame, jobs_csv: str, rcf_rule_idx: int, scd_rule_idx: int) -> pd.DataFrame:
    """
    Évalue la règle (rcf_rule_idx, scd_rule_idx) pour chaque instance_id du meta_df.
    Hypothèse: env.reset(seed=instance_id) rejoue de manière déterministe l’instance correspondante.
    Si ce n'est pas le cas chez toi, remplace la logique de sélection d'instance par l'API de ton env.
    """
    # ⚙️ Initialise l'env une fois (évite de le recréer à chaque épisode)
    env = RMS_env.env(
        instances_data_path='new_instances/instances_test_for_generic_model_without_non_dispo.csv',
        setupTime=60,
        job_list_path=jobs_csv,
        breakdown_on=True,
        delay_percentage=10, 
        delta_percentage=5, 
        fraction=20,
        csv_file_name_of_final_system_time="final_system_times_40000.csv",
    )

    out_rows = []
    # Boucle sur toutes les instances
    for inst_id, row in tqdm(meta_df.set_index("instance_id").iterrows(), total=len(meta_df), desc="Running rule episodes"):
        # 🧠 Hypothèse: seed=instance_id sélectionne l'instance (adapter si nécessaire)
        env.reset(seed=int(inst_id))
        # Itère jusqu'à fin d’épisode en suivant la règle
        for agent in env.agent_iter():
            observation, reward, termination, truncation, info = env.last()
            if termination or truncation:
                action = None
            else:
                # Règle déterministe
                if agent == "RCF":
                    action = rcf_rule_idx
                elif agent == "SCD":
                    action = scd_rule_idx
                else:
                    action = None
            env.step(action)
        # Récupère le coût total
        rule_cost = getattr(env, "total_tardiness_cost", None)
        if rule_cost is None:
            raise RuntimeError("env.total_tardiness_cost introuvable : adapte la récupération du coût.")

        out_rows.append({
            "instance_id": inst_id,
            "rcf_rule": f"A{rcf_rule_idx+1}",
            "scd_rule": f"A{scd_rule_idx+1}",
            "rule_cost": float(rule_cost),
            "n": int(row["n"]),
            "m": int(row["m"]),
            "X": int(row["X"]),
            "arrival_rate": int(row["arrival_rate"]),
            "nb_f": row["nb_f"],
            "nb_e": row["nb_e"],
        })

    env.close()
    return pd.DataFrame(out_rows)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rcf", type=int, required=True, help="Index 1..4 (A1..A4). Ex: 2 pour A2")
    ap.add_argument("--scd", type=int, required=True, help="Index 1..8 (A1..A8). Ex: 2 pour A2")
    ap.add_argument("--instances_meta", type=str, required=True)
    ap.add_argument("--jobs_csv", type=str, required=True)
    ap.add_argument("--out", type=str, required=True)
    args = ap.parse_args()
    # Convertit vers indices 0-based
    rcf_idx = args.rcf - 1
    scd_idx = args.scd - 1
    if not (0 <= rcf_idx <= 3):
        raise ValueError("--rcf doit être dans [1..4]")
    if not (0 <= scd_idx <= 7):
        raise ValueError("--scd doit être dans [1..8]")

    meta_df = load_instance_meta(args.instances_meta)
    res_df = evaluate_rule_on_instances(meta_df, args.jobs_csv, rcf_idx, scd_idx)
    res_df.to_csv(args.out, index=False)
    print(f"Saved: {args.out}")

if __name__ == "__main__":
    main()
