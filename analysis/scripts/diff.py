# add_perf_diff.py
# -*- coding: utf-8 -*-

import argparse
from pathlib import Path
import pandas as pd
import numpy as np

def parse_args():
    p = argparse.ArgumentParser(
        description="Ajoute des colonnes de différence de performance à un CSV existant (PPO vs RuleBased)."
    )
    p.add_argument("--in", dest="inp", required=True,
                   help="Chemin du CSV déjà généré (ex: reports/full_summary.csv)")
    p.add_argument("--out", dest="outp", default=None,
                   help="Chemin de sortie. Par défaut: <input_basename>_with_delta.csv dans le même dossier.")
    p.add_argument("--in-place", action="store_true",
                   help="Écraser le fichier d'entrée (pas de fichier de sortie séparé).")
    return p.parse_args()

def main():
    args = parse_args()
    inp = Path(args.inp)
    if not inp.is_file():
        raise SystemExit(f"Fichier introuvable: {inp}")

    df = pd.read_csv(inp)

    # Vérifs minimales
    required = {"PPO", "RuleBased"}
    missing = required - set(df.columns)
    if missing:
        raise SystemExit(f"Colonnes manquantes dans {inp}: {missing}")

    # Calculs
    df["Delta"] = df["PPO"] - df["RuleBased"]
    # Gestion division par zéro éventuelle
    df["DeltaPct"] = np.where(
        df["RuleBased"] == 0,
        np.nan,
        (df["Delta"] / df["RuleBased"]) * 100.0
    )
    df["Winner"] = np.where(
        df["PPO"] < df["RuleBased"], "PPO",
        np.where(df["PPO"] > df["RuleBased"], "RuleBased", "Tie")
    )

    # Optionnel: arrondir pour lecture (tu peux ajuster)
    df["PPO"] = df["PPO"].astype(float).round(6)
    df["RuleBased"] = df["RuleBased"].astype(float).round(6)
    df["Delta"] = df["Delta"].astype(float).round(6)
    df["DeltaPct"] = df["DeltaPct"].astype(float).round(3)

    # Réordonner pour placer les colonnes calculées après RuleBased
    def reorder(cols):
        base_order = ["param", "value", "RCF", "SCD", "PPO", "RuleBased", "Delta", "DeltaPct", "Winner", "num_instances", "source_file"]
        return [c for c in base_order if c in cols] + [c for c in cols if c not in base_order]

    df = df[reorder(df.columns.tolist())]

    # Sortie
    if args.in_place:
        outp = inp
    else:
        outp = Path(args.outp) if args.outp else inp.with_name(inp.stem + "_with_delta.csv")

    df.to_csv(outp, index=False)
    print(f"Écrit: {outp}")

if __name__ == "__main__":
    main()
