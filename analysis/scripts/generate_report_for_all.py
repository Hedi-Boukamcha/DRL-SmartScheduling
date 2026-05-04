# build_full_summary.py
# -*- coding: utf-8 -*-

import argparse
from pathlib import Path
from typing import List, Optional
import pandas as pd

# ----- Domaines demandés (tels que fournis) -----
DOMAINS = {
    "n":            [50, 80, 100, 120, 150],
    "m":            [3, 4, 6, 8],
    "X":            [3, 4, 6, 8],
    "arrival_rate": [25, 35, 45, 60, 100],  # aussi pris en charge via 'lambda' dans les noms de fichiers
    "nb_f":         [0, 1, 2, 3, 4],
    "nb_e":         [0, 1, 2, 3, 4],
}

def parse_args():
    p = argparse.ArgumentParser(
        description="Agrège tous les best_rule_summary_* en un seul CSV (un rang par (param, valeur))."
    )
    p.add_argument("--reports-dir", default="/home/wael/myprojects/RMSWithRL/reports",
                   help="Dossier contenant les fichiers best_rule_summary_*.csv")
    p.add_argument("--out", default=None,
                   help="Chemin de sortie CSV (par défaut: reports/full_summary.csv)")
    return p.parse_args()

# ----- Aides nommage fichiers -----
def value_label_for_filename(param: str, value: int) -> str:
    """Pour nb_f/nb_e, la valeur 0 est stockée comme 'dash' dans les noms de fichiers."""
    if param in ("nb_f", "nb_e") and value == 0:
        return "dash"
    return str(value)

def pick_latest(reports_dir: Path, patterns: List[str]) -> Optional[Path]:
    """Retourne le fichier le plus récent qui matche l'un des patterns."""
    candidates = []
    for pat in patterns:
        candidates.extend(reports_dir.glob(pat))
    if not candidates:
        return None
    candidates.sort(key=lambda p: p.stat().st_mtime, reverse=True)
    return candidates[0]

def find_summary_file(reports_dir: Path, param: str, value: int) -> Optional[Path]:
    """
    Trouve le best_rule_summary correspondant au couple (param, value),
    en gérant arrival_rate vs lambda et 0→dash pour nb_f/nb_e.
    """
    label = value_label_for_filename(param, value)
    if param == "arrival_rate":
        patterns = [
            f"best_rule_summary_arrival_rate{label}_*.csv",
            f"best_rule_summary_lambda{label}_*.csv",
        ]
    else:
        patterns = [f"best_rule_summary_{param}{label}_*.csv"]
    return pick_latest(reports_dir, patterns)

def main():
    args = parse_args()
    reports_dir = Path(args.reports_dir)
    if not reports_dir.is_dir():
        raise SystemExit(f"Dossier introuvable: {reports_dir}")

    rows = []
    missing = []

    # ----- Parcours de tous les couples (param, valeur) -----
    for param, values in DOMAINS.items():
        for val in values:
            path = find_summary_file(reports_dir, param, val)
            if path is None:
                missing.append((param, val))
                continue

            df = pd.read_csv(path)
            if df.empty:
                missing.append((param, val))
                continue

            row = df.iloc[0]  # fichiers de synthèse = 1 ligne
            # Valeurs à sortir
            out = {
                "param": param,
                "value": int(val) if isinstance(val, (int, float)) else val,
                "RCF": str(row.get("best_rcf_rule")),
                "SCD": str(row.get("best_scd_rule")),
                "PPO": float(row.get("ppo_score")),
                "RuleBased": float(row.get("best_rule_score")),
                "num_instances": int(row.get("num_instances", 0)),
                "source_file": path.name,
            }
            rows.append(out)

    # ----- Construction du DataFrame final -----
    if not rows:
        raise SystemExit("Aucun fichier best_rule_summary_* correspondant n'a été trouvé.")

    out_df = pd.DataFrame(rows).sort_values(by=["param", "value"]).reset_index(drop=True)

    # Fichier de sortie
    out_path = Path(args.out) if args.out else (reports_dir / "full_summary.csv")
    out_df.to_csv(out_path, index=False)
    print(f"Écrit: {out_path}")
    if missing:
        # Affiche les manquants (utile pour compléter tes runs)
        miss_txt = ", ".join([f"{p}={v}" for p, v in missing])
        print(f"Manquants ({len(missing)}): {miss_txt}")

if __name__ == "__main__":
    main()
