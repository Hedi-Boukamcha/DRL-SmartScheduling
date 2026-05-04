# #!/usr/bin/env python
# import pandas as pd
# import matplotlib.pyplot as plt
# from pathlib import Path

# # -------------------------------------------------------------------
# # Paramètres de base
# # -------------------------------------------------------------------
# SCORES_PATH = Path("reports_tardiness_large_with_fine_tune/per_instance_scores_n200_20251205_011328.csv")
# META_PATH = Path("new_instances_2/filtered_test_large_instance_metadata.csv")

# OUTPUT_CSV = Path("summary_groups_n200.csv")
# OUTPUT_PNG = Path("boxplot_diff_rule_minus_ppo_n200.png")

# # Décalage entre instance_id et episode
# INSTANCE_SHIFT = 12000

# # -------------------------------------------------------------------
# # 1. Chargement des fichiers
# # -------------------------------------------------------------------
# # On enlève les colonnes n, m, X, ... du premier fichier (elles sont vides)
# scores = pd.read_csv(SCORES_PATH)
# cols_to_drop = ["n", "m", "X", "arrival_rate", "nb_f", "nb_e"]
# scores = scores.drop(columns=[c for c in cols_to_drop if c in scores.columns])

# # On force nb_f et nb_e en string pour garder les '-' correctement
# meta = pd.read_csv(
#     META_PATH,
#     dtype={"nb_f": "string", "nb_e": "string"}
# )

# # On reconstruit l'index "episode" à partir de instance_id
# meta["episode"] = meta["instance_id"] - INSTANCE_SHIFT

# # On nettoie nb_f et nb_e
# meta["nb_f"] = meta["nb_f"].astype("string").str.strip()
# meta["nb_e"] = meta["nb_e"].astype("string").str.strip()

# # On ne garde que les colonnes utiles dans le metadata
# meta_keep = meta[["episode", "n", "m", "X", "arrival_rate", "nb_f", "nb_e"]]

# # Jointure sur "episode"
# df = scores.merge(meta_keep, on="episode", how="left")

# # -------------------------------------------------------------------
# # 2. Filtre sur nb_f et nb_e (0 ou '-'), et sur n = 200
# # -------------------------------------------------------------------
# mask_nb = df["nb_f"].isin(["0", "-"]) & df["nb_e"].isin(["0", "-"])
# df = df[mask_nb].copy()

# df = df[df["n"] == 200].copy()

# # -------------------------------------------------------------------
# # 3. Nouvelle variable : diff_rule_minus_ppo = - diff_ppo_minus_rule
# # -------------------------------------------------------------------
# df["diff_rule_minus_ppo"] = -df["diff_ppo_minus_rule"]

# # -------------------------------------------------------------------
# # 4. Définition des groupes m, X, arrival_rate
# # -------------------------------------------------------------------
# def group_m(value):
#     if value in [3, 4]:
#         return "{3,4}"
#     if value in [6, 8]:
#         return "{6,8}"
#     return "autre"

# def group_X(value):
#     if value in [3, 4]:
#         return "{3,4}"
#     if value in [6, 8]:
#         return "{6,8}"
#     return "autre"

# def group_lambda(value):
#     if value in [25, 35, 45]:
#         return "{25,35,45}"
#     if value in [60, 100]:
#         return "{60,100}"
#     return "autre"

# df["m_group"] = df["m"].apply(group_m)
# df["X_group"] = df["X"].apply(group_X)
# df["lambda_group"] = df["arrival_rate"].apply(group_lambda)

# # On garde uniquement les 8 groupes d'intérêt
# df = df[
#     (df["m_group"] != "autre")
#     & (df["X_group"] != "autre")
#     & (df["lambda_group"] != "autre")
# ].copy()

# # -------------------------------------------------------------------
# # 5. Statistiques par groupe
# # -------------------------------------------------------------------
# group_cols = ["m_group", "X_group", "lambda_group"]

# stats = df.groupby(group_cols)["diff_rule_minus_ppo"].agg(
#     minimum="min",
#     Q1=lambda s: s.quantile(0.25),
#     median="median",
#     Q3=lambda s: s.quantile(0.75),
#     mean="mean",
#     maximum="max",
#     count="count",
# ).reset_index()

# # Colonne n (toujours 200, écrit comme dans ton tableau LaTeX)
# stats.insert(0, "n", "{200}")

# # Arrondi des valeurs numériques (optionnel)
# numeric_cols = ["minimum", "Q1", "median", "Q3", "mean", "maximum"]
# stats[numeric_cols] = stats[numeric_cols].round(2)

# # Sauvegarde en CSV
# stats.to_csv(OUTPUT_CSV, index=False)
# print(f"Résumé sauvegardé dans: {OUTPUT_CSV}")

# # -------------------------------------------------------------------
# # 6. Boxplots par groupe (une boîte par groupe)
# # -------------------------------------------------------------------
# # Ordre explicite des 8 groupes
# group_order = [
#     ("{3,4}", "{3,4}", "{25,35,45}"),
#     ("{3,4}", "{3,4}", "{60,100}"),
#     ("{3,4}", "{6,8}", "{25,35,45}"),
#     ("{3,4}", "{6,8}", "{60,100}"),
#     ("{6,8}", "{3,4}", "{25,35,45}"),
#     ("{6,8}", "{3,4}", "{60,100}"),
#     ("{6,8}", "{6,8}", "{25,35,45}"),
#     ("{6,8}", "{6,8}", "{60,100}"),
# ]

# data = []
# labels = []

# for m_g, X_g, lam_g in group_order:
#     subset = df[
#         (df["m_group"] == m_g)
#         & (df["X_group"] == X_g)
#         & (df["lambda_group"] == lam_g)
#     ]
#     if not subset.empty:
#         data.append(subset["diff_rule_minus_ppo"].values)
#         labels.append(f"m={m_g}, X={X_g}, λ={lam_g}")

# if data:
#     plt.figure(figsize=(14, 6))
#     plt.boxplot(data, labels=labels, showmeans=True)
#     plt.xticks(rotation=30, ha="right")
#     plt.ylabel("diff_rule_minus_ppo")
#     plt.tight_layout()
#     plt.savefig(OUTPUT_PNG, dpi=300)
#     print(f"Boxplot sauvegardé dans: {OUTPUT_PNG}")
# else:
#     print("Aucun groupe avec des données pour tracer le boxplot.")


#!/usr/bin/env python3
from pathlib import Path

# Dossier source (là où sont tes scripts actuels)
SOURCE_DIR = Path("slurm_scripts")

# Nouveau dossier cible
TARGET_DIR = Path("slurm_scripts_tmpvenv")

# Valeurs de n que tu veux dans les nouveaux scripts
N_VALUES = [50, 80, 100, 120, 150, 200, 250]

# Bloc environnement ancien à remplacer
OLD_ENV_BLOCK = """# Création d'un environnement propre
source ~/projects/def-adhaj/wakhe5/rllib_env/bin/activate
"""

# Nouveau bloc environnement avec venv sur $SLURM_TMPDIR
NEW_ENV_BLOCK = """# Création d'un environnement virtuel local au noeud
python -m venv $SLURM_TMPDIR/rllib_env

# Activation de l'environnement
source $SLURM_TMPDIR/rllib_env/bin/activate

# Installation des dépendances (mode hors-ligne avec --no-index)
pip install --upgrade pip --no-index
pip install --no-index -r requirement.txt

"""

# Modèle pour les NOUVEAUX scripts n=50,80,100,120,150,200,250
N_TEMPLATE = """#!/bin/bash
#SBATCH --nodes=1
#SBATCH --cpus-per-task=2
#SBATCH --time=72:00:00
#SBATCH --gpus=1
#SBATCH --mem=16G
#SBATCH --account=def-adhaj
#SBATCH --mail-user=wael.khemakhem.1@ulaval.ca
#SBATCH --mail-type=FAIL
#SBATCH --job-name=generic_vs_rules_n{n}
#SBATCH --output=./outputs/logs_generic_vs_rules_n{n}.out

module load python/3.11
module load gcc arrow/17.0.0

# Création d'un environnement virtuel local au noeud
python -m venv $SLURM_TMPDIR/rllib_env

# Activation de l'environnement
source $SLURM_TMPDIR/rllib_env/bin/activate

# Installation des dépendances (mode hors-ligne avec --no-index)
pip install --upgrade pip --no-index
pip install --no-index -r requirement.txt

echo "Using Python: $(which python)"
echo "Ray version: $(python -c 'import ray; print(ray.__version__)')"

# Démarrer Ray sans dashboard
export RAY_DASHBOARD_HOST=127.0.0.1
export PYTHONWARNINGS="ignore::DeprecationWarning"

# Lancer le script Python avec le bon n
python ./generic_model_vs_best_performing_rules.py --n {n}

# Désactivation de l'environnement
deactivate
"""

def main():
    # Création du dossier cible
    TARGET_DIR.mkdir(parents=True, exist_ok=True)

    # 1) Copier tous les scripts existants SAUF ceux de type n_*
    for sh_path in SOURCE_DIR.glob("*.sh"):
        name = sh_path.name

        # On ignore les anciens scripts n_* (on va recréer ceux qu'on veut)
        if name.startswith("run_generic_vs_rules_n_"):
            continue

        content = sh_path.read_text()

        # Remplacement du bloc environnement s'il existe
        if OLD_ENV_BLOCK in content:
            content = content.replace(OLD_ENV_BLOCK, NEW_ENV_BLOCK)
        else:
            # Si le bloc n'est pas trouvé, on laisse tel quel
            print(f"[AVERTISSEMENT] Bloc env non trouvé dans {name}, copie sans modification.")

        target_path = TARGET_DIR / name
        target_path.write_text(content)
        target_path.chmod(0o750)

    # 2) Générer les NOUVEAUX scripts pour n = 50,80,100,120,150,200,250
    for n in N_VALUES:
        script_name = f"run_generic_vs_rules_n_{n}.sh"
        target_path = TARGET_DIR / script_name
        target_path.write_text(N_TEMPLATE.format(n=n))
        target_path.chmod(0o750)

    print(f"Scripts générés dans: {TARGET_DIR.resolve()}")

if __name__ == "__main__":
    main()
