import pandas as pd
import matplotlib.pyplot as plt

# --- Fichiers d'entrée ---
jobs_file = "new_instances/jobs_test_for_generic_model_per_type_all_n_m_X_arrival_rate_nb_f_nb_e.csv"
meta_file = "new_instances/instances_test_for_generic_model_per_type_all_n_m_X_arrival_rate_nb_f_nb_e_metadata.csv"

# --- Chargement des fichiers ---
jobs = pd.read_csv(jobs_file)
meta = pd.read_csv(meta_file)

# --- Filtrage des instances ---
filtered_meta = meta[
    (meta["n"].isin([50, 80])) &
    (meta["m"].isin([3, 4])) &
    (meta["X"].isin([6, 8])) &
    (meta["arrival_rate"].isin([25, 35, 45])) &
    (meta["nb_e"].isin(["0", 0, "-"])) &
    (meta["nb_f"].isin(["0", 0, "-"]))
]

# --- Extraction des lignes correspondantes dans le fichier jobs ---
penalty_values = []
for _, row in filtered_meta.iterrows():
    start, end = int(row["start"]), int(row["end"])
    instance_rows = jobs.iloc[start:end]
    penalty_values.extend(instance_rows["unit tardiness penalty"].tolist())

# --- Sauvegarde dans un CSV ---
output_csv = "filtered_unit_tardiness_penalty.csv"
pd.DataFrame({"unit_tardiness_penalty": penalty_values}).to_csv(output_csv, index=False)

# --- Visualisation de la distribution ---
plt.figure(figsize=(8, 5))
plt.hist(penalty_values, bins=20, color='steelblue', edgecolor='black', alpha=0.7)
plt.title("Distribution des valeurs de 'unit tardiness penalty'")
plt.xlabel("unit tardiness penalty")
plt.ylabel("Fréquence")
plt.grid(True, linestyle='--', alpha=0.5)
plt.tight_layout()
plt.savefig("unit_tardiness_penalty_distribution.png", dpi=300)
plt.close()

print(f"✅ Extraction terminée.")
print(f"→ Fichier CSV : {output_csv}")
print(f"→ Image : unit_tardiness_penalty_distribution.png")
