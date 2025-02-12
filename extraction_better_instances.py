import pandas as pd

# Charger le fichier CSV
file_path = "results/detailed_comparison_report_for_experience_6.csv"
df = pd.read_csv(file_path)

# Identifier les instances où Rule-Based est meilleur ou égal
df_worse_or_equal = df[df["rule based tardiness cost"] <= df["rl algo tardiness cost"]]

# Filtrer uniquement les instances où RL est strictement meilleur
df_rl_better = df[df["rl algo tardiness cost"] < df["rule based tardiness cost"]]

# Exclure les instances où elles apparaissent dans la liste où Rule-Based est meilleur
key_columns = ["n", "m", "X"]
# df_rl_better = df_rl_better[~df_rl_better.set_index(key_columns).index.isin(df_worse_or_equal.set_index(key_columns).index)]

# Calculer la différence de performance pour chaque instance
df_rl_better["Performance Difference"] = df_rl_better["rule based tardiness cost"] - df_rl_better["rl algo tardiness cost"]

# Regrouper par (n, m, X) et conserver uniquement les instances où RL est meilleur au moins 2 fois
summary = df_rl_better.groupby(key_columns).agg(
    count=("Performance Difference", "size"),  # Nombre de tests où RL est meilleur
    performance_differences=("Performance Difference", lambda x: list(x))  # Liste des différences
).reset_index()

# Filtrer les instances où RL est meilleur dans au moins 2 tests
summary = summary[summary["count"] >= 2]

# Supprimer la colonne 'count' car elle n'est plus nécessaire
summary = summary.drop(columns=["count"])

# Sauvegarder le résumé dans un fichier CSV
summary_file = "results/filtered_rl_better_instances_6.csv"
summary[key_columns].to_csv(summary_file, index=False)

print(f"✅ Résumé enregistré dans : {summary_file}")
