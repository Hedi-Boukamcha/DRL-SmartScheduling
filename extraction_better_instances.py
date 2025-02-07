import pandas as pd

# Charger le fichier CSV
file_path = "results/detailed_comparison_report_for_experience_2.csv"
df = pd.read_csv(file_path)

# Identifier les instances où Rule-Based est meilleur ou égal
df_worse_or_equal = df[df["rule based tardiness cost"] <= df["rl algo tardiness cost"]]

# Filtrer uniquement les instances où RL est strictement meilleur
df_rl_better = df[df["rl algo tardiness cost"] < df["rule based tardiness cost"]]

# Exclure les instances où elles apparaissent dans la liste où Rule-Based est meilleur
key_columns = ["n", "m", "X"]
df_rl_better = df_rl_better[~df_rl_better.set_index(key_columns).index.isin(df_worse_or_equal.set_index(key_columns).index)]

# Calculer la différence de performance pour chaque instance
df_rl_better["Performance Difference"] = df_rl_better["rule based tardiness cost"] - df_rl_better["rl algo tardiness cost"]

# Regrouper par (n, m, X) et ajouter la liste des différences de performance
summary = df_rl_better.groupby(["n", "m", "X"]).agg(
    count=("Performance Difference", "size"),  # Nombre d'occurrences
    performance_differences=("Performance Difference", lambda x: list(x)),  # Liste des différences
    total_performance_gain=("Performance Difference", "sum")  # Somme des différences
).reset_index()

# Trier par la somme totale des gains obtenus par RL (ordre décroissant)
summary = summary.sort_values(by="total_performance_gain", ascending=False)

# Sauvegarder le résumé dans un fichier CSV
summary_file = "results/rl_better_summary_sorted_2.csv"
summary.to_csv(summary_file, index=False)


print(f"✅ Résumé trié enregistré dans : {summary_file}")
