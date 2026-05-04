import pandas as pd
import numpy as np

INPUT_CSV = "synthetic_all_algorithms_results_group_dependent.csv"
OUTPUT_LATEX = "ppo_comparison_tables.tex"

comparisons = {
    "A2C": "A2C_tardiness_cost",
    "IG50": "IG_50iter_tardiness_cost",
    "IG300": "IG_300iter_tardiness_cost",
    "GA50": "GA_50iter_tardiness_cost",
    "GA300": "GA_300iter_tardiness_cost"
}

df = pd.read_csv(INPUT_CSV)

# difference metric
for name, col in comparisons.items():
    df[f"{name}_diff"] = df[col] - df["PPO_tardiness_cost"]

# groups
n_groups = [
    [50,80],
    [100,120,150],
    [200],
    [250]
]

m_groups = [[3,4],[6,8]]
X_groups = [[3,4],[6,8]]
lambda_groups = [[25,35,45],[60,100]]

def group_label(value, groups):
    for g in groups:
        if value in g:
            return "{" + ",".join(map(str,g)) + "}"
    return None

df["n_group"] = df["n"].apply(lambda x: group_label(x,n_groups))
df["m_group"] = df["m"].apply(lambda x: group_label(x,m_groups))
df["X_group"] = df["X"].apply(lambda x: group_label(x,X_groups))
df["lambda_group"] = df["arrival_rate"].apply(lambda x: group_label(x,lambda_groups))

tables = []

for algo in comparisons.keys():

    metric = f"{algo}_diff"

    rows = []

    for (n,m,X,l), g in df.groupby(["n_group","m_group","X_group","lambda_group"]):

        vals = g[metric]

        rows.append({
            "n": n,
            "m": m,
            "X": X,
            "λ": l,
            "min": vals.min(),
            "Q1": vals.quantile(.25),
            "median": vals.quantile(.5),
            "Q3": vals.quantile(.75),
            "mean": vals.mean(),
            "max": vals.max()
        })

    tab = pd.DataFrame(rows)

    # find max median to bold
    max_med = tab["median"].max()

    latex_rows = ""
    for _, r in tab.iterrows():

        med = f"\\textbf{{{r['median']:.2f}}}" if r["median"] == max_med else f"{r['median']:.2f}"

        latex_rows += f"""{r['n']} & {r['m']} & {r['X']} & {r['λ']} & {r['min']:.2f} & {r['Q1']:.2f} & {med} & {r['Q3']:.2f} & {r['mean']:.2f} & {r['max']:.2f} \\\\\n"""
    table = f"""
\\begin{{table*}}[htbp]
\\centering
\\footnotesize
\\setlength{{\\tabcolsep}}{{2pt}}
\\caption{{Statistics of the tardiness cost difference between PPO and {algo}.}}
\\begin{{tabular}}{{llll@{{\\hskip 6pt}}|@{{\\hskip 6pt}}rrrrrr}}
\\toprule
\\(n\\) & \\(m\\) & \\(X\\) & \\(\\lambda\\) & min & Q1 & median & Q3 & mean & max \\\\
\\midrule
{latex_rows}
\\bottomrule
\\end{{tabular}}
\\end{{table*}}

"""

    tables.append(table)

with open(OUTPUT_LATEX,"w") as f:
    f.write("\n".join(tables))

print("Latex file generated:", OUTPUT_LATEX)