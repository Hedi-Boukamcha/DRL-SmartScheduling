
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


# ============================================================
# Configuration
# ============================================================

INPUT_CSV = "synthetic_all_algorithms_results_group_dependent.csv"
OUTPUT_DIR = "ppo_comparison_outputs_3"

# Choix :
# - "relative_pct"  -> 100 * (algo - PPO) / algo
# - "absolute_diff" -> algo - PPO
METRIC = "absolute_diff"

COMPARISONS = {
    "A2C_vs_PPO": "A2C_tardiness_cost",
    "IG_50_vs_PPO": "IG_50iter_tardiness_cost",
    "IG_300_vs_PPO": "IG_300iter_tardiness_cost",
    "GA_50_vs_PPO": "GA_50iter_tardiness_cost",
    "GA_300_vs_PPO": "GA_300iter_tardiness_cost",
}

PPO_COL = "PPO_tardiness_cost"

# Groupes comme dans ton exemple
N_GROUPS = [
    (50, 80),
    (100, 120, 150),

]

M_GROUPS = [
    (3, 4),
    (6, 8),
]

X_GROUPS = [
    (3, 4),
    (6, 8),
]

LAMBDA_GROUPS = [
    (25, 35, 45),
    (60, 100),
]


# ============================================================
# Fonctions utilitaires
# ============================================================

def set_label(values):
    return "{" + ",".join(str(v) for v in values) + "}"


def map_to_group(value, groups):
    for g in groups:
        if value in g:
            return set_label(g)
    return None


def compute_metric(df, algo_col, ppo_col=PPO_COL, metric=METRIC):
    if metric == "absolute_diff":
        return df[algo_col] - df[ppo_col]
    if metric == "relative_pct":
        denom = df[algo_col].replace(0, np.nan)
        return 100.0 * (df[algo_col] - df[ppo_col]) / denom
    raise ValueError(f"Unsupported metric: {metric}")


def summarize_by_groups(df, value_col):
    rows = []
    group_cols = ["n_group", "m_group", "X_group", "lambda_group"]

    for keys, g in df.groupby(group_cols, sort=False):
        values = g[value_col].dropna().to_numpy()
        if len(values) == 0:
            continue

        n_group, m_group, X_group, lambda_group = keys
        rows.append({
            "n": n_group,
            "m": m_group,
            "X": X_group,
            "λ": lambda_group,
            "min": np.min(values),
            "Q1": np.percentile(values, 25),
            "median": np.percentile(values, 50),
            "Q3": np.percentile(values, 75),
            "mean": np.mean(values),
            "max": np.max(values),
            "count": len(values),
        })

    if not rows:
        return pd.DataFrame(columns=["n", "m", "X", "λ", "min", "Q1", "median", "Q3", "mean", "max", "count"])

    return pd.DataFrame(rows)[["n", "m", "X", "λ", "min", "Q1", "median", "Q3", "mean", "max", "count"]]


def format_summary(summary):
    out = summary.copy()
    num_cols = ["min", "Q1", "median", "Q3", "mean", "max"]
    if not out.empty:
        out[num_cols] = out[num_cols].round(2)
    return out


def save_latex_table(summary, caption, out_tex):
    if summary.empty:
        out_tex.write_text("% No data for this subset.\n", encoding="utf-8")
        return

    export_df = format_summary(summary).drop(columns=["count"])
    latex = export_df.to_latex(
        index=False,
        escape=False,
        column_format="llllrrrrrr",
        caption=caption,
    )
    out_tex.write_text(latex, encoding="utf-8")


def make_boxplot(df, value_col, title, ylabel, out_png):
    grouped = []
    labels = []

    for keys, g in df.groupby(["n_group", "m_group", "X_group", "lambda_group"], sort=False):
        values = g[value_col].dropna().to_numpy()
        if len(values) == 0:
            continue

        grouped.append(values)
        n_group, m_group, X_group, lambda_group = keys
        labels.append(
            f"n={n_group}\n"
            f"m={m_group}\n"
            f"X={X_group}\n"
            f"λ={lambda_group}"
        )

    if not grouped:
        return

    plt.figure(figsize=(max(12, len(grouped) * 1.1), 6))
    plt.boxplot(grouped, tick_labels=labels, showfliers=True)
    plt.title(title)
    plt.ylabel(ylabel)
    plt.xlabel("Parameter groups")
    plt.xticks(rotation=45, ha="right")
    plt.tight_layout()
    plt.savefig(out_png, dpi=200, bbox_inches="tight")
    plt.close()


def safe_name(text):
    return (
        text.replace(" ", "_")
            .replace("=", "")
            .replace(",", "_")
            .replace("{", "")
            .replace("}", "")
            .replace("(", "")
            .replace(")", "")
    )


def prepare_dataframe(csv_path):
    df = pd.read_csv(csv_path)

    required_cols = {
        "instance_id",
        PPO_COL,
        "A2C_tardiness_cost",
        "IG_50iter_tardiness_cost",
        "IG_300iter_tardiness_cost",
        "GA_50iter_tardiness_cost",
        "GA_300iter_tardiness_cost",
        "n",
        "m",
        "X",
        "arrival_rate",
        "nb_e",
        "nb_f",
    }

    missing = required_cols - set(df.columns)
    if missing:
        raise ValueError(f"Missing columns: {sorted(missing)}")

    int_cols = ["instance_id", "n", "m", "X", "arrival_rate", "nb_e", "nb_f"]
    for col in int_cols:
        df[col] = pd.to_numeric(df[col], errors="coerce").fillna(0).astype(int)

    cost_cols = [
        PPO_COL,
        "A2C_tardiness_cost",
        "IG_50iter_tardiness_cost",
        "IG_300iter_tardiness_cost",
        "GA_50iter_tardiness_cost",
        "GA_300iter_tardiness_cost",
    ]
    for col in cost_cols:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    df["n_group"] = df["n"].apply(lambda v: map_to_group(v, N_GROUPS))
    df["m_group"] = df["m"].apply(lambda v: map_to_group(v, M_GROUPS))
    df["X_group"] = df["X"].apply(lambda v: map_to_group(v, X_GROUPS))
    df["lambda_group"] = df["arrival_rate"].apply(lambda v: map_to_group(v, LAMBDA_GROUPS))

    df = df.dropna(subset=["n_group", "m_group", "X_group", "lambda_group"]).copy()
    return df


def export_for_subset(subset_df, subset_name, output_root):
    subset_dir = output_root / safe_name(subset_name)
    subset_dir.mkdir(parents=True, exist_ok=True)

    for comparison_name, algo_col in COMPARISONS.items():
        metric_col = f"{comparison_name}_metric"
        subset_df[metric_col] = compute_metric(subset_df, algo_col, metric=METRIC)

        summary = summarize_by_groups(subset_df, metric_col)
        summary_export = format_summary(summary)

        csv_path = subset_dir / f"{comparison_name}_summary.csv"
        tex_path = subset_dir / f"{comparison_name}_summary.tex"
        png_path = subset_dir / f"{comparison_name}_boxplot.png"

        summary_export.to_csv(csv_path, index=False)

        caption = f"{comparison_name} | {subset_name} | metric={METRIC}"
        save_latex_table(summary, caption, tex_path)

        ylabel = (
            "Gap (%) = 100 * (algo - PPO) / algo"
            if METRIC == "relative_pct"
            else "Difference = algo - PPO"
        )

        make_boxplot(
            subset_df,
            metric_col,
            title=caption,
            ylabel=ylabel,
            out_png=png_path,
        )


def main():
    input_path = Path(INPUT_CSV)
    if not input_path.exists():
        raise FileNotFoundError(f"Input CSV not found: {input_path.resolve()}")

    out_dir = Path(OUTPUT_DIR)
    out_dir.mkdir(parents=True, exist_ok=True)

    df = prepare_dataframe(input_path)

    # 1) Séparation exacte par paire (nb_e, nb_f)
    pairs = (
        df[["nb_e", "nb_f"]]
        .drop_duplicates()
        .sort_values(["nb_e", "nb_f"])
        .itertuples(index=False, name=None)
    )

    pair_dir = out_dir / "by_nb_e_nb_f_pair"
    pair_dir.mkdir(parents=True, exist_ok=True)

    for nb_e_value, nb_f_value in pairs:
        subset = df[(df["nb_e"] == nb_e_value) & (df["nb_f"] == nb_f_value)].copy()
        if not subset.empty:
            export_for_subset(subset, f"nb_e={nb_e_value}, nb_f={nb_f_value}", pair_dir)

    # 2) Agrégation par nb_e uniquement
    by_nbe_dir = out_dir / "by_nb_e"
    by_nbe_dir.mkdir(parents=True, exist_ok=True)

    for nb_e_value in sorted(df["nb_e"].unique()):
        subset = df[df["nb_e"] == nb_e_value].copy()
        if not subset.empty:
            export_for_subset(subset, f"nb_e={nb_e_value}", by_nbe_dir)

    # 3) Agrégation par nb_f uniquement
    by_nbf_dir = out_dir / "by_nb_f"
    by_nbf_dir.mkdir(parents=True, exist_ok=True)

    for nb_f_value in sorted(df["nb_f"].unique()):
        subset = df[df["nb_f"] == nb_f_value].copy()
        if not subset.empty:
            export_for_subset(subset, f"nb_f={nb_f_value}", by_nbf_dir)

    print(f"Outputs saved in: {out_dir.resolve()}")


if __name__ == "__main__":
    main()
