import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import os

# ============================================================
# Publication-quality settings
# Large fonts because the PDF will be shrunk in LaTeX
# ============================================================
plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman", "Times", "DejaVu Serif"],
    "mathtext.fontset": "stix",

    "axes.labelsize": 26,
    "axes.titlesize": 28,
    "axes.titleweight": "bold",

    "legend.fontsize": 22,
    "legend.title_fontsize": 23,

    "xtick.labelsize": 23,
    "ytick.labelsize": 23,

    "axes.linewidth": 2.0,
    "xtick.major.width": 1.8,
    "ytick.major.width": 1.8,
    "xtick.major.size": 7,
    "ytick.major.size": 7,

    "figure.dpi": 300,
    "savefig.dpi": 300,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})


def clean_numeric(series):
    """
    Convert a column to numeric and turn null-like strings into NaN.
    Handles None, null, NaN, empty strings, and invalid numeric values.
    """
    return pd.to_numeric(
        series.replace(["None", "none", "NULL", "null", "NaN", "nan", ""], np.nan),
        errors="coerce"
    )


def generate_performance_plots(csv_file, target_optimizers, output_filename="performance.pdf"):
    """
    Generates publication-quality line charts for d2h mean and d2h std
    over evaluation budgets.
    """
    if not os.path.exists(csv_file):
        print(f"Error: {csv_file} not found.")
        return

    df = pd.read_csv(csv_file)
    budgets = [30, 50, 100, 200]

    palette = sns.color_palette("tab10", n_colors=len(target_optimizers))
    markers = ['o', 's', '^', 'D', 'v', '<', '>', 'p', '*', 'h', 'X']

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(20, 8))

    for i, opt in enumerate(target_optimizers):
        means, stds = [], []
        marker = markers[i % len(markers)]

        for b in budgets:
            c_mean = f"{opt}-{b}_mean"
            c_std = f"{opt}-{b}_std"

            if c_mean in df.columns:
                vals = clean_numeric(df[c_mean]).replace([np.inf, -np.inf], np.nan)
                means.append(vals.mean(skipna=True))
            else:
                means.append(np.nan)

            if c_std in df.columns:
                vals = clean_numeric(df[c_std]).replace([np.inf, -np.inf], np.nan)
                stds.append(vals.mean(skipna=True))
            else:
                stds.append(np.nan)

        ax1.plot(
            budgets,
            means,
            marker=marker,
            markersize=14,
            markeredgewidth=1.8,
            label=opt,
            color=palette[i],
            linewidth=4.0
        )

        ax2.plot(
            budgets,
            stds,
            marker=marker,
            markersize=14,
            markeredgewidth=1.8,
            label=opt,
            color=palette[i],
            linewidth=4.0
        )

    for ax in [ax1, ax2]:
        ax.set_xticks(budgets)
        ax.grid(True, linestyle=":", alpha=0.65, linewidth=1.4)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.tick_params(axis="both", which="major", length=7, width=1.8)

    ax1.set_title("Mean Performance (d2h)")
    ax1.set_xlabel("Evaluation Budget")
    ax1.set_ylabel("Mean d2h, lower is better")

    ax2.set_title("Performance Stability ($\\sigma$)")
    ax2.set_xlabel("Evaluation Budget")
    ax2.set_ylabel("Standard Deviation")

    handles, labels = ax1.get_legend_handles_labels()

    fig.legend(
        handles,
        labels,
        loc="center left",
        bbox_to_anchor=(1.01, 0.5),
        frameon=False,
        fontsize=22,
        title_fontsize=23
    )

    plt.tight_layout(rect=[0, 0, 0.84, 1])
    plt.savefig(output_filename, bbox_inches="tight")
    plt.close()

    print(f"Publication-quality performance plot saved as {output_filename}")


def plot_runtime_across_all_budgets(csv_file, target_optimizers, output_filename="runtime_dist_all.pdf"):
    """
    Generates a grouped log-scaled box plot of runtime distribution.

    Important:
    Runtime is included only if the matching result column is valid.

    Example:
    EZR-100_runtime_mean is counted only when EZR-100_mean is not null.
    """
    if not os.path.exists(csv_file):
        print(f"Error: {csv_file} not found.")
        return

    df = pd.read_csv(csv_file)
    budgets = [30, 50, 100, 200]

    rows = []

    for opt in target_optimizers:
        for b in budgets:
            runtime_col = f"{opt}-{b}_runtime_mean"
            result_col = f"{opt}-{b}_mean"

            if runtime_col not in df.columns:
                continue

            runtime = clean_numeric(df[runtime_col]).replace([np.inf, -np.inf], np.nan)

            if result_col in df.columns:
                result = clean_numeric(df[result_col]).replace([np.inf, -np.inf], np.nan)

                # Runtime is counted only if the optimizer produced a valid result.
                valid_mask = result.notna() & runtime.notna() & (runtime > 0)
            else:
                # If no matching result column exists, do not count the runtime.
                valid_mask = pd.Series(False, index=df.index)

            runtime = runtime[valid_mask]

            # Preserve your original RandomSearch scaling.
            if opt == "RandomSearch":
                runtime = runtime * 0.1

            for val in runtime:
                rows.append({
                    "Optimizer": opt,
                    "Budget": b,
                    "Runtime": val
                })

    if not rows:
        print("Error: No valid runtime values found after filtering null results.")
        return

    df_melted = pd.DataFrame(rows)

    df_melted["Optimizer"] = pd.Categorical(
        df_melted["Optimizer"],
        categories=target_optimizers,
        ordered=True
    )

    df_melted["Budget"] = pd.Categorical(
        df_melted["Budget"],
        categories=budgets,
        ordered=True
    )

    plt.figure(figsize=(22, 9))

    ax = sns.boxplot(
        data=df_melted,
        x="Optimizer",
        y="Runtime",
        hue="Budget",
        palette="viridis",
        width=0.86,
        linewidth=2.2,
        fliersize=3.2,
        saturation=0.95
    )

    ax.set_yscale("log")

    ax.set_title("Runtime Distribution Across Budgets")
    ax.set_xlabel("Optimizer")
    ax.set_ylabel("Mean Runtime in Seconds, log scale")

    ax.grid(True, axis="y", which="both", linestyle=":", alpha=0.65, linewidth=1.4)
    ax.grid(False, axis="x")

    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    ax.tick_params(axis="both", which="major", length=7, width=1.8)

    plt.xticks(rotation=30, ha="right", fontsize=23)
    plt.yticks(fontsize=23)

    plt.legend(
        title="Eval Budget",
        bbox_to_anchor=(1.01, 1),
        loc="upper left",
        frameon=False,
        fontsize=22,
        title_fontsize=23
    )

    plt.tight_layout()
    plt.savefig(output_filename, bbox_inches="tight")
    plt.close()

    print(f"Publication-quality runtime plot saved as {output_filename}")


# ============================================================
# Execution pipeline
# ============================================================
if __name__ == "__main__":

    # RQ1: Budget boundary performance plot
    generate_performance_plots(
        "full.csv",
        target_optimizers=["RandomSearch", "SWAY", "DODGE", "LINE", "EZR"],
        output_filename="RQ1_budget_boundary.pdf"
    )

    # RQ1: Runtime plot
    plot_runtime_across_all_budgets(
        "full.csv",
        target_optimizers=["RandomSearch", "SWAY", "DODGE", "LINE", "EZR"],
        output_filename="RQ1_budget_boundary_runtime.pdf"
    )

    # RQ2: Champion handover performance plot
    generate_performance_plots(
        "full.csv",
        target_optimizers=[
            "TS", "ILS", "PSO", "GA", "SMAC", "DE", "EZR",
            "RandomSearch", "SWAY", "DODGE", "LINE"
        ],
        output_filename="RQ2_champions_handover_perf.pdf"
    )

    # RQ2: Runtime distribution plot
    plot_runtime_across_all_budgets(
        "full.csv",
        target_optimizers=[
            "RandomSearch", "TS", "PSO", "DE", "SMAC", "EZR", "NSGA2", "SPEA2"
        ],
        output_filename="RQ2_runtime_distribution_all_budgets.pdf"
    )