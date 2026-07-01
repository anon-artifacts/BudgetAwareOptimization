#!/usr/bin/env python3

import argparse
import pandas as pd
import subprocess
import shlex


def build_budget_arg(opt_name, budgets):
    return f"{opt_name}:{','.join(str(b).strip() for b in budgets)}"


def main():
    parser = argparse.ArgumentParser(
        description="Run Scott-Knott tournament comparisons from CSV."
    )

    parser.add_argument(
        "--csv",
        required=True,
        help="CSV containing optimizer 1, optimizer 2, and budgets columns",
    )

    parser.add_argument(
        "--results_dir",
        default="results",
        help="Results directory (default: results)",
    )

    parser.add_argument(
        "--dry_run",
        action="store_true",
        help="Print commands without executing",
    )

    args = parser.parse_args()

    df = pd.read_csv(args.csv)

    required_cols = {"optimizer 1", "optimizer 2", "budgets"}
    missing = required_cols - set(df.columns)

    if missing:
        raise ValueError(f"Missing columns: {missing}")

    for _, row in df.iterrows():
        opt1 = str(row["optimizer 1"]).strip()
        opt2 = str(row["optimizer 2"]).strip()

        budgets = [
            b.strip()
            for b in str(row["budgets"]).split(",")
            if b.strip()
        ]

        cmd = [
            "python3.10",
            "rq1_scott_knott.py",
            "--results_dir",
            args.results_dir,
            "--optimizers",
            opt1,
            opt2,
            "--budgets",
            build_budget_arg(opt1, budgets),
            build_budget_arg(opt2, budgets),
        ]

        print("\nRunning:")
        print(" ".join(shlex.quote(x) for x in cmd))

        if not args.dry_run:
            subprocess.run(cmd, check=True)


if __name__ == "__main__":
    main()