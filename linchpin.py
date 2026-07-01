import os
import re
import pandas as pd
import numpy as np

BUDGETS = [30, 50, 100, 200]
FULL_CSV_PATH = "full.csv"


def load_from_full_csv(filepath):
    if not os.path.exists(filepath):
        return pd.DataFrame()

    df = pd.read_csv(filepath)

    if "Dataset" in df.columns:
        df.set_index("Dataset", inplace=True)
    elif "Unnamed: 0" in df.columns:
        df.set_index("Unnamed: 0", inplace=True)
        df.index.name = "Dataset"

    return df


def main():
    df = load_from_full_csv(FULL_CSV_PATH)

    if df.empty:
        print(f"[!] No valid data loaded. Please ensure '{FULL_CSV_PATH}' exists.")
        return

    # ====================================================================
    # Extract optimizers
    # ====================================================================
    opts = set()

    for col in df.columns:
        m = re.match(r"(.+)-(\d+)_mean$", col)
        if m and int(m.group(2)) in BUDGETS:
            opts.add(m.group(1))

    opts = list(opts)

    # ====================================================================
    # 1. Build d2h and rank cubes
    # ====================================================================
    D = {}  # d2h
    R = {}  # rank

    for ds in df.index:
        D[ds] = {}
        R[ds] = {}

        for b in BUDGETS:
            D[ds][b] = {}
            R[ds][b] = {}

            d2h_vals = {}

            for opt in opts:
                col_mean = f"{opt}-{b}_mean"
                if col_mean in df.columns and pd.notna(df.loc[ds, col_mean]):
                    d2h_vals[opt] = df.loc[ds, col_mean]

            if not d2h_vals:
                continue

            for opt, val in d2h_vals.items():
                D[ds][b][opt] = val

            # Scott-Knott or fallback rank
            has_sk = all(f"{opt}-{b}_tier" in df.columns for opt in d2h_vals.keys())

            if has_sk:
                for opt in d2h_vals.keys():
                    R[ds][b][opt] = df.loc[ds, f"{opt}-{b}_tier"]
            else:
                s = pd.Series(d2h_vals)
                ranks = s.rank(method='min', ascending=True)
                for opt, r in ranks.items():
                    R[ds][b][opt] = r

    # ====================================================================
    # 1.5 Budget-normalized regret cube
    # ====================================================================
    REG = {}

    for ds in df.index:
        REG[ds] = {}

        for b in BUDGETS:
            if b not in D[ds]:
                continue

            REG[ds][b] = {}

            vals = list(D[ds][b].values())
            if len(vals) == 0:
                continue

            dmin = min(vals)
            dmax = max(vals)
            denom = dmax - dmin

            for opt, val in D[ds][b].items():
                if denom == 0:
                    REG[ds][b][opt] = 0.0
                else:
                    REG[ds][b][opt] = (val - dmin) / denom

    # ====================================================================
    # Helper: best optimizer per dataset per budget
    # ====================================================================
    def get_best_opt(ds, b):
        if b not in R[ds] or not R[ds][b]:
            return None

        min_rank = min(R[ds][b].values())
        top_opts = [opt for opt, r in R[ds][b].items() if r == min_rank]

        return min(top_opts, key=lambda opt: D[ds][b][opt])

    # ====================================================================
    # 2. Metrics matrices
    # ====================================================================
    matrix_subopt = {b_ref: {b_tgt: 0.0 for b_tgt in BUDGETS} for b_ref in BUDGETS}
    matrix_rank = {b_ref: {b_tgt: 0.0 for b_tgt in BUDGETS} for b_ref in BUDGETS}
    matrix_d2h = {b_ref: {b_tgt: 0.0 for b_tgt in BUDGETS} for b_ref in BUDGETS}
    matrix_regret = {b_ref: {b_tgt: 0.0 for b_tgt in BUDGETS} for b_ref in BUDGETS}

    # ====================================================================
    # 3. Main loop
    # ====================================================================
    for b_ref in BUDGETS:
        for b_tgt in BUDGETS:

            suboptimal_count = 0
            total_pairs = 0

            rank_lost_list = []
            d2h_lost_list = []
            regret_lost_list = []

            for ds in df.index:

                frozen_opt = get_best_opt(ds, b_ref)
                if frozen_opt is None:
                    continue

                if b_tgt not in R[ds] or frozen_opt not in R[ds][b_tgt]:
                    continue

                total_pairs += 1

                # =========================
                # Rank
                # =========================
                rank_frozen = R[ds][b_tgt][frozen_opt]
                oracle_rank = min(R[ds][b_tgt].values())

                # =========================
                # D2H
                # =========================
                d2h_frozen = D[ds][b_tgt][frozen_opt]
                oracle_d2h = min(D[ds][b_tgt].values())

                # =========================
                # Regret
                # =========================
                regret_frozen = REG[ds][b_tgt][frozen_opt]
                oracle_regret = min(REG[ds][b_tgt].values())

                # =========================
                # Suboptimality
                # =========================
                if rank_frozen > oracle_rank:
                    suboptimal_count += 1

                rank_lost_list.append(rank_frozen - oracle_rank)
                d2h_lost_list.append(d2h_frozen - oracle_d2h)
                regret_lost_list.append(regret_frozen - oracle_regret)

            if total_pairs > 0:
                matrix_subopt[b_ref][b_tgt] = (suboptimal_count / total_pairs) * 100
                matrix_rank[b_ref][b_tgt] = np.mean(rank_lost_list)
                matrix_d2h[b_ref][b_tgt] = np.mean(d2h_lost_list)
                matrix_regret[b_ref][b_tgt] = np.mean(regret_lost_list)

    # ====================================================================
    # 4. Print
    # ====================================================================
    def print_matrix(title, data_matrix, fmt, is_percent=False):
        print(f"\n{title}")
        print("-" * 50)

        header = "Ref\\Tgt | " + " | ".join([f"B={b:<3}" for b in BUDGETS]) + " |"
        print(header)
        print("-" * 50)

        for b_ref in BUDGETS:
            row = f"B={b_ref:<3} | "

            for b_tgt in BUDGETS:
                val = data_matrix[b_ref][b_tgt]
                s = fmt.format(val)
                if is_percent:
                    s += "%"
                row += f"{s:>7} | "

            print(row)

        print("-" * 50)

    print("=" * 90)
    print("COST OF IGNORING BUDGET MIGRATION")
    print("=" * 90)

    print_matrix("1. Suboptimality Rate (%)", matrix_subopt, "{:4.1f}", True)
    print_matrix("2. Mean Rank Loss", matrix_rank, "{:4.1f}")
    print_matrix("3. Mean D2H Loss", matrix_d2h, "{:6.4f}")
    print_matrix("4. Mean Normalized Regret Loss (NEW)", matrix_regret, "{:6.4f}")

    print("=" * 90)


if __name__ == "__main__":
    main()