"""
rq_bracket_per_cell.py
======================
Replays your EXACT single-objective tournament bracket (the tree in
populated_so_champ_tournament) separately on each free-attribute CELL (subset of
tasks), using the Scott-Knott _tier columns. The bracket champion of a cell is
written into that cell -> this is the RQ4 footprint / RQ5 guide on the SAME
Scott-Knott basis as your results table (so DE wins where your bracket says DE,
not SMAC).

Winner of a matchup on a cell = the optimizer with the lower MEAN Scott-Knott
tier across that cell's tasks (ties broken by mean d2h, then mean runtime).

All cells are shown as computed; per-cell task count n is reported for context.

If a matchup's pairwise file is missing, it is generated on demand with:
  {python} {sk_script} --results_dir {results} --output <scott_knott>/<file>.csv \
      --optimizers A B --budgets A:{bspec} B:{bspec}
(run with --generate; needs your results/ folder + rq1_scott_knott.py present).

Inputs : scott_knott/ (pairwise _tier files) + optimize/ (raw tables for cells)
Output : rq_bracket_per_cell.csv  +  RQ_Bracket_Footprint.pdf
"""
import os, re, glob, argparse, subprocess, warnings
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
warnings.filterwarnings("ignore"); np.seterr(all="ignore")

plt.rcParams.update({"font.family": "serif", "font.serif": ["Times New Roman"],
                     "axes.titleweight": "bold", "figure.dpi": 300, "pdf.fonttype": 42, "ps.fonttype": 42})

# optimizer -> family (for colouring the footprint)
FAM = {"SA": "Trajectory", "ILS": "Trajectory", "TS": "Trajectory", "HILL": "Trajectory",
       "ONEPLUSONE": "Trajectory",
       "GA": "Evolution", "EDA": "Evolution", "PSO": "Evolution", "DE": "Evolution",
       "GPEI": "Surrogate", "SMAC": "Surrogate", "TPE": "Surrogate",
       "LINE": "Geometric", "EZR": "Geometric", "SWAY": "Geometric", "DODGE": "Geometric",
       "RandomSearch": "Random", "Random": "Random"}
FAM_COLOR = {"Trajectory": "#8da0cb", "Evolution": "#fc8d62", "Surrogate": "#66c2a5",
             "Geometric": "#e78ac3", "Random": "#bdbdbd"}
ALIASES = {"RandomSearch": ["RandomSearch", "Random"], "Random": ["Random", "RandomSearch"]}

# globals set in main
SK_DIR = "scott_knott"; GEN = False
PY = "python3"; SK_SCRIPT = "rq1_scott_knott.py"; RESULTS = "results"; BSPEC = "30,50,100,200"


def find_file(a, b):
    for x in glob.glob(os.path.join(SK_DIR, "**", "*.csv"), recursive=True):
        if "__MACOSX" in x:
            continue
        base = os.path.basename(x)
        for an in ALIASES.get(a, [a]):
            for bn in ALIASES.get(b, [b]):
                if f"_{an}_{bn}." in base or f"_{bn}_{an}." in base:
                    return x
    return None


def generate_file(a, b):
    if not GEN:
        return None
    out = os.path.join(SK_DIR, f"scott_knott_dataset_{a}_{b}.csv")
    cmd = [PY, SK_SCRIPT, "--results_dir", RESULTS, "--output", out,
           "--optimizers", a, b, "--budgets", f"{a}:{BSPEC}", f"{b}:{BSPEC}"]
    print(f"      [gen] {' '.join(cmd)}")
    try:
        subprocess.run(cmd, check=True, capture_output=True)
        return out if os.path.exists(out) else None
    except Exception as e:
        print(f"      [gen-failed] {e}")
        return None


def tier_col(df, tok, b):
    for name in ALIASES.get(tok, [tok]):
        c = f"{name}-{b}_tier"
        if c in df.columns:
            return c
    return None


def metric_mean(df, tok, b, suffix):
    for name in ALIASES.get(tok, [tok]):
        c = f"{name}-{b}_{suffix}"
        if c in df.columns:
            return pd.to_numeric(df[c], errors="coerce").mean()
    return np.nan


def matchup_winner(a, b, tasks, budget):
    """Lower mean Scott-Knott tier over `tasks` wins; tie -> lower mean d2h -> lower mean runtime."""
    if a is None or b is None:
        return a or b
    path = find_file(a, b) or generate_file(a, b)
    if path is None:
        print(f"   [MISSING] {a} vs {b}  -> generate with --generate (or add the file)")
        return None
    df = pd.read_csv(path)
    if "Dataset" in df.columns:
        df = df[df["Dataset"].isin(tasks)]
    ca, cb = tier_col(df, a, budget), tier_col(df, b, budget)
    if ca is None or cb is None:
        print(f"   [no tier cols] {a}/{b} @ {budget} in {os.path.basename(path)}")
        return None
    ta, tb = pd.to_numeric(df[ca], errors="coerce").mean(), pd.to_numeric(df[cb], errors="coerce").mean()
    if not (np.isfinite(ta) and np.isfinite(tb)):
        return None

    if abs(ta - tb) < 1e-9:   # tie on tier -> break by mean d2h
        ma = metric_mean(df, a, budget, "mean")
        mb = metric_mean(df, b, budget, "mean")

        # lower d2h wins
        if np.isfinite(ma) and np.isfinite(mb) and abs(ma - mb) >= 1e-9:
            return a if ma < mb else b
        if np.isfinite(ma) and not np.isfinite(mb):
            return a
        if not np.isfinite(ma) and np.isfinite(mb):
            return b

        # if d2h is also tied/missing, lower runtime wins
        ra = metric_mean(df, a, budget, "runtime")
        rb = metric_mean(df, b, budget, "runtime")

        if np.isfinite(ra) and np.isfinite(rb) and abs(ra - rb) >= 1e-9:
            return a if ra < rb else b
        if np.isfinite(ra) and not np.isfinite(rb):
            return a
        if not np.isfinite(ra) and np.isfinite(rb):
            return b

        # final fallback only if tier, d2h, and runtime are all tied/missing
        return a

    return a if ta < tb else b


def bracket_champion(tasks, budget):
    """Replay the updated tournament tree.

    TREE 1 — Single-objective:
      A Trajectory : M1(HILL, SA) -> M2(+ ONEPLUSONE); M3(TS, ILS); SF-A = M2 vs M3
      B Population : M1(EDA, GA); M2(PSO, DE); SF-B = M1 vs M2
      C Models     : M1(GPEI, SMAC); SF-C = M1 vs TPE
      D Samplers   : M1(EZR, DODGE); M2(SWAY, LINE); SF-D = M1 vs M2 vs RandomSearch
      T1-SO        : Local(SF-A vs SF-B) vs Rep(SF-C vs SF-D)

    This keeps the script output as the single-objective T1-SO champion.
    """
    W = lambda a, b: matchup_winner(a, b, tasks, budget)

    # A. Trajectory
    a1 = W("HILL", "SA")
    a_cont = W(a1, "ONEPLUSONE") if a1 else None
    a_div = W("TS", "ILS")
    sfa = W(a_cont, a_div) if a_cont and a_div else None

    # B. Population
    b1 = W("EDA", "GA")
    b2 = W("PSO", "DE")
    sfb = W(b1, b2) if b1 and b2 else None

    # C. Models
    #c1 = W("GPEI", "SMAC")
    sfc = W("SMAC", "TPE") 

    # D. Samplers
    d1 = W("EZR", "LINE")
    d2 = W("SWAY", "DODGE")

    # Random enters the sampler final after the two sampler branches.
    d2_rand = W(d2, "RandomSearch") if d2 else None
    sfd = W(d1, d2_rand) if d1 and d2_rand else None

    # SO tournament semifinals
    local = W(sfa, sfb) if sfa and sfb else None
    rep = W(sfc, sfd) if sfc and sfd else None

    # T1-SO champion
    t1 = W(local, rep) if local and rep else None
    return t1


def free_cells(data_root, datasets):
    files = {os.path.splitext(os.path.basename(f))[0]: f
             for f in glob.glob(os.path.join(data_root, "**", "*.csv"), recursive=True) if "__MACOSX" not in f}
    rows = {}
    for ds in datasets:
        if ds not in files:
            continue
        df = pd.read_csv(files[ds])
        yc = [c for c in df.columns if c.strip().endswith(("+", "-"))]
        xc = [c for c in df.columns if c not in yc]
        card = np.array([df[c].nunique() for c in xc], float)
        ls = float(np.sum(np.log2(np.clip(card, 2, None)))) if len(card) else 0.0
        fb = float(np.mean(card == 2)) if len(card) else 0.0
        obj = "multi" if len(yc) >= 2 else "single"
        space = "binary/SAT" if fb >= 0.8 else ("large-numeric" if ls >= 40 else "small-numeric")
        rows[ds] = f"{obj} | {space}"
    return pd.Series(rows)


def all_datasets():
    ds = set()
    for x in glob.glob(os.path.join(SK_DIR, "**", "*.csv"), recursive=True):
        if "__MACOSX" in x:
            continue
        d = pd.read_csv(x)
        if "Dataset" in d.columns:
            ds.update(d["Dataset"].tolist())
    return sorted(ds)


def main():
    global SK_DIR, GEN, PY, SK_SCRIPT, RESULTS, BSPEC
    ap = argparse.ArgumentParser()
    ap.add_argument("--scott_knott", default="scott_knott")
    ap.add_argument("--data_root", default="moot/optimize")
    ap.add_argument("--budgets", default="30,50,100,200")
    ap.add_argument("--generate", action="store_true", help="generate missing matchup files via rq1_scott_knott.py")
    ap.add_argument("--python", default="python3"); ap.add_argument("--sk_script", default="rq1_scott_knott.py")
    ap.add_argument("--results_dir", default="results"); ap.add_argument("--gen_budgets", default="30,50,100,200")
    a = ap.parse_args()
    SK_DIR, GEN, PY, SK_SCRIPT, RESULTS, BSPEC = (a.scott_knott, a.generate, a.python, a.sk_script,
                                                  a.results_dir, a.gen_budgets)
    budgets = [int(x) for x in a.budgets.split(",")]

    cell = free_cells(a.data_root, all_datasets())
    cell_order = ["single | small-numeric", "single | large-numeric", "single | binary/SAT",
                  "multi | small-numeric", "multi | large-numeric", "multi | binary/SAT"]
    cell_order = [c for c in cell_order if c in set(cell.values)]

    # per-cell task counts (context only; not used to filter)
    cell_n = {cl: int((cell == cl).sum()) for cl in cell_order}

    grid, rows = {}, []
    for cl in cell_order:
        tasks = cell[cell == cl].index.tolist()
        for b in budgets:
            champ = bracket_champion(tasks, b)
            grid[(cl, b)] = champ
            rows.append({"cell": cl, "budget": b, "n_tasks": len(tasks),
                         "champion": champ, "family": FAM.get(champ, "?")})
            print(f"  {cl:24s} (n={len(tasks):3d}) B={b:3d} -> champion = {champ}")
    pd.DataFrame(rows).to_csv("rq_bracket_per_cell.csv", index=False)
    print("\n[+] rq_bracket_per_cell.csv")

    # footprint figure (all cells shown as computed)
    fig, ax = plt.subplots(figsize=(8, 6))
    for i, cl in enumerate(cell_order):
        for j, b in enumerate(budgets):
            champ = grid.get((cl, b)); fam = FAM.get(champ, "Random")
            ax.add_patch(plt.Rectangle((j, len(cell_order) - 1 - i), 1, 1,
                                       facecolor=FAM_COLOR.get(fam, "#eeeeee"), edgecolor="white", lw=2))
            ax.text(j + 0.5, len(cell_order) - 1 - i + 0.5, champ or "-", ha="center", va="center",
                    fontsize=9, fontweight="bold")
    ax.set_xlim(0, len(budgets)); ax.set_ylim(0, len(cell_order))
    ax.set_xticks(np.arange(len(budgets)) + 0.5); ax.set_xticklabels([f"B={b}" for b in budgets], fontweight="bold")
    ylabels = [f"{cl}  (n={cell_n[cl]})" for cl in cell_order]
    ax.set_yticks(np.arange(len(cell_order)) + 0.5); ax.set_yticklabels(list(reversed(ylabels)), fontweight="bold")
    ax.set_title("Bracket champion per cell (Scott-Knott basis)", pad=12); ax.tick_params(length=0)
    for s in ax.spines.values():
        s.set_visible(False)
    used = {FAM.get(grid[k], "Random") for k in grid if grid[k]}
    ax.legend(handles=[Patch(facecolor=FAM_COLOR[f], label=f) for f in FAM_COLOR if f in used],
              title="Family", bbox_to_anchor=(1.02, 1), loc="upper left", framealpha=1, edgecolor="black")
    plt.tight_layout(); plt.savefig("RQ_Bracket_Footprint.pdf", bbox_inches="tight"); plt.close()
    print("[+] RQ_Bracket_Footprint.pdf")


if __name__ == "__main__":
    main()