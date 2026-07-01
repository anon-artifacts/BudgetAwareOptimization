# Which Optimizer, At What Budget? A Tournament of Optimizers for Search-Based SE

> Submitted to ICSE 2026

---

## Summary

This repository contains the code, scripts, and data used to reproduce the results
from our paper. We run an **assumption-indexed, budget-indexed tournament** over
**20 black-box optimizers** across **106 SE optimization tasks** from the MOOT
benchmark, at four labeling budgets, repeated 20 times (roughly **14,000 CPU hours**).

Our central findings:

- Optimization pays even with very few labels: a few dozen labels close **31–75%**
  of the gap between an uninformed choice and the best setting.
- **No optimizer wins outright.** The best optimizer *migrates with the budget* —
  from a geometric active learner (**EZR**) when labels are scarce to differential
  evolution (**DE**) when labels are plentiful. A winner crowned at one budget is
  wrong at another on up to **50%** of tasks, and **58%** of tasks change their best
  optimizer at least once.
- Single-objective search matches or beats multi-objective search at equal budget;
  NSGA-II needs **1000** samples to reach what EZR reaches in **200**.
- The 14,000-hour tournament can be replaced by a **cheap table lookup** over two
  zero-cost task attributes plus the budget. This guide ties or beats a hindsight
  oracle on **≈ 75%** of held-out tasks, far above the **≈ 45%** ceiling of
  expensive instance-clustering features.

---

## Experimental Setup

| Setting | Value |
|---|---|
| Datasets | 106 MOOT SE tasks (`moot/optimize/`), 7 SE domains |
| Optimizers | 20 black-box optimizers (see inventory below) |
| Budgets | {30, 50, 100, 200} (plus 1000 for the RQ3 5× comparison) |
| Repeats | 20 seeds per (optimizer, task, budget) |
| Primary metric | Distance-to-Heaven (D2H) |
| Frontier metrics | IGD, GD, HV |
| Statistics | Scott-Knott (bootstrap + Cliff's delta) |

---

## Requirements

All experiments require **Python 3.10+**. Install dependencies first:

```bash
pip install -r requirements.txt
```

Download the datasets from [github.com/timm/moot](https://github.com/timm/moot)
into `moot/optimize/`. For the exact list of tasks used, see Table I of the paper.

---

## Reproducing the Results

The pipeline has three stages:

1. **Run each optimizer individually** to produce raw per-task results.
2. **Run the tournament** (pairwise Scott-Knott matches) from a CSV of match-ups.
3. **Generate the figures and tables** for RQ1–RQ4, the selection guide, and the
   runtime chart.

---

### Step 1 — Run the Individual Optimizers

Individual optimizer results are required before the tournament (and before any
tuning/analysis). Run each optimizer from the paper through the same three-command
Makefile flow, substituting `NAME` with the optimizer you want to run:

```bash
make generate-commands NAME=EZR   # produces experiments/commands.sh
make convert-commands  NAME=EZR   # produces per-dataset LSF job scripts
make submit-jobs       NAME=EZR   # submits the jobs via bsub
```

Repeat for every optimizer in the tournament. For example:

```bash
for NAME in EZR MOSMAC NSGA2 SPEA2 RandomSearch; do
    make generate-commands NAME=$NAME
    make convert-commands  NAME=$NAME
    make submit-jobs       NAME=$NAME
done
```

The runnable `NAME` for each optimizer is the key registered in the
`optimizer_classes` dictionary in `experiments/experiment_runner_cluster.py`.
Consult that dictionary for the complete, authoritative list of aliases for all
20 optimizers. (Confirmed examples above: `EZR`, `MOSMAC` = SMAC, `NSGA2`,
`SPEA2`, `RandomSearch`.)

Results land in `results/results_<NAME>/`.

**Budgets.** By default the runs cover the four budgets {30, 50, 100, 200}. To
generate the **1000**-budget results used in the RQ3 5× comparison (Table VI),
pass the `BUDGETS` variable:

```bash
make generate-commands NAME=EZR BUDGETS=1000
make convert-commands  NAME=EZR
make submit-jobs       NAME=EZR
```

`BUDGETS` overrides the default budget set, so you can also pass a comma-separated
list, e.g. `BUDGETS="30,50,100,200,1000"`.

---

### Step 2 — Run the Tournament (Pairwise Scott-Knott)

The tournament is a set of head-to-head matches, each isolating one landscape
assumption (see Figure 2 of the paper). To run it, describe the match-ups in a CSV
file. Each row is one pairwise match plus the budgets to evaluate it at:

```csv
optimizer 1,optimizer 2,budgets
EZR,SPEA2,"30,50,100,200"
NSGA2,EZR,"30,50,100,200"
```

Then run:

```bash
python3 create_tournament_table.py --csv=tournament.csv
```

This writes the pairwise Scott-Knott results into the `scott_knott/` folder.

The tournament is **multi-level**: run this repeatedly to advance winners up the
bracket. Run the first-level matches, read off the winners, then write a new CSV
pitting those winners against each other (semifinals, then the grand final) and run
`create_tournament_table.py` again. Each invocation adds its pairwise results to
`scott_knott/`, which the downstream RQ scripts read.

---

### Step 3 — RQ1: Is Optimization Worth Doing?

Generates the regret-reduction result (how much of the random-to-optimal gap the
champion closes at each budget):

```bash
python3 linchpin.py
```

---

### Step 4 — RQ2: Does the Budget Change Which Optimizer Wins?

Analyzes the tournament winners per stage and per budget (the EZR → DE migration):

```bash
python3 analyze_winners.py
```

---

### Step 5 — RQ3: Do These Optimizers Really Differ?

Runs the single- vs. multi-objective comparison with the frontier-aware metrics
(IGD, GD, HV) and the 5× budget cross-check:

```bash
python3 moo_frontier.py
```

---

### Step 6 — RQ4: Can We Cheaply Predict the Winner?

RQ4 has two parts: the (failed) instance-clustering / ELA predictor and the
cheap-attribute selection guide.

Run the cross-validation for **both** predictors, together with the PCA projection
of tasks in landscape-feature space (Figure 4):

```bash
python3.10 ela_vs_static.py \
  --scott_knott scott_knott \
  --data_root moot/optimize \
  --results_dir results \
  --probe 100 \
  --ela_label_budget 200 \
  --ela_models rf
```

Generate the final budget-aware selection guide (Figure 5):

```bash
python3 decision_guide.py
```

---

### Runtime Chart

Generate the per-optimizer runtime distribution across budgets (Figure 3):

```bash
python3 plot_d2h.py
```

---

## Optimizer Inventory

The 20 optimizers, grouped by the landscape assumption each one bets on
(A1–A7; see Section III of the paper). A6 (reinforcement learning) is described in
the paper for completeness but excluded from the tournament, since it needs
thousands of environment steps.

| Optimizer | Assumption | Role |
|---|---|---|
| Hill Climbing | A1 (local continuity) | greedy trajectory |
| Simulated Annealing | A1 | annealed trajectory |
| (1+1)-ES | A1 | self-adaptive-step trajectory |
| Iterated Local Search | A2 (memory / diversification) | restart escape |
| Tabu Search | A2 | memory escape |
| Genetic Algorithm | A3 (building-block decomposability) | crossover population |
| EDA | A3 | distribution model |
| PSO | A3 | velocity swarm |
| DE | A3 | difference-vector search |
| SMAC | A5 (surrogate feasible) | Random-Forest surrogate BO |
| TPE | A5 | density estimation |
| LINE (kpp) | A7 (low intrinsic dimensionality) | centroid sampling |
| SWAY | A7 | distance bisection |
| EZR | A7 | proximity active learning |
| DODGE | A7 | ε-pruning |
| Random Search | floor | blind probing |
| NSGA-II | A4 (Pareto incomparability) | dominance sort |
| SPEA2 | A4 | strength archive |
| SMS-EMOA | A4 | hypervolume selection |
| MOEA/D | A4 | decomposition |

All methods run at their **originating-paper defaults** (Table IV of the paper) to
avoid a tuning-the-tuner confound.

---

## Adding Your Own Optimizer

New optimizers plug into the same generate/convert/submit and tournament flow. To
add one (say, with the alias `myoptimizer`):

1. **Implement it** in the `optimizers/` folder, extending the abstract base class
   in `optimizers/base_optimizer.py`. Follow the interface used by the existing
   optimizers (e.g. `EZROptimizer.py`).
2. **Export it** by adding it to `optimizers/__init__.py`.
3. **Register an alias** for it in the `optimizer_classes` dictionary in
   `experiments/experiment_runner_cluster.py`, mapping the alias (e.g.
   `myoptimizer`) to your optimizer class.

Once registered, your optimizer runs through the exact same commands as the
built-in ones:

```bash
make generate-commands NAME=myoptimizer
make convert-commands  NAME=myoptimizer
make submit-jobs       NAME=myoptimizer
```

To compare it against the paper's optimizers, simply add it to `tournament.csv`
as one side of a match:

```csv
optimizer 1,optimizer 2,budgets
myoptimizer,EZR,"30,50,100,200"
```

and re-run `python3 create_tournament_table.py --csv=tournament.csv`. It will then
appear in the Scott-Knott results and flow through the RQ scripts automatically.

---

## Repository Structure

```
.
├── moot/
│   └── optimize/                      # 106 MOOT SE optimization datasets (CSV)

├── experiments/
│   ├── experiment_runner_cluster.py   # Main runner; optimizer_classes alias map
│   ├── commands.sh                    # Generated by the Makefile
│   └── run.log                        # Local run output

├── optimizers/
│   ├── base_optimizer.py              # Abstract base class (extend this)
│   ├── EZROptimizer.py                # EZR: proximity active learning
│   ├── MOSMACOptimizer.py             # MOSMAC: SMAC global Bayesian optimizer
│   ├── NSGAIIOptimizer.py             # NSGA-II: dominance-sort Pareto optimizer
│   ├── SPEA2Optimizer.py              # SPEA2: archive-based Pareto optimizer
│   ├── RandomSearchOptimizer.py       # Random: uniform sampling baseline
│   ├── __init__.py                    # Register/export optimizers here
│   └── ...                            # remaining optimizers (20 total, Table II)

├── results/
│   └── results_<NAME>/                # Raw per-task results, one dir per optimizer

├── scott_knott/                       # Pairwise Scott-Knott tournament results

├── utils/
│   ├── DistanceUtil.py                # D2H (distance-to-heaven) computation
│   ├── LoggingUtil.py                 # Logging setup
│   └── data_loader_templated.py       # CSV dataset loading and parsing

├── tournament.csv                     # Match-ups for the tournament (you edit this)
├── create_tournament_table.py         # Runs pairwise Scott-Knott -> scott_knott/
├── linchpin.py                        # RQ1: optimization payoff / regret reduction
├── analyze_winners.py                 # RQ2: winners by stage and budget
├── moo_frontier.py                    # RQ3: single- vs multi-objective (IGD/GD/HV)
├── ela_vs_static.py                   # RQ4: ELA vs static-guide CV + PCA projection
├── decision_guide.py                  # RQ4: budget-aware selection guide (Figure 5)
├── plot_d2h.py                        # Runtime distribution chart (Figure 3)

├── Makefile                           # Command generation and cluster job submission
├── requirements.txt                   # Python dependencies
└── README.md
```

---

## Statistical Testing

All matches and rankings use the **Scott-Knott** recursive bi-clustering test over
the 20 seeds:

- Bootstrap permutation test (accepts a split only when groups are distinct), and
- Cliff's delta effect size (split only when the effect is non-negligible).

Both conditions must hold to split a cluster. Methods that land in the same group
are statistically indistinguishable and share a rank.

---

## License

MIT license. See `LICENSE` for details.

---

## External Links

> Will be updated upon acceptance:
- Paper DOI
- Dataset DOI
- Artifact DOI

Reproduction package: https://github.com/anon-artifacts/BudgetAwareOptimization