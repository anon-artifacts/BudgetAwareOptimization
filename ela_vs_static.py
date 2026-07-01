"""
fair_compare_guide_vs_ela_family_algo_moot.py
=================================================
Heatmap validation plus two MOOT-table ELA/ISA predictors.

This version uses the MOOT tabular data directly for ELA/ISA features. It does
not fit or use an RF surrogate for feature extraction and it does not predict
performance values.

ELA/ISA reports two classifier baselines at a fixed reference budget
(default B_ref=200):
  1. winner-FAMILY prediction, evaluated with repeated stratified K-fold CV over
     family labels so held-out folds are representative over families. If rare
     classes make exact 10-fold stratification impossible, labels are coarsened
     for fold construction only; the classifier still trains on true labels.
  2. exact winner-OPTIMIZER prediction, evaluated with LOOCV. This is stricter:
     the model must name the exact optimizer, not just its assumption family.

The PCA projection is colored by the family target. The heatmap guide is left
unchanged: it is budget-aware, learns cell->optimizer tables from training folds
only, and is scored by the win-or-tie Scott--Knott rule against a held-out
hindsight oracle.

Run:
  python3 fair_compare_guide_vs_ela_family_algo_moot.py \
      --scott_knott scott_knott --data_root moot/optimize \
      --results_dir results --probe 100 --ela_label_budget 200 \
      --ela_models rf --plot_ela_projection ela_pc1_pc2.png
"""

import os, re, glob, zlib, argparse, subprocess, warnings
import numpy as np, pandas as pd
from scipy.stats import skew, kurtosis, wilcoxon
from scipy.spatial.distance import pdist, squareform
from sklearn.model_selection import StratifiedKFold, KFold
from sklearn.ensemble import RandomForestClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.decomposition import PCA
warnings.filterwarnings("ignore"); np.seterr(all="ignore")

# ---------------------------------------------------------------- mappings
FAM = {"SA": "Trajectory", "ILS": "Trajectory", "TS": "Trajectory", "HILL": "Trajectory",
       "ONEPLUSONE": "Trajectory",
       "GA": "Evolution", "EDA": "Evolution", "PSO": "Evolution", "DE": "Evolution",
       "GPEI": "Surrogate", "SMAC": "Surrogate", "TPE": "Surrogate",
       "LINE": "Geometric", "EZR": "Geometric", "SWAY": "Geometric", "DODGE": "Geometric",
       "RandomSearch": "Random"}
ALIASES = {}
BUDGETS = [30, 50, 100, 200]
SEEDS = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10]
N_SPLITS = 10

# globals (set in main)
SK_DIR = "scott_knott"; RESULTS = "results"; GEN = False
PY = "python3"; SK_SCRIPT = "rq1_scott_knott.py"; BSPEC = "30,50,100,200"
RF_TREES = 200
N_JOBS = -1

# Compact, reviewer-safe ELA feature set.
# Covers the standard ELA/ISA families while avoiding redundant or confounding features.
DEFAULT_ELA_FEATURES = [
    # Fitness-distance correlation
    "fdc_to_best",

    # y-distribution
    "y_skew", "y_kurtosis", "y_n_peaks",

    # meta-model
    "lin_adj_r2", "quad_adj_r2",

    # dispersion
    "disp_ratio_best_2", "disp_ratio_best_5", "disp_ratio_best_10", "disp_ratio_best_25",

    # nearest-better clustering
    "nbc_mean_ratio", "nbc_sd_ratio", "nbc_cor",

    # PCA / geometry
    "pca_pc1_var", "pca_pc2_var",
]


# ====================================================================== #
#  PART A.  Scott-Knott bracket logic (unchanged from your validator)    #
# ====================================================================== #
def load_means(folder):
    data = {}
    for f in [x for x in glob.glob(os.path.join(folder, "**", "*.csv"), recursive=True) if "__MACOSX" not in x]:
        df = pd.read_csv(f)
        for _, r in df.iterrows():
            if "Dataset" not in r: continue
            ds = r["Dataset"]; data.setdefault(ds, {})
            for c in df.columns:
                m = re.match(r"(.+)-(\d+)_mean$", c)
                if m: data[ds][f"{m.group(1)}-{int(m.group(2))}_mean"] = r[c]
    return pd.DataFrame(data).T


def _pair_key(a, b):
    if a is None or b is None:
        return None
    return tuple(sorted([str(a), str(b)]))


def _sk_files():
    """Return the Scott--Knott CSV list once. Recursive globbing on every
    matchup was a major runtime bottleneck in the previous version."""
    global SK_FILE_LIST
    if SK_FILE_LIST is None:
        SK_FILE_LIST = [x for x in glob.glob(os.path.join(SK_DIR, "**", "*.csv"), recursive=True)
                        if "__MACOSX" not in x]
    return SK_FILE_LIST


def find_file(a, b):
    # Guard against failed upstream bracket matches. Without this, a missing
    # champion can trigger attempts to generate files such as "DE vs None".
    if a is None or b is None:
        return None
    key = _pair_key(a, b)
    if key in PAIR_FILE_CACHE:
        return PAIR_FILE_CACHE[key]
    for x in _sk_files():
        base = os.path.basename(x)
        for an in ALIASES.get(a, [a]):
            for bn in ALIASES.get(b, [b]):
                if f"_{an}_{bn}." in base or f"_{bn}_{an}." in base:
                    PAIR_FILE_CACHE[key] = x
                    return x
    PAIR_FILE_CACHE[key] = None
    return None


def generate_file(a, b):
    # Do not try to create Scott--Knott files for a missing opponent.
    if a is None or b is None:
        return None
    if not GEN: return None
    gen_dir = os.path.join(SK_DIR, "_generated", f"{a}_{b}"); os.makedirs(gen_dir, exist_ok=True)
    base_prefix = os.path.join(gen_dir, "sk")
    cmd = [PY, SK_SCRIPT, "--results_dir", RESULTS, "--output", base_prefix,
           "--optimizers", a, b, "--budgets", f"{a}:{BSPEC}", f"{b}:{BSPEC}"]
    before = set(glob.glob(os.path.join(gen_dir, "*.csv")))
    try:
        subprocess.run(cmd, check=True, capture_output=True)
    except Exception as e:
        print(f"      [gen-failed] {a} vs {b}: {e}"); return None
    after = set(glob.glob(os.path.join(gen_dir, "*.csv")))
    new = after - before
    out = None
    if new:
        out = sorted(new)[0]
    else:
        ex = glob.glob(os.path.join(gen_dir, "*.csv"))
        out = ex[0] if ex else None
    if out:
        key = _pair_key(a, b)
        PAIR_FILE_CACHE[key] = out
        global SK_FILE_LIST
        if SK_FILE_LIST is not None and out not in SK_FILE_LIST:
            SK_FILE_LIST.append(out)
    return out


def read_sk_table(path, tasks=None):
    """Read Scott-Knott CSVs once; repeated disk I/O dominates CV runtime."""
    if path not in SK_TABLE_CACHE:
        SK_TABLE_CACHE[path] = pd.read_csv(path)
    df = SK_TABLE_CACHE[path]
    if tasks is not None and "Dataset" in df.columns:
        return df[df["Dataset"].isin(tasks)]
    return df


def tier_col(df, tok, b):
    for name in ALIASES.get(tok, [tok]):
        c = f"{name}-{b}_tier"
        if c in df.columns: return c
    return None


def matchup_winner(a, b, tasks, budget):
    if a is None: return b
    if b is None: return a
    path = find_file(a, b) or generate_file(a, b)
    if path is None: return None
    df = read_sk_table(path, tasks)
    ca, cb = tier_col(df, a, budget), tier_col(df, b, budget)
    if ca is None or cb is None: return None
    ta, tb = pd.to_numeric(df[ca], errors="coerce").mean(), pd.to_numeric(df[cb], errors="coerce").mean()
    if abs(ta - tb) < 1e-9:
        ma = pd.to_numeric(df.get(f"{a}-{budget}_mean", pd.Series([np.nan])), errors="coerce").mean()
        mb = pd.to_numeric(df.get(f"{b}-{budget}_mean", pd.Series([np.nan])), errors="coerce").mean()
        return a if (np.isfinite(ma) and (not np.isfinite(mb) or ma <= mb)) else b
    return a if ta < tb else b


def pairwise_tiers(a, b, tasks, budget):
    if a is None or b is None:
        return None, None
    path = find_file(a, b) or generate_file(a, b)
    if path is None: return None, None
    df = read_sk_table(path, tasks)
    ca, cb = tier_col(df, a, budget), tier_col(df, b, budget)
    if ca is None or cb is None: return None, None
    return (pd.to_numeric(df[ca], errors="coerce").mean(),
            pd.to_numeric(df[cb], errors="coerce").mean())


def bracket_champion(tasks, budget):
    key = (tuple(sorted(map(str, tasks))), int(budget))
    if key in BRACKET_CACHE:
        return BRACKET_CACHE[key]
    def W(a, b):
        if a is None: return b
        if b is None: return a
        return matchup_winner(a, b, tasks, budget)
    a1 = W("HILL", "SA")
    a_cont = W(a1, "ONEPLUSONE")
    a_div = W("TS", "ILS")
    sfa = W(a_cont, a_div)
    sfb = W(W("EDA", "GA"), W("PSO", "DE"))
    sfc = W("SMAC", "TPE")        # surrogate-only: GPEI->SMAC->TPE, DE removed
    d1 = W("EZR", "LINE"); d2 = W("SWAY", "DODGE"); d2b = W(d2, "RandomSearch")
    sfd = W(d1, d2b)
    ans = W(W(sfa, sfb), W(sfc, sfd))
    BRACKET_CACHE[key] = ans
    return ans


def get_baseline_champions(tasks, budget=200):
    W = lambda a, b: matchup_winner(a, b, tasks, budget)
    champs = {"Trajectory": W(W(W("HILL", "SA"), "ONEPLUSONE"), W("TS", "ILS")),
              "Evolution":  W(W("EDA", "GA"), W("PSO", "DE")),
              "Surrogate":  W("SMAC", "TPE"),
              "Geometric":  W(W("EZR", "LINE"), W(W("SWAY", "DODGE"), "RandomSearch"))}
    return {k: v for k, v in champs.items() if v is not None}


def fetch_val(M, opt, task, b):
    if opt is None: return np.nan
    for name in ALIASES.get(opt, [opt]):
        c = f"{name}-{b}_mean"
        if c in M.columns and pd.notna(M.loc[task, c]): return M.loc[task, c]
    return np.nan


def best_available_optimizer(M, tasks, budget):
    """Fallback oracle when a Scott--Knott bracket cannot return a champion.

    This should be rare, but it makes scoring robust when some pairwise SK files
    are missing for a fold. It selects the optimizer with the lowest mean d2h
    over the supplied tasks using the already-loaded performance matrix, rather
    than trying to generate a bogus matchup against None.
    """
    cols = []
    pat = re.compile(r"(.+)-%d_mean$" % int(budget))
    for c in M.columns:
        m = pat.match(c)
        if m:
            cols.append((m.group(1), c))
    if not cols:
        return None
    best_opt, best_val = None, np.inf
    for opt, c in cols:
        vals = pd.to_numeric(M.loc[tasks, c], errors="coerce")
        val = vals.mean()
        if np.isfinite(val) and val < best_val:
            best_opt, best_val = opt, val
    return best_opt


# ====================================================================== #
#  PART B.  Cheap free attributes (heatmap) + ELA features (RF)          #
# ====================================================================== #
def split_cols(df):
    yc = [c for c in df.columns if c.strip().endswith(("+", "-"))]
    return [c for c in df.columns if c not in yc], yc


def free_cells(data_root, datasets):
    """The heatmap's features: read off the table header for free, no probe."""
    files = {os.path.splitext(os.path.basename(f))[0]: f
             for f in glob.glob(os.path.join(data_root, "**", "*.csv"), recursive=True) if "__MACOSX" not in f}
    rows = {}
    for ds in datasets:
        if ds not in files: continue
        try:
            df = pd.read_csv(files[ds]); xc, yc = split_cols(df)
            card = np.array([df[c].nunique() for c in xc], float)
            ls = float(np.sum(np.log2(np.clip(card, 2, None)))) if len(card) else 0.0
            fb = float(np.mean(card == 2)) if len(card) else 0.0
            obj = "multi" if len(yc) >= 2 else "single"
            space = "binary/SAT" if fb >= 0.8 else ("large-numeric" if ls >= 40 else "small-numeric")
            rows[ds] = f"{obj} | {space}"
        except Exception:
            pass
    return pd.Series(rows)


def d2h_all(df, yc):
    co = []
    for c in yc:
        v = pd.to_numeric(df[c], errors="coerce").values.astype(float)
        lo, hi = np.nanmin(v), np.nanmax(v)
        n = (v - lo) / (hi - lo) if hi > lo else np.zeros_like(v)
        co.append(n if c.strip().endswith("-") else 1 - n)
    return np.sqrt(np.mean(np.vstack(co) ** 2, axis=0))


def normX(df, xc):
    X = df[xc].apply(pd.to_numeric, errors="coerce").fillna(0).values.astype(float)
    mn, mx = X.min(0), X.max(0)
    return (X - mn) / np.where(mx > mn, mx - mn, 1)


def _safe_corr(a, b):
    """Correlation with graceful handling of constants / tiny samples."""
    a = np.asarray(a, dtype=float); b = np.asarray(b, dtype=float)
    ok = np.isfinite(a) & np.isfinite(b)
    a, b = a[ok], b[ok]
    if len(a) < 3 or np.std(a) <= 1e-12 or np.std(b) <= 1e-12:
        return 0.0
    r = np.corrcoef(a, b)[0, 1]
    return float(r) if np.isfinite(r) else 0.0


def _mean_pdist(x):
    if x is None or len(x) < 2:
        return 0.0
    d = pdist(x)
    return float(np.mean(d)) if len(d) else 0.0


def _r2_from_design(A, y):
    """Return raw and adjusted R^2 for a least-squares meta-model."""
    y = np.asarray(y, dtype=float)
    if len(y) < 3 or np.std(y) <= 1e-12:
        return 0.0, 0.0
    coef, _, _, _ = np.linalg.lstsq(A, y, rcond=None)
    pred = A @ coef
    ss_res = float(np.sum((y - pred) ** 2))
    ss_tot = float(np.sum((y - y.mean()) ** 2)) + 1e-12
    r2 = 1.0 - ss_res / ss_tot
    # Number of predictors excluding the intercept.
    p = max(1, A.shape[1] - 1)
    n = len(y)
    if n > p + 1:
        adj = 1.0 - (1.0 - r2) * (n - 1) / (n - p - 1)
    else:
        adj = r2
    return float(r2), float(adj)


def _count_y_peaks(y):
    """Simple y-distribution peak count using a histogram density estimate."""
    y = np.asarray(y, dtype=float)
    if len(y) < 5 or np.std(y) <= 1e-12:
        return 0.0
    bins = min(20, max(5, int(np.sqrt(len(y)))))
    hist, _ = np.histogram(y, bins=bins)
    if len(hist) < 3:
        return 0.0
    peaks = 0
    for i in range(1, len(hist) - 1):
        if hist[i] > hist[i - 1] and hist[i] >= hist[i + 1] and hist[i] > 0:
            peaks += 1
    return float(peaks)


def _pca_features(x):
    """PCA geometry features from the sampled decision space."""
    x = np.asarray(x, dtype=float)
    if x.ndim != 2 or x.shape[0] < 3 or x.shape[1] < 1:
        return {"pca_pc1_var": 0.0, "pca_pc2_var": 0.0}
    z = x - np.mean(x, axis=0, keepdims=True)
    try:
        _, svals, _ = np.linalg.svd(z, full_matrices=False)
        var = svals ** 2
        tot = float(np.sum(var)) + 1e-12
        ratios = var / tot
        return {
            "pca_pc1_var": float(ratios[0]) if len(ratios) > 0 else 0.0,
            "pca_pc2_var": float(ratios[1]) if len(ratios) > 1 else 0.0,
        }
    except Exception:
        return {"pca_pc1_var": 0.0, "pca_pc2_var": 0.0}


def _nbc_features(D, y):
    """Compact nearest-better clustering features.

    We keep the core NN/NB distance summaries: mean ratio, standard-deviation
    ratio, and correlation. The old CV and indegree-correlation extras are
    omitted to keep the feature set compact.
    """
    y = np.asarray(y, dtype=float)
    n = len(y)
    if n < 3 or D is None or D.shape[0] != n:
        return {"nbc_mean_ratio": 0.0, "nbc_sd_ratio": 0.0, "nbc_cor": 0.0}

    d_nn = np.array([D[i].min() for i in range(n)], dtype=float)
    d_nb = np.zeros(n, dtype=float)
    for i in range(n):
        better = np.where(y < y[i])[0]
        if len(better):
            j = better[np.argmin(D[i, better])]
        else:
            j = int(np.argmin(D[i]))
        d_nb[i] = D[i, j]

    return {
        "nbc_mean_ratio": float(np.mean(d_nn) / (np.mean(d_nb) + 1e-12)),
        "nbc_sd_ratio": float(np.std(d_nn) / (np.std(d_nb) + 1e-12)),
        "nbc_cor": _safe_corr(d_nn, d_nb),
    }


def ela_features(ds, path, n, reps=1):
    """Compact standard ELA/ISA-style features from a random probe.

    IMPORTANT: features are computed from the sampled probe rows only. The old
    version normalized X and y over the full table before sampling; that made the
    ELA probe quietly use more than the advertised 100 rows. This version avoids
    that leakage and is faster because all numeric transforms are applied only to
    the probe.

    Kept feature families:
      * FDC-to-best-sampled.
      * y-distribution: skewness, kurtosis, simple peak count.
      * meta-model: adjusted R^2 for linear and quadratic models.
      * dispersion: pairwise-distance ratios for the best 2%, 5%, 10%, 25%.
      * nearest-better clustering: mean ratio, sd ratio, NN/NB correlation.
      * PCA geometry: first and second explained-variance ratios.

    Removed redundant / non-standard / confounding features:
      lin_r2, quad_r2, dispersion differences, nbc CV, nbc indegree correlation,
      IC / features, gap, funnel, p_best, p_std, quad_gain, n_x, n_y,
      frac_binary, log_space.
    """
    df = pd.read_csv(path)
    xc, yc = split_cols(df)
    rng = np.random.default_rng(zlib.crc32(ds.encode()))
    acc = []

    if len(df) == 0 or not yc:
        return {k: 0.0 for k in DEFAULT_ELA_FEATURES}

    for _ in range(max(1, reps)):
        idx = rng.choice(len(df), min(n, len(df)), replace=False)
        sdf = df.iloc[idx].reset_index(drop=True)
        x = normX(sdf, xc)
        y = d2h_all(sdf, yc)
        out = {}

        # Distances in sampled decision space.
        if len(y) >= 2:
            D = squareform(pdist(x))
            np.fill_diagonal(D, np.inf)
            all_dist = _mean_pdist(x)
        else:
            D = None
            all_dist = 0.0

        # Fitness-distance correlation (FDC) to the best sampled point.
        best_i = int(np.argmin(y))
        dist_to_best = np.linalg.norm(x - x[best_i], axis=1)
        out["fdc_to_best"] = _safe_corr(dist_to_best, y)

        # y-distribution.
        out["y_skew"] = float(skew(y)) if len(y) > 2 and np.std(y) > 1e-12 else 0.0
        out["y_kurtosis"] = float(kurtosis(y)) if len(y) > 3 and np.std(y) > 1e-12 else 0.0
        out["y_n_peaks"] = _count_y_peaks(y)

        # Dispersion over best quantiles: keep ratios only.
        order = np.argsort(y)
        for q in (0.02, 0.05, 0.10, 0.25):
            k = max(2, int(np.ceil(q * len(y))))
            top = x[order[:min(k, len(y))]]
            top_dist = _mean_pdist(top)
            tag = int(q * 100)
            out[f"disp_ratio_best_{tag}"] = float(top_dist / (all_dist + 1e-12))

        # Nearest-better clustering.
        out.update(_nbc_features(D, y))

        # Meta-model features: keep adjusted R^2 only.
        A_lin = np.hstack([x, np.ones((len(x), 1))])
        _, lin_adj = _r2_from_design(A_lin, y)
        A_quad = np.hstack([x, x ** 2, np.ones((len(x), 1))])
        _, quad_adj = _r2_from_design(A_quad, y)
        out.update({"lin_adj_r2": lin_adj, "quad_adj_r2": quad_adj})

        # PCA geometry.
        # We intentionally omit information-content features here. Canonical IC
        # needs a random-walk sequence; inducing a deterministic nearest-neighbour
        # path through an unordered tabular probe would not be a standard IC
        # implementation and would weaken the RQ4 claim.
        out.update(_pca_features(x))

        # Ensure a stable schema even for edge cases.
        acc.append({k: float(out.get(k, 0.0)) for k in DEFAULT_ELA_FEATURES})

    return {k: float(np.mean([a[k] for a in acc])) for k in DEFAULT_ELA_FEATURES}


def build_ela_matrix(data_root, datasets, probe, reps=1, cache_path=None, rebuild_cache=False):
    """Build or load the ELA feature matrix.

    Cache this matrix while experimenting with feature subsets; selecting/dropping
    columns should not require re-reading all MOOT task CSVs.
    """
    if cache_path and os.path.exists(cache_path) and not rebuild_cache:
        print(f"[*] Loading cached ELA features from {cache_path}")
        F = pd.read_csv(cache_path, index_col=0)
        return F.replace([np.inf, -np.inf], 0).fillna(0)

    files = {os.path.splitext(os.path.basename(f))[0]: f
             for f in glob.glob(os.path.join(data_root, "**", "*.csv"), recursive=True) if "__MACOSX" not in f}
    feats = {}
    for ds in datasets:
        if ds in files:
            try:
                feats[ds] = ela_features(ds, files[ds], probe, reps=reps)
            except Exception as e:
                print(f"[!] ELA failed for {ds}: {e}")
    F = pd.DataFrame(feats).T.replace([np.inf, -np.inf], 0).fillna(0)
    if cache_path:
        os.makedirs(os.path.dirname(cache_path) or ".", exist_ok=True)
        F.to_csv(cache_path)
        print(f"[*] Saved ELA feature cache to {cache_path}")
    return F


def make_clf(name):
    if name == "rf":
        return RandomForestClassifier(n_estimators=RF_TREES, class_weight="balanced_subsample",
                                      random_state=0, n_jobs=N_JOBS)
    if name == "knn":
        return make_pipeline(StandardScaler(), KNeighborsClassifier(n_neighbors=5))
    if name == "logreg":
        return make_pipeline(StandardScaler(),
                             LogisticRegression(max_iter=2000, class_weight="balanced", n_jobs=N_JOBS))
    raise ValueError(name)


def _parse_feature_list(text):
    if text is None:
        return []
    text = str(text).strip()
    if not text:
        return []
    return [x.strip() for x in text.split(",") if x.strip()]


def select_ela_features(F, keep=None, drop=None):
    """Select ELA columns in one place so ablations are easy.

    By default this returns DEFAULT_ELA_FEATURES. To run a smaller ablation:
      --drop_ela_features y_n_peaks,disp_ratio_best_2
    Or to use an explicit feature list:
      --keep_ela_features fdc_to_best,y_skew,y_kurtosis,lin_adj_r2
    """
    keep_list = _parse_feature_list(keep)
    drop_set = set(_parse_feature_list(drop))
    if keep_list:
        cols = keep_list
    else:
        cols = list(DEFAULT_ELA_FEATURES)
    missing = [c for c in cols if c not in F.columns]
    if missing:
        print(f"[!] Requested ELA features missing and ignored: {missing}")
    cols = [c for c in cols if c in F.columns and c not in drop_set]
    if not cols:
        raise ValueError("No ELA features left after selection.")
    print(f"[*] Using {len(cols)} ELA features: {cols}")
    return F.loc[:, cols].copy()


# ====================================================================== #
#  PART C.  Two recommenders with the SAME contract                      #
#           recommend(train, test, budget) -> {task: optimizer}          #
# ====================================================================== #
class HeatmapGuide:
    """Budget-AWARE. Cell -> optimizer table fit on TRAIN tasks via the bracket.

    Important fairness detail: if a training fold has no examples for a held-out
    cell, the old version fell back to the geometric champion for all budgets.
    That can unfairly depress the guide because the fallback ignored the training
    fold and ignored the budget. Here the fallback is the TRAIN-fold champion at
    each budget, so every recommendation is still learned from training tasks
    only and remains budget-aware.
    """
    name = "Heatmap (free attrs, budget-aware)"
    def __init__(self, cell, champions):
        self.cell = cell
        self.global_default = champions.get("Geometric", "EZR")
    def fit(self, train_tasks):
        self.policy = {}
        self.fallback_policy = {b: bracket_champion(train_tasks, b) or self.global_default
                                for b in BUDGETS}
        train_set = set(train_tasks)
        for cl in self.cell.unique():
            ctr = [t for t in train_tasks if t in train_set and self.cell[t] == cl]
            if ctr:
                self.policy[cl] = {b: bracket_champion(ctr, b) or self.fallback_policy[b]
                                   for b in BUDGETS}
        return self
    def recommend(self, test_tasks, budget):
        out = {}
        for t in test_tasks:
            pol = self.policy.get(self.cell[t])
            out[t] = (pol.get(budget) if pol else None) or self.fallback_policy.get(budget, self.global_default)
        return out


class ElaSelector:
    """ELA features -> winning family -> optimizer (shared champions map).

    Standard mode is budget-blind: fit one classifier at a fixed reference
    budget (`label_budget`, default 200) and replay that single landscape-based
    recommendation at every budget. A budget-conditioned mode is retained only
    for optional diagnostics and should not be reported as the standard ELA
    baseline.
    """
    def __init__(self, F, champions, clf="rf", budget_aware=False, label_budget=200, fit_budgets=None, label_series=None):
        self.F = F; self.champions = champions; self.clf_name = clf
        self.budget_aware = budget_aware; self.label_budget = label_budget
        self.fit_budgets = fit_budgets
        self.label_series = label_series
        self.fallback = champions.get("Geometric", "EZR")
        tag = "budget-aware" if budget_aware else f"budget-blind@{label_budget}"
        self.name = f"ELA-{clf.upper()} ({tag})"

    def _fit_one(self, train_tasks, budget):
        tr = [t for t in train_tasks if t in self.F.index]
        if (not self.budget_aware) and self.label_series is not None:
            lab = pd.Series(self.label_series)
            y = [str(lab.loc[t]) for t in tr]
        else:
            # Use cached per-task labels; do not recompute the full bracket inside every fold.
            y = [winner_family(t, budget) for t in tr]   # train-only labels
        if len(set(y)) < 2:
            return ("const", y[0] if y else "Geometric")
        return ("model", make_clf(self.clf_name).fit(self.F.loc[tr].values, y))

    def fit(self, train_tasks):
        if self.budget_aware:
            budgets = self.fit_budgets or BUDGETS
            self._fitted = {b: self._fit_one(train_tasks, b) for b in budgets}   # one per requested budget
        else:
            self._fitted = {None: self._fit_one(train_tasks, self.label_budget)} # one, reused
        self._cache = {}
        return self

    def _predict_family(self, fitted, test_tasks):
        te = [t for t in test_tasks if t in self.F.index]
        kind, obj = fitted
        if kind == "const":
            return {t: obj for t in te}
        return dict(zip(te, obj.predict(self.F.loc[te].values)))

    def recommend(self, test_tasks, budget):
        fitted = self._fitted[budget] if self.budget_aware else self._fitted[None]
        key = (budget if self.budget_aware else None, tuple(sorted(test_tasks)))
        if key not in self._cache:
            self._cache[key] = self._predict_family(fitted, test_tasks)
        fam = self._cache[key]
        return {t: self.champions.get(fam.get(t), self.fallback) for t in test_tasks}


# ====================================================================== #
#  PART D.  Shared scoring + method-specific CV wrappers                  #
# ====================================================================== #
def tier_vs_oracle(reco, test_tasks, budget, M):
    """Shared rule: group test tasks by the selector's pick; a Scott-Knott tie
    counts for the selector; the oracle must be STRICTLY better to win.

    If the bracket cannot return an oracle champion because some pairwise SK
    table is unavailable for this fold, fall back to the best available optimizer
    in the performance matrix. This avoids invalid generated matchups such as
    "DE vs None" while keeping the scoring conservative and transparent.
    """
    base = bracket_champion(test_tasks, budget)
    if base is None:
        base = best_available_optimizer(M, test_tasks, budget)
    if base is None:
        return ("Oracle", 0, len(test_tasks), np.nan)

    groups = {}
    fallback_opt = base
    for t in test_tasks:
        groups.setdefault(reco.get(t) or fallback_opt, []).append(t)

    sel_fav = base_fav = 0
    for opt, gt in groups.items():
        if opt == base:
            sel_fav += len(gt); continue
        tg, tb = pairwise_tiers(opt, base, gt, budget)
        if tg is None or tb is None:
            gv = np.nanmean([fetch_val(M, opt, t, budget) for t in gt])
            bc = f"{base}-{budget}_mean"
            bv = pd.to_numeric(M.loc[gt, bc], errors="coerce").mean() if bc in M.columns else np.inf
            if np.isfinite(gv) and gv <= bv: sel_fav += len(gt)
            else: base_fav += len(gt)
        elif tg <= tb:
            sel_fav += len(gt)
        else:
            base_fav += len(gt)
    # mean d2h gap (selector - oracle); negative = selector better
    msel = np.nanmean([fetch_val(M, reco.get(t) or fallback_opt, t, budget) for t in test_tasks])
    bc = f"{base}-{budget}_mean"
    mbase = pd.to_numeric(M.loc[test_tasks, bc], errors="coerce").mean() if bc in M.columns else np.inf
    gap = msel - mbase if np.isfinite(msel) and np.isfinite(mbase) else np.nan
    return ("Selector" if sel_fav >= base_fav else "Oracle"), sel_fav, base_fav, gap



def plot_ela_projection(F, strata, out_png, label_budget):
    """Save a standard 2-D PCA projection of ELA feature vectors.

    This is the usual ISA/ELA visual sanity check: each task is one point in the
    first two principal components of the standardized ELA feature matrix, and
    point labels/colors are the algorithm-selection target class (winner family
    at the fixed reference budget).
    """
    if not out_png:
        return None
    if F is None or len(F) < 3 or F.shape[1] < 2:
        print("[!] Skipping ELA PCA plot: need at least 3 tasks and 2 features.")
        return None

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    out_png = str(out_png)
    os.makedirs(os.path.dirname(out_png) or ".", exist_ok=True)

    X = F.replace([np.inf, -np.inf], 0).fillna(0).values.astype(float)
    Xz = StandardScaler().fit_transform(X)
    pca = PCA(n_components=2)
    Z = pca.fit_transform(Xz)
    expl = pca.explained_variance_ratio_ * 100.0

    y = pd.Series(strata, index=F.index).astype(str)
    P = pd.DataFrame({
        "task": list(F.index),
        "pc1": Z[:, 0],
        "pc2": Z[:, 1],
        f"winner_family_B{label_budget}": y.loc[F.index].values,
    })
    csv_path = os.path.splitext(out_png)[0] + ".csv"
    P.to_csv(csv_path, index=False)

    plt.figure(figsize=(7.2, 5.4))
    for lab in sorted(P[f"winner_family_B{label_budget}"].unique()):
        sub = P[P[f"winner_family_B{label_budget}"] == lab]
        plt.scatter(sub["pc1"], sub["pc2"], label=lab, s=42, alpha=0.82)
    plt.axhline(0, linewidth=0.8, alpha=0.35)
    plt.axvline(0, linewidth=0.8, alpha=0.35)
    plt.xlabel(f"PC1 ({expl[0]:.1f}% variance)")
    plt.ylabel(f"PC2 ({expl[1]:.1f}% variance)")
    plt.title(f"ELA feature projection (target: winner family at B={label_budget})")
    plt.legend(title="Winner family", fontsize=8, title_fontsize=9, frameon=True)
    plt.tight_layout()
    plt.savefig(out_png, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"[*] Saved ELA PC1/PC2 projection to {out_png}")
    print(f"[*] Saved ELA PC1/PC2 coordinates to {csv_path}")
    return out_png


WINNER_FAMILY_CACHE = {}
SK_TABLE_CACHE = {}
PAIR_FILE_CACHE = {}
BRACKET_CACHE = {}
SK_FILE_LIST = None


def winner_family(task, budget):
    """Cached per-task winning family used as the ELA stratification label."""
    key = (task, budget)
    if key not in WINNER_FAMILY_CACHE:
        WINNER_FAMILY_CACHE[key] = FAM.get(bracket_champion([task], budget), "Geometric")
    return WINNER_FAMILY_CACHE[key]




def winner_optimizer(task, budget, M=None):
    """Per-task exact winning optimizer at a fixed budget.

    This label is used only as the supervised target for the exact-optimizer
    ELA/ISA baseline. In LOOCV, the held-out task's label is never included in
    the training fold; it is used only for scoring after prediction.
    """
    opt = bracket_champion([task], budget)
    if opt is None and M is not None and task in M.index:
        opt = best_available_optimizer(M, [task], budget)
    return opt


def coarsen_ela_strata_for_cv(target, n_splits=N_SPLITS):
    """Coarsen only the CV stratification labels when rare classes make
    10-fold stratification impossible.

    The classifier target remains the original winner-family label. This function
    only changes the labels passed to StratifiedKFold. For the common case in
    this study (Trajectory has one task at B_ref=200), we merge Trajectory into
    Evolution for fold construction only, yielding stable 10-fold strata while
    preserving the original four-class target for training and scoring.
    """
    y = pd.Series(target).astype(str).copy()
    counts = y.value_counts()

    # Domain-specific coarsening for this tournament: Trajectory and Evolution
    # are both non-geometric search families; the merge is for CV fold creation
    # only, not for the supervised labels.
    if "Trajectory" in counts and counts["Trajectory"] < n_splits:
        y = y.replace({"Trajectory": "Evolution"})

    # Safety net: if any other class is still too small for n_splits, merge it
    # into the largest remaining stratum for fold construction only. This avoids
    # silently reducing k or falling back to unstratified folds.
    while True:
        counts = y.value_counts()
        small = counts[counts < n_splits]
        if small.empty or len(counts) < 2:
            break
        rare = small.index[0]
        target_class = counts.drop(index=rare).idxmax()
        y = y.replace({rare: target_class})
    return y

def make_splits(index, strata, seed, n_splits=N_SPLITS):
    """Return stratified splits when possible, otherwise fall back to KFold.

    StratifiedKFold requires at least n_splits examples in every class. Some
    budgets may have rare winning families, so we reduce k when needed. If a
    label occurs only once, true stratification is impossible and we use KFold.
    """
    index = list(index)
    y = pd.Series(strata, index=index).astype(str)
    counts = y.value_counts()
    if len(counts) >= 2 and counts.min() >= 2:
        k = min(n_splits, int(counts.min()))
        skf = StratifiedKFold(n_splits=k, shuffle=True, random_state=seed)
        return list(skf.split(index, y.values))
    k = min(n_splits, len(index))
    kf = KFold(n_splits=k, shuffle=True, random_state=seed)
    return list(kf.split(index))


def score_ela_budget_blind(make_selector, M, strata, label, split_name):
    """Standard budget-blind ELA validation.

    A single ELA classifier is trained using the fixed reference-budget target
    labels and then the same predicted recommendation is replayed at all budgets.
    Folds are stratified by that target winner-family label, as in ordinary
    supervised classification, not by the heatmap cell.
    """
    records = []
    tasks = M.index.tolist()
    strata = pd.Series(strata, index=tasks).astype(str)
    for seed in SEEDS:
        for fold, (tr, te) in enumerate(make_splits(tasks, strata.loc[tasks].values, seed)):
            train_tasks = [tasks[i] for i in tr]
            test_tasks = [tasks[i] for i in te]
            sel = make_selector().fit(train_tasks)  # TRAIN-ONLY fit
            for b in BUDGETS:
                reco = sel.recommend(test_tasks, b)
                winner, sf, bf, gap = tier_vs_oracle(reco, test_tasks, b, M)
                records.append({"selector": label, "seed": seed, "fold": fold + 1, "budget": b,
                                "winner": winner, "sel_fav": sf, "base_fav": bf, "gap": gap,
                                "split": split_name})
    return pd.DataFrame(records)



def score_ela_family_stratified_cv(F, target, clf_name="rf", label="ELA-RF@B200-FAMILY-STRATCV"):
    """ELA/ISA family prediction with repeated stratified K-fold CV.

    This is a classifier accuracy experiment, not a performance-regression
    experiment and not the relaxed win-or-tie guide score.  The model predicts
    the winning optimizer FAMILY at the fixed reference budget from ELA/ISA
    descriptors computed from a 100-row MOOT-table probe.

    No leakage: for each fold, the classifier is fitted only on training tasks.
    The held-out tasks' features are used only at prediction time, and their true
    family labels are used only for scoring.  As in standard stratified CV, the
    labels may be used to create representative folds.  If a rare family makes
    exact 10-fold stratification impossible, labels are coarsened only for fold
    construction; the supervised training labels remain the original families.
    """
    target = pd.Series(target).astype(str)
    tasks = [t for t in F.index if t in target.index]
    true_y = target.loc[tasks].astype(str)

    # Use coarsened labels only for the splitter so each fold is representative.
    # The model below always trains on true_y, not on split_y.
    split_y = coarsen_ela_strata_for_cv(true_y, n_splits=N_SPLITS).loc[tasks].astype(str)
    counts = split_y.value_counts()

    records = []
    for seed in SEEDS:
        if len(counts) >= 2 and counts.min() >= N_SPLITS:
            splitter = StratifiedKFold(n_splits=N_SPLITS, shuffle=True, random_state=seed)
            splits = splitter.split(tasks, split_y.values)
            split_name = "winner-family-stratified"
        else:
            # Very defensive fallback; should rarely trigger after coarsening.
            splitter = KFold(n_splits=min(N_SPLITS, len(tasks)), shuffle=True, random_state=seed)
            splits = splitter.split(tasks)
            split_name = "fallback-kfold"

        for fold, (tr, te) in enumerate(splits):
            train_tasks = [tasks[i] for i in tr]
            test_tasks = [tasks[i] for i in te]
            y_train = true_y.loc[train_tasks].values

            if len(set(y_train)) < 2:
                preds = [str(y_train[0]) if len(y_train) else "Geometric"] * len(test_tasks)
            else:
                model = make_clf(clf_name)
                model.fit(F.loc[train_tasks].values, y_train)
                preds = [str(x) for x in model.predict(F.loc[test_tasks].values)]

            for t, pred in zip(test_tasks, preds):
                truth = str(true_y.loc[t])
                records.append({
                    "selector": label,
                    "seed": seed,
                    "fold": fold + 1,
                    "task": t,
                    "true_family": truth,
                    "pred_family": pred,
                    "split_stratum": str(split_y.loc[t]),
                    "correct": int(pred == truth),
                    "split": split_name,
                })
    return pd.DataFrame(records)


def score_ela_family_loocv(F, target, clf_name="rf", label="ELA-RF@B200-FAMILY-LOOCV"):
    """Original-paper ELA/ISA baseline: LOOCV family prediction.

    This is a classifier accuracy experiment, not a performance-regression
    experiment and not the relaxed win-or-tie guide score.  For each held-out
    task, the model is trained on all other tasks using ELA/ISA descriptors
    computed from the MOOT table probe, then predicts the winning optimizer
    FAMILY for the held-out task at B_ref.  The held-out task's label is never
    used for training that fold.
    """
    target = pd.Series(target).astype(str)
    tasks = [t for t in F.index if t in target.index]
    records = []
    for i, test_task in enumerate(tasks):
        train_tasks = [t for t in tasks if t != test_task]
        y_train = target.loc[train_tasks].astype(str).values
        if len(train_tasks) == 0:
            pred = "Geometric"
        elif len(set(y_train)) < 2:
            pred = str(y_train[0])
        else:
            model = make_clf(clf_name)
            model.fit(F.loc[train_tasks].values, y_train)
            pred = str(model.predict(F.loc[[test_task]].values)[0])
        truth = str(target.loc[test_task])
        records.append({
            "selector": label,
            "fold": i + 1,
            "task": test_task,
            "true_family": truth,
            "pred_family": pred,
            "correct": int(pred == truth),
        })
    return pd.DataFrame(records)


def report_ela_family_stratified_cv(df, label):
    """Print repeated stratified-CV family-prediction accuracy."""
    print("\n" + "=" * 78)
    print(f"{label}  —  stratified CV optimizer-FAMILY prediction accuracy")
    print("=" * 78)
    if df.empty:
        print("Accuracy: nan%  (0/0)")
        return {"STRAT_CV": float("nan")}

    per_seed = []
    for s in SEEDS:
        sub = df[df.seed == s]
        if len(sub):
            per_seed.append(100.0 * sub["correct"].mean())
    acc = float(np.mean(per_seed)) if per_seed else float("nan")
    sd = float(np.std(per_seed)) if per_seed else float("nan")
    n_ok = int(df["correct"].sum())
    n = len(df)
    print(f"Accuracy: {acc:.1f} +/- {sd:.1f}% across {len(per_seed)} seeds")
    print("per-seed: " + ", ".join(f"{x:.0f}" for x in per_seed))
    print(f"pooled decisions: {n_ok}/{n} correct")
    print("\nTrue target distribution:")
    print(df.drop_duplicates("task")["true_family"].value_counts().to_string())
    print("\nFold-stratification distribution:")
    print(df.drop_duplicates("task")["split_stratum"].value_counts().to_string())
    print("\nConfusion table over all repeated held-out predictions (rows=true, cols=pred):")
    print(pd.crosstab(df["true_family"], df["pred_family"], dropna=False).to_string())
    return {"STRAT_CV": acc, "STRAT_CV_SD": sd}


def report_ela_family_loocv(df, label):
    """Print LOOCV family-prediction accuracy and a compact confusion table."""
    acc = 100.0 * df["correct"].mean() if len(df) else float("nan")
    n_ok = int(df["correct"].sum()) if len(df) else 0
    n = len(df)
    print("\n" + "=" * 78)
    print(f"{label}  —  LOOCV optimizer-FAMILY prediction accuracy")
    print("=" * 78)
    print(f"Accuracy: {acc:.1f}%  ({n_ok}/{n})")
    if n:
        print("\nTarget distribution:")
        print(df["true_family"].value_counts().to_string())
        print("\nConfusion table (rows=true, cols=pred):")
        print(pd.crosstab(df["true_family"], df["pred_family"], dropna=False).to_string())
    return {"LOOCV": acc}


def score_ela_optimizer_loocv(F, target, clf_name="rf", label="ELA-RF@B200-OPT-LOOCV"):
    """ELA/ISA exact optimizer prediction with LOOCV.

    This is the stricter companion to the family predictor. The model receives
    the same MOOT-table landscape descriptors but the label is the exact winning
    optimizer at the fixed reference budget. For each test task, the classifier
    is trained on all other tasks only; the held-out optimizer label is used only
    for scoring. No coarsened labels are used here.
    """
    target = pd.Series(target).dropna().astype(str)
    tasks = [t for t in F.index if t in target.index]
    records = []
    for i, test_task in enumerate(tasks):
        train_tasks = [t for t in tasks if t != test_task]
        y_train = target.loc[train_tasks].astype(str).values
        if len(train_tasks) == 0:
            pred = ""
        elif len(set(y_train)) < 2:
            pred = str(y_train[0])
        else:
            model = make_clf(clf_name)
            model.fit(F.loc[train_tasks].values, y_train)
            pred = str(model.predict(F.loc[[test_task]].values)[0])
        truth = str(target.loc[test_task])
        records.append({
            "selector": label,
            "fold": i + 1,
            "task": test_task,
            "true_optimizer": truth,
            "pred_optimizer": pred,
            "true_family": FAM.get(truth, "Other"),
            "pred_family": FAM.get(pred, "Other"),
            "correct_optimizer": int(pred == truth),
            "correct_family_from_optimizer": int(FAM.get(pred, "Other") == FAM.get(truth, "Other")),
        })
    return pd.DataFrame(records)


def report_ela_optimizer_loocv(df, label):
    """Print LOOCV exact optimizer accuracy, with family-level agreement as context."""
    opt_acc = 100.0 * df["correct_optimizer"].mean() if len(df) else float("nan")
    fam_acc = 100.0 * df["correct_family_from_optimizer"].mean() if len(df) else float("nan")
    n_ok = int(df["correct_optimizer"].sum()) if len(df) else 0
    n = len(df)
    print("\n" + "=" * 78)
    print(f"{label}  —  LOOCV exact optimizer prediction accuracy")
    print("=" * 78)
    print(f"Exact optimizer accuracy: {opt_acc:.1f}%  ({n_ok}/{n})")
    print(f"Family agreement from exact-optimizer predictions: {fam_acc:.1f}%")
    if n:
        print("\nExact optimizer target distribution:")
        print(df["true_optimizer"].value_counts().to_string())
        print("\nConfusion table (rows=true optimizer, cols=pred optimizer):")
        print(pd.crosstab(df["true_optimizer"], df["pred_optimizer"], dropna=False).to_string())
    return {"LOOCV_OPT": opt_acc, "LOOCV_OPT_FAMILY_AGREE": fam_acc}


def score_ela_budget_conditioned_diagnostic(make_selector_for_budget, M, label):
    """Optional non-standard diagnostic: one ELA classifier per budget.

    This is deliberately not the main RQ4 ELA baseline. It asks whether even a
    stronger, budget-conditioned ELA selector can recover the per-budget winners.
    """
    records = []
    tasks = M.index.tolist()
    for seed in SEEDS:
        for b in BUDGETS:
            strata = pd.Series({t: winner_family(t, b) for t in tasks})
            for fold, (tr, te) in enumerate(make_splits(tasks, strata.loc[tasks].values, seed)):
                train_tasks = [tasks[i] for i in tr]
                test_tasks = [tasks[i] for i in te]
                sel = make_selector_for_budget(b).fit(train_tasks)  # TRAIN-ONLY fit
                reco = sel.recommend(test_tasks, b)
                winner, sf, bf, gap = tier_vs_oracle(reco, test_tasks, b, M)
                records.append({"selector": label, "seed": seed, "fold": fold + 1, "budget": b,
                                "winner": winner, "sel_fav": sf, "base_fav": bf, "gap": gap,
                                "split": "budget-conditioned-winner-family-stratified"})
    return pd.DataFrame(records)


def score(make_selector, M, cell, label):
    """Run the identical seed/fold/budget loop for one selector factory.
    make_selector() must return a fresh selector exposing .fit(train).recommend(test,b)."""
    records = []
    for seed in SEEDS:
        skf = StratifiedKFold(n_splits=N_SPLITS, shuffle=True, random_state=seed)
        for fold, (tr, te) in enumerate(skf.split(M.index, cell.values)):
            train_tasks = M.index[tr].tolist(); test_tasks = M.index[te].tolist()
            sel = make_selector().fit(train_tasks)        # TRAIN-ONLY fit
            for b in BUDGETS:
                reco = sel.recommend(test_tasks, b)
                winner, sf, bf, gap = tier_vs_oracle(reco, test_tasks, b, M)
                records.append({"selector": label, "seed": seed, "fold": fold + 1, "budget": b,
                                "winner": winner, "sel_fav": sf, "base_fav": bf, "gap": gap,
                                "split": "heatmap-cell-stratified"})
    return pd.DataFrame(records)


def report(df, label):
    print("\n" + "=" * 78)
    print(f"{label}  —  win-or-tie vs hindsight oracle (mean +/- std across {len(SEEDS)} seeds)")
    print("=" * 78)
    print(f"{'Budget':<8} | {'Win %':<14} | per-seed")
    print("-" * 78)
    for b in BUDGETS:
        per_seed = [100.0 * (df[(df.seed == s) & (df.budget == b)].winner == "Selector").mean()
                    for s in SEEDS]
        print(f"B={b:<6} | {np.mean(per_seed):5.1f} +/- {np.std(per_seed):<4.1f} | "
              + ", ".join(f"{r:.0f}" for r in per_seed))
    overall = [100.0 * (df[df.seed == s].winner == "Selector").mean() for s in SEEDS]
    print("-" * 78)
    print(f"{'OVERALL':<8} | {np.mean(overall):5.1f} +/- {np.std(overall):<4.1f}")
    return {b: np.mean([100.0 * (df[(df.seed == s) & (df.budget == b)].winner == "Selector").mean()
                        for s in SEEDS]) for b in BUDGETS}


def paired_wilcoxon(df_a, df_b, label_a, label_b):
    """Paired test on per-(seed,fold,budget) selector-vs-oracle gaps: is A better than B?"""
    print("\n" + "=" * 78)
    print(f"PAIRED WILCOXON: ({label_a}) vs ({label_b}) on selector-minus-oracle d2h gap")
    print("Lower gap = closer to oracle. Negative (A-B) median => A closer than B.")
    print("=" * 78)
    print(f"{'Budget':<8} | {'n pairs':<8} | {'median(A-B)':<12} | {'p-value':<10} | verdict")
    print("-" * 78)
    key = ["seed", "fold", "budget"]
    m = df_a.merge(df_b, on=key, suffixes=("_a", "_b"))
    for b in BUDGETS:
        sub = m[m.budget == b].dropna(subset=["gap_a", "gap_b"])
        d = (sub.gap_a - sub.gap_b).values
        d = d[d != 0]
        if len(d) < 5:
            print(f"B={b:<6} | {len(sub):<8} | {'-':<12} | {'-':<10} | insufficient pairs"); continue
        stat, p = wilcoxon(d); med = np.median(sub.gap_a - sub.gap_b)
        verdict = ("A closer to oracle" if med < 0 else "B closer to oracle") if p < 0.05 else "no sig. difference"
        print(f"B={b:<6} | {len(sub):<8} | {med:<+12.4f} | {p:<10.4f} | {verdict}")


# ====================================================================== #
def main():
    global SK_DIR, GEN, PY, SK_SCRIPT, RESULTS, BSPEC, RF_TREES, N_JOBS
    ap = argparse.ArgumentParser()
    ap.add_argument("--scott_knott", default="scott_knott")
    ap.add_argument("--data_root", default="moot/optimize")
    ap.add_argument("--generate", action="store_true")
    ap.add_argument("--python", default="python3")
    ap.add_argument("--sk_script", default="rq1_scott_knott.py")
    ap.add_argument("--results_dir", default="results")
    ap.add_argument("--gen_budgets", default="30,50,100,200")
    ap.add_argument("--probe", type=int, default=100, help="rows sampled for ELA features")
    ap.add_argument("--ela_reps", type=int, default=1, help="independent random probes averaged for ELA features; default 1 keeps a true probe-size budget")
    ap.add_argument("--ela_label_budget", type=int, default=200, choices=BUDGETS,
                    help="fixed reference budget used to define the single standard ELA target label")
    ap.add_argument("--ela_models", default="rf", help="comma list: rf,knn,logreg")
    ap.add_argument("--keep_ela_features", default="",
                    help="comma-separated explicit ELA feature list; default uses the compact standard set")
    ap.add_argument("--drop_ela_features", default="",
                    help="comma-separated ELA features to drop from the compact standard set")
    ap.add_argument("--list_ela_features", action="store_true",
                    help="print the default compact ELA feature list")
    ap.add_argument("--ela_cache", default="auto",
                    help="CSV cache for computed ELA features; 'auto' creates a probe/reps-specific cache; empty string disables")
    ap.add_argument("--rebuild_ela_cache", action="store_true",
                    help="ignore an existing ELA cache and recompute features")
    ap.add_argument("--rf_trees", type=int, default=400,
                    help="number of trees for RandomForest; lower this for quick debugging")
    ap.add_argument("--n_jobs", type=int, default=-1,
                    help="parallel jobs for supported classifiers; -1 uses all cores")
    ap.add_argument("--skip_heatmap", action="store_true",
                    help="run only ELA; useful when iterating on feature ablations")
    ap.add_argument("--plot_ela_projection", default="ela_pc1_pc2.png",
                    help="save a PC1-vs-PC2 projection of standardized ELA features; pass empty string to skip")
    ap.add_argument("--diagnostic", action="store_true",
                    help="also run a non-standard budget-conditioned ELA ablation (one model per budget)")
    a = ap.parse_args()
    SK_DIR, GEN, PY, SK_SCRIPT, RESULTS, BSPEC = (a.scott_knott, a.generate, a.python,
                                                  a.sk_script, a.results_dir, a.gen_budgets)
    RF_TREES, N_JOBS = a.rf_trees, a.n_jobs

    if a.list_ela_features:
        print("Default compact ELA features:")
        for c in DEFAULT_ELA_FEATURES:
            print("  " + c)
        return

    if a.ela_cache == "auto":
        a.ela_cache = f"ela_features_probe{a.probe}_reps{a.ela_reps}.csv"

    print("[*] Loading performance matrix + task universe ...")
    M = load_means(SK_DIR)
    ds_sk = set()
    for x in _sk_files():
        d = read_sk_table(x)
        if "Dataset" in d.columns: ds_sk.update(d["Dataset"].tolist())
    all_tasks = sorted(ds_sk)

    cell = free_cells(a.data_root, all_tasks)
    print("[*] Building ELA feature matrix (probe=%d, reps=%d) ..." % (a.probe, a.ela_reps))
    F_raw = build_ela_matrix(a.data_root, all_tasks, a.probe, reps=a.ela_reps,
                             cache_path=a.ela_cache, rebuild_cache=a.rebuild_ela_cache)

    # keep only tasks present in ALL three views, so both selectors see the same set
    valid = [t for t in all_tasks if t in cell.index and t in M.index and t in F_raw.index]
    M, cell, F_raw = M.loc[valid], cell.loc[valid], F_raw.loc[valid]
    F = select_ela_features(F_raw, keep=a.keep_ela_features, drop=a.drop_ela_features)
    print(f"[*] {len(valid)} tasks usable across performance, cells, and ELA features.")

    champions = get_baseline_champions(valid, 200)
    print(f"[*] Family champions (shared menu for BOTH selectors): {champions}")

    # ELA/ISA targets at one fixed reference budget.
    # Family target: repeated stratified K-fold CV over family labels.
    # Exact optimizer target: LOOCV, since optimizer classes may be much rarer.
    # In both cases, labels are used only for training folds and final scoring.
    ela_family_target = pd.Series({t: winner_family(t, a.ela_label_budget) for t in valid})
    ela_split_strata = coarsen_ela_strata_for_cv(ela_family_target, n_splits=N_SPLITS)
    ela_optimizer_target = pd.Series({t: winner_optimizer(t, a.ela_label_budget, M) for t in valid}).dropna().astype(str)
    print(f"[*] ELA/ISA family target: winning optimizer FAMILY at B_ref={a.ela_label_budget}")
    print(f"[*] ELA/ISA true family target distribution: {ela_family_target.value_counts().to_dict()}")
    print(f"[*] ELA/ISA family fold-stratification distribution: {ela_split_strata.value_counts().to_dict()}")
    print(f"[*] ELA/ISA exact optimizer target: winning OPTIMIZER at B_ref={a.ela_label_budget}")
    print(f"[*] ELA/ISA exact optimizer target distribution: {ela_optimizer_target.value_counts().to_dict()}")
    print("[*] ELA/ISA family evaluation: repeated stratified 10-fold CV; true labels unchanged.")
    print("[*] ELA/ISA exact optimizer evaluation: LOOCV; no coarsening.")
    if a.plot_ela_projection:
        # PCA visualization is based on the family target, as requested.
        plot_ela_projection(F, ela_family_target.loc[F.index], a.plot_ela_projection, a.ela_label_budget)

    # ---- run heatmap validation unchanged ----
    results = {}
    if not a.skip_heatmap:
        guide_df = score(lambda: HeatmapGuide(cell, champions), M, cell, "Heatmap")
        results["Heatmap"] = (guide_df, report(guide_df, "HEATMAP GUIDE (free attributes, budget-aware)"))
    else:
        print("[*] Skipping heatmap validation (--skip_heatmap).")

    # ---- run ELA/ISA baselines ----
    ela_family_results = {}
    ela_optimizer_results = {}
    for clf in [s.strip() for s in a.ela_models.split(",") if s.strip()]:
        fam_lbl = f"ELA-{clf.upper()}@B{a.ela_label_budget}-FAMILY-STRATCV"
        fam_df = score_ela_family_stratified_cv(F, ela_family_target, clf_name=clf, label=fam_lbl)
        ela_family_results[fam_lbl] = (fam_df, report_ela_family_stratified_cv(fam_df, fam_lbl))

        opt_lbl = f"ELA-{clf.upper()}@B{a.ela_label_budget}-OPT-LOOCV"
        opt_df = score_ela_optimizer_loocv(F, ela_optimizer_target, clf_name=clf, label=opt_lbl)
        ela_optimizer_results[opt_lbl] = (opt_df, report_ela_optimizer_loocv(opt_df, opt_lbl))

    if a.diagnostic:
        print("\n[!] --diagnostic ignored in this script: the requested setting is family stratified-CV plus exact-optimizer LOOCV.")

    print("\n[!] Heatmap and ELA/ISA are reported with their method-appropriate protocols:")
    print("    Heatmap: repeated cell-stratified folds, win-or-tie vs held-out hindsight oracle.")
    print("    ELA/ISA family: repeated family-stratified folds, family-prediction accuracy at the fixed reference budget.")
    print("    ELA/ISA exact optimizer: LOOCV exact-optimizer accuracy at the fixed reference budget.")

    # ---- compact final tables ----
    if results:
        print("\n" + "#" * 78)
        print("# FINAL HEATMAP: win-or-tie vs oracle (%), per budget")
        print("#" * 78)
        hdr = "Selector".ljust(34) + "".join(f"B={b:<7}" for b in BUDGETS)
        print(hdr); print("-" * len(hdr))
        for lbl, (_, per_b) in results.items():
            print(lbl.ljust(34) + "".join(f"{per_b[b]:<9.1f}" for b in BUDGETS))

    print("\n" + "#" * 78)
    print("# FINAL ELA/ISA: optimizer-family prediction accuracy")
    print("#" * 78)
    print(f"{'Selector':<44} {'Accuracy (%)':>12}")
    print("-" * 58)
    for lbl, (_, accdict) in ela_family_results.items():
        print(f"{lbl:<44} {accdict['STRAT_CV']:>12.1f}")

    print("\n" + "#" * 78)
    print("# FINAL ELA/ISA: exact optimizer prediction accuracy")
    print("#" * 78)
    print(f"{'Selector':<44} {'Exact opt (%)':>13} {'Family agree (%)':>17}")
    print("-" * 78)
    for lbl, (_, accdict) in ela_optimizer_results.items():
        print(f"{lbl:<44} {accdict['LOOCV_OPT']:>13.1f} {accdict['LOOCV_OPT_FAMILY_AGREE']:>17.1f}")

    print("\nELA/ISA uses MOOT tabular data directly: a 100-row probe per task and compact landscape descriptors.")
    print(f"It reports both family prediction and exact optimizer prediction at B_ref={a.ela_label_budget}.")
    print("The PCA projection, if requested, is colored by the family target.")
    print("No RF surrogate is fitted for ELA/ISA feature extraction in this version.")
    print("Heatmap validation is unchanged and remains cell-stratified.")


if __name__ == "__main__":
    main()
