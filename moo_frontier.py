"""
RQ3 — Single-objective champions (EZR, DE) vs MO family
(NSGA2, SPEA2, MOEAD, SMSEMOA)

Reference Pareto front = pooled best-known front across ALL optimizers' metadata.
Reference front uses all REFERENCE_OPTIMIZERS and REF_BUDGETS.

Reported/scored methods:
  EZR-200, EZR-1000
  DE-200, DE-1000
  NSGA2-200, NSGA2-1000
  SPEA2-200, SPEA2-1000
  MOEAD-200, MOEAD-1000
  SMSEMOA-200, SMSEMOA-1000

No tabular CSV required. Orientation auto-detected per file from its own best_value.

Metrics: IGD, GD, HV, SP.
Scott-Knott per dataset on raw run values.
"""

import json, argparse, warnings, sys
import numpy as np
import pandas as pd
from pathlib import Path
from scipy.spatial.distance import cdist
from typing import Dict, List

warnings.filterwarnings("ignore")
np.seterr(all="ignore")

# ===========================================================================
# CONFIG — EDIT THESE TO YOUR LAYOUT
# ===========================================================================

# Methods pooled to BUILD THE REFERENCE front.
REFERENCE_OPTIMIZERS = ["EZR", "DE", "NSGA2", "SPEA2", "MOEAD", "SMSEMOA"]

# Budgets pooled into the reference.
REF_BUDGETS = ["30", "50", "100", "200", "1000"]

# Single-objective methods scored and reported.
SO_VARIANTS = [
    ("EZR", "200",  "ezr_200"),
    ("EZR", "1000", "ezr_1000"),
    ("DE",  "200",  "de_200"),
    ("DE",  "1000", "de_1000"),
]

# Multi-objective methods scored and reported.
MO_VARIANTS = [
    ("NSGA2",   "200",  "nsga2_200"),
    ("NSGA2",   "1000", "nsga2_1000"),
    ("SPEA2",   "200",  "spea2_200"),
    ("SPEA2",   "1000", "spea2_1000"),
    ("MOEAD",   "200",  "moead_200"),
    ("MOEAD",   "1000", "moead_1000"),
    ("SMSEMOA", "200",  "smsemoa_200"),
    ("SMSEMOA", "1000", "smsemoa_1000"),
]

REPORTED_VARIANTS = SO_VARIANTS + MO_VARIANTS

ALL_RUNS = [str(i) for i in range(10)]
D2H_REL_TOL = 1e-2

# Methods shown in the SK summary table.
METHOD_LABELS = {
    "ezr_200":      "EZR-200",
    "ezr_1000":     "EZR-1000",
    "de_200":       "DE-200",
    "de_1000":      "DE-1000",

    "nsga2_200":    "NSGA2-200",
    "nsga2_1000":   "NSGA2-1000",
    "spea2_200":    "SPEA2-200",
    "spea2_1000":   "SPEA2-1000",
    "moead_200":    "MOEAD-200",
    "moead_1000":   "MOEAD-1000",
    "smsemoa_200":  "SMSEMOA-200",
    "smsemoa_1000": "SMSEMOA-1000",
}

SK_METRICS = [
    ("igd_true", False),  # lower is better
    ("gd_true",  False),  # lower is better
    ("hv",       True),   # higher is better, so negate for SK
    ("sp_ne",    False),  # lower is better
]

METRIC_LABELS = {
    "igd_true": "IGD (lower=better)",
    "gd_true":  "GD  (lower=better)",
    "hv":       "HV  (higher=better)",
    "sp_ne":    "SP  (lower=better)",
}

# ===========================================================================
# pymoo fallbacks
# ===========================================================================

try:
    from pymoo.indicators.hv import HV as _PymooHV

    def _hv_pymoo(pts, ref):
        return float(_PymooHV(ref_point=ref).do(pts))

    PYMOO_HV = True
except ImportError:
    PYMOO_HV = False

try:
    from pymoo.util.nds.non_dominated_sorting import NonDominatedSorting

    def first_front_mask(P):
        P = np.asarray(P, float)
        if len(P) == 0:
            return np.zeros(0, dtype=bool)
        idx = NonDominatedSorting().do(P, only_non_dominated_front=True)
        m = np.zeros(len(P), dtype=bool)
        m[idx] = True
        return m

    HAVE_PYMOO_NDS = True
except Exception:
    HAVE_PYMOO_NDS = False

# ===========================================================================
# Scott-Knott
# ===========================================================================

class ScottKnott:
    def __init__(self, alpha=0.05, bootstrap_iters=1000, cliff_delta_thresh=0.35):
        self.alpha = alpha
        self.bootstrap_iters = bootstrap_iters
        self.cliff_delta_thresh = cliff_delta_thresh

    @staticmethod
    def cliffs_delta(x, y):
        nx, ny = len(x), len(y)
        more = sum(1 for xi in x for yi in y if xi > yi)
        less = sum(1 for xi in x for yi in y if xi < yi)
        return abs((more - less) / (nx * ny))

    def _bootstrap_p(self, x, y):
        combined = np.concatenate([x, y])
        obs = abs(np.mean(x) - np.mean(y))
        nx, cnt = len(x), 0

        for _ in range(self.bootstrap_iters):
            np.random.shuffle(combined)
            if abs(np.mean(combined[:nx]) - np.mean(combined[nx:])) >= obs:
                cnt += 1

        return cnt / self.bootstrap_iters

    def rank(self, data: Dict[str, List[float]]) -> Dict[str, float]:
        clean = {
            k: np.array([v for v in vs if not np.isnan(v)])
            for k, vs in data.items()
        }
        clean = {k: v for k, v in clean.items() if len(v) > 0}

        if len(clean) < 2:
            out = {k: 1.0 for k in clean}
            for k in data:
                out.setdefault(k, np.nan)
            return out

        names = sorted(clean, key=lambda k: float(np.mean(clean[k])))
        groups = [clean[n] for n in names]
        tiers = {}

        self._recurse(names, groups, tiers, 1)

        for k in data:
            tiers.setdefault(k, np.nan)

        return tiers

    def _recurse(self, names, groups, tiers, tier):
        if not names:
            return

        if len(names) == 1:
            tiers[names[0]] = float(tier)
            return

        ok, idx = self._best_split(groups)

        if ok:
            for n in names[:idx]:
                tiers[n] = float(tier)
            self._recurse(names[idx:], groups[idx:], tiers, tier + 1)
        else:
            for n in names:
                tiers[n] = float(tier)

    def _best_split(self, groups):
        if len(groups) < 2:
            return False, 0

        allv = np.concatenate(groups)
        mu = np.mean(allv)

        best_i, best_bss = 1, -np.inf

        for i in range(1, len(groups)):
            L = np.concatenate(groups[:i])
            R = np.concatenate(groups[i:])
            bss = len(L) * (np.mean(L) - mu) ** 2 + len(R) * (np.mean(R) - mu) ** 2

            if bss > best_bss:
                best_bss, best_i = bss, i

        L = np.concatenate(groups[:best_i])
        R = np.concatenate(groups[best_i:])

        if len(L) < 2 or len(R) < 2:
            return False, best_i

        p = self._bootstrap_p(L, R)
        d = self.cliffs_delta(L, R)

        return (p < self.alpha and d > self.cliff_delta_thresh), best_i

# ===========================================================================
# File discovery
# ===========================================================================

def meta_dir_for(results_dir, folder):
    return Path(results_dir) / f"results_{folder}" / folder / "metadata"


def find_meta_file(meta_dir, base, budget, run_id):
    p = Path(meta_dir) / f"{base}_{budget}_{run_id}.json"

    if p.exists():
        return p

    fs = list(Path(meta_dir).glob(f"{base}_{budget}_{run_id}*.json"))
    return fs[0] if fs else None


def discover_base_names(results_dir, run_id="0"):
    """Datasets = union of all base names seen across all reference optimizers."""
    names = set()

    for folder in REFERENCE_OPTIMIZERS:
        md = meta_dir_for(results_dir, folder)

        if not md.exists():
            continue

        for budget in REF_BUDGETS:
            for mf in md.glob(f"*_{budget}_{run_id}.json"):
                stem = mf.stem
                suf = f"_{budget}_{run_id}"

                if stem.endswith(suf):
                    names.add(stem[:-len(suf)])

    return names


def infer_n_objectives(meta_file):
    with open(meta_file) as f:
        data = json.load(f)

    for e in data.get("evaluation_history", []):
        objs = e.get("objectives", [])

        if isinstance(objs, list) and len(objs) > 0:
            return len(objs)

    return None

# ===========================================================================
# Geometry helpers
# ===========================================================================

def non_dominated_mask(vecs):
    if len(vecs) == 0:
        return np.array([], dtype=bool)

    N = len(vecs)
    dom = np.zeros(N, dtype=bool)

    for i in range(N):
        if dom[i]:
            continue

        for j in range(N):
            if i == j or dom[j]:
                continue

            if np.all(vecs[j] <= vecs[i]) and np.any(vecs[j] < vecs[i]):
                dom[i] = True
                break

    return ~dom


def nd_mask(P):
    return first_front_mask(P) if HAVE_PYMOO_NDS else non_dominated_mask(P)


def get_extreme_mask(vecs):
    ext = np.zeros(len(vecs), dtype=bool)

    for i in range(vecs.shape[1]):
        ext[np.argmin(vecs[:, i])] = True

    return ext


def indicator_igd(approx, reference):
    if len(approx) == 0 or len(reference) == 0:
        return np.nan

    return float(cdist(reference, approx).min(axis=1).mean())


def indicator_gd(approx, reference):
    if len(approx) == 0 or len(reference) == 0:
        return np.nan

    return float(cdist(approx, reference).min(axis=1).mean())


def indicator_hv(vecs, ref_point):
    if len(vecs) == 0:
        return np.nan

    arr = np.asarray(vecs, float)
    ref = np.asarray(ref_point, float)

    valid = arr[np.all(arr < ref, axis=1)]

    if len(valid) == 0:
        return np.nan

    n = valid.shape[1]

    if n == 2:
        pts = valid[np.argsort(valid[:, 0])]
        hv, py = 0.0, ref[1]

        for p in pts:
            if p[1] < py:
                hv += (ref[0] - p[0]) * (py - p[1])
                py = p[1]

        return float(hv)

    if PYMOO_HV:
        try:
            return _hv_pymoo(valid, ref)
        except Exception:
            pass

    rng = np.random.default_rng(42)
    S = rng.uniform(np.zeros(n), ref, size=(50_000, n))
    dom = np.zeros(50_000, bool)

    for p in valid:
        dom |= np.all(S >= p, axis=1)

    return float(np.prod(ref) * dom.mean())


def indicator_spacing(vecs):
    if len(vecs) < 2:
        return np.nan

    d = cdist(vecs, vecs)
    np.fill_diagonal(d, np.inf)

    return float(np.std(d.min(axis=1)))

# ===========================================================================
# Orientation-aware loader
# ===========================================================================

def _d2h_rows(min_vecs):
    return np.sqrt((np.asarray(min_vecs, float) ** 2).mean(axis=1))


def load_points_minimization(meta_file, n_obj, warn=lambda m: None):
    """Load evaluation points from one file in minimization space.

    If objective values are stored as higher-is-better, use 1 - R.
    If objective values are already lower-is-better, use R.

    The choice is inferred by comparing each interpretation with best_value.
    If best_value is missing/null, default to 1 - R.
    """
    with open(meta_file) as f:
        data = json.load(f)

    raw = []

    for e in data.get("evaluation_history", []):
        objs = e.get("objectives", [])

        if not isinstance(objs, list) or len(objs) != n_obj:
            continue

        try:
            vals = [float(v) for v in objs]
        except (TypeError, ValueError):
            continue

        if all(np.isfinite(vals)):
            raw.append(vals)

    if not raw:
        return np.empty((0, n_obj))

    R = np.asarray(raw, float)

    # A: stored higher=better.
    # B: stored lower=better.
    minA = 1.0 - R
    minB = R

    reported = data.get("best_value", None)

    if reported is None:
        return minA

    try:
        reported = float(reported)
    except (TypeError, ValueError):
        return minA

    eA = abs(_d2h_rows(minA).min() - reported)
    eB = abs(_d2h_rows(minB).min() - reported)

    if min(eA, eB) > max(1e-3, D2H_REL_TOL * abs(reported)):
        warn(
            f"{Path(meta_file).name}: best_value={reported:.4f} fits neither "
            f"orientation "
            f"(A={_d2h_rows(minA).min():.4f}, B={_d2h_rows(minB).min():.4f})."
        )

    return minA if eA <= eB else minB


def frontier_of_file(meta_file, n_obj, warn=lambda m: None):
    pts = load_points_minimization(meta_file, n_obj, warn)

    if len(pts) == 0:
        return np.empty((0, n_obj)), np.empty((0, n_obj))

    pts = np.unique(np.round(pts, 10), axis=0)
    nd = pts[nd_mask(pts)]

    if len(nd) == 0:
        return np.empty((0, n_obj)), np.empty((0, n_obj))

    return nd, nd[~get_extreme_mask(nd)]


def build_reference_front(base, results_dir, runs, n_obj, warn=lambda m: None):
    pooled = []

    for folder in REFERENCE_OPTIMIZERS:
        md = meta_dir_for(results_dir, folder)

        if not md.exists():
            continue

        for budget in REF_BUDGETS:
            for run_id in runs:
                mf = find_meta_file(md, base, budget, run_id)

                if mf:
                    p = load_points_minimization(mf, n_obj, warn)

                    if len(p):
                        pooled.append(p)

    if not pooled:
        return np.empty((0, n_obj)), np.empty((0, n_obj))

    P = np.unique(np.round(np.vstack(pooled), 10), axis=0)
    nd = P[nd_mask(P)]

    if len(nd) == 0:
        return np.empty((0, n_obj)), np.empty((0, n_obj))

    return nd, nd[~get_extreme_mask(nd)]

# ===========================================================================
# Per-method scoring against the shared reference
# ===========================================================================

def score_method(meta_file, n_obj, ref_front, warn):
    full, ne = frontier_of_file(meta_file, n_obj, warn)
    refp = np.ones(n_obj) * 1.1

    return dict(
        igd_true=indicator_igd(full, ref_front) if len(ref_front) else np.nan,
        gd_true=indicator_gd(full, ref_front) if len(ref_front) else np.nan,
        hv=indicator_hv(full, refp),
        sp_ne=indicator_spacing(ne),
        full_size=len(full),
    )

# ===========================================================================
# Per-dataset analysis
# ===========================================================================

def nobj_group(n):
    return "2" if n == 2 else "3" if n == 3 else "4+"


def analyze_dataset(base, results_dir, runs, skip_reasons, warn):
    # Infer n_obj from any available reference metadata file.
    n_obj = None

    for folder in REFERENCE_OPTIMIZERS:
        for budget in REF_BUDGETS:
            for run_id in runs:
                mf = find_meta_file(meta_dir_for(results_dir, folder), base, budget, run_id)

                if mf:
                    n_obj = infer_n_objectives(mf)

                    if n_obj:
                        break

            if n_obj:
                break

        if n_obj:
            break

    # Only multi-objective tasks.
    if not n_obj or n_obj < 2:
        skip_reasons[base] = f"n_obj={n_obj}"
        return None

    ref_full, ref_ne = build_reference_front(base, results_dir, runs, n_obj, warn)

    if len(ref_full) == 0:
        skip_reasons[base] = "empty reference front"
        return None

    # raw[method_key][metric_key] = list of run values
    raw: Dict[str, Dict[str, List[float]]] = {}

    def put(mkey, m):
        d = raw.setdefault(mkey, {k: [] for k, _ in SK_METRICS})

        for k, _ in SK_METRICS:
            d[k].append(m.get(k, np.nan))

    # Score all reported variants: all optimizers at 200 and 1000.
    for folder, budget, prefix in REPORTED_VARIANTS:
        md = meta_dir_for(results_dir, folder)

        if not md.exists():
            continue

        for run_id in runs:
            mf = find_meta_file(md, base, budget, run_id)

            if mf:
                put(prefix, score_method(mf, n_obj, ref_full, warn))

    if not raw:
        return None

    # Scott-Knott per metric across all present reported methods.
    sk = ScottKnott()

    result = dict(
        dataset=base,
        n_objectives=n_obj,
        nobj_group=nobj_group(n_obj),
        reference_front_size=len(ref_full),
    )

    for metric_key, negate in SK_METRICS:
        sk_in = {}

        for mkey, md_ in raw.items():
            vals = [v for v in md_[metric_key] if not np.isnan(v)]

            if vals:
                sk_in[mkey] = [-v for v in vals] if negate else vals

        tiers = sk.rank(sk_in) if len(sk_in) >= 2 else {k: np.nan for k in sk_in}

        for mkey in METHOD_LABELS:
            result[f"sk_{metric_key}_{mkey}"] = tiers.get(mkey, np.nan)

        # Store median raw value per method for numeric table.
        for mkey, md_ in raw.items():
            vals = [v for v in md_[metric_key] if not np.isnan(v)]
            result[f"med_{metric_key}_{mkey}"] = float(np.median(vals)) if vals else np.nan

    print(
        f"  {base:<34} n_obj={n_obj}  |ref|={len(ref_full):<4} "
        f"IGD: ezr200={result.get('med_igd_true_ezr_200', np.nan):.4f} "
        f"ezr1000={result.get('med_igd_true_ezr_1000', np.nan):.4f} "
        f"de200={result.get('med_igd_true_de_200', np.nan):.4f} "
        f"de1000={result.get('med_igd_true_de_1000', np.nan):.4f} "
        f"nsga2_200={result.get('med_igd_true_nsga2_200', np.nan):.4f}"
    )

    return result

# ===========================================================================
# Summary
# ===========================================================================

def sk_summary_table(df, label, mask=None):
    sub = df if mask is None else df[mask]

    if len(sub) == 0:
        return []

    lines = [
        f"\n  -- Scott-Knott tiers -- {label} (n={len(sub)}) --",
        "  cell = T<median tier>[Q1,Q3]  <%datasets in Tier-1>",
        "",
    ]

    cw = 20

    lines.append(
        "  "
        + f"{'Metric':<22}"
        + "".join(f"{v:>{cw}}" for v in METHOD_LABELS.values())
    )

    lines.append("  " + "-" * (22 + cw * len(METHOD_LABELS)))

    for metric_key, _ in SK_METRICS:
        row = f"  {METRIC_LABELS[metric_key]:<22}"

        for mkey in METHOD_LABELS:
            col = f"sk_{metric_key}_{mkey}"
            vals = sub[col].dropna() if col in sub.columns else pd.Series([], dtype=float)

            if len(vals) == 0:
                row += f"{'n/a':>{cw}}"
            else:
                med = np.median(vals)
                q1 = np.percentile(vals, 25)
                q3 = np.percentile(vals, 75)
                t1 = (vals == 1).mean() * 100

                row += f"{f'T{med:.0f}[{q1:.0f},{q3:.0f}] {t1:.0f}%':>{cw}}"

        lines.append(row)

    return lines


def numeric_summary(df, label, mask=None):
    sub = df if mask is None else df[mask]

    if len(sub) == 0:
        return []

    lines = [
        f"\n  {'=' * 60}",
        f"  {label}  (n={len(sub)})",
        f"  {'=' * 60}",
    ]

    for metric_key, _ in SK_METRICS:
        lines.append(f"\n    {METRIC_LABELS[metric_key]} — median over datasets")

        for mkey, mlabel in METHOD_LABELS.items():
            col = f"med_{metric_key}_{mkey}"
            vals = sub[col].dropna() if col in sub.columns else pd.Series([], dtype=float)

            if len(vals):
                lines.append(f"      {mlabel:<14}: {np.median(vals):.4f}")
            else:
                lines.append(f"      {mlabel:<14}: n/a")

    lines += sk_summary_table(df, label, mask)

    return lines

# ===========================================================================
# Main
# ===========================================================================

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results_dir", default="results")
    ap.add_argument("--output_dir", default="output_frontier")
    ap.add_argument("--runs", default=",".join(ALL_RUNS))
    args = ap.parse_args()

    runs = [r.strip() for r in args.runs.split(",") if r.strip()]

    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)

    print(f"Reference optimizers : {REFERENCE_OPTIMIZERS}")
    print(f"Reference budgets    : {REF_BUDGETS}")
    print(f"Reported variants    : {[p for _, _, p in REPORTED_VARIANTS]}")
    print(f"HV backend           : {'pymoo' if PYMOO_HV else 'MC 50k'}")
    print(f"NDS backend          : {'pymoo' if HAVE_PYMOO_NDS else 'O(n^2)'}\n")

    bases = discover_base_names(args.results_dir, run_id=runs[0])
    print(f"Discovered {len(bases)} datasets\n")

    warn = lambda m: warnings.warn(m, stacklevel=2)

    rows, skip = [], {}

    for base in sorted(bases):
        r = analyze_dataset(base, args.results_dir, runs, skip, warn)

        if r:
            rows.append(r)

    print(f"\nCompleted {len(rows)}, skipped {len(skip)}")

    for b, why in sorted(skip.items()):
        print(f"  skip {b}: {why}")

    if not rows:
        sys.exit("No results.")

    df = pd.DataFrame(rows)
    df.to_csv(out / "rq3_frontier_results.csv", index=False)

    body = numeric_summary(df, "OVERALL")

    for g in ["2", "3", "4+"]:
        body += numeric_summary(df, f"n_obj={g}", mask=(df["nobj_group"] == g))

    text = "\n".join([
        "=" * 60,
        f"RQ3 reference = pooled best-known front ({len(rows)} datasets)",
        "Reference methods: " + ", ".join(REFERENCE_OPTIMIZERS),
        "Reference budgets: " + ", ".join(REF_BUDGETS),
        "Reported variants: " + ", ".join(METHOD_LABELS.values()),
        "=" * 60,
        *body,
    ])

    (out / "rq3_frontier_summary.txt").write_text(text)

    print(text)
    print(f"\nOutputs in {out}/")


if __name__ == "__main__":
    main()