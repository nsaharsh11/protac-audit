"""
stats.py -- significance testing for cross-validated model comparisons.

Why this is not just a t-test
-----------------------------
Comparing two models across CV folds breaks the independence assumption a paired t-test
needs: the folds share training data, so their per-fold scores are positively
correlated, the naive variance estimate is too small, and the resulting p-value is
optimistic. Nadeau & Bengio (2003) quantify the correction, and Bouckaert & Frank (2004)
showed the uncorrected test has a Type I error rate several times its nominal level.

This matters here specifically. The censored-regression result is a C-index gain of
+0.004 to +0.029 that is consistent in sign across five protocols. Consistency of sign
across correlated folds is exactly the pattern an uncorrected test calls significant and
a corrected one often does not -- and after an "inverted" identity bin that turned out to
be one target and six near-identical models, a consistent sign is not evidence until it
has an interval attached.

Two tests are provided, because they fail in different directions:

  * `paired_bootstrap` resamples folds. It makes no distributional assumption but
    cannot manufacture information: with 5 folds it is resampling from 5 numbers, and
    its interval should be read as "no useful constraint" rather than as a result.
  * `nadeau_bengio_t` corrects the variance for train/test overlap. It assumes
    approximate normality of the per-fold differences, which 5 folds cannot establish.

When both are reported and disagree, the honest summary is that the comparison is
underpowered.
"""

from __future__ import annotations

import numpy as np
from scipy import stats as _st

__all__ = ["paired_bootstrap", "nadeau_bengio_t", "compare_folds", "main"]


def paired_bootstrap(a: np.ndarray, b: np.ndarray, n_boot: int = 10000,
                     seed: int = 42) -> dict:
    """
    Bootstrap the mean paired difference a - b by resampling FOLDS.

    The fold is the resampling unit because it is the unit that varies: rows within a
    fold share a target, a publication or a scaffold, so resampling rows would treat
    correlated observations as independent and shrink the interval to fiction. (That
    is the same error that made a 49-row identity bin look significant at row level
    and span [0.074, 1.00] at target level.)
    """
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    keep = np.isfinite(a) & np.isfinite(b)
    a, b = a[keep], b[keep]
    n = len(a)
    if n < 2:
        return {"n_folds": int(n), "mean_difference": float("nan"),
                "ci95": [float("nan"), float("nan")], "p_value": float("nan")}

    diff = a - b
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_boot, n))
    means = diff[idx].mean(axis=1)

    # Two-sided p by inversion: how often the resampled mean sits on the other side of
    # zero from the observed one.
    observed = float(diff.mean())
    if observed >= 0:
        p = 2.0 * float((means <= 0).mean())
    else:
        p = 2.0 * float((means >= 0).mean())

    return {
        "n_folds": int(n),
        "mean_difference": observed,
        "ci95": [float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))],
        "p_value": min(1.0, p),
        "n_boot": int(n_boot),
        "folds_favouring_a": int((diff > 0).sum()),
        "folds_favouring_b": int((diff < 0).sum()),
    }


def nadeau_bengio_t(a: np.ndarray, b: np.ndarray, n_train: float,
                    n_test: float) -> dict:
    """
    Corrected resampled t-test for cross-validated differences.

    The correction inflates the variance of the mean difference from the naive
    ``s^2 / k`` to ``s^2 * (1/k + n_test/n_train)``: the second term is the price of
    training sets that overlap between folds. With leave-one-target-out on 51 folds
    and roughly 1,800 training rows against 20 test rows, the term is small; with 5
    folds at an 80/20 split it is 0.25, larger than 1/k, and it dominates.

    Returns the naive p-value alongside the corrected one, because the gap between
    them is the thing worth seeing.
    """
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    keep = np.isfinite(a) & np.isfinite(b)
    diff = a[keep] - b[keep]
    k = len(diff)
    if k < 2 or n_train <= 0:
        return {"n_folds": int(k), "mean_difference": float("nan"),
                "t": float("nan"), "p_value": float("nan"),
                "p_value_uncorrected": float("nan")}

    mean = float(diff.mean())
    var = float(diff.var(ddof=1))
    if var == 0:
        return {"n_folds": k, "mean_difference": mean, "t": float("inf"),
                "p_value": 0.0, "p_value_uncorrected": 0.0,
                "variance_inflation": float("nan")}

    naive_se = np.sqrt(var / k)
    corrected_se = np.sqrt(var * (1.0 / k + float(n_test) / float(n_train)))

    t_corr = mean / corrected_se
    t_naive = mean / naive_se
    df = k - 1
    return {
        "n_folds": int(k),
        "mean_difference": mean,
        "t": float(t_corr),
        "p_value": float(2.0 * _st.t.sf(abs(t_corr), df)),
        "p_value_uncorrected": float(2.0 * _st.t.sf(abs(t_naive), df)),
        "variance_inflation": float((corrected_se / naive_se) ** 2),
        "ci95": [float(mean - _st.t.ppf(0.975, df) * corrected_se),
                 float(mean + _st.t.ppf(0.975, df) * corrected_se)],
        "n_train": float(n_train),
        "n_test": float(n_test),
    }


def compare_folds(a: np.ndarray, b: np.ndarray, n_train: float, n_test: float,
                  n_boot: int = 10000, seed: int = 42) -> dict:
    """Both tests plus a plain-language verdict that refuses to overclaim."""
    boot = paired_bootstrap(a, b, n_boot=n_boot, seed=seed)
    nb = nadeau_bengio_t(a, b, n_train, n_test)

    boot_sig = np.isfinite(boot["ci95"][0]) and (
        boot["ci95"][0] > 0 or boot["ci95"][1] < 0)
    nb_sig = np.isfinite(nb["p_value"]) and nb["p_value"] < 0.05

    if boot["n_folds"] < 10:
        verdict = ("underpowered -- too few folds to resample; "
                   "treat any interval here as indicative only")
    elif boot_sig and nb_sig:
        verdict = "significant under both tests"
    elif not boot_sig and not nb_sig:
        verdict = "not significant under either test"
    else:
        verdict = ("tests disagree -- bootstrap "
                   f"{'excludes' if boot_sig else 'includes'} zero, corrected t "
                   f"p={nb['p_value']:.3f}; underpowered")

    return {"paired_bootstrap": boot, "nadeau_bengio": nb, "verdict": verdict}


# --------------------------------------------------------------------------
# CLI: apply the tests to a benchmark's per-fold results
# --------------------------------------------------------------------------

def main(argv: list[str] | None = None) -> int:
    import argparse
    import json
    from pathlib import Path

    import pandas as pd

    ap = argparse.ArgumentParser(
        description="Paired significance tests between two models, per protocol.")
    ap.add_argument("--folds", default="reports/potency_folds.csv")
    ap.add_argument("--model-a", default="aft_censored")
    ap.add_argument("--model-b", default="point_lgbm")
    ap.add_argument("--metrics", nargs="*", default=["c_index", "spearman"])
    ap.add_argument("--out", default="reports/potency_significance.json")
    args = ap.parse_args(argv)

    df = pd.read_csv(args.folds)
    results: dict = {"model_a": args.model_a, "model_b": args.model_b, "protocols": {}}

    print(f"\n{args.model_a}  vs  {args.model_b}")
    print("=" * 104)
    print(f"{'protocol':<12} {'metric':<10} {'folds':>5} {'mean diff':>10} "
          f"{'bootstrap 95% CI':>22} {'p_boot':>8} {'p_corr':>8} {'p_naive':>8}  verdict")
    print("-" * 104)

    for proto, sub in df.groupby("protocol"):
        a_rows = sub[sub.model == args.model_a].set_index("fold")
        b_rows = sub[sub.model == args.model_b].set_index("fold")
        shared = a_rows.index.intersection(b_rows.index)
        if len(shared) < 2:
            continue
        a_rows, b_rows = a_rows.loc[shared], b_rows.loc[shared]

        # Sizes for the overlap correction: the training set each fold actually used,
        # and the test rows each was scored on.
        n_train = float(b_rows["n_train"].mean())
        n_test = float(b_rows["n"].mean())

        results["protocols"][proto] = {"n_train": n_train, "n_test": n_test}
        for metric in args.metrics:
            if metric not in a_rows.columns:
                continue
            out = compare_folds(a_rows[metric].to_numpy(), b_rows[metric].to_numpy(),
                                n_train=n_train, n_test=n_test)
            results["protocols"][proto][metric] = out
            boot, nb = out["paired_bootstrap"], out["nadeau_bengio"]
            ci = f"[{boot['ci95'][0]:+.4f}, {boot['ci95'][1]:+.4f}]"
            print(f"{proto:<12} {metric:<10} {boot['n_folds']:>5} "
                  f"{boot['mean_difference']:>+10.4f} {ci:>22} "
                  f"{boot['p_value']:>8.3f} {nb['p_value']:>8.3f} "
                  f"{nb['p_value_uncorrected']:>8.3f}  {out['verdict']}")

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(results, indent=2), encoding="utf-8")
    print("-" * 104)
    print(f"wrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
