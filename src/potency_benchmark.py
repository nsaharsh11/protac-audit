"""
potency_benchmark.py -- does handling censoring recover real signal?

The experiment
--------------
Published continuous-potency results are computed on exact measurements only:
qualified readouts like ">100 nM" are dropped. On our data that discards 266 of 2,112
usable DC50 rows (12.6%), and the rows it discards are not a random sample -- they are
systematically the weak compounds, so the remainder is biased toward potent ones.

So, per fold, two models are trained and scored on the SAME test rows:

  point : trained on exact training rows only          (the conventional setup)
  aft   : trained on exact AND censored training rows, the censored ones entering as
          interval-bounded observations via XGBoost's `survival:aft` objective

Both are evaluated on exact test rows, so Spearman is directly comparable to published
figures. The difference between them is the quantity of interest: signal recovered by
not throwing censored measurements away.

A concordance index over ALL test rows, censored included, is reported alongside --
that metric is defined under censoring, and it is the honest headline for a model
intended to rank compounds by potency.

Baselines: `mean` predicts the training mean, which is what an R-squared of zero looks
like; without it a Spearman of 0.3 is uninterpretable.
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import mean_absolute_error, r2_score

sys.path.insert(0, str(Path(__file__).resolve().parent))

from features import FeatureConfig, Featuriser   # noqa: E402
from manifest import Manifest                     # noqa: E402
from benchmark import n_threads                     # noqa: E402
from potency import dc50_to_pdc50                  # noqa: E402
from splits import build_protocols                 # noqa: E402

log = logging.getLogger("potency_benchmark")


# --------------------------------------------------------------------------
# Metrics
# --------------------------------------------------------------------------

def concordance_index(lower: np.ndarray, upper: np.ndarray,
                      pred: np.ndarray) -> tuple[float, int]:
    """
    Harrell's C over interval-censored DC50 observations, in pDC50 orientation.

    A pair is comparable only when the intervals establish a definite ordering: if one
    compound's DC50 interval lies entirely below another's, their true potencies are
    ordered regardless of censoring. Pairs whose intervals overlap carry no ground
    truth and are excluded rather than guessed.

    `pred` is a predicted pDC50 (higher = more potent), while the bounds are in DC50 nM
    (higher = less potent), so the comparison is deliberately inverted.

    Returns (c_index, n_comparable_pairs).
    """
    lower = np.asarray(lower, dtype=float)
    upper = np.asarray(upper, dtype=float)
    pred = np.asarray(pred, dtype=float)
    if len(lower) < 2:
        return float("nan"), 0

    # orderable[i, j] is True when i's whole DC50 interval lies below j's, i.e. i is
    # definitely the more potent compound. Overlapping intervals carry no ground truth
    # and are simply absent from the mask rather than guessed at.
    orderable = upper[:, None] < lower[None, :]
    comparable = int(orderable.sum())
    if comparable == 0:
        return float("nan"), 0

    # Predictions are pDC50 (higher = more potent), so for a pair (i more potent than
    # j) the model is right when pred[i] > pred[j].
    correct = pred[:, None] > pred[None, :]
    ties = pred[:, None] == pred[None, :]
    concordant = int((orderable & correct).sum())
    tied = int((orderable & ties).sum())
    return (concordant + 0.5 * tied) / comparable, comparable


def regression_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    out = {
        "n": int(len(y_true)),
        "spearman": float("nan"), "pearson": float("nan"),
        "r2": float("nan"), "mae": float("nan"), "rmse": float("nan"),
    }
    if len(y_true) < 5 or np.std(y_true) == 0:
        return out
    out["spearman"] = float(stats.spearmanr(y_true, y_pred).statistic)
    out["pearson"] = float(stats.pearsonr(y_true, y_pred).statistic)
    out["r2"] = float(r2_score(y_true, y_pred))
    out["mae"] = float(mean_absolute_error(y_true, y_pred))
    out["rmse"] = float(np.sqrt(np.mean((y_true - y_pred) ** 2)))
    return out


# --------------------------------------------------------------------------
# Models
# --------------------------------------------------------------------------

def fit_point_model(X: np.ndarray, y: np.ndarray, kind: str, seed: int):
    """Conventional regression on exact pDC50 values."""
    if kind == "mean":
        class _Mean:
            def __init__(self, v): self.v = v
            def predict(self, X): return np.full(len(X), self.v)
        return _Mean(float(np.mean(y)))
    if kind == "lgbm":
        from lightgbm import LGBMRegressor
        m = LGBMRegressor(n_estimators=600, learning_rate=0.03, num_leaves=31,
                          min_child_samples=20, subsample=0.8, subsample_freq=1,
                          colsample_bytree=0.4, reg_lambda=5.0,
                          random_state=seed, n_jobs=n_threads(), verbose=-1)
    elif kind == "xgb":
        from xgboost import XGBRegressor
        m = XGBRegressor(n_estimators=600, learning_rate=0.03, max_depth=6,
                         subsample=0.8, colsample_bytree=0.4, reg_lambda=5.0,
                         min_child_weight=3, random_state=seed, n_jobs=n_threads(),
                         tree_method="hist")
    elif kind == "ridge":
        from sklearn.linear_model import Ridge
        from sklearn.pipeline import Pipeline
        from sklearn.preprocessing import StandardScaler
        m = Pipeline([("scale", StandardScaler(with_mean=False)),
                      ("ridge", Ridge(alpha=10.0, random_state=seed))])
    else:
        raise ValueError(f"unknown point model {kind!r}")
    m.fit(X, y)
    return m


def fit_aft_model(X: np.ndarray, lower: np.ndarray, upper: np.ndarray, seed: int):
    """
    XGBoost accelerated failure time on DC50 interval bounds.

    AFT consumes exactly the representation censoring produces: an exact observation
    has lower == upper, a right-censored one has upper = inf. No row is discarded and
    none is assigned a value it was not measured at.
    """
    import xgboost as xgb

    dtrain = xgb.DMatrix(X)
    dtrain.set_float_info("label_lower_bound", lower)
    dtrain.set_float_info("label_upper_bound", upper)
    params = {
        "objective": "survival:aft",
        "eval_metric": "aft-nloglik",
        "aft_loss_distribution": "normal",
        "aft_loss_distribution_scale": 1.0,
        "tree_method": "hist",
        "learning_rate": 0.03,
        "max_depth": 6,
        "subsample": 0.8,
        "colsample_bytree": 0.4,
        "reg_lambda": 5.0,
        "min_child_weight": 3,
        "seed": seed,
        "nthread": n_threads(),
    }
    booster = xgb.train(params, dtrain, num_boost_round=600)
    return booster


def predict_aft_pdc50(booster, X: np.ndarray) -> np.ndarray:
    """AFT predicts DC50 in nM; convert to pDC50 so it is comparable to the point models."""
    import xgboost as xgb

    dc50 = np.asarray(booster.predict(xgb.DMatrix(X)), dtype=float)
    dc50 = np.clip(dc50, 1e-3, 1e6)
    return 9.0 - np.log10(dc50)


# --------------------------------------------------------------------------
# One fold
# --------------------------------------------------------------------------

def run_fold(df: pd.DataFrame, fold, cfg: FeatureConfig, seed: int,
             point_models: list[str]) -> list[dict]:
    train_df = df.iloc[fold.train_idx].reset_index(drop=True)
    test_df = df.iloc[fold.test_idx].reset_index(drop=True)

    exact_tr = train_df["censoring"] == "exact"
    exact_te = test_df["censoring"] == "exact"
    # Fewer than 20 exact training rows cannot support a potency model, and fewer than
    # 5 exact test rows cannot support a Spearman worth reporting.
    if exact_tr.sum() < 20 or exact_te.sum() < 5:
        return []

    # Fitted on the training fold only -- same discipline as the classification harness.
    featuriser = Featuriser(cfg)
    X_train = featuriser.fit_transform(train_df)
    X_test = featuriser.transform(test_df)

    y_tr_exact = train_df.loc[exact_tr, "pdc50"].to_numpy(dtype=float)
    y_te_exact = test_df.loc[exact_te, "pdc50"].to_numpy(dtype=float)
    X_tr_exact = X_train[exact_tr.to_numpy()]
    X_te_exact = X_test[exact_te.to_numpy()]

    lower_te = test_df["dc50_lower"].to_numpy(dtype=float)
    upper_te = test_df["dc50_upper"].to_numpy(dtype=float)

    results = []

    for kind in point_models:
        model = fit_point_model(X_tr_exact, y_tr_exact, kind, seed)
        pred_exact = np.asarray(model.predict(X_te_exact), dtype=float)
        row = regression_metrics(y_te_exact, pred_exact)
        pred_all = np.asarray(model.predict(X_test), dtype=float)
        c, n_pairs = concordance_index(lower_te, upper_te, pred_all)
        row.update({"model": f"point_{kind}", "fold": fold.name,
                    "n_train": int(exact_tr.sum()), "trained_on": "exact_only",
                    "c_index": c, "n_comparable_pairs": n_pairs})
        results.append(row)

    # AFT: trained on every usable training row, censored ones included as intervals.
    usable_tr = train_df["dc50_lower"].notna().to_numpy()
    if usable_tr.sum() >= 20:
        booster = fit_aft_model(
            X_train[usable_tr],
            train_df.loc[usable_tr, "dc50_lower"].to_numpy(dtype=float),
            train_df.loc[usable_tr, "dc50_upper"].to_numpy(dtype=float),
            seed,
        )
        pred_exact = predict_aft_pdc50(booster, X_te_exact)
        row = regression_metrics(y_te_exact, pred_exact)
        pred_all = predict_aft_pdc50(booster, X_test)
        c, n_pairs = concordance_index(lower_te, upper_te, pred_all)
        row.update({"model": "aft_censored", "fold": fold.name,
                    "n_train": int(usable_tr.sum()), "trained_on": "exact+censored",
                    "c_index": c, "n_comparable_pairs": n_pairs})
        results.append(row)

    return results


# --------------------------------------------------------------------------
# Driver
# --------------------------------------------------------------------------

def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", default="data/dataset_potency.csv")
    ap.add_argument("--protocols", nargs="*", default=["random", "scaffold", "publication"])
    ap.add_argument("--point-models", nargs="*", default=["mean", "ridge", "lgbm", "xgb"])
    ap.add_argument("--n-splits", type=int, default=5)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--loto-min-rows", type=int, default=10)
    ap.add_argument("--out-prefix", default="reports/potency")
    args = ap.parse_args(argv)

    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s",
                        stream=sys.stdout)

    df = pd.read_csv(args.data, low_memory=False)
    # Only rows with a usable DC50 interval can take part.
    df = df[df["dc50_lower"].notna()].reset_index(drop=True)
    log.info("%d rows with a usable DC50 (%d exact, %d censored)",
             len(df), int((df["censoring"] == "exact").sum()),
             int((df["censoring"] != "exact").sum()))

    cfg = FeatureConfig()
    man = Manifest.begin("potency_benchmark", config=vars(args), seed=args.seed) \
        .add_input(args.data)

    rows: list[dict] = []
    failures: list[dict] = []
    skipped: list[dict] = []
    for proto in build_protocols(df, args.protocols, args.n_splits, args.seed):
        t0 = time.time()
        for fold in proto.folds:
            try:
                produced = run_fold(df, fold, cfg, args.seed, args.point_models)
            except Exception as exc:
                # A fold that raises must not vanish into a healthy-looking mean. It is
                # recorded so it reaches the summary and the manifest, because the
                # failure mode this guards against is a table that looks complete while
                # quietly averaging fewer folds than it claims.
                log.error("%s/%s FAILED: %s: %s", proto.name, fold.name,
                          type(exc).__name__, exc)
                failures.append({"protocol": proto.name, "fold": fold.name,
                                 "error": f"{type(exc).__name__}: {exc}"})
                continue
            if not produced:
                # run_fold returns nothing when the fold has too few exact rows to
                # support a potency model. Legitimate, but still worth counting.
                skipped.append({"protocol": proto.name, "fold": fold.name,
                                "reason": "too few exact measurements"})
                continue
            for res in produced:
                res["protocol"] = proto.name
                rows.append(res)
        log.info("%-12s %d folds in %5.1fs", proto.name, len(proto.folds), time.time() - t0)

    if not rows:
        log.error("no results produced")
        return 1

    results = pd.DataFrame(rows)
    results.to_csv(f"{args.out_prefix}_folds.csv", index=False)

    summary = (results.groupby(["protocol", "model"])
               .agg(spearman=("spearman", "mean"), spearman_sd=("spearman", "std"),
                    r2=("r2", "mean"), mae=("mae", "mean"),
                    c_index=("c_index", "mean"), n_train=("n_train", "mean"),
                    folds=("spearman", "size"))
               .round(4).reset_index())
    summary.to_csv(f"{args.out_prefix}_summary.csv", index=False)

    if failures or skipped:
        pd.DataFrame(failures + skipped).to_csv(
            f"{args.out_prefix}_incomplete.csv", index=False)

    print()
    print("=" * 84)
    print("CONTINUOUS POTENCY (pDC50) -- Spearman on exact test rows, C-index over all")
    print("=" * 84)
    print(summary.to_string(index=False))

    # The headline contrast: same test rows, with and without censored training data.
    print()
    print("Signal recovered by handling censoring (aft_censored vs best point model):")
    for proto in summary["protocol"].unique():
        sub = summary[summary.protocol == proto]
        aft = sub[sub.model == "aft_censored"]
        pts = sub[sub.model.str.startswith("point_") & (sub.model != "point_mean")]
        if aft.empty or pts.empty:
            continue
        best = pts.loc[pts.spearman.idxmax()]
        a = aft.iloc[0]
        print(f"  {proto:<12} point {best.model.replace('point_',''):<5} "
              f"rho={best.spearman:+.3f} C={best.c_index:.3f}   |   "
              f"aft rho={a.spearman:+.3f} C={a.c_index:.3f}   |   "
              f"delta rho={a.spearman - best.spearman:+.3f} "
              f"delta C={a.c_index - best.c_index:+.3f}")

    if failures or skipped:
        print()
        print(f"INCOMPLETE: {len(failures)} fold(s) raised, {len(skipped)} skipped for "
              f"too few exact measurements -- see {args.out_prefix}_incomplete.csv")
        for f in failures:
            print(f"  FAILED  {f['protocol']}/{f['fold']}: {f['error']}")
        print("  The means above are over the folds that survived, not over every fold "
              "the protocol defines.")

    man.finish(outputs=[f"{args.out_prefix}_summary.csv"]).write(
        f"{args.out_prefix}_manifest.json")
    print()
    print(f"wrote {args.out_prefix}_summary.csv / _folds.csv")
    if failures:
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
