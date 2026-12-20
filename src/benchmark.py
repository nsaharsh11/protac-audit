"""
benchmark.py -- honest multi-protocol evaluation.

Reports AUROC / AUPRC / MCC / balanced accuracy for each model under each split
protocol, with bootstrap confidence intervals, so a 0.95 on a random split and a
0.63 on a target-held-out split appear side by side instead of one of them being
quoted alone.

Two rules this harness enforces that the earlier attempts broke:

  * The featuriser is fitted on the training fold only. Category vocabularies and
    imputation medians never see test rows.
  * The decision threshold is tuned on an inner validation split carved out of
    train, never on test. Tuning the threshold on test is worth a free ~0.05
    accuracy and is the most common way these numbers get inflated.
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import sys
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score, balanced_accuracy_score, f1_score,
    matthews_corrcoef, roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parent))

from features import FeatureConfig, Featuriser          # noqa: E402
from splits import audit_protocols, build_protocols      # noqa: E402

log = logging.getLogger("benchmark")


# --------------------------------------------------------------------------
# Models
# --------------------------------------------------------------------------

def n_threads() -> int:
    """
    Worker threads for LightGBM / XGBoost: half the logical cores, overridable with
    PB_THREADS.

    `n_jobs=-1` claims every logical core, and both libraries synchronise their workers
    with OpenMP barriers that spin. When any other process is busy those barriers stall
    and a fit slows by an order of magnitude -- measured here, on 8 logical cores with
    four other CPU-bound processes: LightGBM 6.6s idle, 151.6s loaded at 8 threads,
    11.0s loaded at 4. Half the cores costs essentially nothing idle (6.8s vs 6.6s) and
    degrades gracefully instead. Predictions are unchanged either way.
    """
    env = os.environ.get("PB_THREADS")
    if env:
        try:
            return max(1, int(env))
        except ValueError:
            log.warning("PB_THREADS=%r is not an integer; ignoring", env)
    return max(1, (os.cpu_count() or 2) // 2)


def make_model(name: str, seed: int = 42):
    if name == "lgbm":
        from lightgbm import LGBMClassifier
        return LGBMClassifier(
            n_estimators=600, learning_rate=0.03, num_leaves=31,
            min_child_samples=20, subsample=0.8, subsample_freq=1,
            colsample_bytree=0.4, reg_lambda=5.0, random_state=seed,
            n_jobs=n_threads(), verbose=-1,
        )
    if name == "xgb":
        from xgboost import XGBClassifier
        return XGBClassifier(
            n_estimators=600, learning_rate=0.03, max_depth=6,
            subsample=0.8, colsample_bytree=0.4, reg_lambda=5.0,
            min_child_weight=3, random_state=seed, n_jobs=n_threads(),
            tree_method="hist", eval_metric="logloss",
        )
    if name == "mlp":
        # The TACK benchmark's co-winner alongside gradient boosting.
        from sklearn.neural_network import MLPClassifier
        from sklearn.pipeline import Pipeline
        return Pipeline([
            ("scale", StandardScaler(with_mean=False)),
            ("mlp", MLPClassifier(
                hidden_layer_sizes=(256, 64), alpha=1e-2, learning_rate_init=1e-3,
                max_iter=400, early_stopping=True, n_iter_no_change=20,
                random_state=seed,
            )),
        ])
    if name == "logreg":
        from sklearn.pipeline import Pipeline
        return Pipeline([
            ("scale", StandardScaler(with_mean=False)),
            ("lr", LogisticRegression(C=0.1, max_iter=2000, random_state=seed)),
        ])
    if name == "majority":
        # The baseline that tells you whether a 0.63 AUROC means anything.
        from sklearn.dummy import DummyClassifier
        return DummyClassifier(strategy="prior")
    raise ValueError(f"unknown model {name!r}")


MODELS = ["majority", "logreg", "lgbm", "xgb", "mlp"]


# --------------------------------------------------------------------------
# Metrics
# --------------------------------------------------------------------------

def metrics_at(y: np.ndarray, p: np.ndarray, threshold: float) -> dict:
    yhat = (p >= threshold).astype(int)
    out = {
        "auroc": float("nan"), "auprc": float("nan"),
        "mcc": float("nan"), "balanced_accuracy": float("nan"),
        "f1": float("nan"), "accuracy": float((yhat == y).mean()),
        "threshold": float(threshold), "n": int(len(y)),
        "pos_rate": float(y.mean()),
    }
    if len(np.unique(y)) < 2:
        return out
    out["auroc"] = float(roc_auc_score(y, p))
    out["auprc"] = float(average_precision_score(y, p))
    out["mcc"] = float(matthews_corrcoef(y, yhat))
    out["balanced_accuracy"] = float(balanced_accuracy_score(y, yhat))
    out["f1"] = float(f1_score(y, yhat, zero_division=0))
    return out


def tune_threshold(y: np.ndarray, p: np.ndarray) -> float:
    """Threshold maximising Youden's J on the inner validation split."""
    if len(np.unique(y)) < 2:
        return 0.5
    best, best_j = 0.5, -np.inf
    for t in np.unique(np.round(p, 3)):
        yhat = (p >= t).astype(int)
        tp = float(((yhat == 1) & (y == 1)).sum())
        tn = float(((yhat == 0) & (y == 0)).sum())
        fp = float(((yhat == 1) & (y == 0)).sum())
        fn = float(((yhat == 0) & (y == 1)).sum())
        sens = tp / (tp + fn) if (tp + fn) else 0.0
        spec = tn / (tn + fp) if (tn + fp) else 0.0
        j = sens + spec - 1.0
        if j > best_j:
            best, best_j = float(t), j
    return best


def bootstrap_ci(y: np.ndarray, p: np.ndarray, n_boot: int = 1000,
                 seed: int = 0) -> dict:
    """Percentile CI for AUROC and AUPRC over resampled test rows."""
    if len(np.unique(y)) < 2 or len(y) < 20:
        return {"auroc_lo": float("nan"), "auroc_hi": float("nan")}
    rng = np.random.default_rng(seed)
    aurocs = []
    for _ in range(n_boot):
        idx = rng.integers(0, len(y), len(y))
        if len(np.unique(y[idx])) < 2:
            continue
        aurocs.append(roc_auc_score(y[idx], p[idx]))
    if not aurocs:
        return {"auroc_lo": float("nan"), "auroc_hi": float("nan")}
    return {
        "auroc_lo": float(np.percentile(aurocs, 2.5)),
        "auroc_hi": float(np.percentile(aurocs, 97.5)),
    }


# --------------------------------------------------------------------------
# One fold
# --------------------------------------------------------------------------

def run_fold(df: pd.DataFrame, fold, model_name: str, cfg: FeatureConfig,
             seed: int, inner_frac: float = 0.2) -> dict:
    train_df = df.iloc[fold.train_idx].reset_index(drop=True)
    test_df = df.iloc[fold.test_idx].reset_index(drop=True)
    y_train = train_df["label"].to_numpy(dtype=int)
    y_test = test_df["label"].to_numpy(dtype=int)

    # Inner split for threshold tuning -- carved out of TRAIN, never from test.
    inner = StratifiedKFold(n_splits=max(2, int(round(1 / inner_frac))),
                            shuffle=True, random_state=seed)
    inner_tr, inner_va = next(inner.split(train_df, y_train))

    featuriser = Featuriser(cfg).fit(train_df.iloc[inner_tr])
    X_inner_tr = featuriser.transform(train_df.iloc[inner_tr])
    X_inner_va = featuriser.transform(train_df.iloc[inner_va])

    model = make_model(model_name, seed)
    model.fit(X_inner_tr, y_train[inner_tr])
    p_va = model.predict_proba(X_inner_va)[:, 1]
    threshold = tune_threshold(y_train[inner_va], p_va)

    # Refit on the whole training fold with the threshold now frozen.
    featuriser_full = Featuriser(cfg).fit(train_df)
    X_train = featuriser_full.transform(train_df)
    X_test = featuriser_full.transform(test_df)

    model_full = make_model(model_name, seed)
    model_full.fit(X_train, y_train)
    p_test = model_full.predict_proba(X_test)[:, 1]

    result = metrics_at(y_test, p_test, threshold)
    result.update(bootstrap_ci(y_test, p_test, seed=seed))
    result["model"] = model_name
    result["fold"] = fold.name
    result["n_features"] = int(X_train.shape[1])
    return result


# --------------------------------------------------------------------------
# Driver
# --------------------------------------------------------------------------

def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", default="data/curated.csv")
    ap.add_argument("--protocols", nargs="*",
                    default=["random", "scaffold", "warhead", "target", "e3", "publication"])
    ap.add_argument("--models", nargs="*", default=MODELS)
    ap.add_argument("--n-splits", type=int, default=5)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--no-assay-context", action="store_true",
                    help="ablation: drop cell line and treatment duration")
    ap.add_argument("--no-fragments", action="store_true")
    ap.add_argument("--out-prefix", default="reports/benchmark")
    args = ap.parse_args(argv)

    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s",
                        stream=sys.stdout)

    df = pd.read_csv(args.data, low_memory=False)
    log.info("loaded %d rows (%.1f%% positive)", len(df), 100 * df["label"].mean())

    cfg = FeatureConfig(
        use_assay_context=not args.no_assay_context,
        use_fragments=not args.no_fragments,
    )
    log.info("feature config: %s", asdict(cfg))

    protocols = build_protocols(df, args.protocols, args.n_splits, args.seed)

    audit = audit_protocols(df, protocols)
    Path(args.out_prefix).parent.mkdir(parents=True, exist_ok=True)
    audit.to_csv(f"{args.out_prefix}_split_audit.csv", index=False)

    rows = []
    for proto in protocols:
        for model_name in args.models:
            t0 = time.time()
            for fold in proto.folds:
                try:
                    res = run_fold(df, fold, model_name, cfg, args.seed)
                except Exception as exc:
                    log.error("%s / %s / %s failed: %s", proto.name, model_name, fold.name, exc)
                    continue
                res["protocol"] = proto.name
                rows.append(res)
            log.info("%-12s %-9s done in %5.1fs", proto.name, model_name, time.time() - t0)

    if not rows:
        log.error("no results produced")
        return 1

    results = pd.DataFrame(rows)
    results.to_csv(f"{args.out_prefix}_folds.csv", index=False)

    summary = (
        results.groupby(["protocol", "model"])
        .agg(auroc_mean=("auroc", "mean"), auroc_std=("auroc", "std"),
             auprc_mean=("auprc", "mean"), mcc_mean=("mcc", "mean"),
             bal_acc_mean=("balanced_accuracy", "mean"), folds=("auroc", "size"))
        .round(4)
        .reset_index()
    )
    summary.to_csv(f"{args.out_prefix}_summary.csv", index=False)

    pivot = summary.pivot(index="protocol", columns="model", values="auroc_mean")
    order = [p for p in ["random", "scaffold", "warhead", "publication", "e3", "target"]
             if p in pivot.index]
    pivot = pivot.reindex(order)

    print()
    print("=" * 78)
    print("MEAN AUROC BY SPLIT PROTOCOL  (easiest protocol first)")
    print("=" * 78)
    print(pivot.round(3).to_string())
    print()
    print("Per-protocol spread (best model, mean +/- std over folds):")
    for proto in order:
        sub = summary[(summary.protocol == proto) & (summary.model != "majority")]
        if sub.empty:
            continue
        best = sub.loc[sub.auroc_mean.idxmax()]
        print(f"  {proto:<12} {best.model:<8} AUROC {best.auroc_mean:.3f} "
              f"+/- {0.0 if pd.isna(best.auroc_std) else best.auroc_std:.3f}  "
              f"(MCC {best.mcc_mean:.3f}, {int(best.folds)} folds)")
    print()
    print(f"wrote {args.out_prefix}_summary.csv / _folds.csv / _split_audit.csv")

    meta = {
        "n_rows": int(len(df)),
        "pos_rate": round(float(df["label"].mean()), 4),
        "feature_config": asdict(cfg),
        "protocols": {p.name: len(p.folds) for p in protocols},
        "models": args.models,
        "seed": args.seed,
    }
    Path(f"{args.out_prefix}_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
