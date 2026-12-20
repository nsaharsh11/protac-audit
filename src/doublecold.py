"""
doublecold.py -- is the compound-leakage effect in LOTO causal, or a confound?

For each LOTO fold (held-out target T) three models are trained and scored on the SAME
test rows:

  A  standard LOTO: every development row whose target != T.
  B  compound-disjoint LOTO: A minus every row whose canonical SMILES also occurs in T's
     test set (n_removed recorded per fold).
  C  size control: A minus a RANDOM sample of n_removed rows from A (several seeds).

B vs C is the decisive contrast: B < C means removing those specific compounds hurt
beyond the loss of data. B ~ C means data volume / target difficulty.

Protocol is identical to potency_benchmark.run_fold / applicability.fold_predictions:
rows with usable DC50 only, eligibility = >= 10 rows per target, a fold needs >= 20 exact
training rows and >= 5 exact test rows, Spearman on exact test rows, C-index over all
test rows. Only data/development_potency.csv is read.

    PB_THREADS=4 python src/doublecold.py
"""
from __future__ import annotations

import argparse
import json
import logging
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats as sps

sys.path.insert(0, str(Path(__file__).resolve().parent))

from applicability import assert_holdout_free, IDENTICAL            # noqa: E402,F401
from features import FeatureConfig, Featuriser                      # noqa: E402
from potency_benchmark import (concordance_index, fit_aft_model,    # noqa: E402
                               fit_point_model, predict_aft_pdc50,
                               regression_metrics)
from splits import build_protocols                                  # noqa: E402
from stats import compare_folds                                     # noqa: E402

log = logging.getLogger("doublecold")
ROOT = Path(__file__).resolve().parents[1]
MODELS = ("aft_censored", "point_lgbm")
CONDS = ("A", "B", "C")
MIN_EXACT_TRAIN, MIN_EXACT_TEST = 20, 5


def fit_predict(train_df: pd.DataFrame, test_df: pd.DataFrame, cfg, seed: int) -> dict:
    """Fit both models on train_df exactly as the benchmark does; predict on test_df."""
    exact_tr = (train_df["censoring"] == "exact").to_numpy()
    fz = Featuriser(cfg)
    X_tr = fz.fit_transform(train_df)
    X_te = fz.transform(test_df)
    point = fit_point_model(X_tr[exact_tr], train_df.loc[exact_tr, "pdc50"].to_numpy(float),
                            "lgbm", seed)
    usable = train_df["dc50_lower"].notna().to_numpy()
    booster = fit_aft_model(X_tr[usable], train_df.loc[usable, "dc50_lower"].to_numpy(float),
                            train_df.loc[usable, "dc50_upper"].to_numpy(float), seed)
    return {"aft_censored": predict_aft_pdc50(booster, X_te),
            "point_lgbm": np.asarray(point.predict(X_te), dtype=float)}


def score(test_df: pd.DataFrame, preds: dict) -> dict:
    ex = (test_df["censoring"] == "exact").to_numpy()
    out = {}
    for m, p in preds.items():
        out[f"spearman_{m}"] = regression_metrics(test_df["pdc50"].to_numpy(float)[ex], p[ex])["spearman"]
        out[f"c_index_{m}"] = concordance_index(test_df["dc50_lower"].to_numpy(float),
                                                test_df["dc50_upper"].to_numpy(float), p)[0]
    return out


def run(df: pd.DataFrame, seed: int, n_seeds: int, max_folds: int, out_prefix: str):
    cfg = FeatureConfig()
    folds = build_protocols(df, ["loto"], 5, seed)[0].folds
    if max_folds:
        folds = folds[:max_folds]
    recs, rowrecs, skipped = [], [], []
    for k, fold in enumerate(folds, 1):
        t0 = time.time()
        train_df = df.iloc[fold.train_idx].reset_index(drop=True)
        test_df = df.iloc[fold.test_idx].reset_index(drop=True)
        n_ex_te = int((test_df.censoring == "exact").sum())
        if (train_df.censoring == "exact").sum() < MIN_EXACT_TRAIN or n_ex_te < MIN_EXACT_TEST:
            skipped.append({"fold": fold.name, "reason": "A: too few exact rows (same as benchmark)"})
            log.info("[%d/%d] %s skipped (benchmark rule)", k, len(folds), fold.name)
            continue
        test_smiles = set(test_df["smiles_canonical"])
        shared = train_df["smiles_canonical"].isin(test_smiles).to_numpy()
        n_removed = int(shared.sum())
        n_test_shared = int(test_df["smiles_canonical"].isin(set(train_df["smiles_canonical"])).sum())
        base = {"fold": fold.name, "target_uniprot": test_df["target_uniprot"].iloc[0],
                "n_test": len(test_df), "n_exact_test": n_ex_te,
                "n_train_A": len(train_df), "n_removed": n_removed,
                "n_test_rows_with_identical_train_compound": n_test_shared,
                "n_train_B": len(train_df) - n_removed, "affected": n_removed > 0}

        # A
        pA = fit_predict(train_df, test_df, cfg, seed)
        sA = score(test_df, pA)
        preds_by_cond = {"A": [pA]}
        if n_removed == 0:
            # B and C are literally A: no refit needed.
            sB, sC_list = sA, [sA]
            base["B_status"] = "identical_to_A"
            preds_by_cond["B"] = [pA]
            preds_by_cond["C"] = [pA]
        else:
            trB = train_df[~shared].reset_index(drop=True)
            if (trB.censoring == "exact").sum() < MIN_EXACT_TRAIN:
                skipped.append({"fold": fold.name, "reason": f"B: only {int((trB.censoring=='exact').sum())} exact training rows left"})
                log.warning("%s: B too small, skipped", fold.name)
                continue
            pB = fit_predict(trB, test_df, cfg, seed)
            sB = score(test_df, pB)
            base["B_status"] = "fit"
            preds_by_cond["B"] = [pB]
            sC_list, preds_by_cond["C"] = [], []
            for s in range(n_seeds):
                rng = np.random.default_rng(1000 * seed + s)
                drop = rng.choice(len(train_df), n_removed, replace=False)
                keep = np.ones(len(train_df), bool)
                keep[drop] = False
                trC = train_df[keep].reset_index(drop=True)
                pC = fit_predict(trC, test_df, cfg, seed)
                sC_list.append(score(test_df, pC))
                preds_by_cond["C"].append(pC)
        rec = dict(base)
        for m in MODELS:
            for met in ("spearman", "c_index"):
                key = f"{met}_{m}"
                rec[f"{key}_A"] = sA[key]
                rec[f"{key}_B"] = sB[key]
                cv = np.array([c[key] for c in sC_list], dtype=float)
                rec[f"{key}_C"] = float(np.nanmean(cv))
                rec[f"{key}_C_sd"] = float(np.nanstd(cv, ddof=1)) if len(cv) > 1 else 0.0
                for i, v in enumerate(cv):
                    rec[f"{key}_C_seed{i}"] = float(v)
        recs.append(rec)

        # per-row predictions (for the identical-rows analysis)
        ident = test_df["smiles_canonical"].isin(set(train_df["smiles_canonical"])).to_numpy()
        for m in MODELS:
            for cond, plist in preds_by_cond.items():
                pm = np.mean([p[m] for p in plist], axis=0)
                for i in range(len(test_df)):
                    rowrecs.append((fold.name, m, cond, i, bool(ident[i]),
                                    test_df["censoring"].iloc[i], float(test_df["pdc50"].iloc[i]),
                                    float(pm[i])))
        pd.DataFrame(recs).to_csv(f"{out_prefix}_folds.csv", index=False)
        log.info("[%d/%d] %s removed=%d  aft rho A/B/C=%.3f/%.3f/%.3f  lgbm A/B/C=%.3f/%.3f/%.3f (%.0fs)",
                 k, len(folds), fold.name, n_removed,
                 rec["spearman_aft_censored_A"], rec["spearman_aft_censored_B"],
                 rec["spearman_aft_censored_C"], rec["spearman_point_lgbm_A"],
                 rec["spearman_point_lgbm_B"], rec["spearman_point_lgbm_C"], time.time() - t0)
    rows = pd.DataFrame(rowrecs, columns=["fold", "model", "cond", "i", "identical_in_A_train",
                                          "censoring", "pdc50", "pred"])
    return pd.DataFrame(recs), rows, skipped


def _mean_sd(x) -> dict:
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    return {"n": int(len(x)), "mean": float(x.mean()) if len(x) else float("nan"),
            "sd": float(x.std(ddof=1)) if len(x) > 1 else float("nan")}


def _cmp(fd: pd.DataFrame, key: str, x: str, y: str) -> dict:
    n_train = float(fd["n_train_A"].mean())
    n_test = float(fd["n_test"].mean())
    r = compare_folds(fd[f"{key}_{x}"].to_numpy(), fd[f"{key}_{y}"].to_numpy(), n_train, n_test)
    r["definition"] = f"{x} - {y} (positive = {x} better)"
    return r


def summarise(fd: pd.DataFrame, rows: pd.DataFrame, skipped: list, n_seeds: int) -> dict:
    out = {"n_folds_scored": int(len(fd)), "n_folds_affected": int(fd.affected.sum()),
           "n_folds_unaffected": int((~fd.affected).sum()), "skipped": skipped,
           "n_C_seeds": n_seeds,
           "n_removed_affected": _mean_sd(fd.loc[fd.affected, "n_removed"]),
           "n_removed_total": int(fd.n_removed.sum()),
           "models": {}}
    aff = fd[fd.affected]
    for m in MODELS:
        res = {}
        for met in ("spearman", "c_index"):
            key = f"{met}_{m}"
            blk = {}
            for name, d in (("all_folds", fd), ("affected_folds_only", aff)):
                b = {c: _mean_sd(d[f"{key}_{c}"]) for c in CONDS}
                b["C_seed_to_seed_sd_mean"] = float(d[f"{key}_C_sd"].mean())
                if len(d) >= 2:
                    b["B_minus_C"] = _cmp(d, key, "B", "C")
                    b["A_minus_B"] = _cmp(d, key, "A", "B")
                    b["A_minus_C"] = _cmp(d, key, "A", "C")
                    b["folds_B_lt_C"] = int((d[f"{key}_B"] < d[f"{key}_C"]).sum())
                    b["folds_B_gt_C"] = int((d[f"{key}_B"] > d[f"{key}_C"]).sum())
                blk[name] = b
            res[met] = blk
        # seed-resolved B vs each individual C draw (is B outside the C distribution?)
        sd_cols = [c for c in aff.columns if c.startswith(f"spearman_{m}_C_seed")]
        res["spearman_B_minus_each_C_seed_mean_over_affected"] = [
            float((aff[f"spearman_{m}_B"] - aff[c]).mean()) for c in sd_cols]
        # the claim itself: rows whose compound is in A's training set
        r = rows[(rows.model == m) & (rows.censoring == "exact")]
        ident = {}
        for cond in CONDS:
            g = r[(r.cond == cond)]
            g = g[g.fold.isin(aff.fold)]
            parts = {}
            for lab, sub in (("identical_compound_rows", g[g.identical_in_A_train]),
                             ("other_rows", g[~g.identical_in_A_train])):
                y = sub.pdc50 - sub.groupby("fold").pdc50.transform("mean")
                p = sub.pred - sub.groupby("fold").pred.transform("mean")
                parts[lab] = {"n_rows": int(len(sub)),
                              "within_fold_centred_spearman":
                              float(sps.spearmanr(y, p).statistic) if len(sub) > 5 else float("nan")}
            ident[cond] = parts
        res["pooled_centred_spearman_affected_folds_by_row_type"] = ident
        out["models"][m] = res
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", default="data/development_potency.csv")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--n-seeds", type=int, default=5)
    ap.add_argument("--max-folds", type=int, default=0)
    ap.add_argument("--out-prefix", default="reports/doublecold")
    ap.add_argument("--summarise-only", action="store_true",
                    help="reuse existing _folds.csv and _rows.csv")
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s",
                        stream=sys.stdout)
    df = pd.read_csv(args.data, low_memory=False)
    assert_holdout_free(df)
    df = df[df["dc50_lower"].notna()].reset_index(drop=True)
    log.info("%d rows usable (%d exact)", len(df), int((df.censoring == "exact").sum()))
    if args.summarise_only:
        fd = pd.read_csv(f"{args.out_prefix}_folds.csv")
        rows = pd.read_csv(f"{args.out_prefix}_rows.csv.gz")
        skipped = json.loads(Path(f"{args.out_prefix}.json").read_text())["skipped"]
    else:
        fd, rows, skipped = run(df, args.seed, args.n_seeds, args.max_folds, args.out_prefix)
        fd.to_csv(f"{args.out_prefix}_folds.csv", index=False)
        rows.to_csv(f"{args.out_prefix}_rows.csv.gz", index=False)
    rep = summarise(fd, rows, skipped, args.n_seeds)
    rep.update({"data": args.data, "seed": args.seed,
                "protocol": "LOTO, benchmark eligibility; Spearman on exact test rows, C-index on all test rows"})
    Path(f"{args.out_prefix}.json").write_text(json.dumps(rep, indent=2), encoding="utf-8")
    for m in MODELS:
        for met in ("spearman", "c_index"):
            for nm in ("all_folds", "affected_folds_only"):
                b = rep["models"][m][met][nm]
                print(f"{m:13s} {met:9s} {nm:20s} A={b['A']['mean']:.4f} B={b['B']['mean']:.4f} "
                      f"C={b['C']['mean']:.4f}  B-C={b['B_minus_C']['paired_bootstrap']['mean_difference']:+.4f} "
                      f"A-B={b['A_minus_B']['paired_bootstrap']['mean_difference']:+.4f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
