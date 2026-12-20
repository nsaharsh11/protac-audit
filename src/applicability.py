"""
applicability.py -- when can a practitioner trust a leave-one-target-out potency prediction?

The LOTO result (see FINDINGS section 6b) is a mean over targets that range from strongly
inverted to nearly perfect. A mean like that is only useful if something observable *before
the fact* says which targets sit in the good part of the distribution. The classic
candidate is an applicability-domain measure: how close is the compound to anything the
model was trained on?

For every test row in every LOTO fold this script computes the Tanimoto similarity (Morgan
fingerprint, radius 2, 2048 bits) between that compound and the *nearest compound in that
fold's training set*, then asks two questions:

  (i)  Is accuracy a function of that similarity?  Rows are binned into quantile bins of
       nearest-training similarity and scored within each bin.
  (ii) What happens to the mean LOTO Spearman if the model declines to predict on the
       least-similar X% of targets (X = 10..50)?  A target is summarised by the mean
       nearest-training similarity of its compounds.  Each declined-fraction is compared
       with the same fraction of targets dropped AT RANDOM, because a mean over fewer
       folds moves by chance alone and that is the only fair null.

A flat curve is a result, and is reported as one.

The models are the two headline LOTO models, `aft_censored` and `point_lgbm`, fitted
exactly as `potency_benchmark.run_fold` fits them (same features, hyper-parameters, seed).
Their per-fold Spearman is checked against the benchmark's own per-fold CSV so that this
analysis is demonstrably scoring the same predictions, not a lookalike.

Only the development set is read. The frozen holdout is neither trained on nor scored.

Run from WSL (RDKit):

    PB_THREADS=4 python src/applicability.py --data data/development_potency.csv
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
from scipy import stats

sys.path.insert(0, str(Path(__file__).resolve().parent))

from features import FeatureConfig, Featuriser                     # noqa: E402
from potency_benchmark import (concordance_index, fit_aft_model,   # noqa: E402
                               fit_point_model, predict_aft_pdc50,
                               regression_metrics)
from splits import build_protocols                                  # noqa: E402

log = logging.getLogger("applicability")

ROOT = Path(__file__).resolve().parents[1]
# Must stay in step with freeze_holdout.ROW_KEY and tests/test_holdout_integrity.py.
ROW_KEY = ["smiles_canonical", "target_uniprot", "e3_ligase", "cell_line", "treatment_hours"]
MODELS = ("aft_censored", "point_lgbm")
FRACTIONS = (0, 10, 20, 30, 40, 50)
N_BINS = 4
# A fingerprint Tanimoto at or above this means the nearest training compound is the same
# molecule (identical Morgan bits), allowing for float rounding.
IDENTICAL = 0.9999


# --------------------------------------------------------------------------
# Guard
# --------------------------------------------------------------------------

def assert_holdout_free(df: pd.DataFrame) -> None:
    """Refuse to run on any file that contains a frozen row or publication."""
    ids = ROOT / "data" / "holdout_ids.json"
    if not ids.exists():
        return
    rec = json.loads(ids.read_text(encoding="utf-8"))
    keys = df[ROW_KEY].astype("string").fillna("<NA>").agg("|".join, axis=1)
    leaked = int(keys.isin(set(rec["holdout_keys"])).sum())
    leaked_doi = int(df["doi"].isin(set(rec["holdout_dois"])).sum()) if "doi" in df else 0
    if leaked or leaked_doi:
        raise SystemExit(f"input contains {leaked} frozen rows / {leaked_doi} frozen-DOI "
                         f"rows; refusing to run. Use data/development_potency.csv.")


# --------------------------------------------------------------------------
# Similarity
# --------------------------------------------------------------------------

def morgan_fps(smiles: pd.Series):
    """Morgan r=2, 2048-bit bit-vector fingerprints; None where the SMILES will not parse."""
    from rdkit import Chem, RDLogger
    from rdkit.Chem import rdFingerprintGenerator

    RDLogger.DisableLog("rdApp.*")
    gen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
    out = []
    for s in smiles:
        mol = Chem.MolFromSmiles(s) if isinstance(s, str) and s else None
        out.append(gen.GetFingerprint(mol) if mol is not None else None)
    return out


def nearest_train_similarity(test_fps: list, train_fps: list) -> np.ndarray:
    """Max Tanimoto from each test fingerprint to any training fingerprint."""
    from rdkit import DataStructs

    train_ok = [f for f in train_fps if f is not None]
    sims = np.full(len(test_fps), np.nan)
    for i, fp in enumerate(test_fps):
        if fp is None or not train_ok:
            continue
        sims[i] = max(DataStructs.BulkTanimotoSimilarity(fp, train_ok))
    return sims


# --------------------------------------------------------------------------
# Per-fold predictions (mirrors potency_benchmark.run_fold)
# --------------------------------------------------------------------------

def fold_predictions(df: pd.DataFrame, fold, cfg: FeatureConfig, seed: int):
    train_df = df.iloc[fold.train_idx].reset_index(drop=True)
    test_df = df.iloc[fold.test_idx].reset_index(drop=True)
    exact_tr = train_df["censoring"] == "exact"
    exact_te = test_df["censoring"] == "exact"
    if exact_tr.sum() < 20 or exact_te.sum() < 5:
        return None

    featuriser = Featuriser(cfg)
    X_train = featuriser.fit_transform(train_df)
    X_test = featuriser.transform(test_df)

    point = fit_point_model(X_train[exact_tr.to_numpy()],
                            train_df.loc[exact_tr, "pdc50"].to_numpy(dtype=float),
                            "lgbm", seed)
    pred_lgbm = np.asarray(point.predict(X_test), dtype=float)

    usable = train_df["dc50_lower"].notna().to_numpy()
    booster = fit_aft_model(X_train[usable],
                            train_df.loc[usable, "dc50_lower"].to_numpy(dtype=float),
                            train_df.loc[usable, "dc50_upper"].to_numpy(dtype=float), seed)
    pred_aft = predict_aft_pdc50(booster, X_test)
    return train_df, test_df, pred_aft, pred_lgbm


def build_row_table(df: pd.DataFrame, seed: int) -> tuple[pd.DataFrame, list[str]]:
    cfg = FeatureConfig()
    protos = build_protocols(df, ["loto"], 5, seed)
    folds = protos[0].folds
    all_fps = morgan_fps(df["smiles_canonical"])
    warhead_fps = morgan_fps(df["warhead_smiles"]) if "warhead_smiles" in df else None

    tables, skipped = [], []
    for k, fold in enumerate(folds, 1):
        t0 = time.time()
        res = fold_predictions(df, fold, cfg, seed)
        if res is None:
            skipped.append(fold.name)
            log.info("[%d/%d] %s skipped (too few exact rows)", k, len(folds), fold.name)
            continue
        _, test_df, pred_aft, pred_lgbm = res

        tr_fps = [all_fps[i] for i in fold.train_idx]
        te_fps = [all_fps[i] for i in fold.test_idx]
        sim = nearest_train_similarity(te_fps, tr_fps)
        if warhead_fps is not None:
            sim_w = nearest_train_similarity([warhead_fps[i] for i in fold.test_idx],
                                             [warhead_fps[i] for i in fold.train_idx])
        else:
            sim_w = np.full(len(test_df), np.nan)

        tables.append(pd.DataFrame({
            "fold": fold.name,
            "target_uniprot": test_df["target_uniprot"].to_numpy(),
            "compound_id": test_df["compound_id"].to_numpy(),
            "censoring": test_df["censoring"].to_numpy(),
            "pdc50": test_df["pdc50"].to_numpy(dtype=float),
            "dc50_lower": test_df["dc50_lower"].to_numpy(dtype=float),
            "dc50_upper": test_df["dc50_upper"].to_numpy(dtype=float),
            "pred_aft_censored": pred_aft,
            "pred_point_lgbm": pred_lgbm,
            "nn_sim": sim,
            "nn_sim_warhead": sim_w,
            "smiles_in_train": test_df["smiles_canonical"].isin(
                set(df.iloc[fold.train_idx]["smiles_canonical"])).to_numpy(),
        }))
        log.info("[%d/%d] %s  n_test=%d  mean nn-sim=%.3f  (%.1fs)", k, len(folds),
                 fold.name, len(test_df), np.nanmean(sim), time.time() - t0)
    return pd.concat(tables, ignore_index=True), skipped


# --------------------------------------------------------------------------
# Metrics over a set of rows
# --------------------------------------------------------------------------

def _spearman(y: np.ndarray, p: np.ndarray) -> float:
    if len(y) < 5 or np.std(y) == 0 or np.std(p) == 0:
        return float("nan")
    return float(stats.spearmanr(y, p).statistic)


def fold_metrics(rows: pd.DataFrame, pred_col: str) -> dict:
    """Spearman on exact rows and censoring-aware C-index over all rows of one fold."""
    ex = rows[rows.censoring == "exact"]
    rho = _spearman(ex["pdc50"].to_numpy(), ex[pred_col].to_numpy())
    c, n = concordance_index(rows["dc50_lower"].to_numpy(), rows["dc50_upper"].to_numpy(),
                             rows[pred_col].to_numpy())
    return {"spearman": rho, "c_index": c, "n_pairs": n}


def per_fold_table(rows: pd.DataFrame) -> pd.DataFrame:
    recs = []
    for fold, g in rows.groupby("fold", sort=False):
        rec = {"fold": fold, "target_uniprot": g["target_uniprot"].iloc[0],
               "n_test": len(g), "n_exact": int((g.censoring == "exact").sum()),
               "mean_nn_sim": float(g["nn_sim"].mean()),
               "median_nn_sim": float(g["nn_sim"].median()),
               "mean_nn_sim_warhead": float(g["nn_sim_warhead"].mean()),
               "frac_identical_compound_in_train": float((g["nn_sim"] >= IDENTICAL).mean())}
        for m in MODELS:
            fm = fold_metrics(g, f"pred_{m}")
            rec[f"spearman_{m}"] = fm["spearman"]
            rec[f"c_index_{m}"] = fm["c_index"]
        recs.append(rec)
    return pd.DataFrame(recs)


# --------------------------------------------------------------------------
# (i) accuracy binned by distance to training
# --------------------------------------------------------------------------

def centred(rows: pd.DataFrame, pred_col: str) -> tuple[np.ndarray, np.ndarray]:
    """Per-fold-centred truth and prediction on exact rows, so targets' offsets cancel."""
    ex = rows[rows.censoring == "exact"]
    y = ex["pdc50"] - ex.groupby("fold")["pdc50"].transform("mean")
    p = ex[pred_col] - ex.groupby("fold")[pred_col].transform("mean")
    return y.to_numpy(), p.to_numpy()


def bin_metrics(sub: pd.DataFrame, model: str) -> dict:
    col = f"pred_{model}"
    ex = sub[sub.censoring == "exact"]
    out = {
        "pooled_spearman": _spearman(ex["pdc50"].to_numpy(), ex[col].to_numpy()),
        "mae": float(np.mean(np.abs(ex["pdc50"] - ex[col]))) if len(ex) else float("nan"),
    }
    # Centred over the *bin's* rows within each fold: removes the per-target offset that
    # dominates pooled correlations, leaving within-target ranking.
    y = ex["pdc50"] - ex.groupby("fold")["pdc50"].transform("mean")
    p = ex[col] - ex.groupby("fold")[col].transform("mean")
    out["within_target_spearman"] = _spearman(y.to_numpy(), p.to_numpy())
    # C-index: pairs formed only inside a fold (same held-out target), counts summed.
    conc, comp = 0.0, 0
    for _, g in sub.groupby("fold"):
        c, n = concordance_index(g["dc50_lower"].to_numpy(), g["dc50_upper"].to_numpy(),
                                 g[col].to_numpy())
        if n:
            conc += c * n
            comp += n
    out["c_index_within_target"] = conc / comp if comp else float("nan")
    out["n_comparable_pairs"] = comp
    return out


def cluster_ci(rows: pd.DataFrame, fn, n_boot: int, seed: int) -> list[float]:
    """Bootstrap 95% interval resampling whole held-out targets, never rows."""
    rng = np.random.default_rng(seed)
    folds = rows["fold"].unique()
    groups = {f: g for f, g in rows.groupby("fold")}
    vals = []
    for _ in range(n_boot):
        pick = rng.choice(folds, len(folds), replace=True)
        # Relabel so a target drawn twice stays two clusters rather than one.
        parts = [groups[f].assign(fold=f"{f}#{i}") for i, f in enumerate(pick)]
        v = fn(pd.concat(parts, ignore_index=True))
        if np.isfinite(v):
            vals.append(v)
    if len(vals) < 20:
        return [float("nan"), float("nan")]
    return [float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))]


def binned_accuracy(rows: pd.DataFrame, n_boot: int, seed: int) -> dict:
    """
    Rows whose nearest training compound is *identical* (Tanimoto = 1: the same molecule
    was measured against a different target, typically a paralog) form their own bin.
    They are 27% of the LOTO test rows here, and pooling them into a quantile bin would
    bury the one distinction that matters: "seen this exact molecule" vs "have not".
    The remaining rows are split into N_BINS quantile bins.
    """
    rows = rows[rows["nn_sim"].notna()].copy()
    ident = rows["nn_sim"] >= IDENTICAL
    rest = rows[~ident]
    edges = np.unique(np.quantile(rest["nn_sim"], np.linspace(0, 1, N_BINS + 1)))
    edges[-1] += 1e-9
    rows["bin"] = N_BINS                     # identical compound
    rows.loc[~ident, "bin"] = np.clip(np.digitize(rest["nn_sim"], edges[1:-1]), 0, N_BINS - 1)
    out = {"bin_edges_non_identical": [float(e) for e in edges[:-1]] + [float(edges[-1] - 1e-9)],
           "binning": f"{N_BINS} quantile bins of nearest-training Tanimoto over the LOTO test "
                      f"rows whose nearest training compound is NOT identical, plus one bin "
                      f"(the last) for rows with an identical training compound (Tanimoto = 1)",
           "bins": []}
    for b in sorted(rows["bin"].unique()):
        sub = rows[rows.bin == b]
        rec = {"bin": int(b), "identical_compound_bin": bool(b == N_BINS),
               "sim_lo": float(sub.nn_sim.min()), "sim_hi": float(sub.nn_sim.max()),
               "sim_median": float(sub.nn_sim.median()),
               "n_rows": int(len(sub)), "n_exact": int((sub.censoring == "exact").sum()),
               "n_targets": int(sub.fold.nunique())}
        for m in MODELS:
            met = bin_metrics(sub, m)
            met["within_target_spearman_ci95"] = cluster_ci(
                sub, lambda d, m=m: bin_metrics(d, m)["within_target_spearman"],
                n_boot, seed + int(b))
            rec[m] = met
        out["bins"].append(rec)
    return out


# --------------------------------------------------------------------------
# (ii) decline to predict on the least-similar X% of targets
# --------------------------------------------------------------------------

def decline_curve(folds: pd.DataFrame, sim_col: str, metric: str, n_perm: int,
                  seed: int) -> list[dict]:
    """
    Mean per-target `metric` after declining the least-similar X% of targets, beside the
    same quantity under random declining. Targets with an undefined metric are excluded
    everywhere so the comparison is like for like.
    """
    t = folds[folds[metric].notna()].sort_values(sim_col).reset_index(drop=True)
    n = len(t)
    vals = t[metric].to_numpy()
    rng = np.random.default_rng(seed)
    out = []
    for x in FRACTIONS:
        k = int(round(x / 100 * n))
        kept = vals[k:]
        null = np.array([np.mean(rng.permutation(vals)[k:]) for _ in range(n_perm)])
        boot = [np.mean(rng.choice(kept, len(kept), replace=True)) for _ in range(2000)]
        out.append({
            "decline_pct": x, "n_declined": k, "n_kept": int(n - k),
            "min_sim_kept": float(t[sim_col].iloc[k]) if k < n else float("nan"),
            "mean": float(np.mean(kept)),
            "mean_ci95_bootstrap_over_targets": [float(np.percentile(boot, 2.5)),
                                                 float(np.percentile(boot, 97.5))],
            "median": float(np.median(kept)),
            "n_negative_kept": int((kept < 0).sum()),
            "frac_negative_kept": float((kept < 0).mean()),
            "mean_if_declined_at_random": float(null.mean()),
            "random_null_ci95": [float(np.percentile(null, 2.5)),
                                 float(np.percentile(null, 97.5))],
            "above_random_null_95": bool(np.mean(kept) > np.percentile(null, 97.5)),
        })
    return out


def row_level_decline(rows: pd.DataFrame, model: str) -> list[dict]:
    """
    The row-wise variant: drop the least-similar X% of *rows* (pooled threshold), then
    recompute each target's Spearman on what remains. A target left with < 5 exact rows
    is dropped from that mean, and the count is reported.
    """
    col = f"pred_{model}"
    rows = rows[rows["nn_sim"].notna()]
    out = []
    for x in FRACTIONS:
        thr = np.percentile(rows["nn_sim"], x) if x else -np.inf
        kept = rows[rows["nn_sim"] >= thr] if x else rows
        rhos = []
        for _, g in kept.groupby("fold"):
            ex = g[g.censoring == "exact"]
            r = _spearman(ex["pdc50"].to_numpy(), ex[col].to_numpy())
            if np.isfinite(r):
                rhos.append(r)
        out.append({"decline_pct": x, "sim_threshold": None if x == 0 else float(thr),
                    "rows_kept": int(len(kept)), "targets_scored": len(rhos),
                    "mean_spearman": float(np.mean(rhos)) if rhos else float("nan")})
    return out


def identical_regime(rows: pd.DataFrame, n_boot: int, n_perm: int, seed: int) -> dict:
    """
    How much of the similarity effect is just "this exact molecule was in training"?

    A leave-one-target-out fold holds out a *target*, not a molecule: many PROTACs are
    measured against several targets (pan-BET degraders against BRD2/3/4, CDK4/6, the
    SMARCA paralogs), so the same compound can sit in train labelled with a paralog's
    potency while its sibling row is in test. Those rows have Tanimoto = 1 to the
    training set by construction. This reports (a) how common they are, (b) accuracy on
    them vs on everything else, and (c) the similarity-vs-accuracy relationship after
    removing them, which is the part that speaks to genuinely new chemistry.
    """
    ident = rows["nn_sim"] >= IDENTICAL
    valid = rows["nn_sim"].notna()
    share = rows[valid].groupby("fold")["nn_sim"].apply(lambda s: float((s >= IDENTICAL).mean()))
    out: dict = {
        "n_rows_identical_fingerprint": int(ident.sum()),
        "share_of_test_rows": float(ident.sum() / valid.sum()),
        "n_targets_with_any_identical_row": int((share > 0).sum()),
        "n_targets_majority_identical": int((share >= 0.5).sum()),
        "n_targets_no_identical_row": int((share == 0).sum()),
        "metrics": {}, "excluding_identical": {},
    }
    if "smiles_in_train" in rows:
        out["n_rows_identical_canonical_smiles"] = int(rows["smiles_in_train"].sum())
        out["fingerprint_identical_and_smiles_identical"] = int(
            (ident & rows["smiles_in_train"]).sum())
    for m in MODELS:
        out["metrics"][m] = {}
        for label, sub in (("identical_compound_in_train", rows[ident]),
                           ("no_identical_compound_in_train", rows[valid & ~ident])):
            met = bin_metrics(sub, m)
            met["within_target_spearman_ci95"] = cluster_ci(
                sub, lambda d, m=m: bin_metrics(d, m)["within_target_spearman"], n_boot, seed)
            met["n_rows"] = int(len(sub))
            met["n_targets"] = int(sub.fold.nunique())
            out["metrics"][m][label] = met

    ni = rows[valid & ~ident]
    folds_ni = per_fold_table(ni)
    folds_all = per_fold_table(rows[valid]).set_index("fold")
    for m in MODELS:
        col = f"spearman_{m}"
        kept = set(folds_ni.loc[folds_ni[col].notna(), "fold"])
        in_k = folds_all.index.isin(kept) & folds_all[col].notna()
        out_k = ~folds_all.index.isin(kept) & folds_all[col].notna()
        out["excluding_identical"][m] = {
            "n_rows": int(len(ni)),
            "targets_scored": int(folds_ni[col].notna().sum()),
            "mean_spearman_all_targets": float(folds_ni[col].mean()),
            # Separates "identical rows are easy" from "targets made mostly of identical
            # rows drop out": the same targets scored on ALL their rows, and the targets
            # that fell out (too few non-identical exact rows) scored on all theirs.
            "mean_spearman_same_targets_all_rows": float(folds_all.loc[in_k, col].mean()),
            "n_targets_dropped_for_lack_of_non_identical_rows": int(out_k.sum()),
            "mean_spearman_dropped_targets_all_rows": float(folds_all.loc[out_k, col].mean()),
            "similarity_vs_per_target_spearman": similarity_vs_accuracy(
                folds_ni, "mean_nn_sim", col),
            "decline_spearman": decline_curve(folds_ni, "mean_nn_sim", col, n_perm, seed),
        }
    return out


def similarity_vs_accuracy(folds: pd.DataFrame, sim_col: str, metric: str) -> dict:
    t = folds[folds[metric].notna() & folds[sim_col].notna()]
    r = stats.spearmanr(t[sim_col], t[metric])
    return {"n_targets": int(len(t)), "spearman_rho": float(r.statistic),
            "p_value": float(r.pvalue)}


# --------------------------------------------------------------------------
# Driver
# --------------------------------------------------------------------------

def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", default="data/development_potency.csv")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--n-boot", type=int, default=500)
    ap.add_argument("--n-perm", type=int, default=2000)
    ap.add_argument("--benchmark-folds", default="reports/potency_dev_folds.csv",
                    help="per-fold CSV from potency_benchmark, used to verify reproduction")
    ap.add_argument("--max-folds", type=int, default=0, help="debug: only the first N folds")
    ap.add_argument("--reuse-rows", default="",
                    help="path of an existing *_rows.csv: skip refitting, redo the analysis")
    ap.add_argument("--out-prefix", default="reports/applicability")
    args = ap.parse_args(argv)

    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s",
                        stream=sys.stdout)

    df = pd.read_csv(args.data, low_memory=False)
    assert_holdout_free(df)
    df = df[df["dc50_lower"].notna()].reset_index(drop=True)
    log.info("%d rows with a usable DC50 (%d exact)", len(df), int((df.censoring == "exact").sum()))

    if args.reuse_rows:
        # Skip the ~15 minute refit: re-run the analysis on a previously written row table.
        # The predictions are unchanged; only the summaries are recomputed.
        rows = pd.read_csv(args.reuse_rows)
        have = set(rows["fold"])
        skipped = [f.name for f in build_protocols(df, ["loto"], 5, args.seed)[0].folds
                   if f.name not in have]
        if "smiles_in_train" not in rows:
            rows["smiles_in_train"] = _smiles_in_train(rows, df)
    elif args.max_folds:
        rows, skipped = _debug_table(df, args)
    else:
        rows, skipped = build_row_table(df, args.seed)
    rows.to_csv(f"{args.out_prefix}_rows.csv", index=False)
    folds = per_fold_table(rows)
    folds.to_csv(f"{args.out_prefix}_folds.csv", index=False)

    # ---- reproduction check against the benchmark's own per-fold file --------------
    repro = {"checked": False}
    bf = Path(args.benchmark_folds)
    if bf.exists():
        ref = pd.read_csv(bf)
        ref = ref[ref.protocol == "loto"]
        repro = {"checked": True}
        for m in MODELS:
            r = ref[ref.model == m].set_index("fold")["spearman"]
            mine = folds.set_index("fold")[f"spearman_{m}"]
            j = pd.concat([r.rename("ref"), mine.rename("mine")], axis=1).dropna()
            d = (j.ref - j.mine).abs()
            repro[m] = {"folds_compared": int(len(j)),
                        "max_abs_diff": float(d.max()) if len(d) else None,
                        "mean_ref": float(j.ref.mean()) if len(j) else None,
                        "mean_mine": float(j.mine.mean()) if len(j) else None}
        log.info("reproduction check: %s", repro)

    report: dict = {
        "data": args.data, "seed": args.seed,
        "n_folds_scored": int(len(folds)), "folds_skipped_too_few_exact": skipped,
        "n_test_rows": int(len(rows)),
        "similarity": "Tanimoto, Morgan radius 2, 2048 bits, full PROTAC smiles_canonical, "
                      "nearest compound in the fold's training set (usable-DC50 rows only)",
        "nn_sim_summary": {k: float(v) for k, v in rows["nn_sim"].describe().items()},
        "reproduction_of_benchmark_per_fold_spearman": repro,
        "binned_by_nearest_training_similarity": binned_accuracy(rows, args.n_boot, args.seed),
        "target_level_decline": {}, "row_level_decline": {}, "similarity_vs_per_target_spearman": {},
        "identical_compound_regime": identical_regime(rows, args.n_boot, args.n_perm, args.seed),
    }
    for m in MODELS:
        report["target_level_decline"][m] = {
            "spearman": decline_curve(folds, "mean_nn_sim", f"spearman_{m}",
                                      args.n_perm, args.seed),
            "c_index": decline_curve(folds, "mean_nn_sim", f"c_index_{m}",
                                     args.n_perm, args.seed),
        }
        report["row_level_decline"][m] = row_level_decline(rows, m)
        report["similarity_vs_per_target_spearman"][m] = {
            "mean_nn_sim": similarity_vs_accuracy(folds, "mean_nn_sim", f"spearman_{m}"),
            "mean_nn_sim_warhead": similarity_vs_accuracy(folds, "mean_nn_sim_warhead",
                                                          f"spearman_{m}"),
        }

    Path(f"{args.out_prefix}.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    log.info("wrote %s.json / _rows.csv / _folds.csv", args.out_prefix)

    print()
    for m in MODELS:
        print(f"--- {m}: mean LOTO Spearman after declining least-similar targets ---")
        for r in report["target_level_decline"][m]["spearman"]:
            print(f"  decline {r['decline_pct']:>2}%  kept {r['n_kept']:>2}  "
                  f"mean {r['mean']:+.3f}  random-decline {r['mean_if_declined_at_random']:+.3f} "
                  f"[{r['random_null_ci95'][0]:+.3f},{r['random_null_ci95'][1]:+.3f}]  "
                  f"neg {r['n_negative_kept']}")
        s = report["similarity_vs_per_target_spearman"][m]["mean_nn_sim"]
        print(f"  target similarity vs target Spearman: rho={s['spearman_rho']:+.3f} "
              f"p={s['p_value']:.3f} (n={s['n_targets']})")
    ir = report["identical_compound_regime"]
    print(f"\nidentical compound in train: {ir['n_rows_identical_fingerprint']} rows "
          f"({100 * ir['share_of_test_rows']:.1f}%), {ir['n_targets_with_any_identical_row']} targets "
          f"({ir['n_targets_majority_identical']} majority-identical)")
    for m in MODELS:
        e = ir["excluding_identical"][m]
        s = e["similarity_vs_per_target_spearman"]
        print(f"--- {m}, identical-compound rows removed ({e['n_rows']} rows, "
              f"{e['targets_scored']} targets): mean {e['mean_spearman_all_targets']:+.3f}; "
              f"similarity vs Spearman rho={s['spearman_rho']:+.3f} p={s['p_value']:.3f}")
        for r in e["decline_spearman"]:
            print(f"  decline {r['decline_pct']:>2}%  kept {r['n_kept']:>2}  mean {r['mean']:+.3f}  "
                  f"random [{r['random_null_ci95'][0]:+.3f},{r['random_null_ci95'][1]:+.3f}]")
    return 0


def _smiles_in_train(rows: pd.DataFrame, df: pd.DataFrame) -> np.ndarray:
    """Whether each LOTO test row's canonical SMILES occurs in its fold's training set."""
    flags = np.zeros(len(rows), dtype=bool)
    for fold, idx in rows.groupby("fold", sort=False).indices.items():
        target = fold.removeprefix("loto_")
        mask = (df["target_uniprot"] == target).to_numpy()
        test = df[mask]
        if list(test["compound_id"]) != list(rows.iloc[idx]["compound_id"]):
            raise SystemExit(f"row table does not align with the data for {fold}")
        flags[idx] = test["smiles_canonical"].isin(set(df.loc[~mask, "smiles_canonical"])).to_numpy()
    return flags


def _debug_table(df, args):
    """--max-folds support: score only the first N folds (smoke test)."""
    import types
    full = build_protocols(df, ["loto"], 5, args.seed)[0]
    real = build_protocols
    try:
        globals()["build_protocols"] = lambda *a, **k: [types.SimpleNamespace(
            folds=full.folds[:args.max_folds])]
        return build_row_table(df, args.seed)
    finally:
        globals()["build_protocols"] = real


if __name__ == "__main__":
    raise SystemExit(main())
