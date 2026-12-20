"""
The single, final evaluation on the frozen holdout.

481 rows across 67 publications were drawn before any model development and have never
been scored. They were, through a pipeline error, trained on for a time (FINDINGS §8);
every model here is fitted on `data/development.csv`, which contains none of them, and
`tests/test_holdout_integrity.py` asserts that property.

A holdout is worth exactly one unbiased number. Looking at it twice -- once, adjusting,
then again -- turns it into a validation set with extra steps, and nothing in the result
would be worth reporting afterwards. So the protocol below is PRE-SPECIFIED, committed to
version control BEFORE this script was run, and is not to be amended in response to what
it returns. If the numbers are poor, that is the finding.

PRE-SPECIFICATION
-----------------
Everything in this block was fixed before the first execution.

1. Classification. Primary model: LightGBM, the configuration pre-specified in §5.3 of
   the manuscript, with the full default feature set. `majority` runs beside it purely as
   a leakage canary and must score AUROC 0.500. Primary metric: AUROC. No threshold is
   tuned on the holdout; the operating point comes from the development set.

2. Continuous potency. Primary model: AFT on exact plus censored development rows, the
   paper's censoring model. LightGBM on exact rows only runs beside it for comparison.
   Primary metrics: Spearman on exact holdout rows, concordance index over all holdout
   rows including censored ones.

3. Compound-leakage decomposition, reported ALONGSIDE every headline number and not
   instead of it. The holdout is grouped by publication, not by compound, so §6.4's
   finding applies here too and the aggregate figure is uninterpretable without it. For
   each holdout row we report nearest-training-compound Tanimoto (Morgan r=2, 2048 bits)
   and split every metric into rows with an identical training compound and rows without.
   This split is specified here, in advance, precisely so that it cannot be presented as
   a post-hoc rescue if the aggregate disappoints.

4. No model selection, no hyperparameter search, no threshold tuning, no feature choice
   is made against these rows. One run, one report.

Outputs `reports/holdout_final.json` and prints a summary.
"""
from __future__ import annotations

import json
import logging
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from features import FeatureConfig, Featuriser  # noqa: E402
from benchmark import make_model  # noqa: E402
from potency_benchmark import (  # noqa: E402
    concordance_index,
    fit_aft_model,
    fit_point_model,
    predict_aft_pdc50,
    regression_metrics,
)
from manifest import Manifest  # noqa: E402

log = logging.getLogger("score_holdout")

ROW_KEY = ["smiles_canonical", "target_uniprot", "e3_ligase", "cell_line", "treatment_hours"]


def row_keys(df: pd.DataFrame) -> pd.Series:
    return df[ROW_KEY].astype("string").fillna("<NA>").agg("|".join, axis=1)


def nearest_training_similarity(test_smiles, train_smiles):
    """Max Tanimoto from each test compound to any training compound (Morgan r=2, 2048)."""
    from rdkit import Chem, DataStructs
    from rdkit.Chem import rdFingerprintGenerator

    gen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)

    def fps(smis):
        out = {}
        for s in set(smis):
            m = Chem.MolFromSmiles(s) if isinstance(s, str) else None
            if m is not None:
                out[s] = gen.GetFingerprint(m)
        return out

    train_fp = fps(train_smiles)
    test_fp = fps(test_smiles)
    train_list = list(train_fp.values())
    cache = {}
    for s, fp in test_fp.items():
        cache[s] = max(DataStructs.BulkTanimotoSimilarity(fp, train_list)) if train_list else np.nan
    return np.array([cache.get(s, np.nan) for s in test_smiles], dtype=float)


def split_report(mask_ident, y, pred, label_fn):
    """Metrics for identical-compound rows and the rest, as pre-specified."""
    out = {}
    for name, m in [("identical_compound_in_train", mask_ident),
                    ("no_identical_compound", ~mask_ident)]:
        if m.sum() >= 3:
            out[name] = label_fn(y[m], pred[m], int(m.sum()))
        else:
            out[name] = {"n": int(m.sum()), "note": "too few rows to score"}
    return out


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")

    ids = json.loads((ROOT / "data" / "holdout_ids.json").read_text(encoding="utf-8"))
    frozen = set(ids["holdout_keys"])

    full = pd.read_csv(ROOT / "data" / "dataset.csv", low_memory=False)
    dev = pd.read_csv(ROOT / "data" / "development.csv", low_memory=False)
    hold = full[row_keys(full).isin(frozen)].copy()

    assert len(hold) == ids["n_holdout"], f"{len(hold)} holdout rows, expected {ids['n_holdout']}"
    assert row_keys(dev).isin(frozen).sum() == 0, "development set is contaminated; aborting"
    log.info("development %d rows | holdout %d rows, %d publications",
             len(dev), len(hold), hold["doi"].nunique())

    result: dict = {
        "n_development": len(dev),
        "n_holdout": len(hold),
        "n_holdout_publications": int(hold["doi"].nunique()),
        "prespecified": True,
    }

    # ---------- compound leakage in the holdout (pre-specified, reported alongside) ----------
    sim = nearest_training_similarity(hold["smiles_canonical"].tolist(),
                                      dev["smiles_canonical"].tolist())
    hold["nn_sim"] = sim
    ident = sim >= 0.99999
    result["compound_leakage"] = {
        "n_identical_compound_in_train": int(ident.sum()),
        "share": float(ident.mean()),
        "median_nn_similarity": float(np.nanmedian(sim)),
    }
    log.info("holdout rows with an identical training compound: %d of %d (%.1f%%)",
             ident.sum(), len(hold), 100 * ident.mean())

    # ---------- 1. classification ----------
    cfg = FeatureConfig()
    lab = "label"
    dev_c = dev[dev[lab].notna()]
    hold_c = hold[hold[lab].notna()]
    feat = Featuriser(cfg)
    Xtr = feat.fit_transform(dev_c)
    Xte = feat.transform(hold_c)
    ytr = dev_c[lab].to_numpy(dtype=int)
    yte = hold_c[lab].to_numpy(dtype=int)
    ident_c = (hold_c["nn_sim"] >= 0.99999).to_numpy()

    result["classification"] = {"n_train": int(len(dev_c)), "n_test": int(len(hold_c)),
                                "test_pos_rate": float(yte.mean()), "models": {}}
    for name in ("lgbm", "majority"):
        mdl = make_model(name, seed=42)
        mdl.fit(Xtr, ytr)
        p = mdl.predict_proba(Xte)[:, 1]
        auroc = float(roc_auc_score(yte, p)) if len(np.unique(yte)) > 1 else float("nan")
        entry = {"auroc": auroc}
        if name == "lgbm":
            entry["by_compound_leakage"] = split_report(
                ident_c, yte, p,
                lambda y, pr, n: {"n": n, "pos_rate": float(y.mean()),
                                  "auroc": float(roc_auc_score(y, pr))
                                  if len(np.unique(y)) > 1 else None})
        result["classification"]["models"][name] = entry
        log.info("classification %-9s AUROC %.4f", name, auroc)

    # ---------- 2. continuous potency ----------
    devp = pd.read_csv(ROOT / "data" / "development_potency.csv", low_memory=False)
    fullp = pd.read_csv(ROOT / "data" / "dataset_potency.csv", low_memory=False)
    holdp = fullp[row_keys(fullp).isin(frozen)].copy()
    holdp["nn_sim"] = nearest_training_similarity(holdp["smiles_canonical"].tolist(),
                                                  devp["smiles_canonical"].tolist())

    tr_any = devp[devp["dc50_lower"].notna()]
    tr_exact = devp[devp["censoring"].eq("exact") & devp["pdc50"].notna()]
    te_exact = holdp[holdp["censoring"].eq("exact") & holdp["pdc50"].notna()]
    te_any = holdp[holdp["dc50_lower"].notna()]

    featp = FeatureConfig()
    fp = Featuriser(featp)
    Xtr_any = fp.fit_transform(tr_any)
    Xtr_exact = fp.transform(tr_exact)
    Xte_exact = fp.transform(te_exact)
    Xte_any = fp.transform(te_any)

    result["potency"] = {
        "n_train_exact": int(len(tr_exact)), "n_train_with_censored": int(len(tr_any)),
        "n_test_exact": int(len(te_exact)), "n_test_all": int(len(te_any)), "models": {},
    }

    aft = fit_aft_model(Xtr_any,
                        tr_any["dc50_lower"].to_numpy(dtype=float),
                        tr_any["dc50_upper"].to_numpy(dtype=float), seed=42)
    lgbm = fit_point_model(Xtr_exact, tr_exact["pdc50"].to_numpy(dtype=float), "lgbm", seed=42)

    y_exact = te_exact["pdc50"].to_numpy(dtype=float)
    ident_p = (te_exact["nn_sim"] >= 0.99999).to_numpy()
    lo = te_any["dc50_lower"].to_numpy(dtype=float)
    hi = te_any["dc50_upper"].to_numpy(dtype=float)

    for name, pred_exact, pred_any in (
        ("aft_censored", predict_aft_pdc50(aft, Xte_exact), predict_aft_pdc50(aft, Xte_any)),
        ("point_lgbm", lgbm.predict(Xte_exact), lgbm.predict(Xte_any)),
    ):
        rho = float(spearmanr(y_exact, pred_exact).statistic)
        ci, npairs = concordance_index(lo, hi, pred_any)
        entry = {"spearman_exact": rho, "c_index_all": float(ci),
                 "n_comparable_pairs": int(npairs),
                 **{k: float(v) for k, v in regression_metrics(y_exact, pred_exact).items()}}
        entry["by_compound_leakage"] = split_report(
            ident_p, y_exact, pred_exact,
            lambda y, pr, n: {"n": n, "spearman": float(spearmanr(y, pr).statistic)
                              if len(y) > 2 else None})
        result["potency"]["models"][name] = entry
        log.info("potency %-13s Spearman %.4f | C-index %.4f", name, rho, ci)

    out = ROOT / "reports" / "holdout_final.json"
    out.write_text(json.dumps(result, indent=2), encoding="utf-8")
    man = Manifest.begin("holdout_final", config={"prespecified": True}, seed=42)
    for f_ in ("data/dataset.csv", "data/development.csv",
               "data/dataset_potency.csv", "data/development_potency.csv",
               "data/holdout_ids.json"):
        man.add_input(ROOT / f_)
    man.note("Single final evaluation on the frozen holdout. Protocol pre-specified and "
             "committed before execution; see the module docstring.")
    man.finish(outputs=[out])
    log.info("wrote %s", out)
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
