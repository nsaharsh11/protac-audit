"""
headtohead.py -- our pipeline vs SE(3)-PROTACs on byte-identical rows.

The claim this script exists to test is "a simple model on well-curated 2D
features matches or beats a geometry-aware graph model on PROTAC degradation
prediction". It is allowed to come out against us, so nothing here is tuned on
the test rows: the featuriser and the decision threshold are fitted inside the
training split only, and the SE(3) side is whatever its shipped checkpoint
produces, scored by ``se3_protacs.py``.

Both sides see the same inputs. SE(3)-PROTACs never consumes ``protac_smiles`` --
its three graph branches take the warhead, linker and E3-ligand ``.mol2`` files,
which are generated from ``warhead_smiles`` / ``linker_smiles`` /
``e3_ligase_smiles``. So the adapter builds ``smiles_canonical`` as the dot-joined
fragments rather than from ``protac_smiles``, which is (a) the same chemical
information the graph model gets and (b) present for 100% of rows, where
``protac_smiles`` is missing for 95% of the identity-split test rows and would
have silently handed our model an all-zero fingerprint block.

Our side is reported twice: with the stock ``features.py`` matrix (2D chemistry
and E3 identity only) and with an added protein block, because SE(3)-PROTACs gets
ESM-2 embeddings of both proteins and a reviewer will rightly ask whether the
comparison handicapped the simple model by withholding the target entirely.

Significance: DeLong's test for two correlated ROC curves (same test rows, two
score vectors), plus a paired bootstrap over test rows as a non-parametric check.
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from benchmark import make_model, metrics_at, tune_threshold   # noqa: E402
from features import FeatureConfig, Featuriser                 # noqa: E402
from splits_identity import UNMEASURED_BIN, _resolve_blank_bins  # noqa: E402

log = logging.getLogger("headtohead")

# The five E3 ligases the upstream table names, keyed by sequence so that the
# 1,489 rows with a blank "E3 Ligase" cell still get their identity. There are
# only seven distinct E3 sequences in the whole table.
_E3_FALLBACK_PREFIX = "e3seq"


# --------------------------------------------------------------------------
# Adapter: 1979_samples.csv -> features.py's column names
# --------------------------------------------------------------------------

def adapt(df: pd.DataFrame) -> pd.DataFrame:
    """
    Map the SE(3)-PROTACs release onto the column names ``features.py`` expects.

    ``curated.csv`` carries assay context (cell line, treatment hours) that this
    release does not; those columns are left absent, and the featuriser degrades
    to chemistry + E3 identity, which is the honest consequence of their table
    not recording the assay.
    """
    out = pd.DataFrame(index=df.index)

    frags = ["warhead_smiles", "linker_smiles", "e3_ligase_smiles"]
    for c in frags:
        out[c] = df[c]

    # Whole-molecule input == the union of the three fragments the graph model
    # is given. Not protac_smiles: see module docstring.
    out["smiles_canonical"] = (
        df[frags].fillna("").agg(lambda r: ".".join(s for s in r if s), axis=1)
        .replace("", np.nan)
    )

    # E3 identity, recovered from the sequence where the name cell is blank.
    name_by_seq = (df.dropna(subset=["E3 Ligase"])
                     .groupby("e3_ligase_sequence")["E3 Ligase"]
                     .agg(lambda s: s.mode().iat[0]))
    seqs = sorted(df["e3_ligase_sequence"].dropna().unique())
    mapping = {s: name_by_seq.get(s, f"{_E3_FALLBACK_PREFIX}_{i}")
               for i, s in enumerate(seqs)}
    out["e3_ligase"] = df["e3_ligase_sequence"].map(mapping)

    # features.py expects these assay-context columns to exist even when the
    # source table has no assay context to put in them. Present-and-empty is the
    # truthful encoding: the featuriser's "treatment_hours_present" flag then
    # correctly reads 0 for every row of this release.
    out["treatment_hours"] = np.nan
    out["cell_line"] = pd.Series([pd.NA] * len(df), index=df.index, dtype="string")

    out["label"] = df["label"].astype(int)
    for c in ["compound id", "uniprot", "piden", "piden_bin", "split",
              "target_sequence", "e3_ligase_sequence", "protac_smiles"]:
        if c in df.columns:
            out[c] = df[c]
    return out


_AA = "ACDEFGHIKLMNPQRSTVWY"


def protein_block(df: pd.DataFrame) -> tuple[np.ndarray, list[str]]:
    """
    Amino-acid composition + length for both proteins.

    Deliberately crude. The point is not to compete with ESM-2, it is to make
    sure the simple model is not being compared while blindfolded to the protein
    half of the problem. Composition is a function of the sequence alone, so it
    leaks nothing across a fold boundary.
    """
    cols, names = [], []
    for seq_col, tag in (("target_sequence", "tgt"), ("e3_ligase_sequence", "e3s")):
        s = df[seq_col].fillna("").astype(str)
        lens = s.str.len().to_numpy(dtype=np.float32)
        comp = np.zeros((len(s), len(_AA)), dtype=np.float32)
        for i, seq in enumerate(s):
            if not seq:
                continue
            n = len(seq)
            for j, aa in enumerate(_AA):
                comp[i, j] = seq.count(aa) / n
        cols.append(np.column_stack([lens, np.log1p(lens)]))
        names += [f"{tag}_len", f"{tag}_loglen"]
        cols.append(comp)
        names += [f"{tag}_frac_{aa}" for aa in _AA]
    return np.hstack(cols), names


# --------------------------------------------------------------------------
# Our model on a fixed train/test partition
# --------------------------------------------------------------------------

def run_our_model(train_df: pd.DataFrame, test_df: pd.DataFrame, *,
                  model_name: str = "lgbm", seed: int = 42,
                  with_protein: bool = False,
                  cfg: FeatureConfig | None = None) -> dict:
    from sklearn.model_selection import StratifiedKFold

    cfg = cfg or FeatureConfig()
    y_train = train_df["label"].to_numpy(dtype=int)
    y_test = test_df["label"].to_numpy(dtype=int)

    def build(fitted: Featuriser, d: pd.DataFrame) -> np.ndarray:
        X = fitted.transform(d)
        if with_protein:
            blk, _ = protein_block(d)
            X = np.hstack([X, blk])
        return X

    # Threshold from an inner split of TRAIN. Never from test.
    inner = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
    itr, iva = next(inner.split(train_df, y_train))
    f_inner = Featuriser(cfg).fit(train_df.iloc[itr])
    m = make_model(model_name, seed)
    m.fit(build(f_inner, train_df.iloc[itr]), y_train[itr])
    p_va = m.predict_proba(build(f_inner, train_df.iloc[iva]))[:, 1]
    threshold = tune_threshold(y_train[iva], p_va)

    f_full = Featuriser(cfg).fit(train_df)
    X_tr, X_te = build(f_full, train_df), build(f_full, test_df)
    m_full = make_model(model_name, seed)
    m_full.fit(X_tr, y_train)
    p_test = m_full.predict_proba(X_te)[:, 1]

    res = {
        "model": model_name,
        "with_protein_features": with_protein,
        "n_features": int(X_tr.shape[1]),
        "n_train": int(len(train_df)),
        "threshold_tuned_on_inner_train": float(threshold),
        "at_tuned_threshold": metrics_at(y_test, p_test, threshold),
        "at_0.5": metrics_at(y_test, p_test, 0.5),
    }
    return res, p_test


# --------------------------------------------------------------------------
# Significance
# --------------------------------------------------------------------------

def _midrank(x: np.ndarray) -> np.ndarray:
    order = np.argsort(x)
    xs = x[order]
    n = len(x)
    tc = np.empty(n, dtype=float)
    i = 0
    while i < n:
        j = i
        while j < n and xs[j] == xs[i]:
            j += 1
        tc[i:j] = 0.5 * (i + j - 1) + 1
        i = j
    out = np.empty(n, dtype=float)
    out[order] = tc
    return out


def delong_test(y: np.ndarray, p1: np.ndarray, p2: np.ndarray) -> dict:
    """
    DeLong's test for two correlated ROC curves (DeLong 1988; fast algorithm of
    Sun & Xu 2014). Returns both AUCs, their difference, the covariance-derived
    standard error, z and a two-sided p-value.
    """
    from scipy import stats

    y = np.asarray(y, dtype=int)
    pos = y == 1
    neg = ~pos
    m, n = int(pos.sum()), int(neg.sum())
    if m == 0 or n == 0:
        return {"error": "single-class test set"}

    preds = np.vstack([np.asarray(p1, dtype=float), np.asarray(p2, dtype=float)])
    k = preds.shape[0]
    tx = np.empty((k, m)); ty = np.empty((k, n)); tz = np.empty((k, m + n))
    for r in range(k):
        px, py = preds[r, pos], preds[r, neg]
        tx[r] = _midrank(px)
        ty[r] = _midrank(py)
        tz[r] = _midrank(np.concatenate([px, py]))

    aucs = (tz[:, :m].sum(axis=1) / m - (m + 1) / 2.0) / n
    v01 = (tz[:, :m] - tx) / n
    v10 = 1.0 - (tz[:, m:] - ty) / m
    s01 = np.cov(v01)
    s10 = np.cov(v10)
    if k == 1:
        s01 = np.array([[float(s01)]]); s10 = np.array([[float(s10)]])
    cov = s01 / m + s10 / n

    contrast = np.array([1.0, -1.0])
    var = float(contrast @ cov @ contrast)
    diff = float(aucs[0] - aucs[1])
    se = float(np.sqrt(var)) if var > 0 else 0.0
    z = diff / se if se > 0 else 0.0
    p = float(2 * stats.norm.sf(abs(z))) if se > 0 else float("nan")
    return {
        "auc_a": float(aucs[0]), "auc_b": float(aucs[1]),
        "auc_difference_a_minus_b": diff, "std_error": se,
        "z": float(z), "p_value": p,
        "ci95_difference": [diff - 1.96 * se, diff + 1.96 * se] if se > 0 else None,
    }


def paired_bootstrap(y: np.ndarray, p1: np.ndarray, p2: np.ndarray,
                     n_boot: int = 10000, seed: int = 0) -> dict:
    """Resample test rows, recompute both AUROCs on the same resample."""
    from sklearn.metrics import roc_auc_score
    rng = np.random.default_rng(seed)
    y = np.asarray(y, dtype=int)
    diffs = []
    for _ in range(n_boot):
        idx = rng.integers(0, len(y), len(y))
        if len(np.unique(y[idx])) < 2:
            continue
        diffs.append(roc_auc_score(y[idx], p1[idx]) - roc_auc_score(y[idx], p2[idx]))
    if not diffs:
        return {"error": "no valid resamples"}
    d = np.asarray(diffs)
    # two-sided p: fraction of resamples on the other side of zero, doubled
    frac = float(min((d <= 0).mean(), (d >= 0).mean()))
    return {
        "n_boot": int(len(d)),
        "mean_difference_a_minus_b": float(d.mean()),
        "ci95": [float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))],
        "p_value_two_sided": float(min(1.0, 2 * frac)),
    }


# --------------------------------------------------------------------------
# Driver
# --------------------------------------------------------------------------

def _metric_rows(y: np.ndarray, p: np.ndarray, yhat: np.ndarray) -> dict:
    from sklearn.metrics import (average_precision_score, balanced_accuracy_score,
                                 confusion_matrix, matthews_corrcoef, roc_auc_score)
    cm = confusion_matrix(y, yhat, labels=[0, 1])
    return {
        "n": int(len(y)), "pos_rate": float(y.mean()),
        "auroc": float(roc_auc_score(y, p)) if len(np.unique(y)) == 2 else None,
        "auprc": float(average_precision_score(y, p)) if len(np.unique(y)) == 2 else None,
        "mcc": float(matthews_corrcoef(y, yhat)),
        "balanced_accuracy": float(balanced_accuracy_score(y, yhat)),
        "accuracy": float((yhat == y).mean()),
        "confusion_matrix": {"tn": int(cm[0, 0]), "fp": int(cm[0, 1]),
                             "fn": int(cm[1, 0]), "tp": int(cm[1, 1])},
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--repo", default="/mnt/e/Protac/SE3KHUB2/SE3-protacs")
    ap.add_argument("--se3-preds", default="reports/se3_protacs_preds_{name}.csv")
    ap.add_argument("--eval-set", default="both",
                    choices=["published", "identity", "both"])
    ap.add_argument("--models", nargs="*", default=["lgbm", "logreg", "majority"])
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out", default="reports/headtohead.json")
    args = ap.parse_args(argv)

    logging.basicConfig(level=logging.INFO, stream=sys.stdout,
                        format="%(asctime)s [%(levelname)s] %(message)s")
    repo = Path(args.repo)
    d = repo / "data"
    full = pd.read_csv(d / "1979_samples.csv", low_memory=False)

    names = ["published", "identity"] if args.eval_set == "both" else [args.eval_set]
    report = {"eval_sets": {}}

    for name in names:
        if name == "identity":
            train_raw = full[full["split"] == "train"].reset_index(drop=True)
            test_raw = full[full["split"] == "test"].reset_index(drop=True)
            partition_note = ("1979_samples.csv split column: train (n=%d) vs "
                              "test (n=%d). Sequence-identity-aware." %
                              (len(train_raw), len(test_raw)))
        else:
            tr = pd.read_csv(d / "train.csv")
            te = pd.read_csv(d / "test.csv")
            key = ["compound id", "label", "target_sequence", "warhead_smiles",
                   "linker_smiles", "e3_ligase_smiles"]
            extra = (full[key + ["piden_bin", "piden", "split", "uniprot", "E3 Ligase"]]
                     .drop_duplicates(subset=key))
            train_raw = tr.merge(extra, on=key, how="left")
            test_raw = te.merge(extra, on=key, how="left")
            partition_note = ("data/train.csv (n=%d) vs data/test.csv (n=%d): the "
                              "random 80/10/10 split main.py trains on, i.e. the "
                              "partition the shipped checkpoint was selected on." %
                              (len(train_raw), len(test_raw)))

        train_df = adapt(train_raw)
        test_df = adapt(test_raw)
        entry = {"partition": partition_note,
                 "n_train": int(len(train_df)), "n_test": int(len(test_df)),
                 "test_pos_rate": round(float(test_df["label"].mean()), 4),
                 "ours": {}}

        y_test = test_df["label"].to_numpy(dtype=int)
        our_scores: dict[str, np.ndarray] = {}
        for model_name in args.models:
            for with_prot in (False, True):
                if model_name == "majority" and with_prot:
                    continue
                tag = f"{model_name}+protein" if with_prot else model_name
                log.info("[%s] fitting %s", name, tag)
                res, p = run_our_model(train_df, test_df, model_name=model_name,
                                       seed=args.seed, with_protein=with_prot)
                entry["ours"][tag] = res
                our_scores[tag] = p

        # SE(3) side
        pred_path = Path(args.se3_preds.format(name=name))
        if not pred_path.exists():
            entry["se3_protacs"] = {"status": "absent",
                                    "note": f"no predictions at {pred_path}; run "
                                            "src/baselines/se3_protacs.py first"}
            report["eval_sets"][name] = entry
            continue

        se3 = pd.read_csv(pred_path)
        if len(se3) != len(test_df):
            entry["se3_protacs"] = {"status": "row-count-mismatch",
                                    "n_se3": int(len(se3)), "n_ours": int(len(test_df))}
            report["eval_sets"][name] = entry
            continue
        if not np.array_equal(se3["label"].to_numpy(dtype=int), y_test):
            entry["se3_protacs"] = {"status": "label-order-mismatch",
                                    "note": "SE(3) prediction rows are not in the "
                                            "same order as the adapted test frame"}
            report["eval_sets"][name] = entry
            continue

        p_se3 = se3["y_score"].to_numpy(dtype=float)
        yhat_se3 = se3["y_pred"].to_numpy(dtype=int)
        entry["se3_protacs"] = {
            "status": "ok",
            "predictions_csv": str(pred_path),
            "at_argmax": _metric_rows(y_test, p_se3, yhat_se3),
        }

        # Per-identity-bin, both sides
        # A blank piden_bin is NOT "no alignment found". 18 of the 19 blank
        # cold-target rows belong to P51531 and P51532, the same ~90%-identity targets
        # that make up the 60-90 and 90-100 bins, so filing them as novel inverts the
        # meaning of the bin. Resolve from the target, and drop what stays unknown.
        bins = _resolve_blank_bins(test_df, np.arange(len(test_df)),
                                   "piden_bin", "uniprot")
        bins.index = test_df.index
        entry["by_piden_bin"] = {}
        for b, idx in bins.groupby(bins).groups.items():
            if b == UNMEASURED_BIN:
                continue
            pos = np.asarray([test_df.index.get_loc(i) for i in idx])
            if len(pos) < 5:
                continue
            row = {"n": int(len(pos)),
                   "pos_rate": float(y_test[pos].mean())}
            if len(np.unique(y_test[pos])) == 2:
                from sklearn.metrics import roc_auc_score
                row["se3_auroc"] = float(roc_auc_score(y_test[pos], p_se3[pos]))
                for tag, p in our_scores.items():
                    row[f"ours_{tag}_auroc"] = float(roc_auc_score(y_test[pos], p[pos]))
            entry["by_piden_bin"][str(b)] = row

        # Significance, our best threshold-free model vs theirs
        entry["significance"] = {}
        for tag, p in our_scores.items():
            if tag == "majority":
                continue
            entry["significance"][f"{tag}_vs_se3"] = {
                "delong": delong_test(y_test, p, p_se3),
                "paired_bootstrap": paired_bootstrap(y_test, p, p_se3,
                                                     seed=args.seed),
            }

        report["eval_sets"][name] = entry

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2, default=float))
    log.info("wrote %s", out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
