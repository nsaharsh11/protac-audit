"""
splits.py -- evaluation protocols for PROTAC degradation prediction.

A single "test AUROC" is meaningless on this task. The published numbers span
0.85-0.88 on random splits and collapse to 0.60-0.65 when the target protein is
unseen, so any honest claim has to report several protocols side by side.

Protocols
---------
random        Stratified K-fold. Comparable to most published numbers. Optimistic:
              linker analogues of a training compound land in test.

scaffold      Bemis-Murcko scaffold-disjoint. Measures new chemistry.

warhead       Warhead-scaffold-disjoint. Stricter than `scaffold`: a PROTAC series
              usually shares a warhead and varies the linker, so whole-molecule
              scaffold splits still leak the series. This is the split the earlier
              attempts in this tree thought they were doing.

target        Target-protein-disjoint. Measures generalisation to a new protein of
              interest -- the question a medicinal chemist actually asks, and where
              the field's numbers drop to ~0.6.

e3            E3-ligase transfer: train on CRBN, test on VHL (and vice versa).

publication   DOI-disjoint. The strictest protocol here: a paper's compounds, assay
              conditions and house style all stay on one side. Closest available
              stand-in for prospective performance.

Every protocol returns the same shape so the benchmark loop treats them uniformly.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Iterator

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold, StratifiedKFold

log = logging.getLogger("splits")


@dataclass
class Fold:
    """One train/test partition."""
    name: str
    train_idx: np.ndarray
    test_idx: np.ndarray
    note: str = ""

    def describe(self, df: pd.DataFrame) -> dict:
        tr, te = df.iloc[self.train_idx], df.iloc[self.test_idx]
        return {
            "fold": self.name,
            "n_train": len(tr),
            "n_test": len(te),
            "train_pos_rate": round(float(tr["label"].mean()), 4) if len(tr) else None,
            "test_pos_rate": round(float(te["label"].mean()), 4) if len(te) else None,
            "note": self.note,
        }


@dataclass
class Protocol:
    """A named family of folds plus the leakage audit that justifies its name."""
    name: str
    folds: list[Fold] = field(default_factory=list)
    description: str = ""


# --------------------------------------------------------------------------
# Group helpers
# --------------------------------------------------------------------------

# When a grouping column is missing for a row, fall back down this chain rather
# than handing the row a singleton group. A singleton lets the SAME compound sit on
# both sides of the boundary, which is how a "warhead-disjoint" split ends up with
# 22% of its test compounds already in train.
_FALLBACKS = {
    "warhead_scaffold": ["scaffold", "smiles_canonical"],
    "scaffold": ["smiles_canonical"],
    "target_uniprot": ["target_name"],
    "doi": [],
}


def _group_series(df: pd.DataFrame, column: str) -> pd.Series:
    """
    Group labels for a GroupKFold.

    First propagates any non-null value of `column` across identical canonical SMILES
    (so duplicate compounds sourced from multiple databases with uneven fragment
    annotation never split into two groups). Remaining missing values fall back down
    `_FALLBACKS` before assigning singleton groups.
    """
    out = df[column].astype("string").copy()
    if column == "warhead_scaffold" and "smiles_canonical" in df.columns:
        nonnull = df.loc[out.notna() & df["smiles_canonical"].notna(), ["smiles_canonical", column]]
        smi_map = nonnull.drop_duplicates("smiles_canonical").set_index("smiles_canonical")[column].astype("string")
        fill_mask = out.isna() & df["smiles_canonical"].isin(smi_map.index)
        if fill_mask.any():
            out.loc[fill_mask] = df.loc[fill_mask, "smiles_canonical"].map(smi_map).astype("string")
            log.info("%s: %d rows inherited group from identical smiles_canonical",
                     column, int(fill_mask.sum()))
    for fallback in _FALLBACKS.get(column, []):
        if fallback not in df.columns:
            continue
        missing = out.isna()
        if not missing.any():
            break
        filled = df.loc[missing, fallback].astype("string")
        out.loc[missing] = filled.radd(f"__{fallback}:")
        log.info("%s: %d rows fell back to %s", column, int(filled.notna().sum()), fallback)

    missing = out.isna()
    if missing.any():
        out.loc[missing] = [f"__missing_{i}__" for i in range(int(missing.sum()))]
        log.info("%s: %d rows had no groupable identifier", column, int(missing.sum()))
    return out


def _grouped_folds(df: pd.DataFrame, column: str, n_splits: int, label: str) -> list[Fold]:
    groups = _group_series(df, column)
    n_groups = groups.nunique()
    if n_groups < n_splits:
        log.warning("%s: only %d groups for %d folds -- reducing", label, n_groups, n_splits)
        n_splits = max(2, n_groups)
    splitter = GroupKFold(n_splits=n_splits)
    folds = []
    for k, (tr, te) in enumerate(splitter.split(df, df["label"], groups)):
        folds.append(Fold(name=f"{label}_fold{k}", train_idx=tr, test_idx=te,
                          note=f"disjoint on {column}"))
    return folds


# --------------------------------------------------------------------------
# Protocols
# --------------------------------------------------------------------------

def protocol_random(df: pd.DataFrame, n_splits: int = 5, seed: int = 42) -> Protocol:
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    folds = [
        Fold(f"random_fold{k}", tr, te, "stratified, no grouping")
        for k, (tr, te) in enumerate(skf.split(df, df["label"]))
    ]
    return Protocol("random", folds,
                    "Stratified K-fold. Comparable to published numbers; optimistic.")


def protocol_scaffold(df: pd.DataFrame, n_splits: int = 5, **_) -> Protocol:
    return Protocol("scaffold", _grouped_folds(df, "scaffold", n_splits, "scaffold"),
                    "Bemis-Murcko scaffold-disjoint. Measures new chemistry.")


def protocol_warhead(df: pd.DataFrame, n_splits: int = 5, **_) -> Protocol:
    if df["warhead_scaffold"].notna().sum() < 50:
        log.warning("warhead protocol: too few warhead scaffolds, skipping")
        return Protocol("warhead", [], "skipped -- insufficient warhead coverage")
    return Protocol("warhead", _grouped_folds(df, "warhead_scaffold", n_splits, "warhead"),
                    "Warhead-disjoint (whole-scaffold fallback where the warhead is "
                    "unknown). Breaks the PROTAC analogue series.")


def protocol_target(df: pd.DataFrame, n_splits: int = 5, **_) -> Protocol:
    return Protocol("target", _grouped_folds(df, "target_uniprot", n_splits, "target"),
                    "Target-protein-disjoint. The hardest realistic question.")


def protocol_publication(df: pd.DataFrame, n_splits: int = 5, **_) -> Protocol:
    return Protocol("publication", _grouped_folds(df, "doi", n_splits, "publication"),
                    "DOI-disjoint. Closest stand-in for prospective performance.")


def protocol_e3(df: pd.DataFrame, min_rows: int = 80, **_) -> Protocol:
    """
    E3-ligase transfer. Each direction is one fold: train on every row whose E3 is
    not the held-out ligase, test on the held-out ligase.
    """
    folds = []
    counts = df["e3_ligase"].value_counts()
    for ligase, n in counts.items():
        if n < min_rows:
            continue
        te = np.flatnonzero((df["e3_ligase"] == ligase).to_numpy())
        tr = np.flatnonzero((df["e3_ligase"] != ligase).to_numpy())
        if len(tr) < min_rows:
            continue
        # A held-out set with one class in it cannot produce an AUROC.
        if df.iloc[te]["label"].nunique() < 2 or df.iloc[tr]["label"].nunique() < 2:
            log.warning("e3 %s: single-class side, skipping", ligase)
            continue
        folds.append(Fold(f"e3_holdout_{ligase}", tr, te, f"test = {ligase} only"))
    return Protocol("e3", folds, "E3-ligase transfer (e.g. CRBN-trained -> VHL-tested).")


def protocol_loto(df: pd.DataFrame, min_rows: int = 10, **_) -> Protocol:
    """
    Leave-one-target-out: one fold per eligible target, that target held out entirely.

    This is the protocol Klamt et al. (arXiv 2605.11764) report against, so including
    it is what makes our numbers comparable to theirs rather than merely adjacent.
    Their eligibility gate is n >= 10 plus a positive rate in [0.1, 0.9]; the class
    constraint is dropped here because this harness also scores regression targets,
    where it would exclude targets that are perfectly usable.

    Reported as a macro-mean across folds, not pooled -- a pooled average is dominated
    by the handful of targets with hundreds of measurements.
    """
    counts = df["target_uniprot"].value_counts()
    eligible = [t for t, n in counts.items() if n >= min_rows]
    folds = []
    for target in eligible:
        test_mask = (df["target_uniprot"] == target).to_numpy()
        te = np.flatnonzero(test_mask)
        tr = np.flatnonzero(~test_mask)
        if len(tr) < min_rows:
            continue
        folds.append(Fold(f"loto_{target}", tr, te, f"held out target {target}"))
    log.info("loto: %d eligible targets of %d (min %d rows each)",
             len(folds), len(counts), min_rows)
    return Protocol("loto", folds,
                    "Leave-one-target-out, macro-averaged. Comparable to Klamt et al. 2026.")


PROTOCOLS = {
    "random": protocol_random,
    "loto": protocol_loto,
    "scaffold": protocol_scaffold,
    "warhead": protocol_warhead,
    "target": protocol_target,
    "e3": protocol_e3,
    "publication": protocol_publication,
}


def build_protocols(df: pd.DataFrame, names: list[str] | None = None,
                    n_splits: int = 5, seed: int = 42) -> list[Protocol]:
    names = names or list(PROTOCOLS)
    out = []
    for name in names:
        if name not in PROTOCOLS:
            raise ValueError(f"unknown protocol {name!r}; known: {sorted(PROTOCOLS)}")
        proto = PROTOCOLS[name](df, n_splits=n_splits, seed=seed)
        log.info("protocol %-12s -> %d folds", proto.name, len(proto.folds))
        out.append(proto)
    return out


# --------------------------------------------------------------------------
# Leakage audit
# --------------------------------------------------------------------------

def audit_fold(df: pd.DataFrame, fold: Fold) -> dict:
    """
    Measure what actually leaks across one fold boundary.

    This is the check every earlier attempt in this tree skipped: a split is only
    as strict as its *measured* overlap, not as its name.
    """
    tr, te = df.iloc[fold.train_idx], df.iloc[fold.test_idx]

    def overlap(col: str) -> float:
        if col not in df.columns:
            return float("nan")
        seen = set(tr[col].dropna())
        vals = te[col].dropna()
        if not len(vals):
            return float("nan")
        return round(float(vals.isin(seen).mean()), 4)

    return {
        "fold": fold.name,
        "n_train": len(tr),
        "n_test": len(te),
        "test_pos_rate": round(float(te["label"].mean()), 4) if len(te) else None,
        "frac_test_smiles_in_train": overlap("smiles_canonical"),
        "frac_test_scaffold_in_train": overlap("scaffold"),
        "frac_test_warhead_in_train": overlap("warhead_scaffold"),
        "frac_test_target_in_train": overlap("target_uniprot"),
        "frac_test_cellline_in_train": overlap("cell_line"),
        "frac_test_doi_in_train": overlap("doi"),
    }


def audit_protocols(df: pd.DataFrame, protocols: list[Protocol]) -> pd.DataFrame:
    rows = []
    for proto in protocols:
        for fold in proto.folds:
            row = audit_fold(df, fold)
            row["protocol"] = proto.name
            rows.append(row)
    cols = ["protocol", "fold", "n_train", "n_test", "test_pos_rate",
            "frac_test_smiles_in_train", "frac_test_scaffold_in_train",
            "frac_test_warhead_in_train", "frac_test_target_in_train",
            "frac_test_cellline_in_train", "frac_test_doi_in_train"]
    return pd.DataFrame(rows)[cols]


def main(argv: list[str] | None = None) -> int:
    import argparse
    import json
    import sys
    from pathlib import Path

    ap = argparse.ArgumentParser(description="Build and audit the split protocols.")
    ap.add_argument("--data", default="data/curated.csv")
    ap.add_argument("--protocols", nargs="*", default=None)
    ap.add_argument("--n-splits", type=int, default=5)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out", default="reports/split_audit.csv")
    args = ap.parse_args(argv)

    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s",
                        stream=sys.stdout)

    df = pd.read_csv(args.data, low_memory=False)
    log.info("loaded %d rows from %s", len(df), args.data)

    protos = build_protocols(df, args.protocols, args.n_splits, args.seed)
    audit = audit_protocols(df, protos)

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    audit.to_csv(out, index=False)
    log.info("wrote %s", out)

    print()
    summary = audit.groupby("protocol")[[
        "frac_test_smiles_in_train", "frac_test_scaffold_in_train",
        "frac_test_warhead_in_train", "frac_test_target_in_train",
        "frac_test_doi_in_train",
    ]].mean().round(3)
    print("Mean fraction of test rows whose <X> was already seen in train:")
    print(summary.to_string())
    print()
    print(json.dumps({p.name: len(p.folds) for p in protos}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
