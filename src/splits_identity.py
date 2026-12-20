"""
splits_identity.py -- target holdout graded by sequence identity to train.

Companion to ``splits.py``; merge ``protocol_identity`` into ``PROTOCOLS`` there.

Why this and not ``protocol_target``
-------------------------------------
``protocol_target`` answers one binary question: is the target protein in train
or not? That is already the right question, but it hides an enormous spread. A
"held-out" kinase that is 95% identical to three kinases in the training set is
not held out in any sense a medicinal chemist would accept; a held-out protein
with 30% identity to anything seen is a genuinely new problem. Collapsing both
into a single number is how a 0.66 target-unseen AUROC gets quoted as if it
described the hard case.

The SE(3)-PROTACs release (github.com/drugparadigm/SE3-protacs) ships its test
rows pre-binned this way -- ``piden_bin`` in ``data/1979_samples.csv``, with bins
90-100 / 60-90 / 25-60 -- and that is the protocol this function reproduces, so
the two benchmarks can be read against each other. Each bin becomes its own fold
sharing the same training rows, which keeps the benchmark loop's per-fold metrics
directly interpretable as per-identity-bin metrics.

Identity source
---------------
Sequence identity is a measured quantity, never a guess. In order:

  1. ``identity_fn(seq_a, seq_b) -> percent`` if you pass one (e.g. a wrapper
     around MMseqs2 or BLAST, which is what the SE(3)-PROTACs authors used).
  2. Biopython's ``Bio.Align.PairwiseAligner`` (global, BLOSUM62) if installed.
  3. A precomputed per-row column (``piden_col``), e.g. the ``piden`` that
     ``1979_samples.csv`` already carries.

If none of those is available the function raises rather than substituting a
k-mer proxy: calling something "sequence identity" when it is not is exactly the
sort of quiet substitution this benchmark exists to avoid.

Caveat on option 2, which matters for any number that goes in a paper: Biopython's
global aligner reports an identity for *every* pair, and two unrelated proteins
typically score 15-25% ("the twilight zone"). A homology search like MMseqs2
instead reports no hit at all below its threshold. So the Biopython path will put
rows in `25-60` that MMseqs2 would put in `no-hit`, which makes the hardest bin
look smaller and easier than it is. Use it for development; pass an MMseqs2- or
BLAST-backed `identity_fn` for anything published, and record which was used --
the protocol description string carries the source for exactly that reason.
"""

from __future__ import annotations

import logging
from typing import Callable, Sequence

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold

try:  # when merged into src/ this is a plain sibling import
    from splits import Fold, Protocol, _group_series
except ImportError:  # pragma: no cover - package-style import
    from .splits import Fold, Protocol, _group_series  # type: ignore

log = logging.getLogger("splits_identity")

# The SE(3)-PROTACs bins, as (low, high] percent identity to the nearest training
# target. Anything below the lowest bound lands in `<25` -- the genuinely novel
# fold, and the one everybody's headline number quietly excludes.
DEFAULT_BINS: tuple[tuple[float, float], ...] = ((90.0, 100.0), (60.0, 90.0), (25.0, 60.0))

# "No alignment was reported above the search threshold." Not the same thing as
# "identity was never measured": the first is evidence of novelty, the second is
# absence of evidence, and conflating them is how an easy fold gets filed under
# the hard one. UNMEASURED folds are never emitted.
UNMATCHED_BIN = "no-hit"
UNMEASURED_BIN = "__unmeasured__"


# --------------------------------------------------------------------------
# Identity measurement
# --------------------------------------------------------------------------

def _biopython_identity_fn() -> Callable[[str, str], float] | None:
    try:
        from Bio import Align
        from Bio.Align import substitution_matrices
    except Exception:
        return None
    aligner = Align.PairwiseAligner()
    aligner.mode = "global"
    aligner.substitution_matrix = substitution_matrices.load("BLOSUM62")
    aligner.open_gap_score = -11
    aligner.extend_gap_score = -1

    def ident(a: str, b: str) -> float:
        try:
            aln = aligner.align(a, b)[0]
        except Exception:
            return 0.0
        sa, sb = aln[0], aln[1]
        matches = sum(1 for x, y in zip(sa, sb) if x == y and x != "-")
        denom = min(len(a), len(b))
        return 100.0 * matches / denom if denom else 0.0

    return ident


def _max_identity_to_train(test_seqs: Sequence[str], train_seqs: Sequence[str],
                           identity_fn: Callable[[str, str], float],
                           cache: dict) -> dict[str, float]:
    """Best percent identity of each test sequence against any training sequence."""
    out: dict[str, float] = {}
    for ts in test_seqs:
        best = 0.0
        for rs in train_seqs:
            key = (ts, rs) if ts <= rs else (rs, ts)
            val = cache.get(key)
            if val is None:
                val = float(identity_fn(ts, rs))
                cache[key] = val
            if val > best:
                best = val
        out[ts] = best
    return out


def _bin_label(pct: float, bins: Sequence[tuple[float, float]]) -> str:
    for lo, hi in bins:
        if lo < pct <= hi or (pct == lo and lo == min(b[0] for b in bins)):
            return f"{int(lo)}-{int(hi)}"
    # highest bin is inclusive at the top; anything above it still belongs there
    top = max(bins, key=lambda b: b[1])
    if pct > top[1]:
        return f"{int(top[0])}-{int(top[1])}"
    return UNMATCHED_BIN


# --------------------------------------------------------------------------
# Protocol
# --------------------------------------------------------------------------

def _unusable(labels: pd.Series) -> str | None:
    """
    Why a bin cannot be scored, or None if it can.

    Binary labels need both classes; a continuous target needs some variance.
    Deciding this from the dtype rather than hard-coding the binary case is what
    lets this protocol be reused unchanged for pDC50 / Dmax regression, where
    "only one class present" is not a meaningful complaint.
    """
    vals = pd.to_numeric(labels, errors="coerce").dropna()
    if vals.empty:
        return "no usable labels"
    binary = set(vals.unique()) <= {0.0, 1.0}
    if binary:
        return "single class" if vals.nunique() < 2 else None
    return "zero variance" if float(vals.std()) == 0.0 else None



def protocol_identity(
    df: pd.DataFrame,
    n_splits: int = 5,
    *,
    group_col: str = "target_uniprot",
    sequence_col: str = "target_sequence",
    piden_col: str | None = "piden",
    identity_fn: Callable[[str, str], float] | None = None,
    bins: Sequence[tuple[float, float]] = DEFAULT_BINS,
    min_bin_rows: int = 10,
    include_pooled_fold: bool = True,
    **_,
) -> Protocol:
    """
    Target-disjoint folds, each split further by identity of the held-out target
    to the nearest training target.

    Returns the same shape as every protocol in ``splits.py``. For each outer
    GroupKFold fold the emitted folds are:

      ``identity_fold{k}_all``     every held-out row (equals ``protocol_target``)
      ``identity_fold{k}_90-100``  held-out rows whose target is 90-100% identical
                                   to something in train
      ``identity_fold{k}_60-90``   ... and so on, one fold per bin
      ``identity_fold{k}_<25``     no training target above the lowest bound

    Bins with fewer than ``min_bin_rows`` rows, or with a single class, are
    dropped: an AUROC over six rows is noise with a decimal point on it.
    """
    if group_col not in df.columns:
        log.warning("identity protocol: no %s column, skipping", group_col)
        return Protocol("identity", [], f"skipped -- no {group_col} column")

    have_seq = sequence_col in df.columns and df[sequence_col].notna().any()
    fn = identity_fn or (_biopython_identity_fn() if have_seq else None)
    use_precomputed = fn is None and piden_col is not None and piden_col in df.columns

    if fn is None and not use_precomputed:
        raise RuntimeError(
            "protocol_identity needs a way to measure sequence identity: pass "
            "identity_fn=..., install biopython, or supply a precomputed "
            f"{piden_col!r} column. Refusing to substitute a proxy."
        )
    source = ("identity_fn" if identity_fn else
              "biopython-global-blosum62" if fn else
              f"precomputed:{piden_col}")
    log.info("identity protocol: identity source = %s", source)

    groups = _group_series(df, group_col)
    n_groups = groups.nunique()
    if n_groups < n_splits:
        log.warning("identity: only %d target groups for %d folds -- reducing",
                    n_groups, n_splits)
        n_splits = max(2, n_groups)

    cache: dict = {}
    folds: list[Fold] = []
    splitter = GroupKFold(n_splits=n_splits)
    for k, (tr, te) in enumerate(splitter.split(df, df["label"], groups)):
        if include_pooled_fold:
            folds.append(Fold(f"identity_fold{k}_all", tr, te,
                              f"disjoint on {group_col}; all identity bins pooled"))

        test_df = df.iloc[te]
        if fn is not None:
            train_seqs = sorted(set(df.iloc[tr][sequence_col].dropna()))
            test_seqs = sorted(set(test_df[sequence_col].dropna()))
            best = _max_identity_to_train(test_seqs, train_seqs, fn, cache)
            pct = test_df[sequence_col].map(best)
        else:
            # Precomputed column: already "identity to the nearest training
            # target" in the upstream release. It was computed against *their*
            # training set, so it only describes this fold if the fold matches.
            pct = pd.to_numeric(test_df[piden_col], errors="coerce")

        # A missing identity means different things depending on where it came
        # from. Measured here -> no alignment found -> genuinely novel. Read from
        # somebody else's precomputed column -> simply not computed for this row,
        # and silently filing it under the hardest bin would flatter us.
        missing_label = UNMATCHED_BIN if fn is not None else UNMEASURED_BIN
        labels = pct.map(lambda v: _bin_label(float(v), bins)
                         if pd.notna(v) else missing_label)
        n_missing = int((labels == missing_label).sum())
        if n_missing and missing_label is UNMEASURED_BIN:
            log.warning("identity fold%d: %d test rows have no %s value and are "
                        "excluded from every bin -- a precomputed identity column "
                        "only describes the split it was computed for",
                        k, n_missing, piden_col)

        for bin_name in [f"{int(lo)}-{int(hi)}" for lo, hi in bins] + [UNMATCHED_BIN]:
            mask = (labels == bin_name).to_numpy()
            sub = te[mask]
            if len(sub) < min_bin_rows:
                log.info("identity fold%d bin %s: %d rows (<%d), dropped",
                         k, bin_name, len(sub), min_bin_rows)
                continue
            reason = _unusable(df.iloc[sub]["label"])
            if reason:
                log.info("identity fold%d bin %s: %s, dropped", k, bin_name, reason)
                continue
            folds.append(Fold(
                name=f"identity_fold{k}_{bin_name}",
                train_idx=tr, test_idx=sub,
                note=(f"disjoint on {group_col}; held-out target {bin_name}% "
                      f"identical to nearest training target (source: {source})"),
            ))

    return Protocol(
        "identity", folds,
        "Target-disjoint, graded by sequence identity of the held-out target to "
        f"the nearest training target (bins: {[f'{int(l)}-{int(h)}' for l, h in bins]}"
        f" plus {UNMATCHED_BIN}; identity source: {source}).",
    )


def _resolve_blank_bins(df: pd.DataFrame, te: np.ndarray, bin_col: str,
                        target_col: str) -> pd.Series:
    """
    Fill a blank identity bin from the same target's other rows; never from novelty.

    Identity is a property of the TARGET, not of the row, so if a release measured
    identity for one row of a target it has measured it for all of them. A blank is
    then a gap in the release's bookkeeping, and the target's own measured bin is the
    correct value -- not ``no-hit``, which would assert the opposite of the truth.

    Only a blank whose target has no measured bin anywhere is genuinely unknown, and
    that is ``UNMEASURED_BIN``: absence of evidence, filed as such and never emitted.
    """
    sub = df.iloc[te]
    bins = sub[bin_col].astype("string")
    if target_col not in sub.columns:
        log.warning("identity_fixed: no %s column; cannot resolve blank bins by "
                    "target, filing %d blank rows as unmeasured",
                    target_col, int(bins.isna().sum()))
        return bins.fillna(UNMEASURED_BIN).astype(str)

    # One measured bin per target, where the release provides one.
    known = (sub.loc[bins.notna(), [target_col]]
             .assign(_bin=bins[bins.notna()].to_numpy())
             .groupby(target_col)["_bin"].agg(lambda s: s.mode().iloc[0]))

    blank = bins.isna()
    if blank.any():
        inherited = sub.loc[blank, target_col].map(known)
        n_inherited = int(inherited.notna().sum())
        if n_inherited:
            log.warning("identity_fixed: %d blank-bin rows inherited their target's "
                        "measured bin (%s) instead of being filed as novel",
                        n_inherited,
                        ", ".join(f"{k}={v}" for k, v in
                                  inherited.dropna().value_counts().items()))
        bins = bins.where(~blank, inherited)

    return bins.fillna(UNMEASURED_BIN).astype(str)


def protocol_identity_fixed(
    df: pd.DataFrame,
    *,
    split_col: str = "split",
    bin_col: str = "piden_bin",
    test_value: str = "test",
    train_values: Sequence[str] = ("train",),
    min_bin_rows: int = 10,
    target_col: str = "uniprot",
    **_,
) -> Protocol:
    """
    The same breakdown over a split that someone else already fixed.

    A blank ``bin_col`` is NOT read as "no alignment found". In the release this
    exists for, that reading is demonstrably wrong: of the 19 cold-target test rows
    with a blank bin, 18 belong to P51531 and P51532 -- the very targets that make up
    the ``60-90`` and ``90-100`` bins, at about 90% identity. Filing them under
    ``no-hit`` manufactures a "most novel" fold out of the easiest rows in the set and
    inverts what the reported number means.

    So a blank bin is resolved from the same target's other rows where the release
    measured them, and is otherwise ``UNMEASURED_BIN``, which is never emitted as a
    fold. Absence of a measurement is not evidence of novelty.

    Use this for an external release that ships its own ``split`` and identity-bin
    columns -- ``SE3-protacs/data/1979_samples.csv`` is the case this exists for --
    so our model and theirs are scored on byte-identical train and test rows.
    """
    for col in (split_col, bin_col):
        if col not in df.columns:
            log.warning("identity_fixed: no %s column, skipping", col)
            return Protocol("identity_fixed", [], f"skipped -- no {col} column")

    tr = np.flatnonzero(df[split_col].isin(list(train_values)).to_numpy())
    te = np.flatnonzero((df[split_col] == test_value).to_numpy())
    folds = [Fold("identity_fixed_all", tr, te,
                  f"{split_col}=={test_value} as published; all bins pooled")]

    bins = _resolve_blank_bins(df, te, bin_col, target_col)
    for bin_name, idx in bins.groupby(bins).groups.items():
        if bin_name == UNMEASURED_BIN:
            log.warning("identity_fixed: %d rows have no identity measurement and no "
                        "other row for their target; not emitted as a fold",
                        len(idx))
            continue
        sub = np.asarray([df.index.get_loc(i) for i in idx])
        reason = (f"{len(sub)} rows (<{min_bin_rows})" if len(sub) < min_bin_rows
                  else _unusable(df.iloc[sub]["label"]))
        if reason:
            log.info("identity_fixed bin %s: %s, dropped", bin_name, reason)
            continue
        folds.append(Fold(f"identity_fixed_{bin_name}", tr, sub,
                          f"published split; {bin_col}=={bin_name}"))
    return Protocol("identity_fixed", folds,
                    f"Externally published split, broken down by {bin_col}.")
