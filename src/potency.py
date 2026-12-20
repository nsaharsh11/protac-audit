"""
potency.py -- continuous degradation-potency targets, with censoring handled properly.

The argument
------------
Binary PROTAC activity prediction has hit a reproducibility ceiling: Klamt et al.
(arXiv 2605.11764) show eight published predictors and ESM-2 at every size from 8M to
3B all land at 0.656-0.691 LOTO AUROC, and estimate an inter-laboratory floor of
0.668-0.678. Architecture is not the bottleneck; the label is.

Part of why the field binarises is that potency readouts are often *qualified*:
PROTAC-DB records values like ">100 nM" when a compound failed to reach 50%
degradation at the top dose tested. A threshold rule absorbs those neatly, so
binarising looks like the path of least resistance.

But ">100 nM" is not missing data. It is a **right-censored observation**: the true
DC50 exists and is known to be at least 100 nM. Survival analysis has handled exactly
this shape of data for fifty years. Discarding those rows throws away real
information and biases the remainder toward potent compounds; forcing them to a point
value invents precision that was never measured.

This module therefore emits, for each row:

  * `dc50_lower`, `dc50_upper` -- interval bounds in nM, the form an accelerated
    failure time (AFT) model consumes directly. Exact: lower == upper. Right-censored:
    upper = inf. Left-censored: lower = 0.
  * `pdc50` -- the point estimate where one exists, for conventional regression and
    for direct comparison with published Spearman values.
  * `censoring` -- "exact" / "right" / "left", so every analysis can state how much of
    it rests on censored rows.

Physical validity is enforced here too. The raw data contains DC50 = 0 (impossible;
-log10(0) is infinite) and Dmax up to 2000% (impossible; a compound cannot degrade
more than all of its target). Those are recorded as invalid rather than silently
clipped into plausibility.
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

import numpy as np
import pandas as pd

log = logging.getLogger("potency")

# A DC50 below this is not a measurement. Sub-picomolar degradation is not physical in
# a cellular assay, and values at or near zero are data-entry artefacts.
MIN_PLAUSIBLE_DC50_NM = 1e-3
# Assays occasionally report above the top dose; beyond this the value is a unit error.
MAX_PLAUSIBLE_DC50_NM = 1e6


def dc50_to_pdc50(dc50_nm: float) -> float:
    """
    pDC50 = -log10(DC50 in molar). DC50 is supplied in nM, hence the 9.

    Higher pDC50 means more potent. 1 nM -> 9.0, 100 nM -> 7.0, 1 uM -> 6.0.
    """
    return 9.0 - float(np.log10(dc50_nm))


def build_potency_targets(df: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Attach continuous potency columns and return a data-quality report."""
    out = df.copy()
    n = len(out)

    dc50 = pd.to_numeric(out.get("dc50_nm"), errors="coerce")
    qual = out.get("dc50_qualifier")
    if qual is None:
        qual = pd.Series([None] * n, index=out.index)
    qual = qual.astype("string")

    # ---- physical validity -------------------------------------------------
    implausible_low = dc50.notna() & (dc50 < MIN_PLAUSIBLE_DC50_NM)
    implausible_high = dc50.notna() & (dc50 > MAX_PLAUSIBLE_DC50_NM)
    invalid_dc50 = implausible_low | implausible_high
    if invalid_dc50.any():
        log.warning("%d DC50 values outside [%g, %g] nM marked invalid "
                    "(%d at/near zero, %d above the plausible ceiling)",
                    int(invalid_dc50.sum()), MIN_PLAUSIBLE_DC50_NM, MAX_PLAUSIBLE_DC50_NM,
                    int(implausible_low.sum()), int(implausible_high.sum()))
    dc50 = dc50.where(~invalid_dc50)

    # ---- censoring ---------------------------------------------------------
    # ">100 nM": the true DC50 is at least 100 -> right-censored, upper bound infinite.
    # "<5 nM":   the true DC50 is at most 5    -> left-censored, lower bound zero.
    # "~5.6":    an approximation, treated as exact; the imprecision is smaller than
    #            the 3.7-fold median inter-laboratory spread reported for this data.
    # Comparing a nullable string column yields a nullable boolean, whose NA makes
    # np.where ambiguous. Collapse to plain bool arrays: a missing qualifier means
    # "not qualified", which is exactly an exact measurement.
    has_dc50 = dc50.notna().to_numpy(dtype=bool)
    right = has_dc50 & (qual == ">").fillna(False).to_numpy(dtype=bool)
    left = has_dc50 & (qual == "<").fillna(False).to_numpy(dtype=bool)
    exact = has_dc50 & ~right & ~left

    out["dc50_lower"] = np.where(right, dc50, np.where(left, 0.0, dc50))
    out["dc50_upper"] = np.where(right, np.inf, dc50)
    out.loc[~has_dc50, ["dc50_lower", "dc50_upper"]] = np.nan

    out["censoring"] = pd.Series(
        np.select([right, left, exact], ["right", "left", "exact"], default=None),
        index=out.index, dtype="string",
    )

    # Point estimate only where the measurement is exact. A censored row has no
    # defensible point value, and inventing one is how censoring becomes bias.
    out["pdc50"] = np.where(exact, dc50.map(
        lambda v: dc50_to_pdc50(v) if pd.notna(v) else np.nan), np.nan)
    # Bound in pDC50 space, for models that prefer the log scale. Note the flip:
    # a lower bound on DC50 is an UPPER bound on pDC50.
    with np.errstate(divide="ignore", invalid="ignore"):
        out["pdc50_upper_bound"] = np.where(right, dc50.map(
            lambda v: dc50_to_pdc50(v) if pd.notna(v) else np.nan), np.nan)
        out["pdc50_lower_bound"] = np.where(left, dc50.map(
            lambda v: dc50_to_pdc50(v) if pd.notna(v) else np.nan), np.nan)

    # ---- Dmax --------------------------------------------------------------
    dmax = pd.to_numeric(out.get("dmax_pct"), errors="coerce")
    dmax_impossible = dmax.notna() & ((dmax < 0) | (dmax > 100))
    if dmax_impossible.any():
        log.warning("%d Dmax values outside [0, 100]%% marked invalid (max seen %.0f%%)",
                    int(dmax_impossible.sum()), float(dmax.max()))
    out["dmax_frac"] = (dmax.where(~dmax_impossible) / 100.0)

    # ---- report ------------------------------------------------------------
    report = {
        "n_rows": int(n),
        "dc50": {
            "n_usable": int(dc50.notna().sum()),
            "n_invalid_dropped": int(invalid_dc50.sum()),
            "n_exact": int(exact.sum()),
            "n_right_censored": int(right.sum()),
            "n_left_censored": int(left.sum()),
            "censored_fraction_of_usable": round(
                float((right.sum() + left.sum()) / max(dc50.notna().sum(), 1)), 4),
        },
        "pdc50": {
            "n": int(out["pdc50"].notna().sum()),
            "min": _round(out["pdc50"].min()),
            "median": _round(out["pdc50"].median()),
            "max": _round(out["pdc50"].max()),
            "std": _round(out["pdc50"].std()),
        },
        "dmax": {
            "n_usable": int(out["dmax_frac"].notna().sum()),
            "n_impossible_dropped": int(dmax_impossible.sum()),
            "median": _round(out["dmax_frac"].median()),
        },
        "both_pdc50_and_dmax": int((out["pdc50"].notna() & out["dmax_frac"].notna()).sum()),
        "note": (
            "Censored rows carry interval bounds and no point estimate. Any model or "
            "metric restricted to `pdc50` silently drops "
            f"{int(right.sum() + left.sum())} censored rows and biases the remainder "
            "toward potent compounds."
        ),
    }
    return out, report


def _round(value, digits: int = 4):
    return None if value is None or pd.isna(value) else round(float(value), digits)


def regression_frame(df: pd.DataFrame, target: str = "pdc50",
                     include_censored: bool = True) -> pd.DataFrame:
    """
    Rows usable for a potency model.

    `include_censored=True` keeps censored rows (they carry bounds and are usable by an
    AFT or interval model). `False` reproduces the conventional point-estimate-only
    setup, which is what published Spearman figures are computed on -- so the two are
    directly comparable, and the difference between them is the thing this work is
    actually measuring.
    """
    if target == "pdc50":
        if include_censored:
            mask = df["dc50_lower"].notna() | df["dc50_upper"].notna()
        else:
            mask = df["pdc50"].notna()
    elif target == "dmax":
        mask = df["dmax_frac"].notna()
    else:
        raise ValueError(f"unknown target {target!r}; use 'pdc50' or 'dmax'")
    return df[mask].reset_index(drop=True)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", default="data/dataset.csv")
    ap.add_argument("--out", default="data/dataset_potency.csv")
    ap.add_argument("--report", default="reports/potency_report.json")
    args = ap.parse_args(argv)

    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s",
                        stream=sys.stdout)

    df = pd.read_csv(args.data, low_memory=False)
    log.info("loaded %d rows from %s", len(df), args.data)

    out, report = build_potency_targets(df)

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(args.out, index=False)
    Path(args.report).parent.mkdir(parents=True, exist_ok=True)
    Path(args.report).write_text(json.dumps(report, indent=2), encoding="utf-8")

    log.info("wrote %s and %s", args.out, args.report)
    print()
    print(json.dumps(report, indent=2))

    usable = regression_frame(out, "pdc50", include_censored=True)
    point_only = regression_frame(out, "pdc50", include_censored=False)
    print()
    print(f"pDC50 modelling set : {len(usable)} rows with censoring, "
          f"{len(point_only)} point-estimate only "
          f"({len(usable) - len(point_only)} rows recovered by handling censoring)")
    print(f"Dmax modelling set  : {len(regression_frame(out, 'dmax'))} rows")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
