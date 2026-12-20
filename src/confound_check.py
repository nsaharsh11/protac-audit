"""Within-target control for the identical-compound decomposition (§6.4, §8.3).

The decomposition in §6.4 compares two populations of rows: those whose compound
also appears in the fold's training set, and those whose compound does not. Pooled
across targets, that comparison mixes compound novelty with target difficulty,
because the two populations are unevenly distributed over targets.

This script runs the control that exposed the confound. It restricts to targets
holding at least `--min-rows` of BOTH kinds of row, so that target identity is held
fixed, and recomputes the gap within each. It also tests two secondary confounds:
whether identical-compound targets differ in training-set size, and whether they
differ in label spread (a wider spread makes a high rank correlation easier).

This is a diagnostic, not the paper's evidence. What settles the causal question is
the controlled removal experiment in src/doublecold.py (§6.5); this script only
establishes that the POOLED comparison cannot settle it. Both conclusions can hold
at once, and §6.4 says so.

Usage:
  python -m src.confound_check [--min-rows 5] [--out reports/confound_check.json]
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import mannwhitneyu, spearmanr

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_ROWS = ROOT / "reports" / "applicability_rows.csv"
DEFAULT_OUT = ROOT / "reports" / "confound_check.json"

# Fingerprint-identical. Note this is Morgan-identity, which is marginally looser
# than canonical-SMILES identity: 378 rows here against 374 by SMILES, because a
# few distinct SMILES collide on a 2048-bit folded fingerprint. src/doublecold.py
# keys on SMILES, so its removal set is the 374.
IDENTICAL_AT = 0.99999


def _load(rows_path: Path) -> pd.DataFrame:
    df = pd.read_csv(rows_path)
    df = df[df["censoring"].eq("exact") & df["pdc50"].notna()].copy()
    df["identical"] = df["nn_sim"] >= IDENTICAL_AT
    return df


def within_target(df: pd.DataFrame, pred_col: str, min_rows: int) -> pd.DataFrame:
    """Per-target gap, restricted to targets holding both kinds of row."""
    out = []
    for target, g in df.groupby("target_uniprot"):
        ident, novel = g[g["identical"]], g[~g["identical"]]
        if (
            len(ident) >= min_rows
            and len(novel) >= min_rows
            and ident["pdc50"].nunique() > 1
            and novel["pdc50"].nunique() > 1
        ):
            out.append(
                {
                    "target_uniprot": target,
                    "n_identical": len(ident),
                    "n_novel": len(novel),
                    "rho_identical": spearmanr(ident["pdc50"], ident[pred_col]).statistic,
                    "rho_novel": spearmanr(novel["pdc50"], novel[pred_col]).statistic,
                }
            )
    w = pd.DataFrame(out)
    if len(w):
        w["delta"] = w["rho_identical"] - w["rho_novel"]
    return w


def pooled_gap(df: pd.DataFrame, pred_col: str) -> dict:
    """The §6.4 comparison: pooled within-target-centred Spearman per population."""
    res = {}
    for name, mask in [("identical", df["identical"]), ("novel", ~df["identical"])]:
        g = df[mask].copy()
        g["y"] = g["pdc50"] - g.groupby("target_uniprot")["pdc50"].transform("mean")
        g["p"] = g[pred_col] - g.groupby("target_uniprot")[pred_col].transform("mean")
        res[name] = {"n": int(len(g)), "rho": float(spearmanr(g["y"], g["p"]).statistic)}
    res["gap"] = res["identical"]["rho"] - res["novel"]["rho"]
    return res


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--rows", type=Path, default=DEFAULT_ROWS)
    ap.add_argument("--min-rows", type=int, default=5)
    ap.add_argument("--pred-col", default="pred_aft_censored")
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT)
    args = ap.parse_args()

    df = _load(args.rows)
    report: dict = {
        "source": str(args.rows.relative_to(ROOT)),
        "pred_col": args.pred_col,
        "min_rows_each_kind": args.min_rows,
        "identical_threshold": IDENTICAL_AT,
        "n_rows": int(len(df)),
        "n_identical": int(df["identical"].sum()),
    }

    report["pooled"] = pooled_gap(df, args.pred_col)
    print(
        f"pooled gap (the §6.4 comparison): "
        f"identical {report['pooled']['identical']['rho']:.3f} "
        f"(n={report['pooled']['identical']['n']}) vs "
        f"novel {report['pooled']['novel']['rho']:.3f} "
        f"(n={report['pooled']['novel']['n']}) "
        f"-> gap {report['pooled']['gap']:+.3f}"
    )

    w = within_target(df, args.pred_col, args.min_rows)
    if len(w):
        report["within_target"] = {
            "n_targets": int(len(w)),
            "mean_rho_identical": float(w["rho_identical"].mean()),
            "mean_rho_novel": float(w["rho_novel"].mean()),
            "mean_delta": float(w["delta"].mean()),
            "n_delta_positive": int((w["delta"] > 0).sum()),
            "per_target": w.round(4).to_dict("records"),
        }
        print(
            f"within-target control: {len(w)} targets hold >={args.min_rows} of both; "
            f"identical {w['rho_identical'].mean():.3f} vs novel {w['rho_novel'].mean():.3f} "
            f"-> gap {w['delta'].mean():+.3f}, positive in "
            f"{int((w['delta'] > 0).sum())} of {len(w)}"
        )
    else:
        report["within_target"] = None
        print(f"within-target control: no target holds >={args.min_rows} of both kinds")

    # Secondary confound 1: do the two groups of targets differ in corpus size?
    per = df.groupby("target_uniprot").agg(
        n_rows=("pdc50", "size"), frac_identical=("identical", "mean")
    )
    hi = per[per["frac_identical"] > 0.5]
    lo = per[per["frac_identical"] == 0.0]
    size = {
        "n_targets_majority_identical": int(len(hi)),
        "n_targets_no_identical": int(len(lo)),
        "median_rows_majority_identical": float(hi["n_rows"].median()) if len(hi) else None,
        "median_rows_no_identical": float(lo["n_rows"].median()) if len(lo) else None,
    }
    if len(hi) >= 3 and len(lo) >= 3:
        size["mannwhitney_p"] = float(mannwhitneyu(hi["n_rows"], lo["n_rows"]).pvalue)
    report["target_size_confound"] = size
    if "mannwhitney_p" in size:
        print(f"target-size confound: Mann-Whitney p = {size['mannwhitney_p']:.3f}")

    # Secondary confound 2: label spread, which bounds attainable rank correlation.
    report["label_spread"] = {
        "sd_identical": float(df.loc[df["identical"], "pdc50"].std()),
        "sd_novel": float(df.loc[~df["identical"], "pdc50"].std()),
    }
    print(
        f"label spread: identical sd={report['label_spread']['sd_identical']:.3f} "
        f"vs novel sd={report['label_spread']['sd_novel']:.3f}"
    )

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"wrote {args.out.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
