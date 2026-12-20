#!/usr/bin/env python3
"""
cellline_report.py -- build the cell-line expression layer and audit it.

Usage (from the repo root)::

    python src/cellline_report.py --annotate --report
    python src/cellline_report.py --hypothesis

``--annotate``   writes ``data/curated_cellexpr.csv`` (curated.csv + 6 columns)
``--report``     writes ``reports/cellline_match_report.json``
``--hypothesis`` writes ``reports/CELLLINE_HYPOTHESIS.md``

``curated.csv`` is never overwritten.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import celllines as cl  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
CURATED = ROOT / "data" / "curated.csv"
OUT_CSV = ROOT / "data" / "curated_cellexpr.csv"
REPORTS = ROOT / "reports"
MATCH_REPORT = REPORTS / "cellline_match_report.json"
HYPOTHESIS_MD = REPORTS / "CELLLINE_HYPOTHESIS.md"


# --------------------------------------------------------------------------

def build(verbose: bool = True) -> pd.DataFrame:
    df = pd.read_csv(CURATED, low_memory=False)
    ann = cl.annotate(df, verbose=verbose)
    return ann


def write_annotated(ann: pd.DataFrame) -> None:
    OUT_CSV.parent.mkdir(parents=True, exist_ok=True)
    ann.to_csv(OUT_CSV, index=False)
    print(f"wrote {OUT_CSV}  ({len(ann)} rows, {ann.shape[1]} cols)")


# --------------------------------------------------------------------------

def match_report(ann: pd.DataFrame) -> dict:
    models = cl.load_model_metadata()
    index = cl.build_cell_line_index(models)
    model_name = dict(zip(models["ModelID"], models["StrippedCellLineName"]))
    expr_models = set(cl.load_expression(genes=["CRBN"]).index)

    raw = ann["cell_line"].fillna("")
    named = raw[raw.astype(bool)]
    counts = Counter(named)

    matched, unmatched = {}, {}
    for name, n in counts.items():
        token = cl.normalise_cell_line(name)
        mid = index.get(token) if token else None
        entry = {"raw": name, "normalised": token, "n_rows": int(n)}
        if mid:
            entry["depmap_id"] = mid
            entry["depmap_name"] = model_name.get(mid)
            entry["has_expression"] = bool(mid in expr_models)
            matched[name] = entry
        else:
            if not token:
                reason = "no parseable cell-line name"
            elif token in cl.NOT_A_CELL_LINE:
                reason = "not a cell line (tissue / primary culture / disease label)"
            elif token in cl.NON_HUMAN_LINES:
                reason = "non-human line; DepMap Public is human-only"
            elif token in cl.ENGINEERED_REPORTER_LINES:
                reason = ("engineered/reporter line with no DepMap model "
                          "(HEK293 family, SRD-15, etc.)")
            else:
                reason = "no DepMap Public 24Q2 model with this name"
            entry["reason"] = reason
            unmatched[name] = entry

    n_rows_matched = sum(e["n_rows"] for e in matched.values())
    n_rows_unmatched = sum(e["n_rows"] for e in unmatched.values())
    with_expr = {k: v for k, v in matched.items() if v["has_expression"]}

    e3_counts = ann["e3_ligase"].fillna("").value_counts().to_dict()
    e3_genes = {
        lab: (cl.E3_GENE_MAP.get(str(lab).upper()) or [None])[0]
        for lab in e3_counts
    }

    reasons = Counter(e["reason"] for e in unmatched.values())
    rep = {
        "depmap_release": "DepMap Public 24Q2 (figshare 25880521)",
        "expression_matrix": cl.EXPRESSION_FILE,
        "expression_units": "log2(TPM+1), protein-coding genes",
        "n_rows_total": int(len(ann)),
        "cell_lines": {
            "n_distinct_named": len(counts),
            "n_matched_to_depmap": len(matched),
            "n_matched_with_expression": len(with_expr),
            "n_unmatched": len(unmatched),
            "match_rate_cell_lines": round(len(matched) / max(len(counts), 1), 4),
            "match_rate_cell_lines_with_expression":
                round(len(with_expr) / max(len(counts), 1), 4),
        },
        "rows": {
            "n_rows_with_cell_line": int(len(named)),
            "n_rows_without_cell_line": int(len(ann) - len(named)),
            "n_rows_matched_cell_line": int(n_rows_matched),
            "n_rows_unmatched_cell_line": int(n_rows_unmatched),
            "match_rate_rows": round(n_rows_matched / max(len(named), 1), 4),
        },
        "expression_coverage": {
            "expr_target_present": int((ann["expr_target_missing"] == 0).sum()),
            "expr_target_missing": int((ann["expr_target_missing"] == 1).sum()),
            "expr_target_coverage": round(
                float((ann["expr_target_missing"] == 0).mean()), 4),
            "expr_e3_present": int((ann["expr_e3_missing"] == 0).sum()),
            "expr_e3_missing": int((ann["expr_e3_missing"] == 1).sum()),
            "expr_e3_coverage": round(
                float((ann["expr_e3_missing"] == 0).mean()), 4),
            "both_present": int(((ann["expr_target_missing"] == 0) &
                                 (ann["expr_e3_missing"] == 0)).sum()),
        },
        "e3_gene_mapping": {str(k): e3_genes[k] for k in e3_counts},
        "e3_label_counts": {str(k): int(v) for k, v in e3_counts.items()},
        "unresolved_target_accessions": sorted(
            ann.loc[ann["target_gene"].isna() & ann["target_uniprot"].notna(),
                    "target_uniprot"].unique().tolist()),
        "unmatched_reason_counts": dict(reasons),
        "unmatched_cell_lines": sorted(unmatched.values(),
                                       key=lambda e: -e["n_rows"]),
        "matched_cell_lines": sorted(matched.values(),
                                     key=lambda e: -e["n_rows"]),
    }
    return rep


def write_match_report(rep: dict) -> None:
    REPORTS.mkdir(parents=True, exist_ok=True)
    MATCH_REPORT.write_text(json.dumps(rep, indent=2), encoding="utf-8")
    print(f"wrote {MATCH_REPORT}")
    c = rep["cell_lines"]
    print(f"  cell lines matched: {c['n_matched_to_depmap']}/{c['n_distinct_named']}"
          f" ({c['match_rate_cell_lines']:.1%}); rows "
          f"{rep['rows']['match_rate_rows']:.1%}")


# --------------------------------------------------------------------------
# hypothesis test
# --------------------------------------------------------------------------

def _fisher(table) -> tuple:
    from scipy.stats import fisher_exact, chi2_contingency
    a, b = table[0]
    c, d = table[1]
    odds, p_f = fisher_exact([[a, b], [c, d]])
    try:
        chi2, p_c, _, _ = chi2_contingency([[a, b], [c, d]], correction=False)
    except ValueError:
        chi2, p_c = float("nan"), float("nan")
    return odds, p_f, chi2, p_c


def hypothesis(ann: pd.DataFrame) -> dict:
    """Does baseline E3-ligase expression predict degradation success?"""
    from scipy.stats import mannwhitneyu, spearmanr

    out = {}
    rng = np.random.default_rng(0)

    for label, gene in (("CRBN", "CRBN"), ("VHL", "VHL")):
        sub = ann[(ann["e3_ligase"] == label) &
                  (ann["expr_e3_missing"] == 0) &
                  ann["label"].notna() &
                  ann["cell_line_depmap_id"].notna()].copy()
        res = {"gene": gene, "n_rows": int(len(sub)),
               "n_cell_lines": int(sub["cell_line_depmap_id"].nunique())}
        if len(sub) < 20:
            res["verdict"] = "too few rows to test"
            out[label] = res
            continue

        sub["label"] = sub["label"].astype(int)
        med = float(sub["expr_e3"].median())
        hi = sub["expr_e3"] > med
        a = int(((hi) & (sub["label"] == 1)).sum())
        b = int(((hi) & (sub["label"] == 0)).sum())
        c = int(((~hi) & (sub["label"] == 1)).sum())
        d = int(((~hi) & (sub["label"] == 0)).sum())
        odds, p_f, chi2, p_c = _fisher([[a, b], [c, d]])
        rate_hi = a / max(a + b, 1)
        rate_lo = c / max(c + d, 1)

        res.update({
            "expr_median_split": round(med, 4),
            "expr_min": round(float(sub["expr_e3"].min()), 4),
            "expr_max": round(float(sub["expr_e3"].max()), 4),
            "contingency": {
                "high_expr_positive": a, "high_expr_negative": b,
                "low_expr_positive": c, "low_expr_negative": d,
            },
            "positive_rate_high": round(rate_hi, 4),
            "positive_rate_low": round(rate_lo, 4),
            "risk_difference": round(rate_hi - rate_lo, 4),
            "odds_ratio": round(float(odds), 4),
            "fisher_p": float(p_f),
            "chi2": round(float(chi2), 4),
            "chi2_p": float(p_c),
        })

        # expression distribution by outcome (row level)
        pos = sub.loc[sub["label"] == 1, "expr_e3"]
        neg = sub.loc[sub["label"] == 0, "expr_e3"]
        if len(pos) > 5 and len(neg) > 5:
            u, p_u = mannwhitneyu(pos, neg, alternative="two-sided")
            n1, n2 = len(pos), len(neg)
            res["mannwhitney"] = {
                "mean_expr_positive": round(float(pos.mean()), 4),
                "mean_expr_negative": round(float(neg.mean()), 4),
                "u": float(u), "p": float(p_u),
                # rank-biserial correlation = effect size
                "rank_biserial": round(float(2 * u / (n1 * n2) - 1), 4),
            }

        # cell-line level: rows are not independent (many PROTACs per line),
        # so also correlate per-line expression with per-line positive rate.
        grp = sub.groupby("cell_line_depmap_id").agg(
            expr=("expr_e3", "first"), pos_rate=("label", "mean"),
            n=("label", "size"))
        grp = grp[grp["n"] >= 3]
        if len(grp) >= 6:
            rho, p_s = spearmanr(grp["expr"], grp["pos_rate"])
            res["cell_line_level"] = {
                "n_cell_lines_ge3_rows": int(len(grp)),
                "spearman_rho": round(float(rho), 4),
                "spearman_p": float(p_s),
            }
            # permutation test: shuffle expression across cell lines, keeping
            # the row-per-line structure, and re-score the median split.
            lines = sub["cell_line_depmap_id"].values
            line_expr = sub.groupby("cell_line_depmap_id")["expr_e3"].first()
            obs = rate_hi - rate_lo
            null = np.empty(5000)
            keys = line_expr.index.to_numpy()
            vals = line_expr.to_numpy()
            lab = sub["label"].to_numpy()
            for i in range(null.size):
                perm = dict(zip(keys, rng.permutation(vals)))
                e = np.array([perm[l] for l in lines])
                m = np.median(e)
                h = e > m
                rh = lab[h].mean() if h.any() else np.nan
                rl = lab[~h].mean() if (~h).any() else np.nan
                null[i] = rh - rl
            null = null[~np.isnan(null)]
            res["cell_line_permutation"] = {
                "observed_risk_difference": round(float(obs), 4),
                "n_permutations": int(null.size),
                "p_two_sided": round(float(
                    (np.abs(null) >= abs(obs)).sum() / null.size), 4),
            }
        out[label] = res

    # Secondary, same machinery: does TARGET expression predict success?
    sub = ann[(ann["expr_target_missing"] == 0) & ann["label"].notna() &
              ann["cell_line_depmap_id"].notna()].copy()
    if len(sub) >= 20:
        sub["label"] = sub["label"].astype(int)
        med = float(sub["expr_target"].median())
        hi = sub["expr_target"] > med
        a = int((hi & (sub["label"] == 1)).sum()); b = int((hi & (sub["label"] == 0)).sum())
        c = int(((~hi) & (sub["label"] == 1)).sum()); d = int(((~hi) & (sub["label"] == 0)).sum())
        odds, p_f, chi2, p_c = _fisher([[a, b], [c, d]])
        out["TARGET"] = {
            "gene": "per-row target gene", "n_rows": int(len(sub)),
            "expr_median_split": round(med, 4),
            "contingency": {"high_expr_positive": a, "high_expr_negative": b,
                            "low_expr_positive": c, "low_expr_negative": d},
            "positive_rate_high": round(a / max(a + b, 1), 4),
            "positive_rate_low": round(c / max(c + d, 1), 4),
            "risk_difference": round(a / max(a + b, 1) - c / max(c + d, 1), 4),
            "odds_ratio": round(float(odds), 4),
            "fisher_p": float(p_f),
        }
    return out


def write_hypothesis(ann: pd.DataFrame, res: dict) -> None:
    REPORTS.mkdir(parents=True, exist_ok=True)
    L = []
    A = L.append
    A("# Does baseline E3-ligase expression predict PROTAC degradation success?")
    A("")
    A("**Hypothesis under test.** A CRBN-recruiting PROTAC should fail in a cell "
      "line that expresses little CRBN; a VHL-recruiting PROTAC should fail where "
      "VHL is low. If true, baseline E3 expression in the assay cell line is a "
      "model-free predictor of the binary `label`.")
    A("")
    A("**Data.** `data/curated_cellexpr.csv` — PROTAC-DB rows whose free-text assay "
      "string yielded a cell line that resolved to a DepMap Public 24Q2 model with "
      "RNA expression (log2(TPM+1), `OmicsExpressionProteinCodingGenesTPMLogp1.csv`). "
      "Rows with unknown expression are excluded here, never imputed.")
    A("")
    A("**Test.** Rows are split at the median E3 expression across the analysed "
      "rows and cross-tabulated against `label`; Fisher's exact test and a "
      "chi-square give the p-value, the risk difference and odds ratio the effect "
      "size. Because many PROTACs share one cell line, rows are *not* independent, "
      "so a cell-line-level Spearman correlation and a permutation test that "
      "shuffles expression across cell lines (preserving each line's row block) "
      "are reported alongside. Treat the cell-line-level numbers as the honest ones.")
    A("")

    for label in ("CRBN", "VHL"):
        r = res.get(label, {})
        A(f"## {label} (gene `{r.get('gene', label)}`)")
        A("")
        if r.get("verdict") == "too few rows to test":
            A(f"Only {r.get('n_rows', 0)} usable rows — not tested.")
            A("")
            continue
        A(f"- rows analysed: **{r['n_rows']}** across **{r['n_cell_lines']}** DepMap cell lines")
        A(f"- expression range: {r['expr_min']} – {r['expr_max']} log2(TPM+1), "
          f"median split at **{r['expr_median_split']}**")
        A("")
        ct = r["contingency"]
        A(f"| {label} expression | degrades (label=1) | does not (label=0) | positive rate |")
        A("|---|---|---|---|")
        A(f"| high (> median) | {ct['high_expr_positive']} | {ct['high_expr_negative']} | "
          f"{r['positive_rate_high']:.1%} |")
        A(f"| low (<= median) | {ct['low_expr_positive']} | {ct['low_expr_negative']} | "
          f"{r['positive_rate_low']:.1%} |")
        A("")
        A(f"- **Fisher exact p = {r['fisher_p']:.3g}**; chi-square = {r['chi2']} "
          f"(p = {r['chi2_p']:.3g})")
        A(f"- **odds ratio = {r['odds_ratio']}**, risk difference = "
          f"{r['risk_difference']:+.1%} (high minus low)")
        mw = r.get("mannwhitney")
        if mw:
            A(f"- mean {label} expression: {mw['mean_expr_positive']} in degrading rows "
              f"vs {mw['mean_expr_negative']} in non-degrading rows "
              f"(Mann–Whitney p = {mw['p']:.3g}, rank-biserial r = {mw['rank_biserial']})")
        cll = r.get("cell_line_level")
        if cll:
            A(f"- cell-line level ({cll['n_cell_lines_ge3_rows']} lines with >=3 rows): "
              f"Spearman rho = {cll['spearman_rho']} (p = {cll['spearman_p']:.3g}) "
              f"between {label} expression and the line's positive rate")
        perm = r.get("cell_line_permutation")
        if perm:
            A(f"- permutation test shuffling expression across cell lines "
              f"({perm['n_permutations']} draws): observed risk difference "
              f"{perm['observed_risk_difference']:+.4f}, **p = {perm['p_two_sided']:.4g}**")
        A("")

    t = res.get("TARGET")
    if t:
        A("## Secondary: target expression (not the hypothesis, but the obvious control)")
        A("")
        ct = t["contingency"]
        A(f"Across all {t['n_rows']} rows with known target expression, split at the "
          f"median ({t['expr_median_split']} log2(TPM+1)):")
        A("")
        A("| target expression | degrades | does not | positive rate |")
        A("|---|---|---|---|")
        A(f"| high (> median) | {ct['high_expr_positive']} | {ct['high_expr_negative']} | "
          f"{t['positive_rate_high']:.1%} |")
        A(f"| low (<= median) | {ct['low_expr_positive']} | {ct['low_expr_negative']} | "
          f"{t['positive_rate_low']:.1%} |")
        A("")
        A(f"Fisher p = {t['fisher_p']:.3g}, odds ratio {t['odds_ratio']}, risk "
          f"difference {t['risk_difference']:+.1%}. This pools many different target "
          f"genes, so it is a weaker comparison than the per-E3 tests above and is "
          f"reported only for contrast.")
        A("")

    A("## Verdict")
    A("")
    for label in ("CRBN", "VHL"):
        r = res.get(label, {})
        if "fisher_p" not in r:
            A(f"- **{label}**: not tested ({r.get('n_rows', 0)} usable rows).")
            continue
        perm_p = (r.get("cell_line_permutation") or {}).get("p_two_sided")
        decisive = perm_p if perm_p is not None else r["fisher_p"]
        direction = "higher" if r["risk_difference"] > 0 else "lower"
        if decisive < 0.05:
            A(f"- **{label}**: positive rate is {direction} in high-{label} cell lines "
              f"({r['positive_rate_high']:.1%} vs {r['positive_rate_low']:.1%}, "
              f"OR {r['odds_ratio']}), and the effect survives cell-line-level "
              f"resampling (p = {decisive:.3g}). The hypothesis is supported "
              f"for {label}" + ("." if r['risk_difference'] > 0 else
                                ", but in the *opposite* direction to the "
                                "mechanistic prediction."))
        else:
            A(f"- **{label}**: positive rate {r['positive_rate_high']:.1%} in high-{label} "
              f"lines vs {r['positive_rate_low']:.1%} in low-{label} lines "
              f"(OR {r['odds_ratio']}, Fisher p = {r['fisher_p']:.3g}). Once the "
              f"cell-line clustering is respected the effect is not significant "
              f"(p = {decisive:.3g}). **Null result**: baseline {label} expression "
              f"does not predict degradation success in this dataset.")
    A("")
    A("## Caveats")
    A("")
    A("- `label` is a curation of heterogeneous endpoints (DC50, Dmax, percent "
      "degradation) thresholded across many papers, each with its own assay window "
      "and cut-off; that labelling noise is shared by both arms of every split and "
      "dilutes any real effect.")
    A("- Baseline RNA expression is a weak proxy for functional ligase availability: "
      "CRBN and VHL are near-ubiquitously expressed, so the dynamic range across "
      "these cell lines is small and the low/high split is not a knockout/wild-type "
      "contrast.")
    A("- Cell line and compound are confounded — labs pick the line their target is "
      "expressed in — so neither the row-level nor the cell-line-level test is a "
      "clean causal estimate.")
    A("- DepMap expression is from an untreated reference passage, not the assay "
      "plate.")
    A("")
    A("_Generated by `src/cellline_report.py --hypothesis`._")

    HYPOTHESIS_MD.write_text("\n".join(L) + "\n", encoding="utf-8")
    (REPORTS / "cellline_hypothesis.json").write_text(
        json.dumps(res, indent=2), encoding="utf-8")
    print(f"wrote {HYPOTHESIS_MD}")


# --------------------------------------------------------------------------

def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--annotate", action="store_true",
                    help="write data/curated_cellexpr.csv")
    ap.add_argument("--report", action="store_true",
                    help="write reports/cellline_match_report.json")
    ap.add_argument("--hypothesis", action="store_true",
                    help="write reports/CELLLINE_HYPOTHESIS.md")
    ap.add_argument("--all", action="store_true", help="do all three")
    args = ap.parse_args(argv)
    if args.all or not (args.annotate or args.report or args.hypothesis):
        args.annotate = args.report = args.hypothesis = True

    if args.annotate or not OUT_CSV.exists():
        ann = build()
        if args.annotate:
            write_annotated(ann)
    else:
        ann = pd.read_csv(OUT_CSV, low_memory=False)

    if args.report:
        write_match_report(match_report(ann))
    if args.hypothesis:
        write_hypothesis(ann, hypothesis(ann))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
