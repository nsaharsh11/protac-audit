"""
corpus.py -- extend the PROTAC-Bench corpus and carve a genuinely external test set.

Why this exists
---------------
`data_prep.py` builds `data/curated.csv` from one dump: the local PROTAC-DB
`protac.csv`. Every model in this tree has therefore been trained and evaluated
on compounds drawn from a single source, and every previous "external
validation" turned out to overlap the training data (82% in the worst case).

This module adds the other public degradation corpora and, from them, carves a
set of rows whose compounds appear in NONE of the local files. Disjointness is
measured, not asserted: by InChIKey and by Bemis-Murcko scaffold, and both
fractions are reported.

Labelling is NOT reimplemented here. Every readout is pushed through
`data_prep.assign_label` with the same thresholds, so the extension is
comparable with `curated.csv` row for row. Where a source ships labels but no
readouts, those rows are kept strictly apart (see `--hf-bench`), because a label
produced by somebody else's threshold is not the same quantity.

Sources
-------
`PROTAC-Degradation-DB.csv` (Ribes et al. 2024, MIT, Google-Drive copy linked
from github.com/ribesstefano/PROTAC-Degradation-Predictor) carries 2,141 rows
with DC50 / Dmax / cell type / treatment time / DOI, tagged by originating
database: 1,216 from PROTAC-DB and 925 from PROTAC-Pedia. It is the only route
to PROTAC-Pedia records that does not go through PROTAC-Pedia's own
registration-gated bulk download.

`protac_bench.csv` (HuggingFace `ThorKl/protac-bench`, CC-BY-4.0) carries 10,748
labelled rows merged from PROTAC-DB 3.0, Ribes et al. and DegradeMaster -- but
its DC50 and Dmax columns are empty for every single row, so its labels cannot
be reproduced under our rule. It is loaded only on request and never enters
`curated_extended.csv`.

Outputs
-------
  data/curated_extended.csv   merged, rule-comparable corpus, deduped by InChIKey
  data/external_holdout.csv   rows whose compounds are absent from every local file
  reports/CORPUS_REPORT.md    rows per source, overlap measurements, disagreements
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))

# The labelling rules live in data_prep and are imported, never restated. If
# these move, the two corpora stop being comparable and that is the point.
from data_prep import (  # noqa: E402
    assign_label,
    canonical_smiles,
    coerce_numeric,
    murcko_scaffold,
    parse_cell_line,
    parse_treatment_hours,
)

log = logging.getLogger("corpus")

# Default thresholds -- identical to data_prep's argparse defaults.
DC50_THRESHOLD = 100.0
DMAX_THRESHOLD = 60.0
PCT_ACTIVE = 70.0
PCT_INACTIVE = 30.0

# Columns every normalised source must expose.
SCHEMA = [
    "compound_id", "smiles_raw", "target_uniprot", "target_name", "e3_ligase",
    "doi", "pdb", "assay_text", "cell_line", "treatment_hours",
    "dc50_nm", "dc50_qualifier", "dmax_pct", "percent_degradation",
    "label", "label_source", "smiles_canonical", "scaffold",
    "source_db", "source_label_raw",
]


# --------------------------------------------------------------------------
# Chemistry helpers
# --------------------------------------------------------------------------

def inchikey(smiles: object) -> str | None:
    """InChIKey of a SMILES string, or None if it does not parse.

    De-duplication in `data_prep.py` keys on canonical SMILES. That is fine
    inside one source, where one writer canonicalised everything, but across
    sources two writers can hand you the same molecule as two different
    canonical strings (different RDKit versions, different stereo handling).
    InChIKey is the cross-source identity.
    """
    from rdkit import Chem

    if not isinstance(smiles, str) or not smiles.strip():
        return None
    mol = Chem.MolFromSmiles(smiles.strip())
    if mol is None:
        return None
    return Chem.MolToInchiKey(mol)


def scaffold_inchikey(smiles: object) -> str | None:
    """InChIKey of the Bemis-Murcko scaffold, or None."""
    scaf = murcko_scaffold(smiles)
    if not scaf:
        return None
    return inchikey(scaf)


def _cell_via_data_prep(value: object) -> str | None:
    """Normalise a bare cell-line name using data_prep's own parser.

    Sources that store the cell line in a dedicated column ("MCF-7 breast
    cancer cells") are wrapped into the sentence shape data_prep expects, so
    both corpora end up with cell names normalised by exactly one function.
    """
    if not isinstance(value, str) or not value.strip():
        return None
    return parse_cell_line(f"in {value.strip()} cells")


def _hours_via_data_prep(value: object) -> float | None:
    """Normalise a numeric treatment time using data_prep's own parser."""
    if value is None:
        return None
    try:
        if pd.isna(value):
            return None
    except (TypeError, ValueError):
        return None
    return parse_treatment_hours(f"after {float(value)} h treatment")


# --------------------------------------------------------------------------
# Labelling (delegated)
# --------------------------------------------------------------------------

def _label_frame(df: pd.DataFrame, thresholds: dict) -> pd.DataFrame:
    """Attach `label` / `label_source` using data_prep.assign_label."""
    labelled = [
        assign_label(
            r.dc50_nm, r.dc50_qualifier, r.dmax_pct, r.percent_degradation,
            thresholds["dc50_nm"], thresholds["dmax_pct"],
            thresholds["pct_active"], thresholds["pct_inactive"],
        )
        for r in df.itertuples()
    ]
    df = df.copy()
    df["label"] = [lab for lab, _ in labelled]
    df["label_source"] = [src for _, src in labelled]
    return df


# --------------------------------------------------------------------------
# Source loaders
# --------------------------------------------------------------------------

def load_curated(path: Path) -> pd.DataFrame:
    """The existing curated corpus, tagged with its provenance."""
    df = pd.read_csv(path, low_memory=False)
    df = df.copy()
    df["source_db"] = "PROTAC-DB (local dump, via data_prep)"
    df["source_label_raw"] = np.nan
    for col in SCHEMA:
        if col not in df.columns:
            df[col] = np.nan
    log.info("curated.csv: %d rows", len(df))
    return df


def load_ribes(path: Path, thresholds: dict) -> pd.DataFrame:
    """
    Normalise Ribes et al. (2024) PROTAC-Degradation-DB onto the curated schema.

    One caveat worth stating in the report rather than burying: this file stores
    DC50 as a plain float, so PROTAC-DB's ">100 nM" qualifiers -- which
    data_prep reads as "did not reach 50% degradation at the top dose", i.e.
    inactive -- have already been flattened to 100.0. Rows reached only through
    this file can therefore be labelled active where the original dump says
    inactive. That is one of the cross-source disagreements the report counts.
    """
    raw = pd.read_csv(path, low_memory=False)
    log.info("PROTAC-Degradation-DB: %d rows, %d columns", len(raw), len(raw.columns))

    out = pd.DataFrame(index=raw.index)
    out["compound_id"] = raw.get("Compound ID")
    out["smiles_raw"] = raw["Smiles"]
    out["target_uniprot"] = raw.get("Uniprot")
    out["target_name"] = raw.get("Target")
    out["e3_ligase"] = raw["E3 Ligase"].astype(str).str.strip().str.upper()
    out["doi"] = raw.get("Article DOI")
    out["pdb"] = raw.get("PDB")
    out["assay_text"] = raw.get("Assay (DC50/Dmax)")

    # Cell line: an explicit column here, free text in PROTAC-DB. Both go
    # through data_prep.parse_cell_line so the vocabularies match.
    out["cell_line"] = raw.get("Cell Type").map(_cell_via_data_prep)
    out["treatment_hours"] = raw.get("Treatment Time (h)").map(_hours_via_data_prep)

    dc50 = raw["DC50 (nM)"].map(coerce_numeric)
    out["dc50_nm"] = [v for v, _ in dc50]
    out["dc50_qualifier"] = [q for _, q in dc50]
    out["dmax_pct"] = [v for v, _ in raw["Dmax (%)"].map(coerce_numeric)]
    out["percent_degradation"] = np.nan  # this file does not carry one

    out["source_label_raw"] = raw.get("Active")
    db = raw["Database"].astype(str).str.strip()
    out["source_db"] = db.map(
        lambda d: f"{d} (via Ribes et al. 2024)" if d and d != "nan" else "Ribes et al. 2024"
    )

    out = _label_frame(out, thresholds)
    kept = out["label"].notna()
    log.info("Ribes: %d / %d rows carry a label under our rule", int(kept.sum()), len(out))
    log.info("Ribes label_source counts: %s", out["label_source"].value_counts().to_dict())
    out = out[kept].copy()
    out["label"] = out["label"].astype(int)
    return out


def load_hf_protac_bench(path: Path) -> pd.DataFrame:
    """
    Normalise the HuggingFace PROTAC-Bench corpus (CC-BY-4.0).

    This source ships `label` but its `dc50_nm` and `dmax_pct` columns are
    empty for all 10,748 rows, so `assign_label` cannot be applied and the
    labels are taken as given. They were produced by a looser rule -- active if
    DC50 < 1 uM OR Dmax > 50%, against our DC50 <= 100 nM AND Dmax >= 60% -- so
    these rows are marked `label_source="imported_thirdparty"` and are kept out
    of `curated_extended.csv` entirely.
    """
    raw = pd.read_csv(path, low_memory=False)
    log.info("hf protac_bench: %d rows", len(raw))
    n_readout = int(raw["dc50_nm"].notna().sum() + raw["dmax_pct"].notna().sum())
    if n_readout:
        log.warning("hf protac_bench unexpectedly carries %d readouts -- relabel instead", n_readout)

    out = pd.DataFrame(index=raw.index)
    out["compound_id"] = np.nan
    out["smiles_raw"] = raw["smiles"]
    out["target_uniprot"] = raw.get("target_uniprot")
    out["target_name"] = np.nan
    out["e3_ligase"] = raw["e3_type"].astype(str).str.strip().str.upper()
    out["doi"] = np.nan
    out["pdb"] = np.nan
    out["assay_text"] = np.nan
    out["cell_line"] = np.nan
    out["treatment_hours"] = np.nan
    out["dc50_nm"] = [v for v, _ in raw["dc50_nm"].map(coerce_numeric)]
    out["dc50_qualifier"] = None
    out["dmax_pct"] = [v for v, _ in raw["dmax_pct"].map(coerce_numeric)]
    out["percent_degradation"] = np.nan
    out["label"] = raw["label"].astype(int)
    out["label_source"] = "imported_thirdparty"
    out["source_label_raw"] = raw["label"]
    out["source_db"] = "PROTAC-Bench (HuggingFace ThorKl/protac-bench, CC-BY-4.0)"
    return out


# --------------------------------------------------------------------------
# Chemistry annotation
# --------------------------------------------------------------------------

def annotate_chemistry(df: pd.DataFrame) -> pd.DataFrame:
    """Canonical SMILES, scaffold, InChIKey, scaffold InChIKey."""
    df = df.copy()
    need_canon = df["smiles_canonical"].isna() if "smiles_canonical" in df.columns else pd.Series(True, index=df.index)
    if need_canon.any():
        df.loc[need_canon, "smiles_canonical"] = df.loc[need_canon, "smiles_raw"].map(canonical_smiles)
    bad = int(df["smiles_canonical"].isna().sum())
    if bad:
        log.warning("dropping %d rows whose SMILES do not parse", bad)
        df = df.dropna(subset=["smiles_canonical"]).copy()

    need_scaf = df["scaffold"].isna() if "scaffold" in df.columns else pd.Series(True, index=df.index)
    if need_scaf.any():
        df.loc[need_scaf, "scaffold"] = df.loc[need_scaf, "smiles_canonical"].map(murcko_scaffold)

    df["inchikey"] = df["smiles_canonical"].map(inchikey)
    df["scaffold_inchikey"] = df["scaffold"].map(lambda s: inchikey(s) if isinstance(s, str) and s else None)
    return df


# --------------------------------------------------------------------------
# Merge
# --------------------------------------------------------------------------

DEDUPE_KEY = ["inchikey", "target_uniprot", "e3_ligase", "cell_line", "treatment_hours"]

# Preference order when the same measurement context arrives from two sources:
# the locally curated dump wins, because its DC50 qualifiers are intact.
SOURCE_PRIORITY = {
    "PROTAC-DB (local dump, via data_prep)": 0,
    "PROTAC-DB (via Ribes et al. 2024)": 1,
    "PROTAC-Pedia (via Ribes et al. 2024)": 2,
}


def _dupe_key(df: pd.DataFrame) -> pd.Series:
    return df[DEDUPE_KEY].astype("string").fillna("<NA>").agg("|".join, axis=1)


def find_cross_source_disagreements(df: pd.DataFrame) -> pd.DataFrame:
    """
    Same compound, target, E3, cell line and duration; opposite labels; two
    different source databases.

    These are not noise to be smoothed away -- they are the ceiling. A model
    cannot be right about both members of a contradictory pair, so their rate
    bounds achievable accuracy from above.
    """
    work = df.copy()
    work["_k"] = _dupe_key(work)
    grp = work.groupby("_k")
    agg = grp.agg(
        n=("label", "size"),
        labels=("label", "nunique"),
        sources=("source_db", "nunique"),
    )
    bad = agg[(agg["labels"] > 1) & (agg["sources"] > 1)].index
    return work[work["_k"].isin(bad)].sort_values(["_k", "source_db"])


def merge_corpora(frames: list[pd.DataFrame]) -> tuple[pd.DataFrame, dict]:
    """Concatenate normalised sources and de-duplicate by InChIKey context."""
    merged = pd.concat(frames, ignore_index=True, sort=False)
    merged = merged.dropna(subset=["inchikey"]).copy()
    before = len(merged)

    merged["_k"] = _dupe_key(merged)

    agreed = merged.groupby("_k")["label"].agg(["mean", "size"])
    ties = agreed[(agreed["mean"] == 0.5) & (agreed["size"] > 1)].index
    n_tie_rows = int(agreed.loc[ties, "size"].sum()) if len(ties) else 0
    if len(ties):
        log.warning("dropping %d rows in %d contradictory replicate groups", n_tie_rows, len(ties))
        merged = merged[~merged["_k"].isin(ties)]

    merged["replicate_count"] = merged.groupby("_k")["label"].transform("size")
    merged["_prio"] = merged["source_db"].map(lambda s: SOURCE_PRIORITY.get(s, 9))
    merged = merged.sort_values(["_k", "_prio", "label"])
    merged = merged.drop_duplicates(subset=["_k"], keep="first")
    merged = merged.drop(columns=["_k", "_prio"]).reset_index(drop=True)

    stats = {
        "rows_before_dedupe": int(before),
        "rows_after_dedupe": int(len(merged)),
        "contradictory_replicate_groups": int(len(ties)),
        "rows_dropped_as_contradictory": n_tie_rows,
    }
    log.info("merge: %d -> %d rows", before, len(merged))
    return merged, stats


# --------------------------------------------------------------------------
# Contamination universe
# --------------------------------------------------------------------------

SMILES_COLUMNS = ("Smiles", "smiles", "protac_smiles", "smiles_canonical")


def local_compound_universe(paths: list[Path]) -> tuple[set[str], set[str], dict]:
    """
    Every compound that any local file has ever contained.

    Returns (inchikeys, scaffold_inchikeys, per-file counts). A row whose
    compound is in this set cannot be called external for this project, whatever
    database it was fetched from.
    """
    smiles: set[str] = set()
    per_file: dict[str, int] = {}
    for path in paths:
        if not path.exists():
            log.warning("contamination source missing, skipping: %s", path)
            per_file[path.name] = 0
            continue
        try:
            df = pd.read_csv(path, low_memory=False)
        except Exception as exc:
            log.warning("could not read %s: %s", path, exc)
            per_file[path.name] = 0
            continue
        found = 0
        for col in SMILES_COLUMNS:
            if col in df.columns:
                vals = set(df[col].dropna().astype(str))
                smiles |= vals
                found += len(vals)
        per_file[str(path)] = found
        log.info("universe: %s contributed %d distinct SMILES strings", path.name, found)

    keys: set[str] = set()
    scaffolds: set[str] = set()
    for s in smiles:
        k = inchikey(s)
        if k:
            keys.add(k)
        sk = scaffold_inchikey(s)
        if sk:
            scaffolds.add(sk)
    log.info("local universe: %d InChIKeys, %d scaffold InChIKeys", len(keys), len(scaffolds))
    return keys, scaffolds, per_file


def carve_external_holdout(
    corpus: pd.DataFrame,
    local_keys: set[str],
    local_scaffolds: set[str],
) -> tuple[pd.DataFrame, dict]:
    """
    Keep only rows whose compound is absent from the local universe, then
    measure what fraction of the result still overlaps it -- by InChIKey and by
    scaffold. The measurement is the deliverable; the set is only usable if the
    first number is zero.
    """
    corpus = corpus.copy()
    corpus["compound_in_local"] = corpus["inchikey"].isin(local_keys)
    corpus["scaffold_in_local"] = corpus["scaffold_inchikey"].isin(local_scaffolds)

    external = corpus[~corpus["compound_in_local"]].copy()

    n = len(external)
    ik_overlap = float(external["compound_in_local"].mean()) if n else 0.0
    scaf_overlap = float(external["scaffold_in_local"].mean()) if n else 0.0
    strict = external[~external["scaffold_in_local"]]

    stats = {
        "candidate_rows": int(len(corpus)),
        "external_rows": int(n),
        "external_compounds": int(external["inchikey"].nunique()),
        "inchikey_overlap_fraction": round(ik_overlap, 6),
        "scaffold_overlap_fraction": round(scaf_overlap, 6),
        "scaffold_disjoint_rows": int(len(strict)),
        "scaffold_disjoint_compounds": int(strict["inchikey"].nunique()),
        "positives": int((external["label"] == 1).sum()) if n else 0,
        "negatives": int((external["label"] == 0).sum()) if n else 0,
        "qualifies_as_external": bool(n > 0 and ik_overlap == 0.0),
    }
    return external, stats


# --------------------------------------------------------------------------
# Diagnostics
# --------------------------------------------------------------------------

def novel_compound_coverage(path: Path, local_keys: set[str], thresholds: dict) -> dict:
    """
    How much of each source's genuinely new chemistry survives our labelling rule.

    The external set is small, and it matters whether that is because the source
    has little new chemistry or because its new compounds arrive without a
    readout. Those are different problems and only the second one is fixable by
    going back to the source.
    """
    if not path.exists():
        return {}
    raw = pd.read_csv(path, low_memory=False)
    raw = raw.copy()
    raw["_ik"] = raw["Smiles"].astype(str).map(inchikey)
    dc50 = raw["DC50 (nM)"].map(coerce_numeric)
    raw["q_dc50"] = [v for v, _ in dc50]
    raw["q_qual"] = [q for _, q in dc50]
    raw["q_dmax"] = [v for v, _ in raw["Dmax (%)"].map(coerce_numeric)]
    raw["q_label"] = [
        assign_label(r.q_dc50, r.q_qual, r.q_dmax, None,
                     thresholds["dc50_nm"], thresholds["dmax_pct"],
                     thresholds["pct_active"], thresholds["pct_inactive"])[0]
        for r in raw.itertuples()
    ]
    out = {}
    for db, sub in raw.groupby(raw["Database"].astype(str)):
        novel = sub[~sub["_ik"].isin(local_keys) & sub["_ik"].notna()]
        labelled = novel[novel["q_label"].notna()]
        out[db] = {
            "rows": int(len(sub)),
            "compounds": int(sub["_ik"].nunique()),
            "novel_compounds": int(novel["_ik"].nunique()),
            "novel_compounds_with_label": int(labelled["_ik"].nunique()),
            "novel_compounds_without_readout": int(
                novel["_ik"].nunique() - labelled["_ik"].nunique()
            ),
        }
    return out


# --------------------------------------------------------------------------
# Report
# --------------------------------------------------------------------------

def _label_table(df: pd.DataFrame) -> str:
    rows = ["| source_db | rows | positives | negatives | pos. rate |",
            "|---|---:|---:|---:|---:|"]
    for src, sub in df.groupby("source_db"):
        pos = int((sub["label"] == 1).sum())
        neg = int((sub["label"] == 0).sum())
        rate = pos / max(pos + neg, 1)
        rows.append(f"| {src} | {len(sub)} | {pos} | {neg} | {rate:.3f} |")
    return "\n".join(rows)


def write_report(path: Path, ctx: dict) -> None:
    ext = ctx["external_stats"]
    imp = ctx.get("imported_stats")
    corpus = ctx["corpus"]

    if ext["external_rows"] == 0:
        verdict = "**No external set could be carved.**"
    elif ext["inchikey_overlap_fraction"] > 0.0:
        verdict = "**Does NOT qualify as external** -- compound overlap is non-zero."
    elif ext["external_rows"] < 100:
        verdict = (
            f"**Compound-disjoint, but far too small to carry a headline number.** "
            f"{ext['external_rows']} rows supports a sanity check, not an AUROC with "
            "a usable confidence interval."
        )
    else:
        verdict = "**Qualifies as external.**"

    lines = [
        "# Corpus extension and external holdout",
        "",
        f"Generated by `src/corpus.py`. Labelling thresholds: {json.dumps(ctx['thresholds'])} "
        "-- identical to `data_prep.py`, applied through `data_prep.assign_label`.",
        "",
        "## What was fetched, and what was not",
        "",
        "| source | status |",
        "|---|---|",
        "| PROTAC-Pedia (protacpedia.weizmann.ac.il) | **not fetched.** The site currently "
        "serves only \"Our website is temporarily unavailable\"; its archived "
        "`/ptcb/download` page states the complete database is downloadable only after "
        "registering and logging in. Reached instead through Ribes et al. (below), which "
        "redistributes 925 PROTAC-Pedia rows under MIT. |",
        "| PROTAC-DB 3.x (cadd.zju.edu.cn/protacdb) | **not fetched.** A newer dump exists "
        "(`protac.xlsx`, 133.97 MB, released 2026-06-06, vs the local 9,380-row file), but "
        "every download link is behind a usage-agreement checkbox the user must tick. Not "
        "worked around. |",
        "| Ribes et al. 2024, PROTAC-Degradation-DB.csv (MIT) | **fetched**, 2,141 rows "
        "(1,216 PROTAC-DB + 925 PROTAC-Pedia) with DC50, Dmax, cell type, treatment time "
        "and DOI -- relabelled with our rule. |",
        "| PROTAC-Bench, HuggingFace `ThorKl/protac-bench` (CC-BY-4.0) | **fetched**, "
        "10,748 rows, but `dc50_nm` and `dmax_pct` are empty in every row, so its labels "
        "cannot be reproduced under our rule. Kept out of `curated_extended.csv`; shipped "
        "separately as `data/external_holdout_imported_labels.csv`. |",
        "",
        "## Rows per source",
        "",
        _label_table(corpus),
        "",
        f"Merged corpus: **{len(corpus)} rows**, "
        f"{corpus['inchikey'].nunique()} compounds, "
        f"{corpus['target_uniprot'].nunique()} targets, "
        f"{corpus['cell_line'].nunique()} cell lines "
        f"(up from 2,657 rows in `curated.csv`).",
        "",
        f"De-duplication keys on InChIKey + target + E3 + cell line + duration: "
        f"{ctx['merge_stats']['rows_before_dedupe']} -> "
        f"{ctx['merge_stats']['rows_after_dedupe']} rows. "
        f"{ctx['merge_stats']['rows_dropped_as_contradictory']} rows in "
        f"{ctx['merge_stats']['contradictory_replicate_groups']} replicate groups split "
        "evenly between the two classes and were dropped rather than forced to one.",
        "",
        "## External holdout (rule-comparable)",
        "",
        "`data/external_holdout.csv` -- rows whose compound appears in **none** of the "
        "local files: neither the PROTAC-DB dumps under `_data/` nor the decomposed "
        "tables under `_data/protacpred/` and `SE3LRF2/webapp/data/`.",
        "",
        verdict,
        "",
        "| measurement | value |",
        "|---|---:|",
        f"| candidate rows screened | {ext['candidate_rows']} |",
        f"| rows kept | {ext['external_rows']} |",
        f"| distinct compounds | {ext['external_compounds']} |",
        f"| InChIKey overlap with local files | {ext['inchikey_overlap_fraction']:.4f} |",
        f"| Murcko-scaffold overlap with local files | {ext['scaffold_overlap_fraction']:.4f} |",
        f"| rows also scaffold-disjoint | {ext['scaffold_disjoint_rows']} |",
        f"| positives / negatives | {ext['positives']} / {ext['negatives']} |",
        "",
        "Compound overlap is zero **by construction** -- the set is defined as the rows "
        "whose InChIKey is absent from every local file, so that figure only confirms the "
        "filter ran. Scaffold overlap is the informative number: it is measured, not "
        "filtered. Filter on `scaffold_in_local == False` for the stricter claim.",
        "",
        "### Why it is this small",
        "",
        "| source | rows | compounds | novel compounds | of which labelled | no readout at all |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for db, c in (ctx.get("coverage") or {}).items():
        lines.append(
            f"| {db} | {c['rows']} | {c['compounds']} | {c['novel_compounds']} | "
            f"{c['novel_compounds_with_label']} | {c['novel_compounds_without_readout']} |"
        )
    lines += [
        "",
        "The bottleneck is not novel chemistry, it is readouts: most of the genuinely new "
        "compounds arrive with neither a DC50 nor a Dmax, and `assign_label` returns None "
        "for them. Widening the thresholds would manufacture rows, so it was not done. The "
        "fix is a source with readouts attached, which means either PROTAC-Pedia's own "
        "registration-gated dump or the agreement-gated PROTAC-DB 3.x release -- both a "
        "human decision, not a code change.",
        "",
        "## External holdout (imported labels -- NOT rule-comparable)",
        "",
    ]
    if imp:
        lines += [
            "`data/external_holdout_imported_labels.csv`. Same disjointness filter, applied "
            "to the HuggingFace PROTAC-Bench corpus. Its labels were produced by a looser "
            "rule (active if DC50 < 1 uM **or** Dmax > 50%, against our DC50 <= 100 nM "
            "**and** Dmax >= 60%) and it ships no readouts, so these labels cannot be "
            "recomputed or reconciled. Treat any number measured on this file as measuring "
            "a different, more permissive notion of activity.",
            "",
            "| measurement | value |",
            "|---|---:|",
            f"| rows kept | {imp['external_rows']} |",
            f"| distinct compounds | {imp['external_compounds']} |",
            f"| InChIKey overlap with local files | {imp['inchikey_overlap_fraction']:.4f} |",
            f"| Murcko-scaffold overlap with local files | {imp['scaffold_overlap_fraction']:.4f} |",
            f"| rows also scaffold-disjoint | {imp['scaffold_disjoint_rows']} |",
            f"| positives / negatives | {imp['positives']} / {imp['negatives']} |",
            "",
            "One further caution: this corpus is itself called PROTAC-Bench, is dated "
            "2026-04/05, and is described as a NeurIPS submission. The name collides with "
            "this project. Its provenance was not independently verified beyond the "
            "HuggingFace repository metadata, so its records should not be presented as "
            "an independent external source without checking who produced them.",
            "",
        ]
    else:
        lines += ["Not generated -- source file absent.", ""]

    lines += [
        "## Cross-source label disagreements",
        "",
        f"{ctx['disagreement_rows']} rows form {ctx['disagreement_groups']} groups in which "
        "the same compound, target, E3 ligase, cell line and treatment duration carry "
        "opposite labels in two different source databases "
        f"({ctx['disagreement_rate']:.4f} of the "
        f"{ctx['disagreement_contexts_screened']} distinct measurement contexts screened). "
        "No model can be right about both members of such a pair, so this rate bounds "
        "achievable accuracy from above. The rows are listed in "
        "`reports/cross_source_disagreements.csv`.",
        "",
        "A known contributor: Ribes et al. store DC50 as a plain float, so PROTAC-DB's "
        "\">100 nM\" qualifiers -- which `data_prep` reads as \"did not reach 50% at the "
        "top dose\", i.e. inactive -- have been flattened to 100.0 and can label active. "
        "Where the local dump and the redistributed copy describe the same context, the "
        "local row wins (`SOURCE_PRIORITY`), because its qualifier survived.",
        "",
    ]
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    log.info("wrote %s", path)


# --------------------------------------------------------------------------
# Main
# --------------------------------------------------------------------------

DEFAULT_UNIVERSE = [
    "../_data/protacdb_raw/protac.csv",
    "../_data/protacdb_raw/train.csv",
    "../_data/protacpred/protacdb_raw.csv",
    "../_data/protacpred/stan_fine.csv",
    "../_data/protacpred/stan_demo.csv",
    "../_data/protacpred/stan_eval_input.csv",
    "../_data/protacpred/split_scaffold/train.csv",
    "../_data/protacpred/split_scaffold/val.csv",
    "../_data/protacpred/split_scaffold/test.csv",
    "../SE3LRF2/webapp/data/train.csv",
    "../SE3LRF2/webapp/data/val.csv",
    "../SE3LRF2/webapp/data/test.csv",
    "../SE3LRF2/webapp/data/stan_eval_se3lrf.csv",
]


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--curated", default="data/curated.csv")
    ap.add_argument("--ribes", default="../_data/ribes_protac_degradation_db/PROTAC-Degradation-DB.csv")
    ap.add_argument("--hf-bench", default="../_data/hf_protac_bench/protac_bench.csv",
                    help="HuggingFace PROTAC-Bench csv; labels are imported, not recomputed")
    ap.add_argument("--universe", nargs="*", default=DEFAULT_UNIVERSE,
                    help="local files whose compounds can never count as external")
    ap.add_argument("--out-extended", default="data/curated_extended.csv")
    ap.add_argument("--out-external", default="data/external_holdout.csv")
    ap.add_argument("--out-external-imported", default="data/external_holdout_imported_labels.csv")
    ap.add_argument("--out-disagreements", default="reports/cross_source_disagreements.csv")
    ap.add_argument("--report", default="reports/CORPUS_REPORT.md")
    ap.add_argument("--report-json", default="reports/corpus_report.json")
    ap.add_argument("--dc50-threshold", type=float, default=DC50_THRESHOLD)
    ap.add_argument("--dmax-threshold", type=float, default=DMAX_THRESHOLD)
    ap.add_argument("--pct-active", type=float, default=PCT_ACTIVE)
    ap.add_argument("--pct-inactive", type=float, default=PCT_INACTIVE)
    ap.add_argument("-v", "--verbose", action="store_true")
    args = ap.parse_args(argv)

    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(asctime)s [%(levelname)s] %(message)s",
        stream=sys.stdout,
    )
    from rdkit import RDLogger
    RDLogger.DisableLog("rdApp.*")

    thresholds = {
        "dc50_nm": args.dc50_threshold,
        "dmax_pct": args.dmax_threshold,
        "pct_active": args.pct_active,
        "pct_inactive": args.pct_inactive,
    }

    # ---- rule-comparable sources ----
    frames = [annotate_chemistry(load_curated(Path(args.curated)))]
    ribes_path = Path(args.ribes)
    if ribes_path.exists():
        frames.append(annotate_chemistry(load_ribes(ribes_path, thresholds)))
    else:
        log.error("Ribes PROTAC-Degradation-DB not found at %s -- nothing to extend with", ribes_path)

    # Disagreements have to be counted on the concatenation, BEFORE
    # de-duplication: the merge keeps exactly one row per measurement context,
    # so asking the merged frame whether two sources disagree always says no.
    pre_merge = pd.concat(frames, ignore_index=True, sort=False).dropna(subset=["inchikey"])
    dis = find_cross_source_disagreements(pre_merge)
    n_groups = int(dis["_k"].nunique()) if len(dis) else 0
    n_contexts = int(_dupe_key(pre_merge).nunique())
    log.info("cross-source label disagreements: %d rows in %d contexts (of %d)",
             len(dis), n_groups, n_contexts)

    corpus, merge_stats = merge_corpora(frames)

    keep = [c for c in SCHEMA if c in corpus.columns]
    keep += [c for c in ("inchikey", "scaffold_inchikey", "replicate_count") if c in corpus.columns]
    keep += [c for c in corpus.columns if c not in keep]
    corpus = corpus[keep]

    out_ext = Path(args.out_extended)
    out_ext.parent.mkdir(parents=True, exist_ok=True)
    corpus.to_csv(out_ext, index=False)
    log.info("wrote %s (%d rows)", out_ext, len(corpus))

    # ---- disagreements ----
    if len(dis):
        dis_path = Path(args.out_disagreements)
        dis_path.parent.mkdir(parents=True, exist_ok=True)
        dis.drop(columns=["_k"]).to_csv(dis_path, index=False)
        log.info("wrote %s (%d rows)", dis_path, len(dis))

    # ---- contamination universe ----
    keys, scaffolds, per_file = local_compound_universe([Path(p) for p in args.universe])

    coverage = novel_compound_coverage(ribes_path, keys, thresholds)
    for db, c in coverage.items():
        log.info("novel-chemistry coverage, %s: %s", db, c)

    # ---- external holdout: rule-comparable rows only ----
    candidate = corpus[corpus["source_db"] != "PROTAC-DB (local dump, via data_prep)"]
    external, ext_stats = carve_external_holdout(candidate, keys, scaffolds)
    out_hold = Path(args.out_external)
    external.to_csv(out_hold, index=False)
    log.info("wrote %s (%d rows)", out_hold, len(external))

    # ---- external holdout: imported labels, kept apart ----
    imported_stats = None
    hf_path = Path(args.hf_bench)
    if hf_path.exists():
        hf = annotate_chemistry(load_hf_protac_bench(hf_path))
        hf_ext, imported_stats = carve_external_holdout(hf, keys, scaffolds)
        hf_out = Path(args.out_external_imported)
        hf_ext.to_csv(hf_out, index=False)
        log.info("wrote %s (%d rows, IMPORTED labels -- not rule-comparable)", hf_out, len(hf_ext))

    # ---- report ----
    ctx = {
        "thresholds": thresholds,
        "corpus": corpus,
        "merge_stats": merge_stats,
        "external_stats": ext_stats,
        "disagreement_rows": int(len(dis)),
        "disagreement_groups": int(n_groups),
        "disagreement_rate": len(dis) / max(n_contexts, 1),
        "disagreement_contexts_screened": n_contexts,
        "coverage": coverage,
        "imported_stats": imported_stats,
    }
    write_report(Path(args.report), ctx)

    summary = {
        "thresholds": thresholds,
        "rows_per_source": {k: int(v) for k, v in corpus["source_db"].value_counts().items()},
        "merge": merge_stats,
        "external_rule_comparable": ext_stats,
        "external_imported_labels": imported_stats,
        "disagreement_rows": int(len(dis)),
        "disagreement_groups": int(n_groups),
        "disagreement_rate": round(len(dis) / max(n_contexts, 1), 6),
        "disagreement_contexts_screened": n_contexts,
        "novel_chemistry_coverage": coverage,
        "universe_files": per_file,
        "universe_inchikeys": len(keys),
        "universe_scaffolds": len(scaffolds),
    }
    rj = Path(args.report_json)
    rj.parent.mkdir(parents=True, exist_ok=True)
    rj.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print()
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
