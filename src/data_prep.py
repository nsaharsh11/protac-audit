"""
data_prep.py -- build a curated PROTAC degradation dataset from raw PROTAC-DB.

Why this exists
---------------
Every earlier attempt in this tree collapsed the 9,380-row PROTAC-DB dump into
~1,500 rows keyed on (SMILES, target, E3) and threw away the assay context.
That discards the two things the 2026 literature says carry the most signal:

  * the cell line the degradation was measured in
  * the treatment duration

Both are encoded in the free-text `Assay (DC50/Dmax)` column, e.g.
    "Degradation of BTK in NAMALWA cells after 24 h treatment"

It also threw away `Article DOI`, which is what makes a *publication-held-out*
split possible -- the strictest honest evaluation available for this task.

Output: data/curated.csv, one row per (compound, target, E3, cell line, time).
"""

from __future__ import annotations

import argparse
import json
import logging
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

log = logging.getLogger("data_prep")

# --------------------------------------------------------------------------
# Assay-string parsing
# --------------------------------------------------------------------------

# "Degradation of BTK in NAMALWA cells after 18 h treatment"
# "Degradation of WT/Exon 20 Ins EGFR in OVCAR8/HeLa cells after 24 h treatment"
_CELL_RE = re.compile(r"\bin\s+(.+?)\s+cells?\b", re.IGNORECASE)
_TIME_RE = re.compile(r"after\s+([0-9]+(?:\.[0-9]+)?)\s*(h|hr|hrs|hour|hours|d|day|days|min)\b", re.IGNORECASE)

_TIME_TO_HOURS = {
    "h": 1.0, "hr": 1.0, "hrs": 1.0, "hour": 1.0, "hours": 1.0,
    "d": 24.0, "day": 24.0, "days": 24.0,
    "min": 1.0 / 60.0,
}


def parse_cell_line(assay: object) -> str | None:
    """Extract the cell line from a PROTAC-DB assay description."""
    if not isinstance(assay, str):
        return None
    m = _CELL_RE.search(assay)
    if not m:
        return None
    cell = m.group(1).strip()
    # Multi-cell assays ("OVCAR8/HeLa") -- keep the first, record the rest nowhere.
    # Splitting into separate rows would duplicate one measurement across lines.
    cell = cell.split("/")[0].strip()
    # Strip leading qualifiers the regex may have swallowed.
    cell = re.sub(r"^(the|a|an)\s+", "", cell, flags=re.IGNORECASE)
    cell = cell.strip(" ,;:")
    if not cell or len(cell) > 40:
        return None
    return cell.upper()


def parse_treatment_hours(assay: object) -> float | None:
    """Extract treatment duration in hours."""
    if not isinstance(assay, str):
        return None
    m = _TIME_RE.search(assay)
    if not m:
        return None
    try:
        value = float(m.group(1))
    except ValueError:
        return None
    unit = m.group(2).lower()
    hours = value * _TIME_TO_HOURS.get(unit, 1.0)
    # Guard against parse artefacts (a "2026 h treatment" is a typo, not an assay).
    if not (0.0 < hours <= 336.0):
        return None
    return hours


# --------------------------------------------------------------------------
# Numeric coercion
# --------------------------------------------------------------------------

# PROTAC-DB stores qualified values as strings: ">100", "~5.6", "1.2-3.4", "10 nM".
_NUM_RE = re.compile(r"[-+]?[0-9]*\.?[0-9]+(?:[eE][-+]?[0-9]+)?")

# A hyphenated range must be matched BEFORE the general number regex. That regex
# accepts a leading sign, so "1.2-3.4" otherwise parses as [1.2, -3.4] and averages
# to -1.1 -- a negative DC50, silently. Both bounds here are unsigned by construction.
_RANGE_RE = re.compile(
    r"^\s*([0-9]*\.?[0-9]+(?:[eE][-+]?[0-9]+)?)\s*[-–—]\s*"
    r"([0-9]*\.?[0-9]+(?:[eE][-+]?[0-9]+)?)\s*$"
)


def coerce_numeric(value: object) -> tuple[float | None, str | None]:
    """
    Parse a PROTAC-DB numeric cell.

    Returns (value, qualifier) where qualifier is one of None, '>', '<', '~'.
    A range ("1.2-3.4") returns its midpoint. Returns (None, None) if unparseable.
    """
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return None, None
    if isinstance(value, (int, float)):
        return float(value), None

    s = str(value).strip()
    if not s or s.lower() in {"nan", "none", "n/a", "na", "-", "nd"}:
        return None, None

    qualifier = None
    if s.startswith(">") or ">" in s[:2]:
        qualifier = ">"
    elif s.startswith("<") or "<" in s[:2]:
        qualifier = "<"
    elif s.startswith("~") or s.startswith("≈"):
        qualifier = "~"

    # Strip a leading qualifier so ">10-20" still reads as a range.
    body = s.lstrip("><~≈ ").strip()

    span = _RANGE_RE.match(body)
    if span:
        try:
            low, high = float(span.group(1)), float(span.group(2))
        except ValueError:
            return None, qualifier
        return float((low + high) / 2.0), qualifier

    nums = _NUM_RE.findall(s)
    if not nums:
        return None, qualifier
    try:
        return float(nums[0]), qualifier
    except ValueError:
        return None, qualifier


# --------------------------------------------------------------------------
# Labelling
# --------------------------------------------------------------------------

def _missing_to_none(value: object) -> float | None:
    """Normalise NaN / pd.NA / None to None, leaving real numbers alone."""
    if value is None:
        return None
    try:
        if pd.isna(value):
            return None
    except (TypeError, ValueError):
        return None
    return float(value)


def assign_label(
    dc50: float | None,
    dc50_qual: str | None,
    dmax: float | None,
    pct_deg: float | None,
    dc50_nm: float,
    dmax_pct: float,
    pct_deg_active: float,
    pct_deg_inactive: float,
) -> tuple[int | None, str]:
    """
    Binary degradation label.

    Active   := DC50 <= dc50_nm AND (Dmax missing OR Dmax >= dmax_pct)
    Inactive := DC50 >  dc50_nm OR  Dmax < dmax_pct
    Fallback := percent degradation above/below the two pct thresholds.

    Rows that satisfy neither (e.g. 60% degradation with no DC50, sitting in the
    ambiguous band) return None and are dropped -- forcing them to a class is how
    you manufacture label noise that then looks like a modelling failure.

    Returns (label, provenance) so every label can be traced to its readout.
    """
    # Once a parsed column round-trips through a pandas float64 Series, a missing
    # readout arrives here as NaN, not None -- and `nan is not None` is True, so a
    # naive None check silently labels every unmeasured row as inactive.
    dc50 = _missing_to_none(dc50)
    dmax = _missing_to_none(dmax)
    pct_deg = _missing_to_none(pct_deg)

    # A ">" qualifier on DC50 means "did not reach 50% at the top dose" -> inactive.
    if dc50 is not None and dc50_qual == ">":
        return 0, "dc50_greater_than"

    if dc50 is not None:
        potent = dc50 <= dc50_nm
        if dmax is not None:
            deep = dmax >= dmax_pct
            if potent and deep:
                return 1, "dc50+dmax"
            if (not potent) or (not deep):
                return 0, "dc50+dmax"
        else:
            return (1, "dc50_only") if potent else (0, "dc50_only")

    if dmax is not None and dc50 is None:
        # Dmax alone is a weak readout; only the extremes are trustworthy.
        if dmax >= dmax_pct:
            return 1, "dmax_only"
        if dmax < dmax_pct * 0.5:
            return 0, "dmax_only"
        return None, "dmax_ambiguous"

    if pct_deg is not None:
        if pct_deg >= pct_deg_active:
            return 1, "percent_degradation"
        if pct_deg <= pct_deg_inactive:
            return 0, "percent_degradation"
        return None, "percent_ambiguous"

    return None, "no_readout"


# --------------------------------------------------------------------------
# SMILES handling
# --------------------------------------------------------------------------

def canonical_smiles(smiles: object) -> str | None:
    """RDKit canonical SMILES, or None if the string does not parse."""
    from rdkit import Chem

    if not isinstance(smiles, str) or not smiles.strip():
        return None
    mol = Chem.MolFromSmiles(smiles.strip())
    if mol is None:
        return None
    return Chem.MolToSmiles(mol, canonical=True)


def murcko_scaffold(smiles: object) -> str | None:
    """Bemis-Murcko scaffold SMILES, or None."""
    from rdkit import Chem
    from rdkit.Chem.Scaffolds import MurckoScaffold

    if not isinstance(smiles, str) or not smiles.strip():
        return None
    mol = Chem.MolFromSmiles(smiles.strip())
    if mol is None:
        return None
    try:
        return Chem.MolToSmiles(MurckoScaffold.GetScaffoldForMol(mol), canonical=True)
    except Exception:
        return None


# --------------------------------------------------------------------------
# Fragment merge
# --------------------------------------------------------------------------

def attach_fragments(df: pd.DataFrame, fragment_csvs: list[Path]) -> pd.DataFrame:
    """
    Left-join warhead / linker / E3-ligand SMILES from previously decomposed
    datasets, matching on canonical PROTAC SMILES.

    PROTAC-DB's own warhead.csv / linker.csv / e3_ligand.csv use a separate
    Compound ID namespace and cannot be joined to protac.csv, so the fragments
    have to come from an already-decomposed table.
    """
    column_sets = [
        ("protac_smiles", "warhead_smiles", "linker_smiles", "e3_ligase_smiles"),
        ("protac_smiles", "smiles_target_lig", "smiles_linker", "smiles_e3_lig"),
    ]

    frames = []
    for path in fragment_csvs:
        if not path.exists():
            log.warning("fragment source missing, skipping: %s", path)
            continue
        try:
            raw = pd.read_csv(path, low_memory=False)
        except Exception as exc:
            log.warning("could not read %s: %s", path, exc)
            continue
        for cols in column_sets:
            if all(c in raw.columns for c in cols):
                sub = raw[list(cols)].copy()
                sub.columns = ["protac_smiles", "warhead_smiles", "linker_smiles", "e3_ligase_smiles"]
                frames.append(sub)
                log.info("fragments: %d rows from %s", len(sub), path.name)
                break

    if not frames:
        log.warning("no fragment sources usable -- fragment columns will be empty")
        for c in ("warhead_smiles", "linker_smiles", "e3_ligase_smiles"):
            df[c] = None
        return df

    frags = pd.concat(frames, ignore_index=True)
    frags["_key"] = frags["protac_smiles"].map(canonical_smiles)
    frags = frags.dropna(subset=["_key"]).drop_duplicates(subset=["_key"], keep="first")
    frags = frags.drop(columns=["protac_smiles"])

    merged = df.merge(frags, left_on="smiles_canonical", right_on="_key", how="left")
    merged = merged.drop(columns=["_key"])
    got = merged["warhead_smiles"].notna().sum()
    log.info("fragment coverage: %d/%d rows (%.1f%%)", got, len(merged), 100.0 * got / max(len(merged), 1))
    return merged


# --------------------------------------------------------------------------
# Main
# --------------------------------------------------------------------------

def build(args: argparse.Namespace) -> pd.DataFrame:
    raw_path = Path(args.raw)
    log.info("reading %s", raw_path)
    df = pd.read_csv(raw_path, low_memory=False)
    log.info("raw rows: %d, columns: %d", len(df), len(df.columns))
    n_raw = len(df)

    out = pd.DataFrame(index=df.index)
    out["compound_id"] = df.get("Compound ID")
    out["smiles_raw"] = df["Smiles"]
    out["target_uniprot"] = df.get("Uniprot")
    out["target_name"] = df.get("Target")
    out["e3_ligase"] = df["E3 ligase"].astype(str).str.strip().str.upper()
    out["doi"] = df.get("Article DOI")
    out["pdb"] = df.get("PDB")

    # ---- assay context: the part every earlier attempt discarded ----
    assay = df.get("Assay (DC50/Dmax)")
    assay_pct = df.get("Assay (Percent degradation)")
    # Prefer the DC50/Dmax assay string; fall back to the percent-degradation one.
    assay_combined = assay.where(assay.notna(), assay_pct) if assay is not None else assay_pct
    out["assay_text"] = assay_combined
    out["cell_line"] = assay_combined.map(parse_cell_line)
    out["treatment_hours"] = assay_combined.map(parse_treatment_hours)

    # ---- readouts ----
    dc50_parsed = df["DC50 (nM)"].map(coerce_numeric)
    out["dc50_nm"] = [v for v, _ in dc50_parsed]
    out["dc50_qualifier"] = [q for _, q in dc50_parsed]
    out["dmax_pct"] = [v for v, _ in df["Dmax (%)"].map(coerce_numeric)]
    out["percent_degradation"] = [v for v, _ in df["Percent degradation (%)"].map(coerce_numeric)]

    # ---- physicochemical columns PROTAC-DB already computed ----
    for src, dst in [
        ("Molecular Weight", "mw"),
        ("XLogP3", "xlogp3"),
        ("Heavy Atom Count", "heavy_atoms"),
        ("Ring Count", "rings"),
        ("Hydrogen Bond Acceptor Count", "hba"),
        ("Hydrogen Bond Donor Count", "hbd"),
        ("Rotatable Bond Count", "rotatable_bonds"),
        ("Topological Polar Surface Area", "tpsa"),
    ]:
        if src in df.columns:
            out[dst] = [v for v, _ in df[src].map(coerce_numeric)]

    # ---- labels ----
    labelled = [
        assign_label(
            r.dc50_nm, r.dc50_qualifier, r.dmax_pct, r.percent_degradation,
            args.dc50_threshold, args.dmax_threshold,
            args.pct_active, args.pct_inactive,
        )
        for r in out.itertuples()
    ]
    out["label"] = [lab for lab, _ in labelled]
    out["label_source"] = [src for _, src in labelled]

    n_with_readout = out["label"].notna().sum()
    log.info("rows with a usable label: %d / %d", n_with_readout, n_raw)
    out = out[out["label"].notna()].copy()
    out["label"] = out["label"].astype(int)

    # ---- chemistry ----
    log.info("canonicalising SMILES ...")
    out["smiles_canonical"] = out["smiles_raw"].map(canonical_smiles)
    bad = out["smiles_canonical"].isna().sum()
    if bad:
        log.warning("dropping %d rows whose SMILES do not parse", bad)
    out = out.dropna(subset=["smiles_canonical"]).copy()

    log.info("computing Murcko scaffolds ...")
    out["scaffold"] = out["smiles_canonical"].map(murcko_scaffold)

    # ---- fragments ----
    out = attach_fragments(out, [Path(p) for p in args.fragments])
    out["warhead_scaffold"] = out["warhead_smiles"].map(
        lambda s: murcko_scaffold(s) if isinstance(s, str) else None
    )

    # ---- de-duplication ----
    # One row per distinct measurement context. Replicates of the SAME context
    # are collapsed by majority label; a genuine tie is dropped as unresolvable.
    key = ["smiles_canonical", "target_uniprot", "e3_ligase", "cell_line", "treatment_hours"]
    before = len(out)
    # fillna before astype(str): pandas keeps float NaN through .astype(str) on a
    # float column, and "|".join then dies on the non-str item.
    out["_dupe_key"] = out[key].astype("string").fillna("<NA>").agg("|".join, axis=1)

    agreed = out.groupby("_dupe_key")["label"].agg(["mean", "size"])
    ties = agreed[(agreed["mean"] == 0.5) & (agreed["size"] > 1)].index
    if len(ties):
        log.warning("dropping %d rows in %d contradictory replicate groups", int(agreed.loc[ties, "size"].sum()), len(ties))
        out = out[~out["_dupe_key"].isin(ties)]

    out["replicate_count"] = out.groupby("_dupe_key")["label"].transform("size")
    out = out.sort_values(["_dupe_key", "label"]).drop_duplicates(subset=["_dupe_key"], keep="last")
    out = out.drop(columns=["_dupe_key"])
    log.info("de-duplication: %d -> %d rows", before, len(out))

    # ---- report ----
    out = out.reset_index(drop=True)
    stats = {
        "raw_rows": int(n_raw),
        "final_rows": int(len(out)),
        "positives": int((out["label"] == 1).sum()),
        "negatives": int((out["label"] == 0).sum()),
        "pos_rate": round(float(out["label"].mean()), 4),
        "unique_compounds": int(out["smiles_canonical"].nunique()),
        "unique_scaffolds": int(out["scaffold"].nunique()),
        "unique_targets": int(out["target_uniprot"].nunique()),
        "unique_e3": int(out["e3_ligase"].nunique()),
        "unique_cell_lines": int(out["cell_line"].nunique()),
        "unique_dois": int(out["doi"].nunique()),
        "cell_line_coverage": round(float(out["cell_line"].notna().mean()), 4),
        "treatment_hours_coverage": round(float(out["treatment_hours"].notna().mean()), 4),
        "fragment_coverage": round(float(out["warhead_smiles"].notna().mean()), 4),
        "label_source_counts": {k: int(v) for k, v in out["label_source"].value_counts().items()},
        "thresholds": {
            "dc50_nm": args.dc50_threshold,
            "dmax_pct": args.dmax_threshold,
            "pct_active": args.pct_active,
            "pct_inactive": args.pct_inactive,
        },
    }
    return out, stats


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--raw", default="../_data/protacdb_raw/protac.csv",
                    help="raw PROTAC-DB protac.csv")
    ap.add_argument("--fragments", nargs="*", default=[
        "../_data/protacpred/split_scaffold/train.csv",
        "../_data/protacpred/split_scaffold/val.csv",
        "../_data/protacpred/split_scaffold/test.csv",
        "../SE3LRF2/webapp/data/train.csv",
        "../SE3LRF2/webapp/data/val.csv",
        "../SE3LRF2/webapp/data/test.csv",
    ], help="already-decomposed datasets to source warhead/linker/E3 SMILES from")
    ap.add_argument("--out", default="data/curated.csv")
    ap.add_argument("--report", default="reports/curation_report.json")
    ap.add_argument("--dc50-threshold", type=float, default=100.0,
                    help="DC50 (nM) at or below which a PROTAC counts as potent")
    ap.add_argument("--dmax-threshold", type=float, default=60.0,
                    help="Dmax (%%) at or above which degradation counts as deep")
    ap.add_argument("--pct-active", type=float, default=70.0,
                    help="percent degradation at or above which a row is active")
    ap.add_argument("--pct-inactive", type=float, default=30.0,
                    help="percent degradation at or below which a row is inactive")
    ap.add_argument("-v", "--verbose", action="store_true")
    args = ap.parse_args(argv)

    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(asctime)s [%(levelname)s] %(message)s",
        stream=sys.stdout,
    )

    df, stats = build(args)

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_path, index=False)
    log.info("wrote %s (%d rows)", out_path, len(df))

    report_path = Path(args.report)
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(stats, indent=2), encoding="utf-8")
    log.info("wrote %s", report_path)

    print()
    print(json.dumps(stats, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
