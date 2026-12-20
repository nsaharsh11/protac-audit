"""
celllines.py -- cell-line biology feature layer for PROTAC-Bench.

PROTAC-DB assay strings carry the cell line the degradation was measured in
("Degradation of BTK in NAMALWA cells after 18 h treatment").  This module
resolves those free-text names to DepMap models and attaches baseline RNA
expression (log2(TPM+1)) for (a) the degradation target and (b) the recruited
E3 ligase, so that downstream models can ask whether assay *context* -- rather
than molecular topology -- carries the signal.

Design notes
------------
* Expression that is unknown for a (cell line, gene) pair is encoded as NaN and
  flagged by an explicit ``*_missing`` column.  It is never imputed to zero:
  "this gene is not expressed here" and "we do not know" are opposite claims.
* Cell-line names that are not cell lines at all (PBMC, "ER-positive breast
  cancer", primary cultures) and non-human lines (4T1, RAW 264.7, NIH-3T3) are
  expected to stay unmatched.  They are listed in the match report rather than
  force-fitted to a human DepMap model.

Data source
-----------
DepMap Public 24Q2 (figshare article 25880521):
  * ``Model.csv``                                    (0.6 MB) -- model metadata
  * ``OmicsExpressionProteinCodingGenesTPMLogp1.csv`` (461 MB) -- log2(TPM+1)
The expression matrix is streamed and re-written as a rounded, gzip-compressed
cache; the 461 MB original is never stored.
"""

from __future__ import annotations

import csv
import gzip
import io
import json
import os
import re
import sys
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Tuple

import numpy as np
import pandas as pd

# --------------------------------------------------------------------------
# paths
# --------------------------------------------------------------------------

_SRC = Path(__file__).resolve().parent
PROJECT_ROOT = _SRC.parent                      # .../protacbench
DEFAULT_CACHE_DIR = PROJECT_ROOT / "data" / "depmap"
DEFAULT_FASTA_DIR = PROJECT_ROOT.parent / "_data" / "uniprot_fasta"

DEPMAP_ARTICLE_ID = 25880521                    # DepMap Public 24Q2
MODEL_FILE = "Model.csv"
EXPRESSION_FILE = "OmicsExpressionProteinCodingGenesTPMLogp1.csv"
EXPRESSION_CACHE = "expression_log2tpm1.csv.gz"
GENE_MAP_CACHE = "uniprot_gene_map.json"

USER_AGENT = "PROTAC-Bench/0.1 (research; cell-line expression annotation)"

# --------------------------------------------------------------------------
# E3 ligase -> HGNC gene symbol
# --------------------------------------------------------------------------

#: PROTAC-DB ``e3_ligase`` value -> candidate gene symbols, first match wins.
E3_GENE_MAP: Dict[str, List[str]] = {
    "CRBN":    ["CRBN"],
    "VHL":     ["VHL"],
    "MDM2":    ["MDM2"],
    "XIAP":    ["XIAP"],
    "CIAP1":   ["BIRC2"],          # cIAP1
    "IAP":     ["BIRC2"],          # PROTAC-DB's generic "IAP" is bestatin/LCL161
                                   # chemistry, i.e. predominantly cIAP1
    "KEAP1":   ["KEAP1"],
    "FEM1B":   ["FEM1B"],
    "DCAF1":   ["DCAF1", "VPRBP"],
    "DCAF16":  ["DCAF16"],
    "UBR BOX": [],                 # N-recognin family, not a single gene
}

#: E3 labels whose gene identity is genuinely ambiguous.
E3_AMBIGUOUS = {"UBR BOX"}

# --------------------------------------------------------------------------
# cell-line name normalisation
# --------------------------------------------------------------------------

# Descriptive words PROTAC-DB glues onto a line name.  Removed before stripping.
_DESCRIPTOR_WORDS = [
    "CELLS", "CELL LINE", "CELL", "WILD-TYPE", "WILD TYPE", "WT",
    "PROSTATE CANCER", "BREAST CANCER", "LUNG CANCER", "GASTRIC CANCER",
    "COLORECTAL CANCER", "OVARIAN CANCER", "FIBROSARCOMA", "NEUROBLASTOMA",
    "GLIOBLASTOMA", "LEUKEMIA", "LEUKAEMIA", "LYMPHOMA", "MYELOMA",
    "T-CELL", "B-CELL", "HUMAN", "MURINE", "MOUSE",
    "CML", "AML", "ALL", "CLL", "DLBCL", "MCL",
    "STABLE", "PARENTAL", "PDX",
]

# Engineered-construct tags appended after a separator.
_CONSTRUCT_TAGS = [
    "HIBIT", "NANOLUC", "NLUC", "LUC", "LUCIFERASE", "EGFP", "GFP", "MCHERRY",
    "HTAU", "FLT3-ITD", "FLT3ITD", "SNCA", "OE-PFF SEEDING", "OE", "PFF",
    "SEEDING", "KNOCKIN", "KI", "KO", "SHRNA", "DOX",
]

#: Normalised PROTAC-DB token -> normalised DepMap ``StrippedCellLineName``.
CELL_LINE_ALIASES: Dict[str, str] = {
    # DepMap keeps the full clone/sub-line name
    "LNCAP": "LNCAPCLONEFGC",
    "U87": "U87MG",
    "U251": "U251MG",
    "SR": "SR786",
    "SUM149": "SUM149PT",
    "CWR22RV1": "22RV1",
    "PC3S1": "PC3",
    "HUH75": "HUH7",          # HuH-7.5 is a HuH-7 derivative
    "JURKATE61": "JURKAT",    # Jurkat Clone E6-1 is the reference Jurkat
    "MM1S": "MM1S",
    "MM1R": "MM1R",
    # punctuation / spacing variants that strip to the same token anyway,
    # kept explicit because they are the aliases the task calls out
    "MOLT4": "MOLT4",
    "HCT116": "HCT116",
    "K562": "K562",
    "NAMALWA": "NAMALWA",
    "MV411": "MV411",
    "RS411": "RS411",
    "MDAMB231": "MDAMB231",
    "DAMB231": "MDAMB231",    # PROTAC-DB typo for MDA-MB-231
    "VCAP": "VCAP",
    # HEK293 family -- DepMap Public has no HEK293 model at all, so these are
    # collapsed onto one canonical token and reported as unmatched rather than
    # mis-assigned to HEK TE (a different, hTERT-immortalised line).
    "HEK293": "HEK293",
    "HEK293T": "HEK293T",
    "HEK293A": "HEK293A",
    "293T": "HEK293T",
    "293FT": "HEK293T",
    "H293T": "HEK293T",
}

#: Strings that name a tissue, a primary culture or a disease, not a cell line.
NOT_A_CELL_LINE = {
    "PBMC", "HPBMC", "PRIMARYSERTOLI", "SERTOLI", "DERMALPAPILLA",
    "HUMANDERMALPAPILLA", "BMDM", "ERPOSITIVE", "ERPOSITIVEBREASTCANCER",
    "EGFR", "PRIMARY", "PRIMARYNEURON", "PRIMARYNEURONS",
    "PRIMARYHEPATOCYTES",
}

#: Non-human lines.  DepMap Public is human-only, so these cannot match and
#: their expression must stay missing.
NON_HUMAN_LINES = {
    "4T1", "B16F10", "NIH3T3", "3T3", "RAW2647", "AML12", "TM3", "BAF3",
    "BA", "MPRO", "XLA", "HEIOC1", "L929", "CT26", "MC38", "NEURO2A",
    "N2A", "C2C12", "PC12",
}

#: Engineered reporter lines built in-house for a specific assay; no DepMap
#: model exists for them.
ENGINEERED_REPORTER_LINES = {"SRD15", "HEK293", "HEK293T", "HEK293A", "231MFP"}

_PAREN_RE = re.compile(r"\([^)]*\)")
_NCIH_RE = re.compile(r"^H(\d{3,4}[A-Z]?)$")


def normalise_cell_line(name: str) -> str:
    """Canonicalise a PROTAC-DB cell-line string to a DepMap-matchable token.

    Uppercases, drops parenthetical annotations, descriptive words and
    engineered-construct tags, removes every non-alphanumeric character, then
    applies a hand-curated alias table.

    >>> normalise_cell_line("MM.1S")
    'MM1S'
    >>> normalise_cell_line("HCT-116")
    'HCT116'
    >>> normalise_cell_line("NCI-H1975")
    'NCIH1975'
    >>> normalise_cell_line("H1975")
    'NCIH1975'
    >>> normalise_cell_line("MV4-11 (WDR5-HiBiT)")
    'MV411'
    >>> normalise_cell_line("LNCaP")
    'LNCAPCLONEFGC'
    >>> normalise_cell_line("")
    ''
    """
    if name is None:
        return ""
    s = str(name).strip().upper()
    if not s or s in {"NA", "N/A", "NAN", "NONE", "-"}:
        return ""

    # parenthetical annotations: "LNCaP (AR T878A)", "MV4-11 (WDR5-HiBiT)"
    s = _PAREN_RE.sub(" ", s)

    # engineered-construct tags, longest first
    for tag in sorted(_CONSTRUCT_TAGS, key=len, reverse=True):
        s = re.sub(r"(?:^|[\s\-_])" + re.escape(tag) + r"(?=$|[\s\-_])", " ", s)

    # descriptive words, longest first
    for word in sorted(_DESCRIPTOR_WORDS, key=len, reverse=True):
        s = re.sub(r"(?:^|\s)" + re.escape(word) + r"(?=$|\s)", " ", s)

    # patient-derived xenograft / donor suffixes: "PDX SJBALL020589"
    s = re.sub(r"\bSJ[A-Z]*\d{4,}\b", " ", s)

    token = re.sub(r"[^A-Z0-9]", "", s)
    if not token:
        return ""

    token = CELL_LINE_ALIASES.get(token, token)

    # bare NCI-H lines are written both ways in PROTAC-DB ("H1975"/"NCI-H1975")
    m = _NCIH_RE.match(token)
    if m:
        token = "NCIH" + m.group(1)

    return CELL_LINE_ALIASES.get(token, token)


# --------------------------------------------------------------------------
# DepMap download / cache
# --------------------------------------------------------------------------

def _figshare_files(article_id: int = DEPMAP_ARTICLE_ID) -> Dict[str, dict]:
    req = urllib.request.Request(
        f"https://api.figshare.com/v2/articles/{article_id}",
        headers={"User-Agent": USER_AGENT},
    )
    with urllib.request.urlopen(req, timeout=120) as fh:
        meta = json.load(fh)
    return {f["name"]: f for f in meta.get("files", [])}


def _download(url: str, dest: Path) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(req, timeout=300) as src, open(tmp, "wb") as out:
        while True:
            chunk = src.read(1 << 20)
            if not chunk:
                break
            out.write(chunk)
    tmp.replace(dest)


def load_model_metadata(cache_dir: os.PathLike | str = DEFAULT_CACHE_DIR) -> pd.DataFrame:
    """DepMap ``Model.csv`` (model id, names, lineage), downloaded once."""
    cache_dir = Path(cache_dir)
    path = cache_dir / MODEL_FILE
    if not path.exists():
        files = _figshare_files()
        if MODEL_FILE not in files:
            raise RuntimeError(f"{MODEL_FILE} not present in DepMap article")
        _download(files[MODEL_FILE]["download_url"], path)
    return pd.read_csv(path, low_memory=False)


def _build_expression_cache(cache_dir: Path, verbose: bool = True) -> Path:
    """Stream the 461 MB DepMap expression CSV into a rounded gzip cache.

    The matrix is models x genes with headers of the form ``SYMBOL (ENTREZ)``.
    Only the symbol is kept; values are rounded to 3 decimals (log2(TPM+1)
    carries nothing like that much precision) and gzipped, which brings the
    cache to a few tens of MB.  The original is never written to disk.
    """
    files = _figshare_files()
    if EXPRESSION_FILE not in files:
        raise RuntimeError(f"{EXPRESSION_FILE} not present in DepMap article")
    info = files[EXPRESSION_FILE]
    if verbose:
        print(f"[celllines] fetching DepMap {EXPRESSION_FILE} "
              f"({info['size'] / 1e6:.1f} MB), streaming to gzip cache",
              file=sys.stderr, flush=True)

    out_path = cache_dir / EXPRESSION_CACHE
    tmp = out_path.with_suffix(".part")
    cache_dir.mkdir(parents=True, exist_ok=True)

    req = urllib.request.Request(info["download_url"],
                                 headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(req, timeout=600) as raw:
        text = io.TextIOWrapper(raw, encoding="utf-8", newline="")
        reader = csv.reader(text)
        header = next(reader)
        genes = ["ModelID"] + [h.split(" (")[0].strip() for h in header[1:]]
        with gzip.open(tmp, "wt", encoding="utf-8", newline="", compresslevel=6) as gz:
            writer = csv.writer(gz)
            writer.writerow(genes)
            for n, row in enumerate(reader, 1):
                out = [row[0]]
                for v in row[1:]:
                    if v == "" or v == "NA":
                        out.append("")
                    else:
                        out.append(f"{float(v):.3f}".rstrip("0").rstrip("."))
                writer.writerow(out)
                if verbose and n % 200 == 0:
                    print(f"[celllines]   {n} models", file=sys.stderr, flush=True)
    tmp.replace(out_path)
    if verbose:
        print(f"[celllines] cache written: {out_path} "
              f"({out_path.stat().st_size / 1e6:.1f} MB)", file=sys.stderr, flush=True)
    return out_path


def load_expression(cache_dir: os.PathLike | str = DEFAULT_CACHE_DIR,
                    genes: Optional[Iterable[str]] = None,
                    verbose: bool = True) -> pd.DataFrame:
    """Baseline RNA expression, log2(TPM+1), indexed by DepMap ``ModelID``.

    Columns are HGNC gene symbols.  Downloads and caches on first call; later
    calls read the local gzip cache.  Pass ``genes`` to read only a subset of
    columns (much faster for the ~160 genes PROTAC-Bench actually needs).
    """
    cache_dir = Path(cache_dir)
    path = cache_dir / EXPRESSION_CACHE
    if not path.exists():
        _build_expression_cache(cache_dir, verbose=verbose)

    usecols = None
    if genes is not None:
        wanted = {g for g in genes if g}
        with gzip.open(path, "rt", encoding="utf-8") as gz:
            header = next(csv.reader(gz))
        usecols = ["ModelID"] + [h for h in header[1:] if h in wanted]

    expr = pd.read_csv(path, index_col=0, usecols=usecols, low_memory=False)
    expr.index.name = "ModelID"
    return expr


# --------------------------------------------------------------------------
# UniProt accession -> gene symbol
# --------------------------------------------------------------------------

def _genes_from_fasta(fasta_dir: Path) -> Dict[str, str]:
    out: Dict[str, str] = {}
    if not fasta_dir.is_dir():
        return out
    for path in sorted(fasta_dir.glob("*.fasta")):
        with open(path, encoding="utf-8") as fh:
            for line in fh:
                if not line.startswith(">"):
                    continue
                acc = re.match(r">\w+\|([^|]+)\|", line)
                gene = re.search(r"\bGN=(\S+)", line)
                if acc and gene:
                    out.setdefault(acc.group(1), gene.group(1))
    return out


def _genes_from_uniprot_api(accessions: List[str], verbose: bool = True) -> Dict[str, str]:
    out: Dict[str, str] = {}
    for i in range(0, len(accessions), 50):
        batch = accessions[i:i + 50]
        query = " OR ".join(f"accession:{a}" for a in batch)
        url = ("https://rest.uniprot.org/uniprotkb/search"
               f"?query={urllib.parse.quote(query)}"
               "&fields=accession,gene_primary&format=tsv&size=500")
        req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
        try:
            with urllib.request.urlopen(req, timeout=60) as fh:
                rows = fh.read().decode("utf-8").splitlines()
        except Exception as exc:                                    # pragma: no cover
            if verbose:
                print(f"[celllines] UniProt query failed: {exc}", file=sys.stderr)
            continue
        for line in rows[1:]:
            parts = line.split("\t")
            if len(parts) >= 2 and parts[1].strip():
                out[parts[0].strip()] = parts[1].split(";")[0].strip()
    return out


def load_uniprot_gene_map(accessions: Iterable[str],
                          cache_dir: os.PathLike | str = DEFAULT_CACHE_DIR,
                          fasta_dir: os.PathLike | str = DEFAULT_FASTA_DIR,
                          verbose: bool = True) -> Dict[str, str]:
    """UniProt accession -> primary HGNC gene symbol.

    Local FASTA headers (``GN=``) first, UniProt REST for the remainder, cached
    as JSON in ``cache_dir``.
    """
    cache_dir, fasta_dir = Path(cache_dir), Path(fasta_dir)
    cache_path = cache_dir / GENE_MAP_CACHE
    mapping: Dict[str, str] = {}
    if cache_path.exists():
        mapping.update(json.loads(cache_path.read_text(encoding="utf-8")))

    wanted = sorted({str(a).strip() for a in accessions
                     if a is not None and str(a).strip()
                     and str(a).strip().lower() != 'nan'})
    missing = [a for a in wanted if a not in mapping]
    if missing:
        mapping.update({k: v for k, v in _genes_from_fasta(fasta_dir).items()
                        if k in missing})
        missing = [a for a in wanted if a not in mapping]
    if missing:
        if verbose:
            print(f"[celllines] resolving {len(missing)} accessions via UniProt REST",
                  file=sys.stderr, flush=True)
        mapping.update(_genes_from_uniprot_api(missing, verbose=verbose))

    cache_dir.mkdir(parents=True, exist_ok=True)
    cache_path.write_text(json.dumps(mapping, indent=1, sort_keys=True),
                          encoding="utf-8")
    return mapping


# --------------------------------------------------------------------------
# cell line -> DepMap model
# --------------------------------------------------------------------------

def build_cell_line_index(models: Optional[pd.DataFrame] = None,
                          cache_dir: os.PathLike | str = DEFAULT_CACHE_DIR
                          ) -> Dict[str, str]:
    """Normalised cell-line token -> DepMap ``ModelID``.

    Indexes ``StrippedCellLineName``, ``CellLineName`` and the leading segment
    of ``CCLEName``; earlier sources win on collision.
    """
    if models is None:
        models = load_model_metadata(cache_dir)
    index: Dict[str, str] = {}
    for _, row in models.iterrows():
        ccle = row.get("CCLEName")
        candidates = [row.get("StrippedCellLineName"), row.get("CellLineName")]
        if isinstance(ccle, str) and ccle:
            candidates.append(ccle.split("_")[0])
        for cand in candidates:
            if not isinstance(cand, str) or not cand:
                continue
            token = re.sub(r"[^A-Z0-9]", "", cand.upper())
            if token:
                index.setdefault(token, row["ModelID"])
    return index


def match_cell_lines(names: Iterable[str],
                     index: Optional[Dict[str, str]] = None,
                     cache_dir: os.PathLike | str = DEFAULT_CACHE_DIR
                     ) -> pd.Series:
    """Map raw PROTAC-DB cell-line strings to DepMap ModelIDs (NaN if unmatched)."""
    if index is None:
        index = build_cell_line_index(cache_dir=cache_dir)
    names = pd.Series(list(names), dtype=object)
    tokens = names.map(normalise_cell_line)
    return tokens.map(lambda t: index.get(t) if t else None)


# --------------------------------------------------------------------------
# annotation
# --------------------------------------------------------------------------

NEW_COLUMNS = [
    "cell_line_depmap_id",
    "expr_target",
    "expr_e3",
    "expr_ratio",
    "expr_target_missing",
    "expr_e3_missing",
]


def _resolve_e3_gene(label: str, available: set) -> Optional[str]:
    if not isinstance(label, str):
        return None
    for cand in E3_GENE_MAP.get(label.strip().upper(), []):
        if cand in available:
            return cand
    return None


def annotate(df: pd.DataFrame,
             expression: Optional[pd.DataFrame] = None,
             cache_dir: os.PathLike | str = DEFAULT_CACHE_DIR,
             fasta_dir: os.PathLike | str = DEFAULT_FASTA_DIR,
             verbose: bool = True) -> pd.DataFrame:
    """Attach cell-line expression features to curated PROTAC rows.

    Adds, per row:

    ``cell_line_depmap_id``  DepMap ModelID the ``cell_line`` string resolved to
    ``expr_target``          log2(TPM+1) of the target gene in that model
    ``expr_e3``              log2(TPM+1) of the recruited E3 ligase gene
    ``expr_ratio``           ``expr_target - expr_e3`` (a log-ratio, since both
                             are already log2)
    ``expr_target_missing``  1 where ``expr_target`` is unknown
    ``expr_e3_missing``      1 where ``expr_e3`` is unknown

    Unknown expression stays NaN -- never 0.
    """
    out = df.copy()

    gene_map = load_uniprot_gene_map(out.get("target_uniprot", pd.Series(dtype=object)),
                                     cache_dir=cache_dir, fasta_dir=fasta_dir,
                                     verbose=verbose)
    target_gene = out.get("target_uniprot", pd.Series(index=out.index, dtype=object)) \
                     .map(lambda a: gene_map.get(str(a).strip()) if pd.notna(a) else None)

    needed = set(g for g in target_gene.dropna().unique())
    for cands in E3_GENE_MAP.values():
        needed.update(cands)

    if expression is None:
        expression = load_expression(cache_dir, genes=needed, verbose=verbose)
    available = set(expression.columns)

    e3_gene = out.get("e3_ligase", pd.Series(index=out.index, dtype=object)) \
                 .map(lambda lab: _resolve_e3_gene(lab, available))

    model_id = match_cell_lines(out.get("cell_line", pd.Series(index=out.index,
                                                              dtype=object)),
                               cache_dir=cache_dir)
    model_id.index = out.index

    def _lookup(gene_series: pd.Series) -> pd.Series:
        vals = np.full(len(out), np.nan)
        for i, (mid, gene) in enumerate(zip(model_id.values, gene_series.values)):
            if mid is None or not isinstance(mid, str) or gene is None:
                continue
            if mid in expression.index and gene in available:
                v = expression.at[mid, gene]
                if pd.notna(v):
                    vals[i] = float(v)
        return pd.Series(vals, index=out.index)

    out["cell_line_depmap_id"] = model_id.values
    out["target_gene"] = target_gene.values
    out["e3_gene"] = e3_gene.values
    out["expr_target"] = _lookup(target_gene)
    out["expr_e3"] = _lookup(e3_gene)
    out["expr_ratio"] = out["expr_target"] - out["expr_e3"]
    out["expr_target_missing"] = out["expr_target"].isna().astype(int)
    out["expr_e3_missing"] = out["expr_e3"].isna().astype(int)
    return out


__all__ = [
    "normalise_cell_line", "load_expression", "load_model_metadata",
    "load_uniprot_gene_map", "build_cell_line_index", "match_cell_lines",
    "annotate", "E3_GENE_MAP", "CELL_LINE_ALIASES", "NOT_A_CELL_LINE",
    "NEW_COLUMNS", "DEFAULT_CACHE_DIR",
]
