"""
build_dataset.py -- compose the canonical modelling dataset.

Three independent layers were built separately and have to be joined once, in a
fixed order, so that every downstream number refers to the same table:

    curated.csv            data_prep.py   -- raw PROTAC-DB -> labelled rows
      -> curated_extended  corpus.py      -- + Ribes/PROTAC-Pedia records
      -> + fragments       fragments.py   -- warhead / linker / E3 ligand
      -> + expression      celllines.py   -- DepMap target & E3 abundance
      -> dataset.csv                      -- what models actually train on

Ordering matters: fragments and expression are both row-wise annotations, so they
must be applied AFTER the corpus merge, or the added rows arrive unannotated.

This script is deliberately the only place the layers meet. Each layer stays
independently testable, and `dataset.csv` has exactly one producer.
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))

from manifest import Manifest  # noqa: E402

log = logging.getLogger("build_dataset")


def add_fragments(df: pd.DataFrame, e3_lib: Path, wh_lib: Path) -> pd.DataFrame:
    """Attach warhead / linker / E3-ligand assignments."""
    from fragments import FragmentLibrary, decompose

    library = FragmentLibrary(e3_lib, wh_lib)
    unique = df[["smiles_canonical", "e3_ligase"]].drop_duplicates()
    log.info("fragments: decomposing %d unique (compound, ligase) pairs", len(unique))

    cache: dict[tuple, dict] = {}
    for n, row in enumerate(unique.itertuples(index=False), 1):
        cache[(row.smiles_canonical, row.e3_ligase)] = decompose(
            row.smiles_canonical, library, row.e3_ligase
        ).as_dict()
        if n % 400 == 0:
            log.info("  %d / %d", n, len(unique))

    records = [cache[(r.smiles_canonical, r.e3_ligase)] for r in df.itertuples(index=False)]
    out = pd.concat([df.reset_index(drop=True), pd.DataFrame(records)], axis=1)
    log.info("fragments: %.1f%% of rows have at least one, %.1f%% have both binders",
             100 * (out["frag_method"] != "none").mean(),
             100 * (out["frag_method"] == "library_both").mean())
    return out


def add_expression(df: pd.DataFrame, cache_dir: Path) -> pd.DataFrame:
    """
    Attach DepMap target and E3 expression.

    Optional by design: the 460 MB DepMap download may be absent on a fresh checkout,
    and the benchmark must still run without it. A missing layer is reported, not
    silently filled -- unknown expression and zero expression mean opposite things.
    """
    try:
        import celllines
    except Exception as exc:                                  # pragma: no cover
        log.warning("expression layer unavailable (%s); continuing without it", exc)
        return df

    try:
        annotated = celllines.annotate(df, cache_dir=str(cache_dir))
    except Exception as exc:
        log.warning("expression annotation failed (%s); continuing without it", exc)
        return df

    for col in ("expr_target", "expr_e3"):
        if col in annotated.columns:
            log.info("expression: %s present on %.1f%% of rows",
                     col, 100 * annotated[col].notna().mean())
    return annotated


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--base", default="data/curated_extended.csv",
                    help="corpus-merged rows; falls back to curated.csv if absent")
    ap.add_argument("--fallback", default="data/curated.csv")
    ap.add_argument("--e3-library", default="../_data/protacdb_raw/e3_ligand.csv")
    ap.add_argument("--warhead-library", default="../_data/protacdb_raw/warhead.csv")
    ap.add_argument("--depmap-cache", default="data/depmap")
    ap.add_argument("--out", default="data/dataset.csv")
    ap.add_argument("--report", default="reports/dataset_report.json")
    ap.add_argument("--skip-expression", action="store_true")
    args = ap.parse_args(argv)

    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s",
                        stream=sys.stdout)

    base = Path(args.base)
    if not base.exists():
        log.warning("%s absent -- falling back to %s", base, args.fallback)
        base = Path(args.fallback)

    df = pd.read_csv(base, low_memory=False)
    log.info("base: %d rows from %s", len(df), base)

    man = Manifest.begin("build_dataset", config=vars(args)).add_input(base)

    df = add_fragments(df, Path(args.e3_library), Path(args.warhead_library))
    if not args.skip_expression:
        df = add_expression(df, Path(args.depmap_cache))

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_path, index=False)

    stats = {
        "source": str(base),
        "n_rows": int(len(df)),
        "n_columns": int(len(df.columns)),
        "positives": int((df["label"] == 1).sum()),
        "negatives": int((df["label"] == 0).sum()),
        "pos_rate": round(float(df["label"].mean()), 4),
        "unique_compounds": int(df["smiles_canonical"].nunique()),
        "unique_scaffolds": int(df["scaffold"].nunique()),
        "unique_targets": int(df["target_uniprot"].nunique()),
        "unique_e3": int(df["e3_ligase"].nunique()),
        "unique_cell_lines": int(df["cell_line"].nunique()),
        "unique_dois": int(df["doi"].nunique()),
        "coverage": {
            "cell_line": round(float(df["cell_line"].notna().mean()), 4),
            "treatment_hours": round(float(df["treatment_hours"].notna().mean()), 4),
            "fragment_any": round(float((df.get("frag_method", pd.Series(dtype=str))
                                        != "none").mean()), 4),
            "fragment_both_binders": round(float((df.get("frag_method", pd.Series(dtype=str))
                                                 == "library_both").mean()), 4),
            "expr_target": round(float(df["expr_target"].notna().mean()), 4)
            if "expr_target" in df else None,
            "expr_e3": round(float(df["expr_e3"].notna().mean()), 4)
            if "expr_e3" in df else None,
        },
        "label_source_counts": {k: int(v) for k, v in df["label_source"].value_counts().items()}
        if "label_source" in df else None,
        "source_db_counts": {str(k): int(v) for k, v in df["source_db"].value_counts().items()}
        if "source_db" in df else None,
    }

    Path(args.report).parent.mkdir(parents=True, exist_ok=True)
    Path(args.report).write_text(json.dumps(stats, indent=2), encoding="utf-8")
    man.add_frame("dataset", df).finish(outputs=[args.out, args.report]).write(
        "reports/dataset_manifest.json")

    log.info("wrote %s (%d rows x %d columns)", out_path, len(df), len(df.columns))
    print()
    print(json.dumps(stats, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
