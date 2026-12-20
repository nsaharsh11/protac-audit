# Licence and provenance for the curated data

The curated dataset in this directory is released under
**Creative Commons Attribution 4.0 International (CC-BY-4.0)**.

## It is derived, not original

Every measurement here was reported by someone else. This dataset's contribution is
curation: assay-context recovery, fragment decomposition, censoring representation and
provenance tracking. The underlying measurements belong to the primary literature and to
the databases below, and their terms flow through to anyone using this file.

| source | role here | cite |
|---|---|---|
| PROTAC-DB (2.0 / 3.0) | majority of measurements; component tables for fragment decomposition | doi:10.1093/nar/gkac946, doi:10.1093/nar/gkae768 |
| PROTAC-Pedia | additional records, reached via the Ribes et al. redistribution | protacpedia.weizmann.ac.il |
| Ribes et al. 2024 | openly licensed redistribution through which PROTAC-Pedia and some PROTAC-DB records were obtained | doi:10.1016/j.ailsci.2024.100104 |

`source` and `label_source` columns record per-row provenance. Please cite the primary
databases alongside this dataset; citing only this file would misattribute the
measurements.

## Not included in this repository

- **DepMap expression data.** The `expr_*` columns are derived from DepMap Public 24Q2,
  which carries its own terms. The matrix is not redistributed here; `src/celllines.py`
  regenerates the columns from a local DepMap download.
- **Third-party docked structures.** PROTAC-8K conformers used for reference are not
  ours to redistribute.
- **Frozen holdout rows.** Only the row *keys* are committed (`data/holdout_ids.json`),
  so the holdout can be reconstructed and verified without being trained on. This is
  deliberate: a holdout published in full stops being a holdout.

## A caution on labels

Binary labels are a thresholding of continuous readouts and are not interchangeable
across papers. Cross-source disagreement is 2.3% in this corpus, and some of that
reflects genuine differences in assay conditions rather than error. Prefer the continuous
columns (`pdc50`, `dc50_lower`, `dc50_upper`, `dmax_frac`) where your method allows, and
read `censoring` before using `pdc50`: it is defined only where the measurement is exact.
