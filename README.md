# PROTAC Audit

PROTAC Audit is a benchmark for evaluating models of targeted protein degradation. It helps researchers check what a train/test split actually holds out and measure how potency ranking changes when both the target and compound are unseen.

## What we built

- **A curated benchmark dataset.** We assembled 3,204 measurements covering 2,322 compounds, 158 targets, and 379 publications. We recovered cell line for 97.4% of measurements and treatment duration for 74.4%. The [dataset report](reports/dataset_report.json) records coverage and label sources.
- **Potency data that retain censored measurements.** Of 2,112 usable DC50 measurements, 266 have an upper or lower bound. The [potency dataset](data/dataset_potency.csv) preserves those bounds, so models that support censoring can use results such as `>100 nM`. See the [potency report](reports/potency_report.json).
- **Six evaluation protocols with overlap checks.** Random, scaffold, warhead, target, E3 ligase, and publication splits expose different kinds of transfer. The [split audit](src/splits.py) measures how often test compounds, scaffolds, warheads, targets, cell lines, and publications also appear in training.

![Bar chart of curated dataset coverage. Cell line is available for 97.4% of measurements, treatment duration for 74.4%, and usable DC50 for 65.9%.](docs/images/dataset-coverage.png)

## What we found

Across 40 leave-one-target-out (LOTO) folds, the censored accelerated failure time (AFT) model averaged **0.374 Spearman correlation**. Removing training rows with compounds present in each fold’s test set reduced the mean to **0.186**. Removing the same number of training rows at random gave **0.373**, averaged across five seeds per fold. All three conditions scored the same test rows within each fold. See the [experiment summary](reports/doublecold.json) and [per-fold results](reports/doublecold_folds.csv).

![Bar chart of mean Spearman correlation over 40 target folds. Standard LOTO scores 0.374, double-cold 0.186, and random removal 0.373.](docs/images/double-cold-results.png)

Use a target split to evaluate transfer to unseen targets. If your application also needs to rank unseen compounds, use a double-cold split and report overlap alongside the score.

## Run it on your own models

Use Linux or WSL and Python 3.12. Run from the repository root. The commands below use the supplied development datasets and write fresh reports under `reports/local/`.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.lock pytest
python -m pytest tests -q

mkdir -p reports/local
python src/splits.py --data data/development.csv \
  --out reports/local/split_audit.csv
python src/benchmark.py --data data/development.csv \
  --protocols random target --models lgbm --out-prefix reports/local/classification
python src/doublecold.py --data data/development_potency.csv \
  --out-prefix reports/local/doublecold
```

| If you want to… | Start here |
| --- | --- |
| Bring your own classifier | [Classification benchmark](src/benchmark.py) and [split definitions](src/splits.py) |
| Compare potency models | [Potency benchmark](src/potency_benchmark.py) and [development potency dataset](data/development_potency.csv) |
| Inspect the experimental workflow in Colab | [Controlled split notebook](notebooks/protac_audit_upgrades.ipynb) |
| Trace a measurement to its source | [Data provenance and upstream attribution](data/LICENSE-DATA.md) |

## Licence and attribution

The code is [MIT licensed](LICENSE). The curated data are CC BY 4.0. The measurements come from the primary literature and upstream databases, including PROTAC-DB and PROTAC-Pedia. See the [data licence and provenance](data/LICENSE-DATA.md) for citations and upstream terms.
