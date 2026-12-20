# protac-audit

This repository contains a benchmark for evaluating PROTAC degradation models. It includes data curation, fragment identification, leakage-aware splits, and classification and potency regression workflows.

## Run the benchmark

Use a Linux environment or WSL on Windows. See [setup_wsl.sh](setup_wsl.sh) for setup and [requirements.lock](requirements.lock) for pinned dependencies.

```bash
pip install -r requirements.lock
python -m pytest tests -q
python src/benchmark.py --help
python src/potency_benchmark.py --help
```

The [Colab notebook](notebooks/protac_audit_upgrades.ipynb) runs the controlled split experiments. Use [data/development.csv](data/development.csv) and [data/development_potency.csv](data/development_potency.csv) for model development. See [data provenance and licence terms](data/LICENSE-DATA.md) and the [code licence](LICENSE).
