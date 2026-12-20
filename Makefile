# PROTAC-Bench pipeline.
#
# Run from WSL (RDKit cannot import under Windows here -- Smart App Control blocks
# its unsigned DLLs; see README.md). From PowerShell:
#
#   wsl -d Ubuntu-24.04 -- bash -c "cd /mnt/e/Protac/protacbench && make all"

PY      ?= $(HOME)/pbvenv/bin/python
RAW     ?= ../_data/protacdb_raw/protac.csv
REPORTS ?= reports

.PHONY: all data splits test benchmark ablation holdout-verify clean-reports help

help:
	@echo "make data            curate raw PROTAC-DB -> data/curated.csv"
	@echo "make splits          build + audit the split protocols"
	@echo "make test            pytest (leakage guard rails)"
	@echo "make benchmark       full protocol x model matrix"
	@echo "make ablation        what the assay context is worth"
	@echo "make all             data -> splits -> test -> benchmark"
	@echo "make holdout-verify  confirm the frozen holdout is intact"
	@echo "make final-eval      score the frozen holdout ONCE (see the warning)"

all: data splits test benchmark

data:
	$(PY) src/data_prep.py --raw $(RAW)

# The freeze is deliberately NOT part of `all`: redrawing it would defeat its
# purpose. It is drawn once, by hand, when the data layer is final.
freeze:
	$(PY) src/freeze_holdout.py

holdout-verify:
	$(PY) src/freeze_holdout.py --verify

splits:
	$(PY) src/splits.py

test:
	$(PY) -m pytest tests/ -q

benchmark:
	$(PY) src/benchmark.py --data data/development.csv --out-prefix $(REPORTS)/full

ablation:
	$(PY) src/benchmark.py --data data/development.csv --no-assay-context \
		--protocols random target publication --models lgbm \
		--out-prefix $(REPORTS)/ablation_noassay

# Scores the held-out publications. This is a ONE-SHOT evaluation: once you have
# looked at this number, iterating against it makes it meaningless.
final-eval:
	@echo "This unlocks the frozen holdout. Ctrl-C now if you are still iterating."
	@sleep 5
	$(PY) src/freeze_holdout.py --unlock
	$(PY) src/benchmark.py --data data/holdout_rows.csv --protocols random \
		--out-prefix $(REPORTS)/FINAL_holdout

clean-reports:
	rm -f $(REPORTS)/*.csv $(REPORTS)/*_run.log
