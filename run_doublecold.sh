#!/usr/bin/env bash
cd /mnt/e/Protac/protacbench
export PB_THREADS=4
"$HOME/pbvenv/bin/python" src/doublecold.py "$@" > "${LOGFILE:-reports/doublecold_run.log}" 2>&1
echo exit=$? >> "${LOGFILE:-reports/doublecold_run.log}"
