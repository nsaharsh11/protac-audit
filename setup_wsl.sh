#!/usr/bin/env bash
# Build the Linux-side environment for protacbench.
#
# Why WSL: this machine enforces Windows Smart App Control, which blocks the
# unsigned DLLs shipped in RDKit's PyPI wheels. RDKit therefore cannot import
# under any Windows interpreter here. WSL has no such policy, so the chemistry
# runs there against the same files on /mnt/e. Nothing about the machine's
# security configuration needs to change.
set -euo pipefail

VENV="${VENV:-$HOME/pbvenv}"
UV="$HOME/.local/bin/uv"

if [ ! -x "$UV" ]; then
  UV="$(command -v uv || true)"
fi

if [ -n "$UV" ] && [ -x "$UV" ]; then
  "$UV" venv --python 3.12 "$VENV"
  "$UV" pip install --python "$VENV/bin/python" \
    rdkit pandas numpy scikit-learn lightgbm xgboost scipy joblib tqdm
else
  python3 -m venv "$VENV"
  "$VENV/bin/pip" install --upgrade pip
  "$VENV/bin/pip" install rdkit pandas numpy scikit-learn lightgbm xgboost scipy joblib tqdm
fi

echo "--- verify ---"
"$VENV/bin/python" - <<'PY'
from rdkit import Chem
import lightgbm, xgboost, sklearn, pandas, numpy
print("rdkit OK   :", Chem.MolToSmiles(Chem.MolFromSmiles("CCO")))
print("lightgbm   :", lightgbm.__version__)
print("xgboost    :", xgboost.__version__)
print("scikit     :", sklearn.__version__)
print("pandas     :", pandas.__version__)
print("numpy      :", numpy.__version__)
PY
