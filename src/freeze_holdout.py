"""
freeze_holdout.py -- carve off a final holdout and lock it, once.

Why this runs before any further model development
--------------------------------------------------
Cross-validation protects against leakage within a run. It does not protect against
the slower failure where the people building the model keep looking at the same
benchmark and gradually fit it: pick the features that score well, keep the
hyperparameters that score well, report the protocol that scores well. Nothing in a
CV loop catches that, and it is how a project talks itself into a number.

So: a holdout is drawn now, its row keys are committed to git, and it is scored
exactly once, at the end, by `--unlock`. Everything in between is cross-validated on
the remaining rows.

The holdout is grouped by PUBLICATION (DOI), not sampled at random. A random holdout
would share papers -- hence compounds, assay conditions and house style -- with the
development set, and would flatter the final number the same way the old tree's
"scaffold split" did. Publication-held-out is the strictest protocol available here.

    python src/freeze_holdout.py                 # draw and freeze
    python src/freeze_holdout.py --verify        # check the freeze is intact
    python src/freeze_holdout.py --unlock        # emit the rows, once, at the end
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from manifest import Manifest, frame_sha256  # noqa: E402

log = logging.getLogger("freeze_holdout")

ROW_KEY = ["smiles_canonical", "target_uniprot", "e3_ligase", "cell_line", "treatment_hours"]


def row_keys(df: pd.DataFrame) -> pd.Series:
    """Stable identity for a measurement row, matching data_prep's dedup key."""
    return df[ROW_KEY].astype("string").fillna("<NA>").agg("|".join, axis=1)


def draw_holdout(df: pd.DataFrame, frac: float, seed: int) -> np.ndarray:
    """
    Choose whole publications until `frac` of rows is reached, preferring a draw whose
    positive rate is close to the full set's so the final number is not decided by an
    unrepresentative class balance.
    """
    rng = np.random.default_rng(seed)
    target_n = int(round(frac * len(df)))
    overall_pos = float(df["label"].mean())

    by_doi = df.groupby("doi", dropna=False).agg(n=("label", "size"), pos=("label", "mean"))
    dois = by_doi.index.to_numpy()

    best, best_score = None, np.inf
    for _ in range(400):
        order = rng.permutation(len(dois))
        chosen, total = [], 0
        for i in order:
            if total >= target_n:
                break
            chosen.append(dois[i])
            total += int(by_doi.iloc[i]["n"])
        mask = df["doi"].isin(chosen).to_numpy()
        if mask.sum() == 0 or df.loc[mask, "label"].nunique() < 2:
            continue
        pos = float(df.loc[mask, "label"].mean())
        # Penalise both an off class balance and an off size.
        score = abs(pos - overall_pos) * 10 + abs(mask.sum() - target_n) / max(target_n, 1)
        if score < best_score:
            best, best_score = mask, score

    if best is None:
        raise RuntimeError("could not draw a usable holdout")
    return np.flatnonzero(best)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", default="data/curated.csv")
    ap.add_argument("--frac", type=float, default=0.15)
    ap.add_argument("--seed", type=int, default=20261220)
    ap.add_argument("--ids", default="data/holdout_ids.json")
    ap.add_argument("--rows-out", default="data/holdout_rows.csv")
    ap.add_argument("--dev-out", default="data/development.csv")
    ap.add_argument("--verify", action="store_true", help="check the freeze is intact")
    ap.add_argument("--unlock", action="store_true",
                    help="materialise the holdout rows for the single final evaluation")
    args = ap.parse_args(argv)

    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s",
                        stream=sys.stdout)

    df = pd.read_csv(args.data, low_memory=False)
    keys = row_keys(df)
    ids_path = Path(args.ids)

    # ---------------- verify / unlock ----------------
    if args.verify or args.unlock:
        if not ids_path.exists():
            log.error("no freeze at %s -- run without --verify/--unlock first", ids_path)
            return 1
        record = json.loads(ids_path.read_text(encoding="utf-8"))
        frozen = set(record["holdout_keys"])
        present = keys.isin(frozen)

        log.info("frozen rows: %d | found in current data: %d", len(frozen), int(present.sum()))
        if int(present.sum()) != len(frozen):
            log.warning("MISMATCH: %d frozen rows are not in the current dataset. "
                        "The holdout is only meaningful against the data it was drawn from.",
                        len(frozen) - int(present.sum()))

        current_digest = frame_sha256(df)
        if current_digest != record["source_digest"]:
            log.warning("the source dataset has CHANGED since the freeze "
                        "(digest %s -> %s). Re-freezing invalidates the one-shot guarantee; "
                        "report this rather than silently re-drawing.",
                        record["source_digest"][:12], current_digest[:12])

        if args.verify:
            print(json.dumps({
                "frozen_rows": len(frozen),
                "found_now": int(present.sum()),
                "source_digest_matches": current_digest == record["source_digest"],
                "frozen_at": record["frozen_at"],
                "dois_held_out": len(record["holdout_dois"]),
            }, indent=2))
            return 0

        out = Path(args.rows_out)
        df[present].to_csv(out, index=False)
        log.warning("UNLOCKED %d holdout rows to %s. This is the single final "
                    "evaluation -- record the result and do not iterate against it.",
                    int(present.sum()), out)
        return 0

    # ---------------- freeze ----------------
    if ids_path.exists():
        log.error("%s already exists. The holdout is frozen; refusing to redraw. "
                  "Delete it deliberately if you genuinely mean to start over.", ids_path)
        return 1

    idx = draw_holdout(df, args.frac, args.seed)
    held = df.iloc[idx]
    dev = df.drop(index=df.index[idx])

    record = {
        "frozen_at": pd.Timestamp.now("UTC").isoformat(),
        "source": args.data,
        "source_digest": frame_sha256(df),
        "seed": args.seed,
        "frac_requested": args.frac,
        "frac_actual": round(len(held) / len(df), 4),
        "n_holdout": int(len(held)),
        "n_development": int(len(dev)),
        "holdout_pos_rate": round(float(held["label"].mean()), 4),
        "development_pos_rate": round(float(dev["label"].mean()), 4),
        "overall_pos_rate": round(float(df["label"].mean()), 4),
        "grouping": "publication (doi)",
        "holdout_dois": sorted(str(d) for d in held["doi"].dropna().unique()),
        "holdout_keys": sorted(row_keys(held).tolist()),
    }
    record["keys_digest"] = hashlib.sha256(
        json.dumps(record["holdout_keys"], sort_keys=True).encode("utf-8")
    ).hexdigest()

    ids_path.parent.mkdir(parents=True, exist_ok=True)
    ids_path.write_text(json.dumps(record, indent=2), encoding="utf-8")
    dev.to_csv(args.dev_out, index=False)

    Manifest.begin("freeze_holdout", config=vars(args), seed=args.seed) \
        .add_input(args.data) \
        .note("holdout grouped by publication; scored exactly once via --unlock") \
        .finish(outputs=[args.ids, args.dev_out]) \
        .write("reports/freeze_manifest.json")

    log.info("froze %d rows (%.1f%%) across %d publications",
             len(held), 100 * len(held) / len(df), len(record["holdout_dois"]))
    log.info("development set: %d rows -> %s", len(dev), args.dev_out)
    print()
    print(json.dumps({k: v for k, v in record.items()
                      if k not in ("holdout_keys", "holdout_dois")}, indent=2))
    print()
    print("From here on, develop against data/development.csv.")
    print("data/holdout_ids.json is committed to git; the rows are not.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
