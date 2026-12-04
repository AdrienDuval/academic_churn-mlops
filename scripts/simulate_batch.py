"""Create a new batch of students, with or without drift.

Manual mode (fixed batches for the demo):
    python simulate_batch.py --source data/students_dropout.csv --out data/batch_ok.csv    --drift none
    python simulate_batch.py --source data/students_dropout.csv --out data/batch_drift.csv --drift admission

Weekly mode (used by the scheduled DAG):
    python simulate_batch.py --source data/reference.csv --data_root data --drift random
    -> picks a drift type at random, writes data/batches/batch_<timestamp>_<drift>.csv
    -> last line printed = the file path relative to data_root (read by the DAG through XCom)

The batch has the same format as the raw file (';' separator, Target column),
so the pipeline can check, prepare and train on it like the original.

Drift types (each one changes ONE variable):
    none       random sample of students, nothing changed
    admission  "Admission grade" lowered (a weaker intake of students)
    tuition    more students no longer up to date with tuition fees (money problems)
    age        students older at enrollment (more adults going back to school)
"""
import argparse
import random
from datetime import datetime
from pathlib import Path

import pandas as pd

DRIFTS = ["none", "admission", "tuition", "age"]
RANDOM_WEIGHTS = [0.5, 0.5 / 3, 0.5 / 3, 0.5 / 3]  # 1 week in 2 without drift


def apply_drift(batch, drift, rng):
    if drift == "admission":
        col, shift = "Admission grade", -rng.uniform(15, 30)
        before = batch[col].mean()
        batch[col] = (batch[col] + shift).clip(lower=0)
    elif drift == "tuition":
        col, share = "Tuition fees up to date", rng.uniform(0.3, 0.5)
        before = batch[col].mean()
        hit = batch.sample(frac=share, random_state=rng.randint(0, 10**6)).index
        batch.loc[hit, col] = 0
    elif drift == "age":
        col, shift = "Age at enrollment", rng.randint(4, 8)
        before = batch[col].mean()
        batch[col] = batch[col] + shift
    else:
        print("no drift applied: random sample of students")
        return batch
    print(f"drift '{drift}' applied: '{col}' mean {before:.2f} -> {batch[col].mean():.2f}")
    return batch


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", required=True, type=Path)
    parser.add_argument("--drift", default="none", choices=DRIFTS + ["random"])
    parser.add_argument("--out", type=Path, help="output file (manual mode)")
    parser.add_argument("--data_root", type=Path, help="data folder (weekly mode: writes into batches/)")
    parser.add_argument("--size", type=int, default=2000, help="number of students in the batch")
    parser.add_argument("--seed", type=int, default=None, help="fix it for a reproducible batch")
    args = parser.parse_args()

    if not args.out and not args.data_root:
        parser.error("give --out (manual mode) or --data_root (weekly mode)")

    rng = random.Random(args.seed)
    drift = rng.choices(DRIFTS, RANDOM_WEIGHTS)[0] if args.drift == "random" else args.drift

    df = pd.read_csv(args.source, sep=";")
    df.columns = df.columns.str.strip()
    # sample with replacement: works even if the source is smaller than the batch
    batch = df.sample(n=args.size, replace=len(df) < args.size,
                      random_state=rng.randint(0, 10**6)).reset_index(drop=True)
    batch = apply_drift(batch, drift, rng)

    if args.out:
        out = args.out
    else:
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        out = args.data_root / "batches" / f"batch_{stamp}_{drift}.csv"

    out.parent.mkdir(parents=True, exist_ok=True)
    batch.to_csv(out, sep=";", index=False)
    print(f"batch of {len(batch)} rows ({drift}) -> {out}")

    if args.data_root:
        print(out.relative_to(args.data_root).as_posix())  # last line: read by the DAG


if __name__ == "__main__":
    main()
