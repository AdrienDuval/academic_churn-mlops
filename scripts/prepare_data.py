"""Prepare the Students' Dropout dataset (Fiche F).

Reads the raw CSV, creates the binary target `abandon`, checks the data,
and writes a stratified train/test split.

Usage:
    python prepare_data.py --raw data/students_dropout.csv --out data/processed

Outputs in --out:
    train.csv, test.csv  the split, target column last
    report.json          rows, positive rate, etc. (useful for the README/video)

Exits with an error (non-zero code) if a check fails, so Airflow marks the task red.
"""
import argparse
import json
import sys
from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

TARGET = "abandon"
RAW_TARGET = "Target"
POSITIVE_CLASS = "Dropout"
EXPECTED_CLASSES = {"Dropout", "Enrolled", "Graduate"}


def fail(msg):
    print(f"[ERROR] {msg}", file=sys.stderr)
    sys.exit(1)


def load(path):
    if not path.exists():
        fail(f"raw file not found: {path}")
    df = pd.read_csv(path, sep=";")
    df.columns = df.columns.str.strip()  # one column name ends with an invisible tab
    if df.shape[1] == 1:
        fail("only 1 column read: wrong separator? this dataset uses ';'")
    return df


def build_target(df):
    if RAW_TARGET not in df.columns:
        fail(f"column '{RAW_TARGET}' missing")
    unknown = set(df[RAW_TARGET].unique()) - EXPECTED_CLASSES
    if unknown:
        fail(f"unexpected values in '{RAW_TARGET}': {unknown}")
    df[TARGET] = (df[RAW_TARGET] == POSITIVE_CLASS).astype(int)
    return df.drop(columns=[RAW_TARGET])


def check(df):
    n_missing = int(df.isna().sum().sum())
    if n_missing:
        fail(f"{n_missing} missing values")
    non_numeric = df.select_dtypes(exclude="number").columns.tolist()
    if non_numeric:
        fail(f"non-numeric columns (the model needs numbers): {non_numeric}")
    if set(df[TARGET].unique()) != {0, 1}:
        fail(f"target '{TARGET}' is not binary 0/1")
    n_dup = int(df.duplicated().sum())
    if n_dup:
        print(f"[WARN] {n_dup} duplicated rows (kept)")


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--raw", required=True, type=Path, help="raw CSV file")
    parser.add_argument("--out", default="data/processed", type=Path, help="output folder")
    parser.add_argument("--test_size", type=float, default=0.2)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    df = build_target(load(args.raw))
    check(df)

    pos_rate = float(df[TARGET].mean())
    print(f"rows={len(df)} features={df.shape[1] - 1} positive_rate={pos_rate:.3f}")

    # stratify keeps the same ~32% dropouts in train and test
    train, test = train_test_split(
        df, test_size=args.test_size, stratify=df[TARGET], random_state=args.seed
    )

    args.out.mkdir(parents=True, exist_ok=True)
    train.to_csv(args.out / "train.csv", index=False)
    test.to_csv(args.out / "test.csv", index=False)

    report = {
        "raw_file": str(args.raw),
        "rows": len(df),
        "features": df.shape[1] - 1,
        "target": TARGET,
        "positive_rate": round(pos_rate, 4),
        "train_rows": len(train),
        "test_rows": len(test),
        "train_positive_rate": round(float(train[TARGET].mean()), 4),
        "test_positive_rate": round(float(test[TARGET].mean()), 4),
        "seed": args.seed,
    }
    (args.out / "report.json").write_text(json.dumps(report, indent=2))
    print(f"train={len(train)} test={len(test)} -> {args.out}")


if __name__ == "__main__":
    main()
