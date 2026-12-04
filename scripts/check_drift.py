"""Compare a new batch with the reference data (the data of the last training).

Usage:
    python check_drift.py --reference data/reference.csv --batch data/batch_drift.csv

For each numeric column we run a Kolmogorov-Smirnov test: "do these two samples
come from the same distribution?". A very small p-value means: no, the column moved.

Result logged in the MLflow experiment `academic_churn-monitoring`.
Contract with the DAG: the LAST line printed is "drift" or "no_drift".
"""
import argparse
import os
from pathlib import Path

os.environ.setdefault("GIT_PYTHON_REFRESH", "quiet")

import mlflow
import pandas as pd
from scipy.stats import ks_2samp

EXPERIMENT = "academic_churn-monitoring"
ALPHA = 0.05  # global risk; divided by the number of columns (Bonferroni)


def read_raw(path):
    df = pd.read_csv(path, sep=";")
    df.columns = df.columns.str.strip()
    return df.drop(columns=["Target"], errors="ignore")  # we watch the inputs, not the answer


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--reference", required=True, type=Path)
    parser.add_argument("--batch", required=True, type=Path)
    args = parser.parse_args()

    mlflow.set_experiment(EXPERIMENT)
    with mlflow.start_run(run_name=f"check-{args.batch.name}"):
        mlflow.log_params({"batch": args.batch.name, "reference": args.reference.name})

        # no reference yet = nothing has been trained: we must train
        if not args.reference.exists():
            print(f"no reference file {args.reference}: first training needed")
            mlflow.log_metric("drift", 1)
            decision = "drift"
        else:
            ref, batch = read_raw(args.reference), read_raw(args.batch)
            columns = ref.select_dtypes("number").columns
            threshold = ALPHA / len(columns)

            drifted = []
            for col in columns:
                stat, p_value = ks_2samp(ref[col], batch[col])
                if p_value < threshold:
                    drifted.append((col, stat, p_value))

            for col, stat, p in drifted:
                print(f"DRIFT on '{col}': ks={stat:.3f} p={p:.2e}")
            print(f"{len(drifted)}/{len(columns)} columns drifted (threshold p < {threshold:.1e})")

            mlflow.log_param("drifted_columns", ", ".join(c for c, _, _ in drifted)[:500] or "none")
            mlflow.log_metrics({
                "n_drifted_columns": len(drifted),
                "share_drifted": len(drifted) / len(columns),
                "max_ks_stat": max((s for _, s, _ in drifted), default=0.0),
                "drift": int(bool(drifted)),
            })
            decision = "drift" if drifted else "no_drift"

    print(decision)  # MUST stay the last line: read by the DAG through XCom


if __name__ == "__main__":
    main()
