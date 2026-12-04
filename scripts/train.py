"""Train a model on train.csv, evaluate on test.csv, log everything to MLflow.

Usage:
    python train.py --data data/processed --model logreg --class_weight balanced

Contract with the DAG: the LAST line printed is the MLflow run_id (Airflow pushes it to XCom).
"""
import argparse
import os
import sys
from pathlib import Path

os.environ.setdefault("GIT_PYTHON_REFRESH", "quiet")  # no git in the container: silence the warning

import mlflow
import mlflow.sklearn
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

TARGET = "abandon"
EXPERIMENT = "academic_churn"
SEED = 42


def build_model(name, class_weight):
    cw = None if class_weight == "none" else "balanced"
    if name == "logreg":
        # scaler inside the pipeline: features have very different scales
        return make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000, class_weight=cw))
    if name == "rf":
        # many independent trees, each votes
        return RandomForestClassifier(n_estimators=200, class_weight=cw, random_state=SEED, n_jobs=-1)
    if name == "gb":
        # trees built one after the other, each one corrects the errors of the previous ones
        return HistGradientBoostingClassifier(class_weight=cw, random_state=SEED)
    raise ValueError(f"unknown model: {name}")


MODELS = ["logreg", "rf", "gb"]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default="data/processed", type=Path)
    parser.add_argument("--model", default="logreg", choices=MODELS)
    parser.add_argument("--class_weight", default="none", choices=["none", "balanced"])
    args = parser.parse_args()

    for f in ("train.csv", "test.csv"):
        if not (args.data / f).exists():
            print(f"[ERROR] {args.data / f} not found: run prepare_data first", file=sys.stderr)
            sys.exit(1)

    train = pd.read_csv(args.data / "train.csv")
    test = pd.read_csv(args.data / "test.csv")
    X_train, y_train = train.drop(columns=[TARGET]), train[TARGET]
    X_test, y_test = test.drop(columns=[TARGET]), test[TARGET]

    mlflow.set_experiment(EXPERIMENT)
    with mlflow.start_run(run_name=f"{args.model}-{args.class_weight}") as run:
        model = build_model(args.model, args.class_weight)
        model.fit(X_train, y_train)
        pred = model.predict(X_test)
        proba = model.predict_proba(X_test)[:, 1]

        metrics = {
            "accuracy": accuracy_score(y_test, pred),
            "precision": precision_score(y_test, pred),
            "recall": recall_score(y_test, pred),
            "f1": f1_score(y_test, pred),
            "roc_auc": roc_auc_score(y_test, proba),
        }
        mlflow.log_params({
            "model": args.model,
            "class_weight": args.class_weight,
            "train_rows": len(train),
            "test_rows": len(test),
        })
        mlflow.log_metrics(metrics)
        mlflow.sklearn.log_model(model, name="model", input_example=X_test.head(3))

        for k, v in metrics.items():
            print(f"{k}={v:.4f}")
        run_id = run.info.run_id

    print(run_id)  # MUST stay the last line: read by the DAG through XCom


if __name__ == "__main__":
    main()
