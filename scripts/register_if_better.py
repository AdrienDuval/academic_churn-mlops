"""Champion / challenger: register the new model only if it beats the current champion.

Usage:
    python register_if_better.py --run_id <mlflow run id> --metric f1

- No champion yet          -> register the model, give it the alias `champion`.
- Challenger strictly better -> register a new version, move the alias to it.
- Otherwise (equal or worse)  -> do nothing: no new version, champion unchanged.
"""
import argparse
import os
import sys

os.environ.setdefault("GIT_PYTHON_REFRESH", "quiet")

import mlflow
from mlflow import MlflowClient
from mlflow.exceptions import MlflowException

MODEL_NAME = "academic_churn-model"
ALIAS = "champion"


def get_champion(client):
    """Return the ModelVersion that has the champion alias, or None."""
    try:
        return client.get_model_version_by_alias(MODEL_NAME, ALIAS)
    except MlflowException:
        return None  # model or alias does not exist yet


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run_id", required=True)
    parser.add_argument("--metric", default="f1")
    args = parser.parse_args()

    client = MlflowClient()

    # 1. score of the challenger (the run just trained)
    metrics = client.get_run(args.run_id).data.metrics
    if args.metric not in metrics:
        print(f"[ERROR] metric '{args.metric}' not in run {args.run_id}: {list(metrics)}", file=sys.stderr)
        sys.exit(1)
    new_score = metrics[args.metric]
    print(f"challenger: run={args.run_id} {args.metric}={new_score:.4f}")

    # 2. score of the champion (if any)
    champion = get_champion(client)
    if champion is None:
        print(f"no champion yet for '{MODEL_NAME}'")
    else:
        champ_score = client.get_run(champion.run_id).data.metrics[args.metric]
        print(f"champion:   version={champion.version} run={champion.run_id} {args.metric}={champ_score:.4f}")

        # 3. decision: strictly better only
        if new_score <= champ_score:
            print(f"DECISION: challenger NOT better ({new_score:.4f} <= {champ_score:.4f}) "
                  f"-> no new version, champion stays version {champion.version}")
            return

    # 4. register + move the alias
    # MLflow 3 stores the model as a "logged model" (id m-...) linked to the run.
    # We register it by its id: "runs:/<run_id>/model" fails on DagsHub's server.
    outputs = client.get_run(args.run_id).outputs
    if not outputs or not outputs.model_outputs:
        print(f"[ERROR] run {args.run_id} has no logged model", file=sys.stderr)
        sys.exit(1)
    model_id = outputs.model_outputs[0].model_id
    version = mlflow.register_model(f"models:/{model_id}", MODEL_NAME)
    client.set_registered_model_alias(MODEL_NAME, ALIAS, version.version)
    print(f"DECISION: new champion -> {MODEL_NAME} version {version.version} (alias '{ALIAS}')")


if __name__ == "__main__":
    main()
