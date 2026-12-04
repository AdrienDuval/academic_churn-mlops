from datetime import datetime

from airflow.sdk import Param, dag, task

SCRIPTS = "/opt/airflow/scripts"
DATA = "/opt/airflow/data"
REFERENCE = f"{DATA}/reference.csv"  # data the current model was trained on
RAW = f"{DATA}/{{{{ params.raw_file }}}}"  # file chosen in the Trigger form (Jinja)


@dag(
    dag_id="academic_churn_pipeline",
    schedule=None,  # no automatic runs: we trigger it by hand
    start_date=datetime(2026, 4, 12),
    catchup=False,
    max_active_runs=1,  # runs share data/processed and reference.csv: one at a time, the others wait
    tags=["mlops", "academic_churn"],
    params={
        "raw_file": Param(
            "students_dropout.csv",
            type="string",
            description="CSV file (inside data/) to check, prepare and train on",
        ),
        # defaults = setting retained after comparing runs in MLflow (v1 champion)
        "model": Param(
            "logreg",
            enum=["logreg", "rf", "gb"],
            description="Algorithm: logreg (logistic regression), rf (random forest) or gb (gradient boosting)",
        ),
        "class_weight": Param(
            "balanced",
            enum=["balanced", "none"],
            description="balanced = give more weight to dropouts (minority class)",
        ),
    },
)
def academic_churn_pipeline():

    @task.bash
    def check_drift():
        # compares the new file with the reference; last line printed = "drift" or "no_drift"
        return f"python {SCRIPTS}/check_drift.py --reference {REFERENCE} --batch {RAW}"

    @task.short_circuit
    def drift_detected(decision):
        # True  -> the pipeline continues
        # False -> every task after this one is skipped (no training needed)
        print(f"check_drift said: {decision}")
        return decision.strip() == "drift"

    @task.bash
    def prepare_data():
        return f"python {SCRIPTS}/prepare_data.py --raw {RAW} --out {DATA}/processed"

    @task.bash
    def train():
        # the last line printed (MLflow run id) is pushed to XCom automatically
        return (
            f"python {SCRIPTS}/train.py "
            f"--data {DATA}/processed "
            "--model {{ params.model }} --class_weight {{ params.class_weight }}"
        )

    @task.bash
    def register_if_better(mlflow_run_id):
        # mlflow_run_id = the XCom returned by train (its last printed line)
        # (not "run_id": that name is reserved by Airflow for the DAG run id)
        return f"python {SCRIPTS}/register_if_better.py --run_id {mlflow_run_id} --metric f1"

    @task.bash
    def update_reference():
        # the model has now learned from this file: it becomes the new "normal"
        return f"cp {RAW} {REFERENCE} && echo 'new reference: {{{{ params.raw_file }}}}'"

    gate = drift_detected(check_drift())
    run_id = train()
    gate >> prepare_data() >> run_id
    register_if_better(run_id) >> update_reference()


academic_churn_pipeline()
