from datetime import datetime

from airflow.sdk import Param, dag, task

SCRIPTS = "/opt/airflow/scripts"
DATA = "/opt/airflow/data"


@dag(
    dag_id="academic_churn_pipeline",
    schedule=None,  # no automatic runs: we trigger it by hand
    start_date=datetime(2026, 4, 12),
    catchup=False,
    tags=["mlops", "academic_churn"],
    params={
        "raw_file": Param(
            "students_dropout.csv",
            type="string",
            description="CSV file (inside data/) to prepare and train on",
        ),
        # defaults = setting retained after comparing runs in MLflow (v1 champion)
        "model": Param(
            "logreg",
            enum=["logreg", "rf"],
            description="Algorithm: logreg (logistic regression) or rf (random forest)",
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
    def prepare_data():
        return (
            f"python {SCRIPTS}/prepare_data.py "
            f"--raw {DATA}/{{{{ params.raw_file }}}} "
            f"--out {DATA}/processed"
        )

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

    prepare_data() >> register_if_better(train())


academic_churn_pipeline()
