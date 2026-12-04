"""Weekly producer: every Monday, a new batch of students "arrives" and is sent to the pipeline.

generate_batch   -> creates data/batches/batch_<timestamp>_<drift>.csv (drift chosen at random)
trigger_pipeline -> starts academic_churn_pipeline with raw_file = that batch
                    (the pipeline then decides: drift -> retrain, no drift -> skip)
"""
from datetime import datetime

from airflow.providers.standard.operators.trigger_dagrun import TriggerDagRunOperator
from airflow.sdk import dag, task

SCRIPTS = "/opt/airflow/scripts"
DATA = "/opt/airflow/data"


@dag(
    dag_id="academic_churn_weekly_batch",
    schedule="@weekly",  # every Monday at 00:00 (UTC)
    start_date=datetime(2026, 4, 12),
    catchup=False,  # do not create the missed weeks since start_date
    tags=["mlops", "academic_churn", "monitoring"],
)
def academic_churn_weekly_batch():

    @task.bash
    def generate_batch():
        # new batch built from the current reference (what the model knows), maybe with drift
        # last line printed = path of the batch relative to data/ -> XCom
        return (
            f"python {SCRIPTS}/simulate_batch.py "
            f"--source {DATA}/reference.csv --data_root {DATA} --drift random"
        )

    batch_file = generate_batch()

    trigger_pipeline = TriggerDagRunOperator(
        task_id="trigger_pipeline",
        trigger_dag_id="academic_churn_pipeline",
        conf={"raw_file": "{{ ti.xcom_pull(task_ids='generate_batch') }}"},
        wait_for_completion=False,
    )

    batch_file >> trigger_pipeline


academic_churn_weekly_batch()
