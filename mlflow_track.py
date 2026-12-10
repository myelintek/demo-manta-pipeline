"""Optional project-scoped MLflow SDK integration for S23."""
import contextlib
import os
from urllib.parse import urlsplit


@contextlib.contextmanager
def track(run_name, params):
    required = os.getenv("S23_REQUIRE_MLFLOW") == "1"
    if not required:
        yield lambda step, metrics: None
        return
    uri = os.getenv("MLFLOW_TRACKING_URI", "").strip()
    experiment = os.getenv("MLFLOW_EXPERIMENT_NAME", "").strip()
    u = urlsplit(uri)
    if u.scheme not in ("http", "https") or not u.hostname or u.username or u.password or u.query or u.fragment or not experiment:
        raise RuntimeError("Manta must inject MLFLOW_TRACKING_URI and MLFLOW_EXPERIMENT_NAME")
    import mlflow
    mlflow.set_tracking_uri(uri)
    mlflow.set_experiment(experiment)
    with mlflow.start_run(run_name=f"S23-{run_name}") as run:
        mlflow.set_tag("s23.pipeline_run_id", run_name)
        execution = os.getenv("MLSTEAM_PIPELINE_EXECUTION_ID")
        if execution:
            mlflow.set_tag("manta.pipeline_execution_id", execution)
        mlflow.log_params(params)
        print(f"MLflow run ID: {run.info.run_id}", flush=True)
        yield lambda step, metrics: mlflow.log_metrics(metrics, step=step)

