"Небольшой адаптер MLflow для API и DVC-стадий пайплайна."

from __future__ import annotations

from typing import Any, Dict, List, Optional

import time

def _now_iso() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%S", time.gmtime())

def log_run(
    tracking_uri: str,
    data_version: str,
    model_version: str,
    metrics: Dict[str, float],
    params: Optional[Dict[str, Any]] = None,
) -> str:

    try:
        import mlflow

        mlflow.set_tracking_uri(tracking_uri)
        exp_name = "lookalike"
        exp = mlflow.get_experiment_by_name(exp_name)
        exp_id = exp.experiment_id if exp else mlflow.create_experiment(exp_name)

        with mlflow.start_run(experiment_id=exp_id) as run:
            mlflow.log_param("data_version", data_version)
            mlflow.log_param("model_version", model_version)
            if params:
                mlflow.log_params({k: str(v) for k, v in params.items()})
            for k, v in metrics.items():
                mlflow.log_metric(k, float(v))
            return run.info.run_id
    except Exception:
        return f"offline-{data_version}-{model_version}-{int(time.time())}"

def list_runs(tracking_uri: str, limit: int = 200) -> List[Dict[str, Any]]:
    try:
        from mlflow.tracking import MlflowClient

        client = MlflowClient(tracking_uri=tracking_uri)
        exp_name = "lookalike"
        exp = client.get_experiment_by_name(exp_name)
        if exp is None:
            return []

        runs = client.search_runs(
            experiment_ids=[exp.experiment_id],
            filter_string="",
            order_by=["attributes.start_time ASC"],
            max_results=limit,
        )

        out: List[Dict[str, Any]] = []
        for r in runs:
            metrics = dict(r.data.metrics or {})
            params = dict(r.data.params or {})
            ts_ms = r.info.start_time or 0
            ts = time.strftime("%Y-%m-%dT%H:%M:%S", time.gmtime(ts_ms / 1000.0)) if ts_ms else _now_iso()
            out.append(
                {
                    "run_id": r.info.run_id,
                    "data_version": params.get("data_version", ""),
                    "model_version": params.get("model_version", ""),
                    "metrics": metrics,
                    "params": params,
                    "timestamp": ts,
                }
            )
        return out
    except Exception:
        return []
