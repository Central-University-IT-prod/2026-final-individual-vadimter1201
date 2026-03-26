"Точка входа offline-пайплайна, которую запускают DVC-стадии."

from __future__ import annotations

import base64
import json
import os
import pickle
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

import numpy as np
import pandas as pd

THIS_FILE = Path(__file__).resolve()
PKG_ROOT = THIS_FILE.parents[1]
if str(PKG_ROOT) not in sys.path:
    sys.path.insert(0, str(PKG_ROOT))

from app.drift import compute_drift
from app.feature_build import build_user_features
from app.ge_validation import validate_tables
from app.mlflow_client import log_run

TABLES = [
    "people",
    "segments",
    "transaction",
    "offer",
    "merchant",
    "financial_account",
    "offer_seens",
    "offer_activation",
    "offer_reward",
    "receipts",
]

TABLE_TO_FILE = {
    "people": "prod_clients.csv",
    "segments": "prizm_segments.csv",
    "transaction": "prod_financial_transaction.csv",
    "offer": "t_offer.csv",
    "merchant": "t_merchant.csv",
    "financial_account": "financial_account.csv",
    "offer_seens": "offer_seens.csv",
    "offer_activation": "offer_activation.csv",
    "offer_reward": "offer_reward.csv",
    "receipts": "receipts.csv",
}

def _root() -> Path:
    return Path(".")

def _ensure_dir(p: Path) -> None:
    p.mkdir(parents=True, exist_ok=True)

def _version_from_args() -> str:
    if len(sys.argv) < 3:
        raise SystemExit("Usage: python lookalike-service/app/pipeline.py <stage> <version>")
    return sys.argv[2]

def _stage_from_args() -> str:
    if len(sys.argv) < 2:
        raise SystemExit("Usage: python lookalike-service/app/pipeline.py <stage> <version>")
    return sys.argv[1]

def _storage() -> Optional[Any]:
    try:
        from app.storage import S3Storage
    except Exception:
        return None

    endpoint = os.environ.get("S3_ENDPOINT", os.environ.get("S3_ENDPOINT_URL", "http://minio:9000"))
    access_key = os.environ.get("S3_ACCESS_KEY", os.environ.get("S3_ACCESS_KEY_ID", "minioadmin"))
    secret_key = os.environ.get("S3_SECRET_KEY", os.environ.get("S3_SECRET_ACCESS_KEY", "minioadmin"))
    bucket = os.environ.get("S3_BUCKET", os.environ.get("S3_BUCKET_RAW", "lookalike"))
    try:
        return S3Storage(endpoint_url=endpoint, access_key=access_key, secret_key=secret_key, bucket=bucket)
    except Exception:
        return None

def _list_batches(storage: Optional[Any], version: str, table: str) -> List[str]:
    if storage is None:
        return []
    prefix = f"data/{version}/{table}/"
    try:
        keys = storage.list(prefix)
    except Exception:
        return []
    keys = [k for k in keys if k.endswith(".json")]

    def _batch_id(key: str) -> int:
        try:
            base = Path(key).name
            return int(base.replace("batch_", "").replace(".json", ""))
        except Exception:
            return 10**9

    return sorted(keys, key=_batch_id)

def _load_local_table(version: str, table: str) -> pd.DataFrame:
    file_name = TABLE_TO_FILE.get(table)
    if not file_name:
        return pd.DataFrame()
    path = _root() / "data-dev" / version / file_name
    if not path.exists():
        return pd.DataFrame()
    try:
        max_rows = int(os.environ.get("MAX_ROWS_PER_TABLE", "0"))
        heavy_tables = {"transaction", "receipts", "offer_seens"}
        if max_rows > 0 and table in heavy_tables:
            def _user_hash_mask(series: pd.Series, mod: int) -> np.ndarray:
                arr = pd.to_numeric(series, errors="coerce").fillna(-1).astype("int64").to_numpy(copy=False)
                h = (arr * np.int64(1103515245) + np.int64(12345)) & np.int64(0x7FFFFFFF)
                return (h % np.int64(max(1, int(mod)))) == 0

            chunks: List[pd.DataFrame] = []
            kept = 0
            mod = 1
            for chunk in pd.read_csv(path, chunksize=200_000, low_memory=False):
                if "user_id" in chunk.columns and mod > 1:
                    chunk = chunk.loc[_user_hash_mask(chunk["user_id"], mod)]
                if not chunk.empty:
                    chunks.append(chunk)
                    kept += int(len(chunk))

                while kept > int(max_rows * 1.20) and mod < 4096:
                    mod *= 2
                    shrunk: List[pd.DataFrame] = []
                    kept = 0
                    for part in chunks:
                        if "user_id" in part.columns:
                            part = part.loc[_user_hash_mask(part["user_id"], mod)]
                        if not part.empty:
                            shrunk.append(part)
                            kept += int(len(part))
                    chunks = shrunk

            if not chunks:
                return pd.DataFrame()
            out = pd.concat(chunks, ignore_index=True)
            if len(out) > max_rows:
                if "user_id" in out.columns:
                    arr = pd.to_numeric(out["user_id"], errors="coerce").fillna(-1).astype("int64").to_numpy(copy=False)
                    h = (arr * np.int64(1103515245) + np.int64(12345)) & np.int64(0x7FFFFFFF)
                    take = np.argpartition(h, max_rows - 1)[:max_rows]
                    out = out.iloc[np.sort(take)].reset_index(drop=True)
                else:
                    out = out.head(max_rows).reset_index(drop=True)
            return out
        return pd.read_csv(path, low_memory=False)
    except Exception:
        return pd.DataFrame()

def _build_offer_table(assembled: Dict[str, pd.DataFrame]) -> pd.DataFrame:
    offer = assembled.get("offer", pd.DataFrame()).copy()
    if offer.empty:
        return pd.DataFrame(columns=["offer_id", "merchant_id_offer", "offer_text", "start_date", "end_date"])
    for col in ["offer_id", "merchant_id_offer", "offer_text", "start_date", "end_date"]:
        if col not in offer.columns:
            offer[col] = None
    offer["offer_id"] = pd.to_numeric(offer["offer_id"], errors="coerce")
    offer["merchant_id_offer"] = pd.to_numeric(offer["merchant_id_offer"], errors="coerce")
    offer = offer.dropna(subset=["offer_id", "merchant_id_offer"]).copy()
    if offer.empty:
        return pd.DataFrame(columns=["offer_id", "merchant_id_offer", "offer_text", "start_date", "end_date"])
    offer["offer_id"] = offer["offer_id"].astype("int64")
    offer["merchant_id_offer"] = offer["merchant_id_offer"].astype("int64")
    offer["offer_text"] = offer["offer_text"].fillna("").astype(str)
    return offer.drop_duplicates("offer_id", keep="last").reset_index(drop=True)

def _compute_train_metrics(
    bundle: Any,
    assembled: Dict[str, pd.DataFrame],
    data_version: Optional[str] = None,
    k: Optional[int] = None,
    max_offers: Optional[int] = None,
    min_pos: Optional[int] = None,
    candidate_pool: Optional[int] = None,
    offer_ids: Optional[List[int]] = None,
) -> Tuple[Dict[str, float], Dict[str, Any]]:
    from app.metrics import compute_tx_proxy_report, resolve_tx_proxy_eval_config, stable_seed_from_version

    resolved_seed = stable_seed_from_version(str(data_version or ""), default_seed=42)
    cfg = resolve_tx_proxy_eval_config(
        k=k,
        max_offers=max_offers,
        min_pos=min_pos,
        candidate_pool=candidate_pool,
        candidate_sampling=None,
        seed=resolved_seed,
    )
    rep = compute_tx_proxy_report(
        bundle=bundle,
        assembled=assembled,
        offer_ids=offer_ids,
        **cfg,
    )
    return rep["metrics"], rep["eval_meta"]

def _candidate_random_states(version: str, n_candidates: int, default_seed: int = 42) -> List[int]:
    from app.metrics import stable_seed_from_version

    n = max(1, int(n_candidates))
    seed = stable_seed_from_version(str(version or ""), default_seed=default_seed)
    rng = np.random.default_rng(int(seed))
    out: List[int] = []
    seen: Set[int] = set()
    while len(out) < n:
        rs = int(rng.integers(1, 2_147_483_647))
        if rs in seen:
            continue
        out.append(rs)
        seen.add(rs)
    return out

def _read_json(path: Path, default: Dict[str, Any]) -> Dict[str, Any]:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return dict(default)

def _write_json(path: Path, payload: Dict[str, Any]) -> None:
    _ensure_dir(path.parent)
    path.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")

def _load_params_yaml() -> Dict[str, Any]:
    path = _root() / "params.yaml"
    if not path.exists():
        return {}
    try:
        import yaml  #type:ignore

        data = yaml.safe_load(path.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {}
    except Exception:
        return {}

def _param_get(params: Dict[str, Any], dotted: str, default: Any) -> Any:
    node: Any = params
    for part in dotted.split("."):
        if not isinstance(node, dict) or part not in node:
            return default
        node = node[part]
    return node

def _bump_model_version(prev: str) -> str:
    try:
        num = float(prev)
        return f"{num + 1.0:.1f}"
    except Exception:
        return "1.0"

def _bundle_dumps(bundle: Any) -> str:
    payload = pickle.dumps(bundle, protocol=pickle.HIGHEST_PROTOCOL)
    return base64.b64encode(payload).decode("ascii")

def _bundle_loads(encoded: str) -> Any:
    payload = base64.b64decode(encoded.encode("ascii"))
    return pickle.loads(payload)

def _write_table(df: pd.DataFrame, base_path: Path) -> Path:
    parquet_path = base_path.with_suffix(".parquet")
    csv_path = base_path.with_suffix(".csv")
    try:
        df.to_parquet(parquet_path, index=False)
        return parquet_path
    except Exception:
        df.to_csv(csv_path, index=False)
        return csv_path

def _read_table(base_path: Path) -> pd.DataFrame:
    parquet_path = base_path.with_suffix(".parquet")
    csv_path = base_path.with_suffix(".csv")
    if parquet_path.exists():
        try:
            return pd.read_parquet(parquet_path)
        except Exception:
            pass
    if csv_path.exists():
        try:
            return pd.read_csv(csv_path)
        except Exception:
            pass
    return pd.DataFrame()

def assemble(version: str) -> None:
    storage = _storage()
    out_dir = _root() / "data" / version
    _ensure_dir(out_dir)

    manifest: Dict[str, Any] = {"version": version, "tables": {}}
    for table in TABLES:
        keys = _list_batches(storage, version, table)
        frames: List[pd.DataFrame] = []
        for key in keys:
            try:
                raw = storage.read_text(key) if storage is not None else "[]"
                rows = json.loads(raw)
                if isinstance(rows, list) and rows:
                    frames.append(pd.DataFrame(rows))
            except Exception:
                continue

        if frames:
            df = pd.concat(frames, ignore_index=True)
            source = "batch"
        else:
            df = _load_local_table(version, table)
            source = "local" if not df.empty else "missing"

        _write_table(df, out_dir / table)
        manifest["tables"][table] = {"rows": int(len(df)), "source": source}

    _write_json(out_dir / "manifest.json", manifest)

def validate(version: str) -> None:
    report_dir = _root() / "reports" / version
    _ensure_dir(report_dir)

    tables: Dict[str, pd.DataFrame] = {}
    for table in TABLES:
        tables[table] = _read_table(_root() / "data" / version / table)

    result = validate_tables(tables)
    report = {
        "version": version,
        "valid": bool(result.get("valid", False)),
        "checks_total": int(result.get("checks_total", 0)),
        "checks_passed": int(result.get("checks_passed", 0)),
        "checks_failed": int(result.get("checks_failed", 0)),
        "failed_checks": list(result.get("failed_checks", [])),
    }
    _write_json(report_dir / "data_quality.json", report)

def features(version: str) -> None:
    _ensure_dir(_root() / "features" / version)

    tables: Dict[str, pd.DataFrame] = {}
    for table in TABLES:
        tables[table] = _read_table(_root() / "data" / version / table)

    max_users = int(os.environ.get("MAX_USERS_FEATURES", "500000"))
    feat = build_user_features(tables=tables, max_users=max_users)
    _write_table(feat, _root() / "features" / version / "user_features")

def drift(version: str) -> None:
    report_dir = _root() / "reports" / version
    _ensure_dir(report_dir)

    dq = _read_json(report_dir / "data_quality.json", default={"valid": False})
    if not bool(dq.get("valid", False)):
        out = {"drift_detected": False, "drift_score": 0.0, "action_taken": "skipped", "version": version}
        _write_json(report_dir / "drift.json", out)
        return

    cur = _read_table(_root() / "features" / version / "user_features")
    if cur.empty:
        out = {"drift_detected": False, "drift_score": 0.0, "action_taken": "skipped", "version": version}
        _write_json(report_dir / "drift.json", out)
        return

    ref = _read_table(_root() / "features" / "reference" / "user_features")
    params = _load_params_yaml()
    threshold = float(os.environ.get("DRIFT_THRESHOLD", str(_param_get(params, "dvc.drift_threshold", 0.2))))
    min_rows = int(os.environ.get("MIN_ROWS_FOR_DRIFT", str(_param_get(params, "dvc.min_rows_for_drift", 500))))
    bundle_path = _root() / "models" / "bundle.b64"
    has_model = bundle_path.exists() and bundle_path.stat().st_size > 0

    has_reference = (not ref.empty) and (len(cur) >= min_rows) and (len(ref) >= min_rows)
    if has_reference:
        num_cols = [
            c
            for c in [
                "w30d_tx_count",
                "w30d_amount_sum",
                "w30d_online_share",
                "w90d_tx_count",
                "w90d_amount_sum",
                "w90d_online_share",
                "w180d_tx_count",
                "w180d_amount_sum",
                "w180d_online_share",
                "rcpt_cnt",
                "rcpt_cost_sum",
                "rcpt_items_sum",
                "acct_cnt",
            ]
            if c in cur.columns and c in ref.columns
        ]
        cat_cols = [
            c
            for c in ["age_bucket", "gender_cd", "region", "segment", "region_size", "auto", "traveler", "entrepreneur", "vip_status"]
            if c in cur.columns and c in ref.columns
        ]
        drift_score = float(compute_drift(ref, cur, num_cols=num_cols, cat_cols=cat_cols))
        drift_detected = bool(drift_score >= threshold)
    else:
        drift_score = 0.0
        drift_detected = False

    cold_start = not has_model
    action_taken = "retrained" if (cold_start or drift_detected) else "none"
    out = {
        "drift_detected": bool(drift_detected),
        "drift_score": float(drift_score),
        "action_taken": action_taken,
        "threshold": float(threshold),
        "cold_start": bool(cold_start and not has_reference),
        "version": version,
    }
    _write_json(report_dir / "drift.json", out)

def train(version: str) -> None:
    from app.modeling import build_training_pairs, train_lookalike_model

    report_dir = _root() / "reports" / version
    _ensure_dir(report_dir)
    _ensure_dir(_root() / "models")
    _ensure_dir(_root() / "features" / "reference")

    def _write_reference_output() -> None:
        cur_feat = _read_table(_root() / "features" / version / "user_features")
        _write_table(cur_feat, _root() / "features" / "reference" / "user_features")

    dq = _read_json(report_dir / "data_quality.json", default={"valid": False})
    drift_info = _read_json(report_dir / "drift.json", default={"action_taken": "skipped"})
    model_meta_path = _root() / "models" / "model_meta.json"
    prev_meta = _read_json(model_meta_path, default={"model_version": "0.0", "trained_on": "", "features_count": 0, "train_metrics": {}})
    bundle_path = _root() / "models" / "bundle.b64"
    bundle_exists = bundle_path.exists() and bundle_path.stat().st_size > 0

    action_taken = str(drift_info.get("action_taken", "skipped"))
    if (not bool(dq.get("valid", False))) or action_taken == "skipped":
        metrics = {"precision_at_100": 0.0, "map_at_100": 0.0}
        (_root() / "reports" / version / "train_metrics.json").write_text(json.dumps(metrics, ensure_ascii=False), encoding="utf-8")
        if not bundle_path.exists():
            bundle_path.write_text("", encoding="utf-8")
        _write_reference_output()
        _write_json(model_meta_path, prev_meta)
        return

    if action_taken == "none" and not bundle_exists:
        action_taken = "retrained"

    if action_taken == "none":
        metrics = prev_meta.get("train_metrics", {"precision_at_100": 0.0, "map_at_100": 0.0})
        (_root() / "reports" / version / "train_metrics.json").write_text(json.dumps(metrics, ensure_ascii=False), encoding="utf-8")
        if not bundle_path.exists():
            bundle_path.write_text("", encoding="utf-8")
        _write_reference_output()
        _write_json(model_meta_path, prev_meta)
        return

    assembled: Dict[str, pd.DataFrame] = {}
    for table in TABLES:
        assembled[table] = _read_table(_root() / "data" / version / table)

    feat = _read_table(_root() / "features" / version / "user_features")
    offer_df = _build_offer_table(assembled)
    merchant_df = assembled.get("merchant", pd.DataFrame())
    n_candidates = max(1, int(os.environ.get("TRAIN_CANDIDATES", "3")))
    candidate_states = _candidate_random_states(version=version, n_candidates=n_candidates, default_seed=42)

    fixed_offer_ids: List[int] = []
    prev_eval_meta = prev_meta.get("eval_meta", {}) if isinstance(prev_meta, dict) else {}
    if isinstance(prev_eval_meta, dict):
        raw_offer_ids = prev_eval_meta.get("eval_offer_ids", [])
        if isinstance(raw_offer_ids, list):
            for x in raw_offer_ids:
                try:
                    fixed_offer_ids.append(int(x))
                except Exception:
                    continue
    fixed_offer_ids = list(dict.fromkeys(fixed_offer_ids))

    retrain_nonreg_eps = float(os.environ.get("RETRAIN_NONREG_EPS", "0.0"))
    old_map: Optional[float] = None
    if bundle_exists:
        try:
            old_encoded = bundle_path.read_text(encoding="utf-8").strip()
            if old_encoded:
                old_bundle = _bundle_loads(old_encoded)
                old_metrics, _ = _compute_train_metrics(
                    bundle=old_bundle,
                    assembled=assembled,
                    data_version=version,
                    offer_ids=fixed_offer_ids if fixed_offer_ids else None,
                )
                old_map = float(old_metrics.get("map_at_100", 0.0))
        except Exception:
            old_map = None

    best_bundle = None
    best_metrics: Dict[str, float] = {}
    best_eval_meta: Dict[str, Any] = {}
    best_state: Optional[int] = None
    best_key: Tuple[float, float] = (-1.0, -1.0)
    guard_bundle = None
    guard_metrics: Dict[str, float] = {}
    guard_eval_meta: Dict[str, Any] = {}
    guard_state: Optional[int] = None
    guard_key: Tuple[float, float] = (-1.0, -1.0)

    for rs in candidate_states:
        pairs = build_training_pairs(
            assembled=assembled,
            max_neg_per_pos=int(os.environ.get("MAX_NEG_PER_POS", "5")),
            random_state=int(rs),
            min_pos_per_offer=int(os.environ.get("MIN_POS_PER_OFFER", "3")),
        )

        cand_bundle = train_lookalike_model(user_feat=feat, offer_df=offer_df, merchant_df=merchant_df, pairs=pairs, assembled=assembled)
        if cand_bundle is None:
            continue

        cand_metrics, cand_eval_meta = _compute_train_metrics(
            bundle=cand_bundle,
            assembled=assembled,
            data_version=version,
            offer_ids=fixed_offer_ids if fixed_offer_ids else None,
        )
        key = (
            float(cand_metrics.get("map_at_100", 0.0)),
            float(cand_metrics.get("precision_at_100", 0.0)),
        )
        if key > best_key:
            best_key = key
            best_bundle = cand_bundle
            best_metrics = cand_metrics
            best_eval_meta = cand_eval_meta
            best_state = int(rs)
        if old_map is not None and key[0] >= float(old_map - retrain_nonreg_eps):
            if key > guard_key:
                guard_key = key
                guard_bundle = cand_bundle
                guard_metrics = cand_metrics
                guard_eval_meta = cand_eval_meta
                guard_state = int(rs)

    bundle = best_bundle
    metrics = best_metrics
    eval_meta = dict(best_eval_meta)
    selected_state = best_state
    train_nonregression_met = True
    if old_map is not None and guard_bundle is not None:
        bundle = guard_bundle
        metrics = guard_metrics
        eval_meta = dict(guard_eval_meta)
        selected_state = guard_state
    elif old_map is not None and guard_bundle is None:
        train_nonregression_met = False

    if bundle is None:
        metrics = {"precision_at_100": 0.0, "map_at_100": 0.0}
        (_root() / "reports" / version / "train_metrics.json").write_text(json.dumps(metrics, ensure_ascii=False), encoding="utf-8")
        bundle_path = _root() / "models" / "bundle.b64"
        if not bundle_path.exists():
            bundle_path.write_text("", encoding="utf-8")
        _write_reference_output()
        _write_json(model_meta_path, prev_meta)
        return

    eval_meta["train_candidates"] = int(len(candidate_states))
    if selected_state is not None:
        eval_meta["train_random_state"] = int(selected_state)
    if fixed_offer_ids:
        eval_meta["train_eval_offer_mode"] = "fixed"
        eval_meta["train_eval_fixed_offers"] = int(len(fixed_offer_ids))
    else:
        eval_meta["train_eval_offer_mode"] = "dynamic"
    if old_map is not None:
        eval_meta["train_old_map_at_100"] = float(old_map)
        eval_meta["train_nonreg_eps"] = float(retrain_nonreg_eps)
        eval_meta["train_nonregression_met"] = bool(train_nonregression_met)
    (_root() / "reports" / version / "train_metrics.json").write_text(json.dumps(metrics, ensure_ascii=False), encoding="utf-8")

    (_root() / "models" / "bundle.b64").write_text(_bundle_dumps(bundle), encoding="utf-8")

    _ensure_dir(_root() / "features" / "reference")
    _write_table(feat, _root() / "features" / "reference" / "user_features")

    model_version = _bump_model_version(str(prev_meta.get("model_version", "0.0")))
    new_meta = {
        "model_name": os.environ.get("MODEL_NAME", "lookalike-lr"),
        "model_version": model_version,
        "trained_on": version,
        "features_count": int(feat.shape[1]) if hasattr(feat, "shape") else 0,
        "train_metrics": metrics,
        "eval_meta": eval_meta,
    }
    _write_json(model_meta_path, new_meta)

    tracking_uri = os.environ.get("MLFLOW_TRACKING_URI", "http://mlflow:5000")
    _ = log_run(
        tracking_uri=tracking_uri,
        data_version=version,
        model_version=model_version,
        metrics={k: float(v) for k, v in metrics.items()},
        params={
            "model_type": "logreg",
            "max_neg_per_pos": os.environ.get("MAX_NEG_PER_POS", "5"),
            **eval_meta,
        },
    )

def main() -> None:
    stage = _stage_from_args()
    version = _version_from_args()

    if stage == "assemble":
        assemble(version)
    elif stage == "validate":
        validate(version)
    elif stage == "features":
        features(version)
    elif stage == "drift":
        drift(version)
    elif stage == "train":
        train(version)
    else:
        raise SystemExit(f"Unknown stage: {stage}")

if __name__ == "__main__":
    main()
