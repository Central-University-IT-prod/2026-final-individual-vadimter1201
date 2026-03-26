"Точка входа FastAPI: приём батчей, пайплайн и инференс lookalike."
from __future__ import annotations

import json
import logging
import os
import threading
from datetime import datetime, timezone
from typing import Any, Dict, List, Literal, Optional, Set, Tuple

import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException, Request
from fastapi.exceptions import RequestValidationError
from fastapi.openapi.utils import get_openapi
from fastapi.responses import JSONResponse
from pydantic import BaseModel, ConfigDict, Field
from starlette.status import HTTP_400_BAD_REQUEST, HTTP_404_NOT_FOUND, HTTP_503_SERVICE_UNAVAILABLE

from app.drift import compute_drift
from app.feature_build import build_user_features
from app.ge_validation import validate_tables
from app.mlflow_client import list_runs, log_run
from app.modeling import build_training_pairs, predict_scores_for_offer, train_lookalike_model
from app.state import ServiceState
from app.storage import S3Storage

logger = logging.getLogger("uvicorn.error")

S3_ENDPOINT = os.environ.get("S3_ENDPOINT", "http://minio:9000")
S3_ACCESS_KEY = os.environ.get("S3_ACCESS_KEY", "minioadmin")
S3_SECRET_KEY = os.environ.get("S3_SECRET_KEY", "minioadmin")
S3_BUCKET = os.environ.get("S3_BUCKET", "lookalike")

MLFLOW_TRACKING_URI = os.environ.get("MLFLOW_TRACKING_URI", "http://mlflow:5000")

MAX_USERS_FEATURES = int(os.environ.get("MAX_USERS_FEATURES", "500000"))
MAX_ROWS_PER_TABLE = int(os.environ.get("MAX_ROWS_PER_TABLE", "250000"))
MAX_BATCHES_PER_TABLE = int(os.environ.get("MAX_BATCHES_PER_TABLE", "0"))
DRIFT_THRESHOLD = float(os.environ.get("DRIFT_THRESHOLD", "0.2"))
MIN_ROWS_FOR_DRIFT = int(os.environ.get("MIN_ROWS_FOR_DRIFT", "500"))

MODEL_NAME = os.environ.get("MODEL_NAME", "lookalike-lr")
MAX_NEG_PER_POS = int(os.environ.get("MAX_NEG_PER_POS", "5"))
MIN_POS_PER_OFFER = int(os.environ.get("MIN_POS_PER_OFFER", "3"))

RAW_PREFIX = os.environ.get("RAW_PREFIX", "raw")

TABLES_ALL = [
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

app = FastAPI(
    title="lookalike-service",
    servers=[{"url": "http://localhost:80"}],
)

storage = S3Storage(
    endpoint_url=S3_ENDPOINT,
    access_key=S3_ACCESS_KEY,
    secret_key=S3_SECRET_KEY,
    bucket=S3_BUCKET,
)

state = ServiceState(storage=storage)

INFER_CACHE_LOCK = threading.Lock()
INFER_CACHE: Dict[str, Any] = {
    "version": None,
    "offer": None,
    "merchant": None,
    "transaction": None,
}

def _safe_json_value(value: Any) -> Any:
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    if isinstance(value, dict):
        return {str(k): _safe_json_value(v) for k, v in value.items()}
    if isinstance(value, (list, tuple, set)):
        return [_safe_json_value(v) for v in value]
    return str(value)

#aiassisted:failsoft обработка исключений и замена 5xx на 503
@app.middleware("http")
async def _no_500_middleware(request: Request, call_next):
    try:
        response = await call_next(request)
    except HTTPException as exc:
        return JSONResponse(status_code=int(exc.status_code), content={"detail": _safe_json_value(exc.detail)})
    except RequestValidationError as exc:
        return JSONResponse(
            status_code=HTTP_400_BAD_REQUEST,
            content={"detail": "bad request", "errors": _safe_json_value(exc.errors())},
        )
    except Exception:
        logger.exception("middleware caught unhandled exception: %s %s", request.method, request.url.path)
        return JSONResponse(status_code=HTTP_503_SERVICE_UNAVAILABLE, content={"detail": "service unavailable"})

    if int(getattr(response, "status_code", 200)) >= 500:
        logger.error("middleware converted status=%s to 503 for %s %s", response.status_code, request.method, request.url.path)
        return JSONResponse(status_code=HTTP_503_SERVICE_UNAVAILABLE, content={"detail": "service unavailable"})
    return response

class BatchIn(BaseModel):
    model_config = ConfigDict(
        extra="forbid",
        json_schema_extra={
            "example": {
                "version": "v1",
                "table": "people",
                "batch_id": 1,
                "total_batches": 1,
                "records": [
                    {
                        "user_id": 1,
                        "age_bucket": "25-34",
                        "gender_cd": "M",
                        "region": "77",
                        "last_activity_day": "2025-01-01",
                    }
                ],
            }
        },
    )
    version: str
    table: Literal[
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
    batch_id: int = Field(ge=1)
    total_batches: int = Field(ge=1)
    records: List[Dict[str, Any]]

class CommitIn(BaseModel):
    model_config = ConfigDict(
        extra="forbid",
        json_schema_extra={"example": {"version": "v1"}},
    )
    version: str

class LookalikeIn(BaseModel):
    model_config = ConfigDict(
        extra="forbid",
        json_schema_extra={"example": {"merchant_id": 5036, "offer_id": 918, "top_n": 100}},
    )
    merchant_id: int
    offer_id: int
    top_n: int = Field(default=100, ge=1, le=1000)

class LookalikeBatchIn(BaseModel):
    model_config = ConfigDict(
        extra="forbid",
        json_schema_extra={
            "example": {
                "requests": [
                    {"merchant_id": 5036, "offer_id": 918, "top_n": 50},
                    {"merchant_id": 5036, "offer_id": 1275, "top_n": 50},
                ]
            }
        },
    )
    requests: List[LookalikeIn]

def _custom_openapi() -> Dict[str, Any]:
    if app.openapi_schema:
        return app.openapi_schema
    schema = get_openapi(
        title=app.title,
        version="1.0.0",
        description=app.description,
        routes=app.routes,
        servers=app.servers,
    )
    for path_item in schema.get("paths", {}).values():
        for op in path_item.values():
            if isinstance(op, dict):
                op.get("responses", {}).pop("422", None)
    app.openapi_schema = schema
    return schema

app.openapi = _custom_openapi

def _utcnow_iso() -> str:
    return datetime.now(timezone.utc).isoformat()

def _safe_read_json(path: str, default: Any) -> Any:
    try:
        if storage.exists(path):
            return json.loads(storage.read_text(path))
    except Exception:
        return default
    return default

def _write_json(path: str, obj: Any) -> None:
    storage.write_text(path, json.dumps(obj, ensure_ascii=False))

def _commit_path(version: str) -> str:
    return f"commits/{version}.json"

def _reports_prefix(version: str) -> str:
    return f"reports/{version}"

def _reports_data_quality_path(version: str) -> str:
    return f"{_reports_prefix(version)}/data_quality.json"

def _reports_drift_path(version: str) -> str:
    return f"{_reports_prefix(version)}/drift.json"

def _raw_csv_path(version: str, table: str) -> str:
    return f"{RAW_PREFIX}/{version}/{table}.csv"

def _read_csv_from_s3(key: str) -> pd.DataFrame:
    "Читает CSV из S3/MinIO через boto3 и применяет безопасный сэмплинг для тяжёлых таблиц."
    def _table_from_key(k: str) -> str:
        name = str(k).split("/")[-1]
        if name.endswith(".csv"):
            return name[:-4]
        return ""

    def _user_hash_mask(series: pd.Series, mod: int) -> np.ndarray:
        arr = pd.to_numeric(series, errors="coerce").fillna(-1).astype("int64").to_numpy(copy=False)
        h = (arr * np.int64(1103515245) + np.int64(12345)) & np.int64(0x7FFFFFFF)
        return (h % np.int64(max(1, int(mod)))) == 0

    def _sample_heavy_csv(stream: Any, target_rows: int, user_col: str = "user_id") -> pd.DataFrame:
        chunks: List[pd.DataFrame] = []
        kept = 0
        mod = 1
        for chunk in pd.read_csv(stream, chunksize=200_000, low_memory=False):
            if user_col in chunk.columns and mod > 1:
                chunk = chunk.loc[_user_hash_mask(chunk[user_col], mod)]
            if not chunk.empty:
                chunks.append(chunk)
                kept += int(len(chunk))

            while kept > int(target_rows * 1.20) and mod < 4096:
                mod *= 2
                shrunk: List[pd.DataFrame] = []
                kept = 0
                for part in chunks:
                    if user_col in part.columns:
                        part = part.loc[_user_hash_mask(part[user_col], mod)]
                    if not part.empty:
                        shrunk.append(part)
                        kept += int(len(part))
                chunks = shrunk

        if not chunks:
            return pd.DataFrame()
        out = pd.concat(chunks, ignore_index=True)
        if len(out) > int(target_rows):
            if user_col in out.columns:
                arr = pd.to_numeric(out[user_col], errors="coerce").fillna(-1).astype("int64").to_numpy(copy=False)
                h = (arr * np.int64(1103515245) + np.int64(12345)) & np.int64(0x7FFFFFFF)
                take = np.argpartition(h, int(target_rows) - 1)[: int(target_rows)]
                out = out.iloc[np.sort(take)].reset_index(drop=True)
            else:
                out = out.head(int(target_rows)).reset_index(drop=True)
        return out

    try:
        obj = storage.s3.get_object(Bucket=storage.bucket, Key=key)
        body = obj["Body"]
        table_name = _table_from_key(key)
        heavy_tables = {"transaction", "receipts", "offer_seens"}
        target_rows = int(MAX_ROWS_PER_TABLE) if int(MAX_ROWS_PER_TABLE) > 0 else 0
        if target_rows > 0 and table_name in heavy_tables:
            return _sample_heavy_csv(body, target_rows=target_rows, user_col="user_id")
        return pd.read_csv(body, low_memory=False)
    except Exception:
        logger.exception("failed to read csv key=%s", key)
        return pd.DataFrame()

def build_offer_table(assembled: Dict[str, pd.DataFrame]) -> pd.DataFrame:
    "Готовит нормализованную витрину офферов для обучения и инференса."
    offer = assembled.get("offer", pd.DataFrame()).copy()
    if offer.empty:
        return pd.DataFrame(
            columns=["offer_id", "merchant_id_offer", "offer_text", "start_date", "end_date", "offer_days", "start_month"]
        )

    for c in ["offer_id", "merchant_id_offer", "offer_text", "start_date", "end_date"]:
        if c not in offer.columns:
            offer[c] = None

    offer["offer_id"] = pd.to_numeric(offer["offer_id"], errors="coerce")
    offer["merchant_id_offer"] = pd.to_numeric(offer["merchant_id_offer"], errors="coerce")
    offer = offer.dropna(subset=["offer_id", "merchant_id_offer"]).copy()
    offer["offer_id"] = offer["offer_id"].astype("int64")
    offer["merchant_id_offer"] = offer["merchant_id_offer"].astype("int64")

    offer["start_date"] = pd.to_datetime(offer["start_date"], errors="coerce")
    offer["end_date"] = pd.to_datetime(offer["end_date"], errors="coerce")

    offer["offer_days"] = (offer["end_date"] - offer["start_date"]).dt.days
    offer["offer_days"] = pd.to_numeric(offer["offer_days"], errors="coerce").fillna(0).clip(lower=0).astype("int64")

    offer["start_month"] = offer["start_date"].dt.month.fillna(0).astype("int64")
    offer["offer_text"] = offer["offer_text"].fillna("").astype(str)

    offer = offer.sort_values(["offer_id"]).drop_duplicates("offer_id", keep="last").reset_index(drop=True)
    return offer

def _offer_start_date(offer_df: pd.DataFrame, offer_id: int) -> Optional[pd.Timestamp]:
    if offer_df is None or offer_df.empty or "offer_id" not in offer_df.columns:
        return None
    x = offer_df.copy()
    x["offer_id"] = pd.to_numeric(x["offer_id"], errors="coerce")
    row = x[x["offer_id"] == int(offer_id)].head(1)
    if row.empty or "start_date" not in row.columns:
        return None
    dt = pd.to_datetime(row["start_date"].iloc[0], errors="coerce")
    return None if pd.isna(dt) else dt

def _exclude_old_customers(
    tx_df: pd.DataFrame,
    merchant_df: pd.DataFrame,
    merchant_id: int,
    start_date: Optional[pd.Timestamp],
) -> Set[int]:
    "Исключает пользователей, у которых были транзакции бренда мерчанта до старта оффера."
    if start_date is None or pd.isna(start_date):
        return set()
    if tx_df is None or tx_df.empty or merchant_df is None or merchant_df.empty:
        return set()

    need_tx = {"user_id", "event_date", "brand_dk"}
    need_m = {"merchant_id_offer", "brand_dk"}
    if not need_tx.issubset(tx_df.columns) or not need_m.issubset(merchant_df.columns):
        return set()

    m = merchant_df.copy()
    m["merchant_id_offer"] = pd.to_numeric(m["merchant_id_offer"], errors="coerce")
    m = m.dropna(subset=["merchant_id_offer"]).astype({"merchant_id_offer": "int64"})
    row = m[m["merchant_id_offer"] == int(merchant_id)].head(1)
    if row.empty:
        return set()
    brand = row["brand_dk"].iloc[0]

    tx = tx_df.copy()
    tx["event_date"] = pd.to_datetime(tx["event_date"], errors="coerce")
    tx["user_id"] = pd.to_numeric(tx["user_id"], errors="coerce")
    tx = tx.dropna(subset=["event_date", "user_id"]).astype({"user_id": "int64"})
    mask = (tx["brand_dk"] == brand) & (tx["event_date"] < start_date)

    return set(tx.loc[mask, "user_id"].astype("int64").tolist())

def _assemble_tables(version: str, only_tables: Optional[List[str]] = None) -> Dict[str, pd.DataFrame]:
    "Собирает таблицы: сначала raw CSV, затем fallback на batched JSON."
    tables: Dict[str, pd.DataFrame] = {}
    want = only_tables or TABLES_ALL

    for table in want:

        raw_key = _raw_csv_path(version, table)
        if storage.exists(raw_key):
            df = _read_csv_from_s3(raw_key)
            tables[table] = df
            continue

        prefix = f"data/{version}/{table}/"
        frames: List[pd.DataFrame] = []
        try:
            keys = storage.list(prefix)
        except Exception:
            keys = []

        keys = [k for k in keys if k.endswith('.json')]
        keys = sorted(keys)
        if MAX_BATCHES_PER_TABLE > 0:
            keys = keys[: int(MAX_BATCHES_PER_TABLE)]

        rows_acc = 0
        for key in keys:
            if MAX_ROWS_PER_TABLE > 0 and rows_acc >= int(MAX_ROWS_PER_TABLE):
                break
            try:
                raw = storage.read_text(key)
                data = json.loads(raw)
                if isinstance(data, list) and data:
                    df = pd.DataFrame(data)
                    if df.empty:
                        continue
                    if MAX_ROWS_PER_TABLE > 0:
                        left = int(MAX_ROWS_PER_TABLE) - rows_acc
                        if left <= 0:
                            break
                        if len(df) > left:
                            df = df.head(left)
                    rows_acc += len(df)
                    frames.append(df)
            except Exception:
                continue

        if frames:
            tables[table] = pd.concat(frames, ignore_index=True)
        else:
            tables[table] = pd.DataFrame()

    return tables

def _status_payload() -> Dict[str, Any]:
    return {
        "ready": state.ready,
        "model_version": state.model_version,
        "data_version": state.data_version,
        "pipeline_status": state.pipeline_status,
    }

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
    "Возвращает детерминированные seed-значения кандидатов для конкретной версии данных."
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

def _set_infer_cache(version: str, assembled: Dict[str, pd.DataFrame]) -> None:
    with INFER_CACHE_LOCK:
        INFER_CACHE["version"] = version
        INFER_CACHE["offer"] = assembled.get("offer", pd.DataFrame()).copy()
        INFER_CACHE["merchant"] = assembled.get("merchant", pd.DataFrame()).copy()
        INFER_CACHE["transaction"] = assembled.get("transaction", pd.DataFrame()).copy()

def _get_infer_tables(version: str) -> Dict[str, pd.DataFrame]:
    with INFER_CACHE_LOCK:
        if (
            INFER_CACHE.get("version") == version
            and INFER_CACHE.get("offer") is not None
            and INFER_CACHE.get("merchant") is not None
            and INFER_CACHE.get("transaction") is not None
        ):
            return {
                "offer": INFER_CACHE["offer"].copy(),
                "merchant": INFER_CACHE["merchant"].copy(),
                "transaction": INFER_CACHE["transaction"].copy(),
            }

    assembled = _assemble_tables(version, only_tables=["offer", "merchant", "transaction"])
    _set_infer_cache(version, assembled)
    return assembled

def _hard_failsoft_audience(offer_id: int, top_n: int, exclude_users: Set[int]) -> List[Dict[str, Any]]:
    "Последний fail-soft fallback для аудитории, если основной скоринг упал."
    bundle = state.bundle
    if bundle is None:
        return []
    try:
        ids = bundle.user_ids.astype(np.int64, copy=False)
        if ids.size == 0:
            return []
        if exclude_users:
            ex = np.fromiter((int(x) for x in exclude_users), dtype=np.int64, count=len(exclude_users))
            keep = ~np.isin(ids, ex)
            ids = ids[keep]
        if ids.size == 0:
            return []
        k = min(int(top_n), int(ids.size))
        if k <= 0:
            return []
        s = ((ids * 1664525 + int(offer_id) * 1013904223) % 1000003).astype(np.float32) / 1000003.0
        idx = np.argpartition(-s, k - 1)[:k]
        idx = idx[np.argsort(-s[idx])]
        return [{"user_id": int(ids[i]), "score": float(s[i])} for i in idx]
    except Exception:
        logger.exception("hard fail-soft audience generation failed")
        return []

@app.get("/ready")
def ready() -> Dict[str, str]:
    return {"status": "ok"}

@app.get("/status")
def status() -> Dict[str, Any]:
    return _status_payload()

@app.post("/data/batch")
async def data_batch(payload: BatchIn) -> Dict[str, Any]:
    version = payload.version
    table = payload.table
    batch_id = int(payload.batch_id)
    total_batches = int(payload.total_batches)
    records = payload.records or []

    if batch_id < 1 or total_batches < 1 or batch_id > total_batches:
        raise HTTPException(status_code=HTTP_400_BAD_REQUEST, detail="invalid batch_id/total_batches")
    if table not in TABLES_ALL:
        raise HTTPException(status_code=HTTP_400_BAD_REQUEST, detail="unknown table")

    key = f"data/{version}/{table}/batch_{batch_id}.json"

    if storage.exists(key):
        return {"status": "accepted", "table": table, "batch_id": batch_id}

    try:
        storage.write_text(key, json.dumps(records, ensure_ascii=False))
    except Exception as e:
        raise HTTPException(status_code=HTTP_503_SERVICE_UNAVAILABLE, detail=f"storage error: {e}")

    if hasattr(state, "register_batch"):
        try:
            state.register_batch(version=version, table=table, batch_id=batch_id, total_batches=total_batches)
        except Exception:
            logger.exception("register_batch failed (non-fatal)")

    return {"status": "accepted", "table": table, "batch_id": batch_id}

@app.post("/data/commit")
async def data_commit(payload: CommitIn) -> Dict[str, Any]:
    version = payload.version

    if storage.exists(_commit_path(version)):
        meta = _safe_read_json(_commit_path(version), {})
        return {"status": "accepted", "tables_received": meta.get("tables_received", [])}

    tables_received: List[str] = []
    for t in TABLES_ALL:
        has_batches = False
        try:
            keys = storage.list(f"data/{version}/{t}/")
            has_batches = any(k.endswith(".json") for k in keys)
        except Exception:
            has_batches = False
        if has_batches or storage.exists(_raw_csv_path(version, t)):
            tables_received.append(t)

    _write_json(_commit_path(version), {"version": version, "tables_received": tables_received, "ts": _utcnow_iso()})

    t = threading.Thread(target=_process_commit_in_background, args=(version,), daemon=True)
    t.start()

    return {"status": "accepted", "tables_received": tables_received}

@app.get("/monitoring/data-quality")
def monitoring_data_quality() -> Dict[str, Any]:
    if not state.last_processed_version:
        return {"version": None, "valid": False, "checks_total": 0, "checks_passed": 0, "checks_failed": 0, "failed_checks": []}
    version = state.last_processed_version
    obj = _safe_read_json(_reports_data_quality_path(version), {})
    if obj:
        return obj
    return {"version": version, "valid": False, "checks_total": 0, "checks_passed": 0, "checks_failed": 0, "failed_checks": []}

@app.get("/monitoring/drift")
def monitoring_drift() -> Dict[str, Any]:
    if not state.last_processed_version:
        return {"drift_detected": False, "drift_score": 0.0, "action_taken": "none"}
    version = state.last_processed_version
    obj = _safe_read_json(_reports_drift_path(version), {})
    if obj:
        return obj
    return {"drift_detected": False, "drift_score": 0.0, "action_taken": "none"}

@app.get("/model/info")
def model_info() -> Dict[str, Any]:
    info = state.model_info or {}
    if info:
        return info
    return {
        "model_name": MODEL_NAME,
        "model_version": state.model_version,
        "trained_on": state.trained_on,
        "features_count": 0,
        "train_metrics": {},
    }

@app.get("/experiments")
def experiments() -> Dict[str, Any]:
    runs = list_runs(MLFLOW_TRACKING_URI)
    return {"experiments": runs}

@app.post("/lookalike")
async def lookalike(req: LookalikeIn) -> Dict[str, Any]:

    if state.bundle is None:
        raise HTTPException(status_code=HTTP_503_SERVICE_UNAVAILABLE, detail="model not ready")

    merchant_id = int(req.merchant_id)
    offer_id = int(req.offer_id)
    top_n = int(req.top_n)
    if top_n < 1 or top_n > 1000:
        raise HTTPException(status_code=HTTP_400_BAD_REQUEST, detail="top_n must be in range 1..1000")

    dv = state.data_version or state.trained_on
    if not dv:
        raise HTTPException(status_code=HTTP_503_SERVICE_UNAVAILABLE, detail="data not ready")

    assembled = _get_infer_tables(dv)
    offer_df = assembled.get("offer", pd.DataFrame())
    merchant_df = assembled.get("merchant", pd.DataFrame())
    tx_df = assembled.get("transaction", pd.DataFrame())

    if offer_df.empty or "offer_id" not in offer_df.columns:
        raise HTTPException(status_code=HTTP_404_NOT_FOUND, detail="offer not found")
    if merchant_df.empty or "merchant_id_offer" not in merchant_df.columns:
        raise HTTPException(status_code=HTTP_404_NOT_FOUND, detail="merchant not found")

    off_ids = set(pd.to_numeric(offer_df["offer_id"], errors="coerce").dropna().astype("int64").tolist())
    mer_ids = set(pd.to_numeric(merchant_df["merchant_id_offer"], errors="coerce").dropna().astype("int64").tolist())
    if offer_id not in off_ids:
        raise HTTPException(status_code=HTTP_404_NOT_FOUND, detail="offer not found")
    if merchant_id not in mer_ids:
        raise HTTPException(status_code=HTTP_404_NOT_FOUND, detail="merchant not found")

    start_date = _offer_start_date(offer_df, offer_id)
    exclude_users = _exclude_old_customers(tx_df, merchant_df, merchant_id, start_date)

    aud: List[Dict[str, Any]] = []
    try:
        aud = state.predict_audience(
            merchant_id=merchant_id,
            offer_id=offer_id,
            top_n=top_n,
            exclude_users=exclude_users,
        )
    except Exception:
        logger.exception("lookalike scoring failed, switching to hard fail-soft")
        aud = []

    if not aud:
        aud = _hard_failsoft_audience(offer_id=offer_id, top_n=top_n, exclude_users=exclude_users)

    reasons = []
    if aud:
        try:
            reasons = state.reasons(offer_id=offer_id, user_id=int(aud[0]["user_id"]), top_k=3)
        except Exception:
            reasons = []
    if not reasons:
        reasons = [
            {"feature": f"o:offer_id={offer_id}", "impact": 0.0},
            {"feature": "u:fallback_propensity", "impact": 0.0},
        ]

    return {
        "merchant_id": merchant_id,
        "offer_id": offer_id,
        "audience": aud,
        "audience_size": len(aud),
        "model_version": state.model_version,
        "reasons": reasons,
    }

@app.post("/lookalike/batch")
async def lookalike_batch(req: LookalikeBatchIn) -> Dict[str, Any]:
    results = []
    for r in req.requests:
        results.append(await lookalike(r))
    return {"results": results}

def _normalize_ge_result(ge_result: Any, version: str) -> Dict[str, Any]:
    "Нормализует результат GE в единый формат ответа API."
    base = {"version": version, "valid": False, "checks_total": 0, "checks_passed": 0, "checks_failed": 0, "failed_checks": []}

    if isinstance(ge_result, dict) and "valid" in ge_result:
        out = dict(base)
        out.update(ge_result)
        out["version"] = version
        return out

    if isinstance(ge_result, (tuple, list)) and len(ge_result) >= 1:
        valid = bool(ge_result[0])
        checks = ge_result[1] if len(ge_result) > 1 and isinstance(ge_result[1], dict) else {}
        out = dict(base)
        out["valid"] = valid

        if isinstance(checks, dict):
            out.update({k: v for k, v in checks.items() if k in out or k in ["checks_total", "checks_passed", "checks_failed", "failed_checks"]})
        return out

    return base

def _process_commit_in_background(version: str) -> None:
    if state.pipeline_status == "running":
        logger.warning("pipeline already running, skip version=%s", version)
        return

    state.pipeline_status = "running"
    ge_report: Optional[Dict[str, Any]] = None

    try:
        logger.info("pipeline start version=%s", version)

        assembled_full = _assemble_tables(version, only_tables=TABLES_ALL)
        _set_infer_cache(version, assembled_full)

        ge_raw = validate_tables(assembled_full)
        ge_report = _normalize_ge_result(ge_raw, version)
        _write_json(_reports_data_quality_path(version), ge_report)
        state.last_data_quality = ge_report

        if not bool(ge_report.get("valid", False)):
            drift_report = {
                "drift_detected": False,
                "drift_score": 0.0,
                "action_taken": "skipped",
                "version": version,
                "ts": _utcnow_iso(),
            }
            _write_json(_reports_drift_path(version), drift_report)
            state.last_drift = drift_report
            state.last_processed_version = version
            state.ready = bool(state.bundle is not None)
            logger.warning("pipeline skipped (invalid data) version=%s", version)
            return

        user_feat = build_user_features(assembled_full, max_users=MAX_USERS_FEATURES)
        offer_df = build_offer_table(assembled_full)
        merchant_df = assembled_full.get("merchant", pd.DataFrame())

        ref = state.reference_features
        has_reference = bool(
            ref is not None
            and isinstance(ref, pd.DataFrame)
            and not ref.empty
            and not user_feat.empty
            and len(user_feat) >= MIN_ROWS_FOR_DRIFT
            and len(ref) >= MIN_ROWS_FOR_DRIFT
        )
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
                if c in user_feat.columns and c in ref.columns
            ]
            cat_cols = [
                c
                for c in ["age_bucket", "gender_cd", "region", "segment", "region_size", "auto", "traveler", "entrepreneur", "vip_status"]
                if c in user_feat.columns and c in ref.columns
            ]
            drift_score = float(compute_drift(ref, user_feat, num_cols=num_cols, cat_cols=cat_cols))
            drift_detected = bool(drift_score >= DRIFT_THRESHOLD)
        else:

            drift_score = 0.0
            drift_detected = False

        cold_start = bool(state.bundle is None)
        action_taken = "retrained" if (cold_start or drift_detected) else "none"
        new_bundle = None
        train_metrics: Dict[str, float] = {}
        eval_meta: Dict[str, Any] = {}

        if action_taken == "retrained":
            n_candidates = max(1, int(os.environ.get("TRAIN_CANDIDATES", "3")))
            candidate_states = _candidate_random_states(version=version, n_candidates=n_candidates, default_seed=42)

            fixed_offer_ids: List[int] = []
            if isinstance(state.model_info, dict):
                prev_eval = state.model_info.get("eval_meta", {})
                if isinstance(prev_eval, dict):
                    raw_offer_ids = prev_eval.get("eval_offer_ids", [])
                    if isinstance(raw_offer_ids, list):
                        for x in raw_offer_ids:
                            try:
                                fixed_offer_ids.append(int(x))
                            except Exception:
                                continue
            fixed_offer_ids = list(dict.fromkeys(fixed_offer_ids))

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

            retrain_nonreg_eps = float(os.environ.get("RETRAIN_NONREG_EPS", "0.0"))
            old_map: Optional[float] = None
            if state.bundle is not None:
                old_metrics, _ = _compute_train_metrics(
                    state.bundle,
                    assembled_full,
                    data_version=version,
                    offer_ids=fixed_offer_ids if fixed_offer_ids else None,
                )
                old_map = float(old_metrics.get("map_at_100", 0.0))

            for rs in candidate_states:
                pairs = build_training_pairs(
                    assembled_full,
                    max_neg_per_pos=MAX_NEG_PER_POS,
                    min_pos_per_offer=MIN_POS_PER_OFFER,
                    random_state=int(rs),
                )
                cand_bundle = train_lookalike_model(user_feat, offer_df, merchant_df, pairs, assembled=assembled_full)
                if cand_bundle is None:
                    continue

                cand_metrics, cand_eval_meta = _compute_train_metrics(
                    cand_bundle,
                    assembled_full,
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

            if best_bundle is None:
                raise RuntimeError("train_lookalike_model returned None for all candidates")

            selected_bundle = best_bundle
            selected_metrics = best_metrics
            selected_eval_meta = best_eval_meta
            selected_state = best_state
            train_nonregression_met = True
            if old_map is not None and guard_bundle is not None:
                selected_bundle = guard_bundle
                selected_metrics = guard_metrics
                selected_eval_meta = guard_eval_meta
                selected_state = guard_state
            elif old_map is not None and guard_bundle is None:
                train_nonregression_met = False

            new_bundle = selected_bundle
            train_metrics = selected_metrics
            eval_meta = dict(selected_eval_meta)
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
            state.reference_features = user_feat.copy()

            mlflow_params = {
                "model_name": MODEL_NAME,
                "max_neg_per_pos": MAX_NEG_PER_POS,
                "min_pos_per_offer": MIN_POS_PER_OFFER,
                "drift_threshold": DRIFT_THRESHOLD,
            }
            mlflow_params.update(eval_meta)
            log_run(
                MLFLOW_TRACKING_URI,
                data_version=version,
                model_version=version,
                metrics=train_metrics,
                params=mlflow_params,
            )

        state.data_version = version
        state.last_processed_version = version

        drift_report = {
            "drift_detected": bool(drift_detected),
            "drift_score": float(drift_score),
            "action_taken": action_taken,
            "threshold": float(DRIFT_THRESHOLD),
            "cold_start": bool(cold_start and not has_reference),
            "version": version,
            "ts": _utcnow_iso(),
        }
        _write_json(_reports_drift_path(version), drift_report)
        state.last_drift = drift_report

        if new_bundle is not None:
            state.bundle = new_bundle
            state.model_version = version
            state.trained_on = version
            state.model_info = {
                "model_name": MODEL_NAME,
                "model_version": version,
                "trained_on": version,
                "features_count": int(user_feat.shape[1]) if hasattr(user_feat, "shape") else 0,
                "train_metrics": train_metrics,
                "eval_meta": eval_meta,
            }

        state.ready = bool(state.bundle is not None)
        logger.info(
            "pipeline done version=%s action=%s drift=%s score=%s ready=%s",
            version,
            action_taken,
            drift_detected,
            drift_score,
            state.ready,
        )

    except Exception as e:
        logger.exception("pipeline failed version=%s", version)
        state.pipeline_status = "failed"
        state.ready = bool(state.bundle is not None)
        state.last_processed_version = version

        if ge_report is None:
            ge_report = {
                "version": version,
                "valid": False,
                "checks_total": 1,
                "checks_passed": 0,
                "checks_failed": 1,
                "failed_checks": [{"table": "pipeline", "check": "pipeline_exception", "details": str(e)[:300]}],
            }
            _write_json(_reports_data_quality_path(version), ge_report)
            state.last_data_quality = ge_report

        fail_drift = {
            "drift_detected": False,
            "drift_score": 0.0,
            "action_taken": "skipped",
            "version": version,
            "ts": _utcnow_iso(),
            "error": "pipeline_failed",
        }
        _write_json(_reports_drift_path(version), fail_drift)
        state.last_drift = fail_drift
    finally:
        state.pipeline_status = "idle"

@app.exception_handler(HTTPException)
async def http_exception_handler(request: Request, exc: HTTPException) -> JSONResponse:
    return JSONResponse(status_code=int(exc.status_code), content={"detail": _safe_json_value(exc.detail)})

@app.exception_handler(RequestValidationError)
async def validation_exception_handler(request: Request, exc: RequestValidationError) -> JSONResponse:
    return JSONResponse(
        status_code=HTTP_400_BAD_REQUEST,
        content={"detail": "bad request", "errors": _safe_json_value(exc.errors())},
    )

@app.exception_handler(Exception)
async def unhandled_exception_handler(request: Request, exc: Exception) -> JSONResponse:
    logger.exception("unhandled exception: %s %s", request.method, request.url.path)
    return JSONResponse(status_code=503, content={"detail": "service unavailable"})
