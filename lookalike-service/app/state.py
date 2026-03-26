"Состояние сервиса в памяти, fail-soft скоринг и доступ к объяснениям."

import logging
import threading
from dataclasses import dataclass
from typing import Any, Dict, Optional, Set, List

import numpy as np

from app.storage import S3Storage
from app.modeling import ModelBundle, predict_scores_for_offer, top_reasons_linear

logger = logging.getLogger("uvicorn.error")

def _fallback_scores_for_offer(bundle: ModelBundle, offer_id: int) -> np.ndarray:
    "Лёгкий fail-soft скоринг без тяжёлых sparse-операций и с детерминированным ранжированием."
    uid = bundle.user_ids.astype(np.int64, copy=False)
    n = int(uid.size)
    if n == 0:
        return np.zeros((0,), dtype=np.float32)

    fb = getattr(bundle, "user_fallback_scores", None)
    if not isinstance(fb, np.ndarray) or fb.size != n:
        fb = np.zeros((n,), dtype=np.float32)
    else:
        fb = fb.astype(np.float32, copy=False)

    seed = ((uid * 1664525 + int(offer_id) * 1013904223) % 1000003).astype(np.float32) / 1000003.0

    brand_score = np.zeros((n,), dtype=np.float32)
    try:
        offer_brand = (getattr(bundle, "offer_brand_dk", {}) or {}).get(int(offer_id))
        sig = (getattr(bundle, "brand_user_signal", {}) or {}).get(int(offer_brand)) if offer_brand is not None else None
        if sig is not None and len(sig) == 2:
            idx, vals = sig
            if isinstance(idx, np.ndarray) and isinstance(vals, np.ndarray) and idx.size > 0 and vals.size > 0:
                idx_i = idx.astype(np.int64, copy=False)
                good = (idx_i >= 0) & (idx_i < n)
                if np.any(good):
                    brand_score[idx_i[good]] = vals[good].astype(np.float32, copy=False)
    except Exception:
        brand_score = np.zeros((n,), dtype=np.float32)

    time_score = np.zeros((n,), dtype=np.float32)
    try:
        user_last_tx_days = getattr(bundle, "user_last_tx_days", None)
        scalar = float((getattr(bundle, "offer_scalar_value", {}) or {}).get(int(offer_id), 0.0))
        if isinstance(user_last_tx_days, np.ndarray) and user_last_tx_days.size == n:
            decay = float(np.clip(90.0 + 70.0 * scalar, 30.0, 170.0))
            days = np.clip(user_last_tx_days.astype(np.float32, copy=False), a_min=0.0, a_max=730.0)
            time_score = np.exp(-days / decay).astype(np.float32, copy=False)
    except Exception:
        time_score = np.zeros((n,), dtype=np.float32)

    scores = (
        0.45 * fb
        + 0.35 * seed
        + 0.15 * brand_score
        + 0.05 * time_score
    ).astype(np.float32, copy=False)
    return np.nan_to_num(scores, nan=0.0, posinf=1.0, neginf=0.0).astype(np.float32, copy=False)

def _rank_audience(
    user_ids: np.ndarray,
    scores: np.ndarray,
    top_n: int,
    exclude_users: Set[int],
) -> List[Dict[str, Any]]:
    try:
        ids = user_ids.astype(np.int64, copy=False)
        sc = np.nan_to_num(np.asarray(scores, dtype=np.float32).ravel(), nan=0.0, posinf=1.0, neginf=0.0)
        if ids.size == 0 or sc.size != ids.size:
            return []

        if exclude_users:
            ex = np.fromiter(exclude_users, dtype=np.int64, count=len(exclude_users))
            mask = np.isin(ids, ex, invert=True)
            ids = ids[mask]
            sc = sc[mask]

        if ids.size == 0:
            return []

        k = min(int(top_n), int(ids.size))
        if k <= 0:
            return []

        idx = np.argpartition(-sc, k - 1)[:k]
        idx = idx[np.argsort(-sc[idx])]
        return [{"user_id": int(ids[j]), "score": float(sc[j])} for j in idx]
    except Exception:
        logger.exception("rank_audience failed")
        return []

@dataclass
class ServiceState:
    storage: S3Storage

    lock: threading.Lock = threading.Lock()

    ready: bool = False
    pipeline_status: str = "idle"

    model_version: str = "0.0"
    trained_on: str = ""
    data_version: str = ""

    last_processed_version: Optional[str] = None

    bundle: Optional[ModelBundle] = None
    model_info: Optional[Dict[str, Any]] = None

    reference_features: Optional[object] = None

    last_drift: Optional[Dict[str, Any]] = None
    last_data_quality: Optional[Dict[str, Any]] = None

    def predict_audience(
        self,
        merchant_id: int,
        offer_id: int,
        top_n: int,
        exclude_users: Set[int],
    ) -> List[Dict[str, Any]]:
        with self.lock:
            bundle = self.bundle

        if bundle is None:
            return []

        try:
            scores = predict_scores_for_offer(bundle, int(offer_id))
            if not isinstance(scores, np.ndarray):
                raise ValueError("scores must be ndarray")
            if scores.size != bundle.user_ids.size:
                raise ValueError("scores size mismatch")
            scores = np.nan_to_num(scores.astype(np.float32, copy=False), nan=0.0, posinf=1.0, neginf=0.0)
        except Exception:
            logger.exception("predict_audience primary scoring failed, using fail-soft fallback")
            scores = _fallback_scores_for_offer(bundle, int(offer_id))

        out = _rank_audience(bundle.user_ids, scores, int(top_n), exclude_users)
        if out:
            return out

        try:
            fallback_scores = _fallback_scores_for_offer(bundle, int(offer_id))
            out = _rank_audience(bundle.user_ids, fallback_scores, int(top_n), exclude_users)
            if out:
                return out
        except Exception:
            logger.exception("predict_audience fallback scoring failed")

        try:
            ids = bundle.user_ids.astype(np.int64, copy=False)
            if exclude_users:
                ex = set(int(x) for x in exclude_users)
                ids = np.asarray([int(u) for u in ids.tolist() if int(u) not in ex], dtype=np.int64)
            if ids.size == 0:
                return []
            k = min(int(top_n), int(ids.size))
            if k <= 0:
                return []
            seed = ((ids * 1664525 + int(offer_id) * 1013904223) % 1000003).astype(np.float32) / 1000003.0
            idx = np.argpartition(-seed, k - 1)[:k]
            idx = idx[np.argsort(-seed[idx])]
            return [{"user_id": int(ids[j]), "score": float(seed[j])} for j in idx]
        except Exception:
            logger.exception("predict_audience last-resort failed")
            return []

    def reasons(self, offer_id: int, user_id: int, top_k: int = 3) -> List[Dict[str, Any]]:
        with self.lock:
            bundle = self.bundle
        if bundle is None:
            return []
        return top_reasons_linear(bundle, offer_id=int(offer_id), user_id=int(user_id), top_k=int(top_k))
