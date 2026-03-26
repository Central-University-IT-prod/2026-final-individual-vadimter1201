"Единый tx-proxy протокол оценки и вспомогательные метрики."

from __future__ import annotations

import hashlib
import os
from typing import Any, Dict, List, Literal, Optional, Set, Tuple

import numpy as np
import pandas as pd

from app.modeling import predict_scores_for_offer

SamplingMode = Literal["top", "random"]

def _int_env(name: str, default: int) -> int:
    raw = os.environ.get(name, str(default))
    try:
        return int(raw)
    except Exception:
        return int(default)

def stable_seed_from_version(version: str, default_seed: int = 42) -> int:
    "Строит детерминированный seed по версии данных."
    v = str(version or "").strip()
    if not v:
        return int(default_seed)
    h = hashlib.sha1(v.encode("utf-8")).hexdigest()

    return int(int(h[:8], 16) % 100000)

def resolve_tx_proxy_eval_config(
    *,
    k: Optional[int] = None,
    max_offers: Optional[int] = None,
    min_pos: Optional[int] = None,
    candidate_pool: Optional[int] = None,
    candidate_sampling: Optional[SamplingMode] = None,
    seed: Optional[int] = None,
) -> Dict[str, Any]:
    "Возвращает конфиг tx-proxy оценки для runtime и offline-скриптов."
    resolved_sampling = os.environ.get("TX_PROXY_CANDIDATE_SAMPLING", "top").strip().lower()
    if resolved_sampling not in {"top", "random"}:
        resolved_sampling = "top"

    cfg = {
        "k": _int_env("TX_PROXY_TOP_N", 100),
        "max_offers": _int_env("TX_PROXY_MAX_OFFERS", 30),
        "min_pos": _int_env("TX_PROXY_MIN_POS", 20),
        "candidate_pool": _int_env("TX_PROXY_CANDIDATE_POOL", 120),
        "candidate_sampling": resolved_sampling,
        "seed": _int_env("TX_PROXY_SEED", 42),
    }

    if k is not None:
        cfg["k"] = int(k)
    if max_offers is not None:
        cfg["max_offers"] = int(max_offers)
    if min_pos is not None:
        cfg["min_pos"] = int(min_pos)
    if candidate_pool is not None:
        cfg["candidate_pool"] = int(candidate_pool)
    if candidate_sampling is not None:
        cfg["candidate_sampling"] = "random" if str(candidate_sampling).lower() == "random" else "top"
    if seed is not None:
        cfg["seed"] = int(seed)

    cfg["k"] = max(1, int(cfg["k"]))
    cfg["max_offers"] = max(1, int(cfg["max_offers"]))
    cfg["min_pos"] = max(1, int(cfg["min_pos"]))
    cfg["candidate_pool"] = max(int(cfg["max_offers"]), int(cfg["candidate_pool"]))
    cfg["seed"] = int(cfg["seed"])
    return cfg

def _ap_at_k(ranked_users: np.ndarray, positives: Set[int], k: int = 100) -> float:
    if ranked_users.size == 0 or not positives:
        return 0.0
    hit = 0
    acc = 0.0
    upto = min(int(k), int(ranked_users.size))
    for i in range(upto):
        uid = int(ranked_users[i])
        if uid in positives:
            hit += 1
            acc += float(hit) / float(i + 1)
    denom = min(len(positives), upto)
    return float(acc / float(denom)) if denom > 0 else 0.0

def _normalize_inputs(
    bundle: Any,
    assembled: Dict[str, pd.DataFrame],
):
    if bundle is None or not isinstance(assembled, dict):
        return None

    offer = assembled.get("offer", pd.DataFrame()).copy()
    merchant = assembled.get("merchant", pd.DataFrame()).copy()
    tx = assembled.get("transaction", pd.DataFrame()).copy()
    act = assembled.get("offer_activation", pd.DataFrame()).copy()

    need_offer = {"offer_id", "merchant_id_offer", "start_date", "end_date"}
    need_merchant = {"merchant_id_offer", "brand_dk"}
    need_tx = {"user_id", "brand_dk", "event_date"}
    if (
        offer.empty
        or merchant.empty
        or tx.empty
        or not need_offer.issubset(offer.columns)
        or not need_merchant.issubset(merchant.columns)
        or not need_tx.issubset(tx.columns)
    ):
        return None

    offer["offer_id"] = pd.to_numeric(offer["offer_id"], errors="coerce")
    offer["merchant_id_offer"] = pd.to_numeric(offer["merchant_id_offer"], errors="coerce")
    offer["start_date"] = pd.to_datetime(offer["start_date"], errors="coerce")
    offer["end_date"] = pd.to_datetime(offer["end_date"], errors="coerce")
    offer = offer.dropna(subset=["offer_id", "merchant_id_offer", "start_date", "end_date"]).astype(
        {"offer_id": "int64", "merchant_id_offer": "int64"}
    )
    if offer.empty:
        return None

    merchant["merchant_id_offer"] = pd.to_numeric(merchant["merchant_id_offer"], errors="coerce")
    merchant["brand_dk"] = pd.to_numeric(merchant["brand_dk"], errors="coerce")
    merchant = merchant.dropna(subset=["merchant_id_offer", "brand_dk"]).astype(
        {"merchant_id_offer": "int64", "brand_dk": "int64"}
    )
    if merchant.empty:
        return None

    tx["user_id"] = pd.to_numeric(tx["user_id"], errors="coerce")
    tx["brand_dk"] = pd.to_numeric(tx["brand_dk"], errors="coerce")
    tx["event_date"] = pd.to_datetime(tx["event_date"], errors="coerce")
    tx = tx.dropna(subset=["user_id", "brand_dk", "event_date"]).astype({"user_id": "int64", "brand_dk": "int64"})
    if tx.empty:
        return None

    if act is not None and not act.empty and {"offer_id", "user_id"}.issubset(act.columns):
        act["offer_id"] = pd.to_numeric(act["offer_id"], errors="coerce")
        act["user_id"] = pd.to_numeric(act["user_id"], errors="coerce")
        act = act.dropna(subset=["offer_id", "user_id"]).astype({"offer_id": "int64", "user_id": "int64"})
    else:
        act = pd.DataFrame(columns=["offer_id", "user_id"])

    meta = offer.merge(
        merchant[["merchant_id_offer", "brand_dk"]].drop_duplicates("merchant_id_offer"),
        on="merchant_id_offer",
        how="left",
    ).dropna(subset=["brand_dk"])
    if meta.empty:
        return None
    meta["brand_dk"] = meta["brand_dk"].astype("int64")
    meta["window_days"] = (meta["end_date"] - meta["start_date"]).dt.days.astype("int64")

    bundle_offers = set(int(x) for x in bundle.offer_ids.astype(np.int64).tolist())
    meta = meta[meta["offer_id"].isin(bundle_offers)].drop_duplicates("offer_id", keep="last").copy()
    if meta.empty:
        return None

    tx_by_brand: Dict[int, Tuple[np.ndarray, np.ndarray]] = {}
    for br, grp in tx.groupby("brand_dk", sort=False):
        tx_by_brand[int(br)] = (
            grp["user_id"].to_numpy(dtype=np.int64, copy=False),
            grp["event_date"].to_numpy(dtype="datetime64[ns]"),
        )

    return meta, act, tx_by_brand, bundle.user_ids.astype(np.int64, copy=False)

def evaluate_tx_proxy_offers(
    bundle: Any,
    assembled: Dict[str, pd.DataFrame],
    k: int = 100,
    max_offers: int = 50,
    min_pos: int = 20,
    candidate_pool: int = 120,
    candidate_sampling: Literal["top", "random"] = "top",
    seed: int = 42,
    offer_ids: Optional[List[int]] = None,
) -> pd.DataFrame:
    normalized = _normalize_inputs(bundle, assembled)
    if normalized is None:
        return pd.DataFrame(
            columns=[
                "offer_id",
                "merchant_id_offer",
                "brand_dk",
                "window_days",
                "gt_cnt",
                "old_cnt",
                "tx_win_cnt",
                "precision_at_100",
                "ap_at_100",
                "hits_at_100",
                "first_hit_rank_at_100",
            ]
        )
    meta, act, tx_by_brand, all_user_ids = normalized

    meta_idx = meta.set_index("offer_id")[["merchant_id_offer", "brand_dk", "start_date", "end_date", "window_days"]]

    candidates: List[int]
    meta_offer_ids = set(meta["offer_id"].astype("int64").tolist())
    if offer_ids:
        seen: Set[int] = set()
        fixed: List[int] = []
        for oid in offer_ids:
            try:
                x = int(oid)
            except Exception:
                continue
            if x in seen:
                continue
            seen.add(x)
            if x in meta_offer_ids:
                fixed.append(x)
        candidates = fixed
    elif not act.empty:
        act = act[act["offer_id"].isin(meta_offer_ids)]
        pop = act.groupby("offer_id")["user_id"].nunique().sort_values(ascending=False)
        candidates = [int(oid) for oid, cnt in pop.items() if int(cnt) >= int(min_pos)]
    else:
        candidates = list(meta_offer_ids)

    if not candidates:
        return pd.DataFrame(
            columns=[
                "offer_id",
                "merchant_id_offer",
                "brand_dk",
                "window_days",
                "gt_cnt",
                "old_cnt",
                "tx_win_cnt",
                "precision_at_100",
                "ap_at_100",
                "hits_at_100",
                "first_hit_rank_at_100",
            ]
        )

    if offer_ids:
        candidates = candidates[: int(max_offers)]
    else:
        candidates = candidates[: max(int(candidate_pool), int(max_offers))]
        if str(candidate_sampling) == "random" and len(candidates) > 1:
            rng = np.random.default_rng(int(seed))
            rng.shuffle(candidates)

    rows: List[Dict[str, Any]] = []
    for oid in candidates:
        if len(rows) >= int(max_offers):
            break
        if int(oid) not in meta_idx.index:
            continue

        row = meta_idx.loc[int(oid)]
        brand = int(row["brand_dk"])
        sd = np.datetime64(pd.Timestamp(row["start_date"]).to_datetime64())
        ed = np.datetime64(pd.Timestamp(row["end_date"]).to_datetime64())

        br_data = tx_by_brand.get(brand)
        if br_data is None:
            continue
        u, d = br_data
        if u.size == 0:
            continue

        m_old = d < sd
        m_win = (d >= sd) & (d <= ed)
        if not np.any(m_win):
            continue

        old_users = set(int(x) for x in np.unique(u[m_old]).tolist()) if np.any(m_old) else set()
        win_users = set(int(x) for x in np.unique(u[m_win]).tolist())
        gt = win_users - old_users
        if len(gt) < int(min_pos):
            continue

        scores = predict_scores_for_offer(bundle, int(oid))
        if scores.size != all_user_ids.size:
            continue

        if old_users:
            old_arr = np.fromiter(old_users, dtype=np.int64, count=len(old_users))
            valid_mask = ~np.isin(all_user_ids, old_arr)
        else:
            valid_mask = np.ones((all_user_ids.size,), dtype=bool)
        idx_valid = np.where(valid_mask)[0]
        if idx_valid.size == 0:
            continue

        sv = scores[idx_valid]
        kk = min(int(k), int(sv.size))
        if kk <= 0:
            continue
        idx = np.argpartition(-sv, kk - 1)[:kk]
        idx = idx[np.argsort(-sv[idx])]
        ranked = all_user_ids[idx_valid[idx]]

        ranked_list = [int(x) for x in ranked.tolist()]
        hit_pos = [i + 1 for i, uid in enumerate(ranked_list) if uid in gt]
        hits = int(len(hit_pos))
        first_hit_rank = int(hit_pos[0]) if hit_pos else int(kk + 1)
        prec = float(hits) / float(kk)
        ap = _ap_at_k(ranked, gt, k=kk)
        rows.append(
            {
                "offer_id": int(oid),
                "merchant_id_offer": int(row["merchant_id_offer"]),
                "brand_dk": int(brand),
                "window_days": int(row["window_days"]),
                "gt_cnt": int(len(gt)),
                "old_cnt": int(len(old_users)),
                "tx_win_cnt": int(len(win_users)),
                "precision_at_100": float(prec),
                "ap_at_100": float(ap),
                "hits_at_100": int(hits),
                "first_hit_rank_at_100": int(first_hit_rank),
            }
        )

    return pd.DataFrame(rows)

def summarize_offer_eval(df: pd.DataFrame) -> Dict[str, float]:
    if df is None or df.empty:
        return {
            "precision_at_100": 0.0,
            "map_at_100": 0.0,
            "hitrate_at_100": 0.0,
            "mean_first_hit_rank_at_100": 0.0,
            "evaluated_offers": 0.0,
            "median_ap_at_100": 0.0,
            "p25_ap_at_100": 0.0,
            "p75_ap_at_100": 0.0,
        }
    if "hits_at_100" in df.columns:
        hitrate = float((pd.to_numeric(df["hits_at_100"], errors="coerce").fillna(0) > 0).mean())
    else:
        hitrate = 0.0
    if "first_hit_rank_at_100" in df.columns:
        mean_first_rank = float(pd.to_numeric(df["first_hit_rank_at_100"], errors="coerce").fillna(0).mean())
    else:
        mean_first_rank = 0.0
    return {
        "precision_at_100": float(df["precision_at_100"].mean()),
        "map_at_100": float(df["ap_at_100"].mean()),
        "hitrate_at_100": hitrate,
        "mean_first_hit_rank_at_100": mean_first_rank,
        "evaluated_offers": float(df.shape[0]),
        "median_ap_at_100": float(df["ap_at_100"].median()),
        "p25_ap_at_100": float(df["ap_at_100"].quantile(0.25)),
        "p75_ap_at_100": float(df["ap_at_100"].quantile(0.75)),
    }

#aiassisted:протокол proxy eval метрик map precision и eval meta
def compute_tx_proxy_report(
    bundle: Any,
    assembled: Dict[str, pd.DataFrame],
    k: int = 100,
    max_offers: int = 50,
    min_pos: int = 20,
    candidate_pool: int = 120,
    candidate_sampling: Literal["top", "random"] = "top",
    seed: int = 42,
    offer_ids: Optional[List[int]] = None,
) -> Dict[str, Any]:
    df = evaluate_tx_proxy_offers(
        bundle=bundle,
        assembled=assembled,
        k=k,
        max_offers=max_offers,
        min_pos=min_pos,
        candidate_pool=candidate_pool,
        candidate_sampling=candidate_sampling,
        seed=seed,
        offer_ids=offer_ids,
    )
    s = summarize_offer_eval(df)
    metrics = {
        "precision_at_100": float(s["precision_at_100"]),
        "map_at_100": float(s["map_at_100"]),
        "hitrate_at_100": float(s["hitrate_at_100"]),
        "mean_first_hit_rank_at_100": float(s["mean_first_hit_rank_at_100"]),
    }
    eval_meta = {
        "eval_protocol": "tx_proxy_v1",
        "eval_top_n": int(k),
        "eval_max_offers": int(max_offers),
        "eval_min_pos": int(min_pos),
        "eval_candidate_pool": int(candidate_pool),
        "eval_candidate_sampling": str(candidate_sampling),
        "eval_seed": int(seed),
        "eval_evaluated_offers": int(s["evaluated_offers"]),
        "eval_median_ap_at_100": float(s["median_ap_at_100"]),
        "eval_p25_ap_at_100": float(s["p25_ap_at_100"]),
        "eval_p75_ap_at_100": float(s["p75_ap_at_100"]),
        "eval_offer_ids": [int(x) for x in df["offer_id"].astype("int64").tolist()] if not df.empty else [],
    }
    return {"metrics": metrics, "eval_meta": eval_meta}

def compute_tx_proxy_metrics(
    bundle: Any,
    assembled: Dict[str, pd.DataFrame],
    k: int = 100,
    max_offers: int = 50,
    min_pos: int = 20,
    candidate_pool: int = 120,
    candidate_sampling: Literal["top", "random"] = "top",
    seed: int = 42,
) -> Dict[str, float]:
    rep = compute_tx_proxy_report(
        bundle=bundle,
        assembled=assembled,
        k=k,
        max_offers=max_offers,
        min_pos=min_pos,
        candidate_pool=candidate_pool,
        candidate_sampling=candidate_sampling,
        seed=seed,
    )
    return rep["metrics"]
