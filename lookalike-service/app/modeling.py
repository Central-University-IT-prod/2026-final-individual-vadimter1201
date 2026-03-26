"Обучение модели, скоринг инференса и генерация объяснений."

import numpy as np
import pandas as pd
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Set, Tuple

from sklearn.feature_extraction import DictVectorizer
from sklearn.feature_extraction.text import TfidfVectorizer
from scipy import sparse

@dataclass
class ModelBundle:
    user_ids: np.ndarray
    user_dv: DictVectorizer
    user_X: sparse.csr_matrix
    user_norms: np.ndarray

    user_tfidf: TfidfVectorizer
    user_text_X: sparse.csr_matrix

    offer_ids: np.ndarray
    offer_tfidf: TfidfVectorizer
    offer_text_X: sparse.csr_matrix
    offer_id_to_idx: Dict[int, int]

    offer_centroid_X: Dict[int, sparse.csr_matrix]
    offer_centroid_norm: Dict[int, float]
    offer_mix_weights: Dict[int, Tuple[float, float, float, float]]
    offer_scalar_value: Dict[int, float]
    offer_text_token: Dict[int, str]
    offer_brand_dk: Dict[int, int]
    offer_start_ts: Dict[int, np.datetime64]
    brand_user_signal: Dict[int, Tuple[np.ndarray, np.ndarray]]
    user_last_tx_days: np.ndarray
    user_online_share: np.ndarray

    feature_names: List[str]
    user_fallback_scores: np.ndarray
    last_reason_features: Optional[Tuple[np.ndarray, np.ndarray]] = None

def _user_df_to_dicts(user_feat: pd.DataFrame) -> Tuple[np.ndarray, List[Dict[str, Any]]]:
    uf = user_feat.copy()
    uf["user_id"] = pd.to_numeric(uf["user_id"], errors="coerce")
    uf = uf.dropna(subset=["user_id"]).astype({"user_id": "int64"}).drop_duplicates("user_id").reset_index(drop=True)

    user_ids = uf["user_id"].to_numpy(dtype=np.int64)
    feat_cols = [c for c in uf.columns if c != "user_id"]
    dicts = []
    for _, r in uf.iterrows():
        d = {}
        for c in feat_cols:
            v = r[c]
            if pd.isna(v):
                continue
            if isinstance(v, (np.bool_, bool)):
                if bool(v):
                    d[c] = 1
                continue
            if isinstance(v, (int, float, np.integer, np.floating)):
                if float(v) != 0.0:
                    d[c] = float(v)
                continue
            s = str(v).strip()
            if s and s.lower() not in ("nan", "none", "null"):
                d[f"{c}={s}"] = 1
        dicts.append(d)
    return user_ids, dicts

def _build_user_text(assembled: Dict[str, pd.DataFrame], user_ids: np.ndarray) -> List[str]:
    rec = assembled.get("receipts", pd.DataFrame())
    if rec.empty or "user_id" not in rec.columns:
        return [""] * int(user_ids.size)

    x = rec.copy()
    x["user_id"] = pd.to_numeric(x["user_id"], errors="coerce")
    x = x.dropna(subset=["user_id"]).astype({"user_id": "int64"})
    if "category_name" not in x.columns:
        return [""] * int(user_ids.size)

    grp = x.groupby("user_id")["category_name"].apply(
        lambda s: " ".join([str(v).replace(" ", "_") for v in s.dropna().astype(str).tolist()[:500]])
    )
    text_by_user = grp.to_dict()

    return [text_by_user.get(int(uid), "") for uid in user_ids]

def _build_offer_text(offer_df: pd.DataFrame) -> Tuple[np.ndarray, List[str]]:
    if offer_df is None or offer_df.empty:
        return np.zeros((0,), dtype=np.int64), []

    off = offer_df.copy()
    for c in ["offer_id", "offer_text"]:
        if c not in off.columns:
            off[c] = None

    off["offer_id"] = pd.to_numeric(off["offer_id"], errors="coerce")
    off = off.dropna(subset=["offer_id"]).astype({"offer_id": "int64"}).drop_duplicates("offer_id").reset_index(drop=True)

    offer_ids = off["offer_id"].to_numpy(dtype=np.int64)
    texts = off["offer_text"].fillna("").astype(str).tolist()
    return offer_ids, texts

def _build_offer_meta(
    offer_df: pd.DataFrame,
    offer_ids: np.ndarray,
    offer_text_X: sparse.csr_matrix,
    tfidf: TfidfVectorizer,
) -> Tuple[Dict[int, Tuple[float, float, float, float]], Dict[int, float], Dict[int, str]]:
    off = offer_df.copy()
    if "offer_id" not in off.columns:
        off["offer_id"] = None
    if "offer_text" not in off.columns:
        off["offer_text"] = ""
    if "start_date" not in off.columns:
        off["start_date"] = None
    if "end_date" not in off.columns:
        off["end_date"] = None

    off["offer_id"] = pd.to_numeric(off["offer_id"], errors="coerce")
    off["start_date"] = pd.to_datetime(off["start_date"], errors="coerce")
    off["end_date"] = pd.to_datetime(off["end_date"], errors="coerce")
    off = off.dropna(subset=["offer_id"]).astype({"offer_id": "int64"})
    off = off.drop_duplicates("offer_id", keep="last").set_index("offer_id")

    feature_names = tfidf.get_feature_names_out().tolist() if hasattr(tfidf, "get_feature_names_out") else []
    text_token_by_offer: Dict[int, str] = {}
    if offer_text_X.shape[1] > 0 and feature_names:
        for i, oid in enumerate(offer_ids.tolist()):
            row = offer_text_X.getrow(i)
            if row.nnz == 0:
                text_token_by_offer[int(oid)] = ""
                continue
            j = int(row.indices[int(np.argmax(row.data))])
            tok = feature_names[j] if 0 <= j < len(feature_names) else ""
            text_token_by_offer[int(oid)] = str(tok)
    else:
        for oid in offer_ids.tolist():
            text_token_by_offer[int(oid)] = ""

    mix_by_offer: Dict[int, Tuple[float, float, float, float]] = {}
    scalar_by_offer: Dict[int, float] = {}

    for oid in offer_ids.tolist():
        oid_i = int(oid)
        row = off.loc[[oid_i]] if oid_i in off.index else pd.DataFrame()

        text_len = 0.0
        month_n = 0.5
        dur_n = 0.5
        if not row.empty:
            r = row.iloc[0]
            txt = str(r.get("offer_text", ""))
            text_len = float(len([w for w in txt.split() if w.strip()]))
            sd = r.get("start_date")
            ed = r.get("end_date")
            if pd.notna(sd):
                month_n = float((int(pd.Timestamp(sd).month) - 1) / 11.0)
            if pd.notna(sd) and pd.notna(ed):
                dd = float((pd.Timestamp(ed) - pd.Timestamp(sd)).days)
                dd = max(1.0, min(120.0, dd))
                dur_n = float(dd / 120.0)

        text_n = max(0.0, min(1.0, text_len / 60.0))
        seed_w = 0.03 + 0.07 * (0.6 * dur_n + 0.4 * month_n)
        text_w = 0.22 + 0.20 * text_n
        fallback_w = 0.04 + 0.05 * (1.0 - text_n)
        cent_w = max(0.35, 1.0 - seed_w - text_w - fallback_w)
        sw = cent_w + text_w + seed_w + fallback_w
        if sw <= 0:
            cent_w, text_w, seed_w, fallback_w = 0.70, 0.20, 0.07, 0.03
        else:
            cent_w, text_w, seed_w, fallback_w = cent_w / sw, text_w / sw, seed_w / sw, fallback_w / sw

        mix_by_offer[oid_i] = (float(cent_w), float(text_w), float(seed_w), float(fallback_w))
        scalar_by_offer[oid_i] = float(0.45 * (month_n - 0.5) + 0.55 * (dur_n - 0.5))

    return mix_by_offer, scalar_by_offer, text_token_by_offer

def _amount_bucket_to_num(series: pd.Series) -> pd.Series:
    amount_map = {
        "0": 0.0,
        "0+": 0.0,
        "1+": 1_000.0,
        "1k+": 1_000.0,
        "3k+": 3_000.0,
        "5k+": 5_000.0,
        "10k+": 10_000.0,
        "30k+": 30_000.0,
        "50k+": 50_000.0,
    }
    return series.map(lambda x: amount_map.get(str(x), np.nan)).astype("float64")

def _build_offer_conditionals(
    assembled: Optional[Dict[str, pd.DataFrame]],
    offer_df: pd.DataFrame,
    merchant_df: Optional[pd.DataFrame],
    user_ids: np.ndarray,
) -> Tuple[
    Dict[int, int],
    Dict[int, np.datetime64],
    Dict[int, Tuple[np.ndarray, np.ndarray]],
    np.ndarray,
    np.ndarray,
]:
    offer_brand_dk: Dict[int, int] = {}
    offer_start_ts: Dict[int, np.datetime64] = {}
    brand_user_signal: Dict[int, Tuple[np.ndarray, np.ndarray]] = {}
    user_last_tx_days = np.full((int(user_ids.size),), 999.0, dtype=np.float32)
    user_online_share = np.zeros((int(user_ids.size),), dtype=np.float32)

    if assembled is None:
        return offer_brand_dk, offer_start_ts, brand_user_signal, user_last_tx_days, user_online_share

    tx = assembled.get("transaction", pd.DataFrame())
    if tx is None or tx.empty:
        return offer_brand_dk, offer_start_ts, brand_user_signal, user_last_tx_days, user_online_share
    if merchant_df is None:
        merchant_df = pd.DataFrame()
    if offer_df is None or offer_df.empty or merchant_df.empty:
        return offer_brand_dk, offer_start_ts, brand_user_signal, user_last_tx_days, user_online_share

    uid2i = {int(u): i for i, u in enumerate(user_ids.tolist())}

    m = merchant_df.copy()
    o = offer_df.copy()
    need_m = {"merchant_id_offer", "brand_dk"}
    need_o = {"offer_id", "merchant_id_offer", "start_date"}
    if not need_m.issubset(m.columns) or not need_o.issubset(o.columns):
        return offer_brand_dk, offer_start_ts, brand_user_signal, user_last_tx_days, user_online_share

    m["merchant_id_offer"] = pd.to_numeric(m["merchant_id_offer"], errors="coerce")
    m["brand_dk"] = pd.to_numeric(m["brand_dk"], errors="coerce")
    m = m.dropna(subset=["merchant_id_offer", "brand_dk"]).astype({"merchant_id_offer": "int64", "brand_dk": "int64"})
    m = m.drop_duplicates("merchant_id_offer", keep="last")

    o["offer_id"] = pd.to_numeric(o["offer_id"], errors="coerce")
    o["merchant_id_offer"] = pd.to_numeric(o["merchant_id_offer"], errors="coerce")
    o["start_date"] = pd.to_datetime(o["start_date"], errors="coerce")
    o = o.dropna(subset=["offer_id", "merchant_id_offer"]).astype({"offer_id": "int64", "merchant_id_offer": "int64"})
    o = o.drop_duplicates("offer_id", keep="last")

    om = o.merge(m[["merchant_id_offer", "brand_dk"]], on="merchant_id_offer", how="left")
    om = om.dropna(subset=["brand_dk"]).copy()
    if om.empty:
        return offer_brand_dk, offer_start_ts, brand_user_signal, user_last_tx_days, user_online_share

    for r in om.itertuples(index=False):
        oid = int(r.offer_id)
        offer_brand_dk[oid] = int(r.brand_dk)
        sd = getattr(r, "start_date", None)
        if pd.notna(sd):
            offer_start_ts[oid] = np.datetime64(pd.Timestamp(sd))

    needed_brands = set(offer_brand_dk.values())
    if not needed_brands:
        return offer_brand_dk, offer_start_ts, brand_user_signal, user_last_tx_days, user_online_share

    need_tx = {"user_id", "brand_dk", "event_date"}
    if not need_tx.issubset(tx.columns):
        return offer_brand_dk, offer_start_ts, brand_user_signal, user_last_tx_days, user_online_share

    x = tx.copy()
    x["user_id"] = pd.to_numeric(x["user_id"], errors="coerce")
    x["brand_dk"] = pd.to_numeric(x["brand_dk"], errors="coerce")
    x["event_date"] = pd.to_datetime(x["event_date"], errors="coerce")
    x = x.dropna(subset=["user_id", "brand_dk", "event_date"]).astype({"user_id": "int64", "brand_dk": "int64"})
    x = x[x["brand_dk"].isin(needed_brands)]
    if x.empty:
        return offer_brand_dk, offer_start_ts, brand_user_signal, user_last_tx_days, user_online_share

    asof = pd.to_datetime(x["event_date"], errors="coerce").max()
    if pd.notna(asof):
        u_last = x.groupby("user_id")["event_date"].max()
        for uid, dt in u_last.items():
            i = uid2i.get(int(uid))
            if i is None:
                continue
            user_last_tx_days[int(i)] = float((pd.Timestamp(asof) - pd.Timestamp(dt)).days)

    if "online_transaction_flg" in x.columns:
        x["online_flg"] = (x["online_transaction_flg"] == "Y").astype("float64")
        u_on = x.groupby("user_id")["online_flg"].mean()
        for uid, val in u_on.items():
            i = uid2i.get(int(uid))
            if i is None:
                continue
            user_online_share[int(i)] = float(np.clip(val, 0.0, 1.0))

    if "amount_bucket" in x.columns:
        x["amount_num"] = _amount_bucket_to_num(x["amount_bucket"]).fillna(0.0)
    else:
        x["amount_num"] = 0.0
    x["amount_num"] = pd.to_numeric(x["amount_num"], errors="coerce").fillna(0.0)

    g = x.groupby(["brand_dk", "user_id"], as_index=False).agg(
        tx_count=("event_date", "count"),
        amount_sum=("amount_num", "sum"),
    )
    if g.empty:
        return offer_brand_dk, offer_start_ts, brand_user_signal, user_last_tx_days, user_online_share

    for br, grp in g.groupby("brand_dk"):
        br_i = int(br)
        u = grp["user_id"].astype("int64").to_numpy(copy=False)
        idx = np.fromiter((uid2i.get(int(uu), -1) for uu in u), dtype=np.int64, count=u.size)
        good = idx >= 0
        if not np.any(good):
            continue
        idx = idx[good]
        cnt = grp["tx_count"].to_numpy(dtype=np.float64, copy=False)[good]
        amt = grp["amount_sum"].to_numpy(dtype=np.float64, copy=False)[good]

        val = 0.65 * np.log1p(np.clip(cnt, a_min=0.0, a_max=None)) + 0.35 * np.log1p(np.clip(amt / 1000.0, a_min=0.0, a_max=None))
        vmax = float(np.max(val)) if val.size > 0 else 0.0
        if vmax > 1e-12:
            val = val / vmax
        brand_user_signal[br_i] = (idx.astype(np.int64, copy=False), val.astype(np.float32, copy=False))

    return offer_brand_dk, offer_start_ts, brand_user_signal, user_last_tx_days, user_online_share

def _collect_all_users(assembled: Dict[str, pd.DataFrame]) -> np.ndarray:
    arrs: List[np.ndarray] = []
    for df in assembled.values():
        if df is None or df.empty or "user_id" not in df.columns:
            continue
        x = pd.to_numeric(df["user_id"], errors="coerce")
        x = x.dropna()
        if x.empty:
            continue
        arrs.append(x.astype("int64").to_numpy(copy=False))
    if not arrs:
        return np.zeros((0,), dtype=np.int64)
    out = np.unique(np.concatenate(arrs))
    return out.astype(np.int64, copy=False)

def _sample_without_forbidden(
    all_users: np.ndarray,
    forbidden: Set[int],
    n: int,
    rng: np.random.Generator,
) -> np.ndarray:
    if n <= 0 or all_users.size == 0:
        return np.zeros((0,), dtype=np.int64)

    target = int(n)
    if len(forbidden) == 0:
        k = min(target, int(all_users.size))
        if k <= 0:
            return np.zeros((0,), dtype=np.int64)
        return rng.choice(all_users, size=k, replace=False).astype(np.int64, copy=False)

    if len(forbidden) > int(0.15 * all_users.size) or target > int(0.05 * all_users.size):
        mask = ~np.isin(all_users, np.fromiter(forbidden, dtype=np.int64, count=len(forbidden)))
        pool = all_users[mask]
        if pool.size == 0:
            return np.zeros((0,), dtype=np.int64)
        k = min(target, int(pool.size))
        return rng.choice(pool, size=k, replace=False).astype(np.int64, copy=False)

    selected: List[int] = []
    selected_set: Set[int] = set()
    tries = 0
    max_tries = target * 40 + 200
    while len(selected) < target and tries < max_tries:
        u = int(all_users[int(rng.integers(0, all_users.size))])
        tries += 1
        if u in forbidden or u in selected_set:
            continue
        selected_set.add(u)
        selected.append(u)

    if len(selected) >= target:
        return np.asarray(selected[:target], dtype=np.int64)

    mask = ~np.isin(all_users, np.fromiter(forbidden.union(selected_set), dtype=np.int64, count=len(forbidden.union(selected_set))))
    pool = all_users[mask]
    need = target - len(selected)
    if need > 0 and pool.size > 0:
        add = rng.choice(pool, size=min(need, int(pool.size)), replace=False).astype(np.int64, copy=False).tolist()
        selected.extend([int(x) for x in add])

    return np.asarray(selected, dtype=np.int64)

def _tx_window_positives_by_offer(
    assembled: Dict[str, pd.DataFrame],
    candidate_offer_ids: Optional[Set[int]],
    min_pos_per_offer: int,
) -> Dict[int, np.ndarray]:
    "Строит positive-пары по логике чекера: tx в окне оффера и отсутствие tx до старта."
    tx = assembled.get("transaction", pd.DataFrame())
    offer = assembled.get("offer", pd.DataFrame())
    merchant = assembled.get("merchant", pd.DataFrame())
    if (
        tx is None
        or offer is None
        or merchant is None
        or tx.empty
        or offer.empty
        or merchant.empty
        or not {"user_id", "brand_dk", "event_date"}.issubset(tx.columns)
        or not {"offer_id", "merchant_id_offer", "start_date", "end_date"}.issubset(offer.columns)
        or not {"merchant_id_offer", "brand_dk"}.issubset(merchant.columns)
    ):
        return {}

    off = offer[["offer_id", "merchant_id_offer", "start_date", "end_date"]].copy()
    off["offer_id"] = pd.to_numeric(off["offer_id"], errors="coerce")
    off["merchant_id_offer"] = pd.to_numeric(off["merchant_id_offer"], errors="coerce")
    off["start_date"] = pd.to_datetime(off["start_date"], errors="coerce")
    off["end_date"] = pd.to_datetime(off["end_date"], errors="coerce")
    off = off.dropna(subset=["offer_id", "merchant_id_offer", "start_date", "end_date"]).astype(
        {"offer_id": "int64", "merchant_id_offer": "int64"}
    )
    if candidate_offer_ids:
        off = off[off["offer_id"].isin(candidate_offer_ids)]
    if off.empty:
        return {}
    off = off.drop_duplicates("offer_id", keep="last")

    mer = merchant[["merchant_id_offer", "brand_dk"]].copy()
    mer["merchant_id_offer"] = pd.to_numeric(mer["merchant_id_offer"], errors="coerce")
    mer["brand_dk"] = pd.to_numeric(mer["brand_dk"], errors="coerce")
    mer = mer.dropna(subset=["merchant_id_offer", "brand_dk"]).astype(
        {"merchant_id_offer": "int64", "brand_dk": "int64"}
    )
    mer = mer.drop_duplicates("merchant_id_offer", keep="last")

    meta = off.merge(mer, on="merchant_id_offer", how="left").dropna(subset=["brand_dk"]).copy()
    if meta.empty:
        return {}
    meta["brand_dk"] = meta["brand_dk"].astype("int64")

    offers_by_brand: Dict[int, List[Tuple[int, np.datetime64, np.datetime64]]] = {}
    for r in meta.itertuples(index=False):
        offers_by_brand.setdefault(int(r.brand_dk), []).append(
            (
                int(r.offer_id),
                np.datetime64(pd.Timestamp(r.start_date).to_datetime64()),
                np.datetime64(pd.Timestamp(r.end_date).to_datetime64()),
            )
        )

    tx_x = tx[["user_id", "brand_dk", "event_date"]].copy()
    tx_x["user_id"] = pd.to_numeric(tx_x["user_id"], errors="coerce")
    tx_x["brand_dk"] = pd.to_numeric(tx_x["brand_dk"], errors="coerce")
    tx_x["event_date"] = pd.to_datetime(tx_x["event_date"], errors="coerce")
    tx_x = tx_x.dropna(subset=["user_id", "brand_dk", "event_date"]).astype({"user_id": "int64", "brand_dk": "int64"})
    tx_x = tx_x[tx_x["brand_dk"].isin(set(offers_by_brand.keys()))]
    if tx_x.empty:
        return {}

    out: Dict[int, np.ndarray] = {}
    for br, grp in tx_x.groupby("brand_dk", sort=False):
        offers = offers_by_brand.get(int(br), [])
        if not offers:
            continue
        u = grp["user_id"].to_numpy(dtype=np.int64, copy=False)
        d = grp["event_date"].to_numpy(dtype="datetime64[ns]")
        if u.size == 0:
            continue

        for oid, sd, ed in offers:
            m_win = (d >= sd) & (d <= ed)
            if not np.any(m_win):
                continue
            win_users = np.unique(u[m_win])
            if win_users.size == 0:
                continue

            m_old = d < sd
            if np.any(m_old):
                old_users = np.unique(u[m_old])
                if old_users.size > 0:
                    win_users = win_users[~np.isin(win_users, old_users)]

            if win_users.size >= int(min_pos_per_offer):
                out[int(oid)] = win_users.astype(np.int64, copy=False)

    return out

#aiassisted:сборка train pairs с балансом positive negative и весами
def build_training_pairs(
    assembled: Dict[str, pd.DataFrame],
    max_neg_per_pos: int = 5,
    random_state: int = 42,
    min_pos_per_offer: int = 3,
) -> pd.DataFrame:
    rng = np.random.default_rng(int(random_state))
    max_neg_per_pos = max(0, int(max_neg_per_pos))
    min_pos_per_offer = max(1, int(min_pos_per_offer))
    hard_neg_share = 0.70
    max_pos_per_offer = 300
    max_neg_per_offer = 900

    act_by_offer: Dict[int, np.ndarray] = {}
    act = assembled.get("offer_activation", pd.DataFrame())
    if act is not None and (not act.empty) and {"user_id", "offer_id"}.issubset(act.columns):
        pos = act[["user_id", "offer_id"]].copy()
        pos["user_id"] = pd.to_numeric(pos["user_id"], errors="coerce")
        pos["offer_id"] = pd.to_numeric(pos["offer_id"], errors="coerce")
        pos = pos.dropna(subset=["user_id", "offer_id"]).astype({"user_id": "int64", "offer_id": "int64"})
        pos = pos.drop_duplicates(["user_id", "offer_id"]).reset_index(drop=True)
        if not pos.empty:
            vc = pos["offer_id"].value_counts()
            good_offers = set(vc[vc >= min_pos_per_offer].index.astype("int64").tolist())
            pos = pos[pos["offer_id"].isin(good_offers)].reset_index(drop=True)
            for oid, grp in pos.groupby("offer_id"):
                users = np.unique(grp["user_id"].astype("int64").to_numpy(copy=False))
                if users.size >= min_pos_per_offer:
                    act_by_offer[int(oid)] = users.astype(np.int64, copy=False)

    candidate_offers: Set[int] = set(act_by_offer.keys())
    seen = assembled.get("offer_seens", pd.DataFrame())
    if seen is not None and (not seen.empty) and "offer_id" in seen.columns:
        so = pd.to_numeric(seen["offer_id"], errors="coerce").dropna().astype("int64")
        if not so.empty:
            svc = so.value_counts()
            candidate_offers.update(set(svc[svc >= min_pos_per_offer].index.astype("int64").tolist()))

    tx_by_offer = _tx_window_positives_by_offer(
        assembled=assembled,
        candidate_offer_ids=(candidate_offers if candidate_offers else None),
        min_pos_per_offer=min_pos_per_offer,
    )

    offer_pool = sorted(set(act_by_offer.keys()).union(set(tx_by_offer.keys())))
    if not offer_pool:
        return pd.DataFrame(columns=["user_id", "offer_id", "label", "sample_weight", "source"])

    pos_rows: List[Tuple[int, int, int, float, str]] = []
    for oid in offer_pool:
        act_users = act_by_offer.get(int(oid), np.zeros((0,), dtype=np.int64))
        tx_users = tx_by_offer.get(int(oid), np.zeros((0,), dtype=np.int64))

        act_set = set(int(x) for x in act_users.tolist())
        tx_set = set(int(x) for x in tx_users.tolist())

        tx_arr = np.asarray(list(tx_set), dtype=np.int64)
        act_only_arr = np.asarray(list(act_set - tx_set), dtype=np.int64)

        if tx_arr.size > max_pos_per_offer:
            tx_arr = rng.choice(tx_arr, size=max_pos_per_offer, replace=False).astype(np.int64, copy=False)
            act_only_arr = np.zeros((0,), dtype=np.int64)
        else:
            rem = int(max_pos_per_offer) - int(tx_arr.size)
            if rem <= 0:
                act_only_arr = np.zeros((0,), dtype=np.int64)
            elif act_only_arr.size > rem:
                act_only_arr = rng.choice(act_only_arr, size=rem, replace=False).astype(np.int64, copy=False)

        selected = np.concatenate([tx_arr, act_only_arr]).astype(np.int64, copy=False)
        if selected.size < min_pos_per_offer:
            continue

        for u in selected.tolist():
            in_tx = int(u) in tx_set
            in_act = int(u) in act_set
            if in_tx and in_act:
                src, w = "tx_window_activation", 1.40
            elif in_tx:
                src, w = "tx_window", 1.25
            else:
                src, w = "activation", 0.85
            pos_rows.append((int(u), int(oid), 1, float(w), src))

    if not pos_rows:
        return pd.DataFrame(columns=["user_id", "offer_id", "label", "sample_weight", "source"])

    pos_df = pd.DataFrame(pos_rows, columns=["user_id", "offer_id", "label", "sample_weight", "source"])
    pos_df = pos_df.drop_duplicates(["user_id", "offer_id", "label"], keep="first").reset_index(drop=True)

    rew = assembled.get("offer_reward", pd.DataFrame())
    if rew is not None and (not rew.empty) and {"user_id", "offer_id"}.issubset(rew.columns):
        rw = rew[["user_id", "offer_id"]].copy()
        rw["user_id"] = pd.to_numeric(rw["user_id"], errors="coerce")
        rw["offer_id"] = pd.to_numeric(rw["offer_id"], errors="coerce")
        rw = rw.dropna(subset=["user_id", "offer_id"]).astype({"user_id": "int64", "offer_id": "int64"})
        rw = rw.drop_duplicates(["user_id", "offer_id"])
        if not rw.empty:
            pos_df = pos_df.merge(rw.assign(_reward=1), on=["user_id", "offer_id"], how="left")
            pos_df["sample_weight"] = np.where(
                pos_df["_reward"].fillna(0) > 0,
                np.minimum(1.60, pos_df["sample_weight"] + 0.20),
                pos_df["sample_weight"],
            )
            pos_df = pos_df.drop(columns=["_reward"])

    vc = pos_df["offer_id"].value_counts()
    keep_offers = set(vc[vc >= min_pos_per_offer].index.astype("int64").tolist())
    if not keep_offers:
        return pd.DataFrame(columns=["user_id", "offer_id", "label", "sample_weight", "source"])
    pos_df = pos_df[pos_df["offer_id"].isin(keep_offers)].reset_index(drop=True)

    pos_user_by_offer = {
        int(oid): set(int(u) for u in grp["user_id"].astype("int64").tolist())
        for oid, grp in pos_df.groupby("offer_id")
        if grp.shape[0] >= int(min_pos_per_offer)
    }
    if not pos_user_by_offer:
        return pd.DataFrame(columns=["user_id", "offer_id", "label", "sample_weight", "source"])
    pos_df = pos_df[pos_df["offer_id"].isin(list(pos_user_by_offer.keys()))].reset_index(drop=True)

    if max_neg_per_pos <= 0:
        return pos_df[["user_id", "offer_id", "label", "sample_weight", "source"]]

    hard_by_offer: Dict[int, np.ndarray] = {}
    if seen is not None and (not seen.empty) and {"user_id", "offer_id"}.issubset(seen.columns):
        sn = seen[["user_id", "offer_id"]].copy()
        sn["user_id"] = pd.to_numeric(sn["user_id"], errors="coerce")
        sn["offer_id"] = pd.to_numeric(sn["offer_id"], errors="coerce")
        sn = sn.dropna(subset=["user_id", "offer_id"]).astype({"user_id": "int64", "offer_id": "int64"})
        sn = sn[sn["offer_id"].isin(list(pos_user_by_offer.keys()))].drop_duplicates(["user_id", "offer_id"])
        if not sn.empty:
            sn = sn.merge(pos_df[["user_id", "offer_id"]].drop_duplicates().assign(_pos=1), on=["user_id", "offer_id"], how="left")
            hard = sn[sn["_pos"].isna()][["user_id", "offer_id"]]
            for oid, grp in hard.groupby("offer_id"):
                hard_by_offer[int(oid)] = grp["user_id"].astype("int64").unique()

    all_users = _collect_all_users(assembled)
    if all_users.size == 0:
        all_users = pos_df["user_id"].astype("int64").unique()

    neg_rows: List[Tuple[int, int, int, float, str]] = []
    for oid, pos_users in pos_user_by_offer.items():
        n_pos = len(pos_users)
        if n_pos <= 0:
            continue
        budget = min(max_neg_per_offer, max_neg_per_pos * n_pos)
        if budget <= 0:
            continue

        hard_target = int(round(float(budget) * hard_neg_share))
        hcand = hard_by_offer.get(int(oid), np.zeros((0,), dtype=np.int64))
        if hcand.size > 0:
            if pos_users:
                hcand = hcand[~np.isin(hcand, np.fromiter(pos_users, dtype=np.int64, count=len(pos_users)))]
        h_take = min(int(hcand.size), int(hard_target))
        if h_take > 0:
            hsel = rng.choice(hcand, size=h_take, replace=False).astype(np.int64, copy=False)
            for u in hsel.tolist():
                neg_rows.append((int(u), int(oid), 0, 1.20, "hard_seen"))
        else:
            hsel = np.zeros((0,), dtype=np.int64)

        easy_target = int(budget) - int(h_take)
        if easy_target > 0:
            forbidden = set(pos_users)
            if hsel.size > 0:
                forbidden.update(int(x) for x in hsel.tolist())
            esel = _sample_without_forbidden(all_users=all_users, forbidden=forbidden, n=easy_target, rng=rng)
            for u in esel.tolist():
                neg_rows.append((int(u), int(oid), 0, 0.70, "easy_random"))

    if not neg_rows:
        return pos_df[["user_id", "offer_id", "label", "sample_weight", "source"]]

    neg_df = pd.DataFrame(neg_rows, columns=["user_id", "offer_id", "label", "sample_weight", "source"])
    out = pd.concat([pos_df, neg_df], ignore_index=True)
    out = out.drop_duplicates(["user_id", "offer_id", "label"], keep="last")
    return out[["user_id", "offer_id", "label", "sample_weight", "source"]]

def train_lookalike_model(
    user_feat: pd.DataFrame,
    offer_df: pd.DataFrame,
    merchant_df: Optional[pd.DataFrame],
    pairs: pd.DataFrame,
    assembled: Optional[Dict[str, pd.DataFrame]] = None,
) -> Optional[ModelBundle]:
    if user_feat is None or user_feat.empty or offer_df is None or offer_df.empty:
        return None

    user_ids, user_dicts = _user_df_to_dicts(user_feat)
    if user_ids.size == 0:
        return None

    user_dv = DictVectorizer(sparse=True)
    user_X = user_dv.fit_transform(user_dicts).tocsr()
    user_norms = np.sqrt(np.asarray(user_X.multiply(user_X).sum(axis=1)).ravel())
    user_norms[user_norms == 0] = 1.0

    if assembled is None:
        user_texts = [""] * int(user_ids.size)
    else:
        user_texts = _build_user_text(assembled, user_ids)

    offer_ids, offer_texts = _build_offer_text(offer_df)
    if offer_ids.size == 0:
        return None

    shared_tfidf = TfidfVectorizer(min_df=2, max_features=5000)
    shared_corpus = list(user_texts) + list(offer_texts)
    try:
        shared_tfidf.fit(shared_corpus)
        user_text_X = shared_tfidf.transform(user_texts).tocsr()
        offer_text_X = shared_tfidf.transform(offer_texts).tocsr()
    except ValueError:

        user_text_X = sparse.csr_matrix((len(user_texts), 0), dtype=np.float32)
        offer_text_X = sparse.csr_matrix((len(offer_texts), 0), dtype=np.float32)
    offer_id_to_idx = {int(o): i for i, o in enumerate(offer_ids)}
    offer_mix_weights, offer_scalar_value, offer_text_token = _build_offer_meta(
        offer_df=offer_df,
        offer_ids=offer_ids,
        offer_text_X=offer_text_X,
        tfidf=shared_tfidf,
    )
    offer_brand_dk, offer_start_ts, brand_user_signal, user_last_tx_days, user_online_share = _build_offer_conditionals(
        assembled=assembled,
        offer_df=offer_df,
        merchant_df=merchant_df,
        user_ids=user_ids,
    )

    if pairs is None or pairs.empty:
        return None

    def _weighted_mean_rows(x: sparse.csr_matrix, idx: List[int], weights: np.ndarray) -> Optional[sparse.csr_matrix]:
        if len(idx) == 0:
            return None
        sub = x[idx]
        w = np.asarray(weights, dtype=np.float64).reshape(-1)
        if w.size != sub.shape[0]:
            w = np.ones((sub.shape[0],), dtype=np.float64)
        wsum = float(np.sum(w))
        if wsum <= 0:
            return None
        m = sub.multiply(w.reshape(-1, 1)).sum(axis=0) / wsum
        return sparse.csr_matrix(m)

    p = pairs.copy()
    p["user_id"] = pd.to_numeric(p["user_id"], errors="coerce")
    p["offer_id"] = pd.to_numeric(p["offer_id"], errors="coerce")
    p = p.dropna(subset=["user_id", "offer_id"]).astype({"user_id": "int64", "offer_id": "int64"})
    if "label" not in p.columns:
        p["label"] = 1
    p["label"] = pd.to_numeric(p["label"], errors="coerce").fillna(1).astype("int64")
    if "sample_weight" not in p.columns:
        p["sample_weight"] = 1.0
    p["sample_weight"] = pd.to_numeric(p["sample_weight"], errors="coerce").fillna(1.0).astype("float64")
    p = p[p["offer_id"].isin(offer_id_to_idx.keys())]
    if p.empty:
        return None

    uid2i = {int(u): i for i, u in enumerate(user_ids)}

    offer_centroid_X: Dict[int, sparse.csr_matrix] = {}
    offer_centroid_norm: Dict[int, float] = {}

    for oid, grp in p.groupby("offer_id"):
        pos_grp = grp[grp["label"] > 0]
        if pos_grp.empty:
            continue
        neg_grp = grp[grp["label"] <= 0]

        pos_idx = [uid2i.get(int(u)) for u in pos_grp["user_id"].astype("int64").tolist()]
        pos_idx = [i for i in pos_idx if i is not None]
        if len(pos_idx) == 0:
            continue
        pos_w = pos_grp["sample_weight"].to_numpy(dtype=np.float64, copy=False)
        pos_mean = _weighted_mean_rows(user_X, pos_idx, pos_w)
        if pos_mean is None:
            continue

        c = pos_mean
        if not neg_grp.empty:
            neg_idx = [uid2i.get(int(u)) for u in neg_grp["user_id"].astype("int64").tolist()]
            neg_idx = [i for i in neg_idx if i is not None]
            if len(neg_idx) > 0:
                neg_w = neg_grp["sample_weight"].to_numpy(dtype=np.float64, copy=False)
                neg_mean = _weighted_mean_rows(user_X, neg_idx, neg_w)
                if neg_mean is not None:
                    pw = float(np.sum(pos_w)) if pos_w.size > 0 else float(len(pos_idx))
                    nw = float(np.sum(neg_w)) if neg_w.size > 0 else float(len(neg_idx))
                    neg_share = nw / max(1e-9, pw + nw)
                    alpha = float(0.22 + 0.38 * neg_share)
                    c = pos_mean - alpha * neg_mean

        c = sparse.csr_matrix(c)
        cn = float(np.sqrt(c.multiply(c).sum()))
        if cn == 0.0:
            cn = 1.0
        offer_centroid_X[int(oid)] = c
        offer_centroid_norm[int(oid)] = cn

    feature_names = [f"u:{n}" for n in user_dv.get_feature_names_out().tolist()]

    uf = user_feat.copy()
    uf["user_id"] = pd.to_numeric(uf.get("user_id"), errors="coerce")
    uf = uf.dropna(subset=["user_id"]).astype({"user_id": "int64"}).drop_duplicates("user_id")
    uf = uf.set_index("user_id").reindex(user_ids)
    fallback_cols = [
        "w30d_tx_count",
        "w90d_tx_count",
        "w180d_tx_count",
        "w30d_amount_sum",
        "w90d_amount_sum",
        "w180d_amount_sum",
        "rcpt_cost_sum",
        "rcpt_cnt",
        "acct_cnt",
    ]
    present = [c for c in fallback_cols if c in uf.columns]
    if present:
        z = uf[present].copy()
        for c in present:
            z[c] = pd.to_numeric(z[c], errors="coerce").fillna(0.0)
            if "amount" in c or "cost" in c:
                z[c] = np.log1p(np.clip(z[c].astype("float64"), a_min=0.0, a_max=None))
        ws = np.array([0.18, 0.16, 0.12, 0.18, 0.14, 0.08, 0.08, 0.04, 0.02], dtype=np.float64)[: len(present)]
        raw = z.to_numpy(dtype=np.float64).dot(ws)
        lo, hi = float(np.min(raw)), float(np.max(raw))
        fallback_scores = np.zeros_like(raw, dtype=np.float32) if hi <= lo else ((raw - lo) / (hi - lo)).astype(np.float32)
    else:
        fallback_scores = np.zeros((user_ids.shape[0],), dtype=np.float32)

    return ModelBundle(
        user_ids=user_ids,
        user_dv=user_dv,
        user_X=user_X,
        user_norms=user_norms,
        user_tfidf=shared_tfidf,
        user_text_X=user_text_X,
        offer_ids=offer_ids,
        offer_tfidf=shared_tfidf,
        offer_text_X=offer_text_X,
        offer_id_to_idx=offer_id_to_idx,
        offer_centroid_X=offer_centroid_X,
        offer_centroid_norm=offer_centroid_norm,
        offer_mix_weights=offer_mix_weights,
        offer_scalar_value=offer_scalar_value,
        offer_text_token=offer_text_token,
        offer_brand_dk=offer_brand_dk,
        offer_start_ts=offer_start_ts,
        brand_user_signal=brand_user_signal,
        user_last_tx_days=user_last_tx_days,
        user_online_share=user_online_share,
        feature_names=feature_names,
        user_fallback_scores=fallback_scores,
        last_reason_features=None,
    )

def _cosine_user_centroid(bundle: ModelBundle, offer_id: int) -> np.ndarray:
    c = bundle.offer_centroid_X.get(int(offer_id))
    if c is None:
        return np.zeros((bundle.user_ids.shape[0],), dtype=np.float32)

    cn = bundle.offer_centroid_norm.get(int(offer_id), 1.0)
    dots = bundle.user_X.dot(c.T)
    dots = np.asarray(dots).ravel() if not hasattr(dots, "toarray") else dots.toarray().ravel()
    scores = dots / (bundle.user_norms * float(cn))
    return scores.astype(np.float32)

def _cosine_user_text_offer_text(bundle: ModelBundle, offer_id: int) -> np.ndarray:
    oi = bundle.offer_id_to_idx.get(int(offer_id))
    if oi is None:
        return np.zeros((bundle.user_ids.shape[0],), dtype=np.float32)

    o = bundle.offer_text_X[oi]
    on = float(np.sqrt(o.multiply(o).sum()))
    if on == 0.0:
        return np.zeros((bundle.user_ids.shape[0],), dtype=np.float32)

    if bundle.user_text_X.shape[1] != bundle.offer_text_X.shape[1]:
        return np.zeros((bundle.user_ids.shape[0],), dtype=np.float32)

    dots_m = bundle.user_text_X.dot(o.T)
    dots = dots_m.toarray().ravel() if hasattr(dots_m, "toarray") else np.asarray(dots_m).ravel()
    un = np.sqrt(np.asarray(bundle.user_text_X.multiply(bundle.user_text_X).sum(axis=1)).ravel())
    un[un == 0] = 1.0
    scores = dots / (un * on)
    return scores.astype(np.float32)

def predict_scores_for_offer(bundle: ModelBundle, offer_id: int) -> np.ndarray:
    s1 = _cosine_user_centroid(bundle, offer_id)
    s2 = _cosine_user_text_offer_text(bundle, offer_id)
    uid = bundle.user_ids.astype(np.int64)
    offer_seed = ((uid * 1664525 + int(offer_id) * 1013904223) % 1000003).astype(np.float32) / 1000003.0
    mix_map = getattr(bundle, "offer_mix_weights", {}) or {}
    cent_w, text_w, seed_w, fallback_w = mix_map.get(int(offer_id), (0.70, 0.20, 0.07, 0.03))
    fb = bundle.user_fallback_scores.astype(np.float32)
    brand_w = 0.08
    time_w = 0.05
    rem = max(0.65, 1.0 - brand_w - time_w)
    cent_w, text_w, seed_w, fallback_w = (
        float(cent_w) * rem,
        float(text_w) * rem,
        float(seed_w) * rem,
        float(fallback_w) * rem,
    )

    brand_score = np.zeros((bundle.user_ids.shape[0],), dtype=np.float32)
    offer_brand_dk = getattr(bundle, "offer_brand_dk", {}) or {}
    brand_user_signal = getattr(bundle, "brand_user_signal", {}) or {}
    br = offer_brand_dk.get(int(offer_id))
    if br is not None:
        sig = brand_user_signal.get(int(br))
        if sig is not None and len(sig) == 2:
            idx, vals = sig
            if idx.size > 0 and vals.size > 0:
                brand_score[idx] = vals

    user_last_tx_days = getattr(bundle, "user_last_tx_days", None)
    scalar_map = getattr(bundle, "offer_scalar_value", {}) or {}
    scalar = float(scalar_map.get(int(offer_id), 0.0))
    if isinstance(user_last_tx_days, np.ndarray) and user_last_tx_days.size == bundle.user_ids.size:
        decay = float(np.clip(90.0 + 70.0 * scalar, 30.0, 170.0))
        days = np.clip(user_last_tx_days.astype(np.float32), a_min=0.0, a_max=730.0)
        time_score = np.exp(-days / decay).astype(np.float32)
    else:
        time_score = np.zeros((bundle.user_ids.shape[0],), dtype=np.float32)

    is_cold_offer = int(offer_id) not in bundle.offer_centroid_X
    if is_cold_offer:

        if int(offer_id) in bundle.offer_id_to_idx:
            txt = min(0.45, float(text_w) + 0.10)
            sdw = min(0.35, float(seed_w) + 0.12)
            base_share = max(0.0, 1.0 - brand_w - time_w)
            fbw = max(0.0, base_share - txt - sdw)
            scores = (
                txt * s2.astype(np.float32)
                + sdw * offer_seed
                + fbw * fb
                + brand_w * brand_score
                + time_w * time_score
            ).astype(np.float32)
        else:
            scores = (0.18 * fb + 0.72 * offer_seed + 0.10 * time_score).astype(np.float32)
        if float(np.nanstd(scores)) < 1e-8:
            scores = (0.12 * fb + 0.78 * offer_seed + 0.10 * time_score).astype(np.float32)
    else:
        scores = (
            cent_w * s1.astype(np.float32)
            + text_w * s2.astype(np.float32)
            + seed_w * offer_seed
            + fallback_w * fb
            + brand_w * brand_score
            + time_w * time_score
        ).astype(np.float32)
        if float(np.nanstd(scores)) < 1e-8:
            scores = (0.50 * fb + 0.35 * offer_seed + 0.15 * time_score).astype(np.float32)

    jitter = ((uid * 1103515245 + int(offer_id) * 12345) % 1000).astype(np.float32) * 1e-9
    return (scores + jitter).astype(np.float32)

def _scale_reason_impact(feature: str, impact: float) -> float:
    v = float(impact)
    a = abs(v)
    fn = str(feature).lower()
    sgn = 1.0 if v >= 0 else -1.0

    if any(k in fn for k in ["amount_sum", "cost_sum", "items_sum"]):
        return float(sgn * (np.log1p(a) / 8.0))
    if any(k in fn for k in ["_tx_count", "_cnt", "items_count"]):
        return float(sgn * (np.log1p(a) / 6.0))
    if any(k in fn for k in ["online_share", "vip_status", "traveler", "entrepreneur", "auto", "region_size"]):
        return float(np.clip(v, -3.0, 3.0))
    if a > 1e3:
        return float(sgn * (np.log1p(a) / 7.0))
    if a > 1e2:
        return float(sgn * (np.log1p(a) / 5.0))
    return float(v)

def _normalize_reasons(reasons: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    if not reasons:
        return reasons
    out: List[Dict[str, Any]] = []
    for r in reasons:
        f = str(r.get("feature", "u:unknown"))
        imp = _scale_reason_impact(f, float(r.get("impact", 0.0)))
        out.append({"feature": f, "impact": float(imp)})

    mx = max(abs(float(r["impact"])) for r in out) if out else 0.0
    if mx > 1e-12:
        for r in out:
            r["impact"] = float(np.clip(float(r["impact"]) / mx, -1.0, 1.0))
    return out

def top_reasons_linear(bundle: ModelBundle, offer_id: int, user_id: int, top_k: int = 3) -> List[Dict[str, Any]]:
    c = bundle.offer_centroid_X.get(int(offer_id))
    if c is None:
        uid = int(user_id)
        pos = np.where(bundle.user_ids == uid)[0]
        if pos.size == 0:
            return _normalize_reasons([{"feature": "u:fallback_propensity", "impact": 0.0}])
        imp = float(bundle.user_fallback_scores[int(pos[0])])
        seed = float(((uid * 1664525 + int(offer_id) * 1013904223) % 1000003) / 1000003.0 - 0.5)
        return _normalize_reasons([
            {"feature": "u:fallback_propensity", "impact": imp},
            {"feature": f"o:offer_id={int(offer_id)}", "impact": seed},
        ])

    uid = int(user_id)
    pos = np.where(bundle.user_ids == uid)[0]
    if pos.size == 0:
        return []

    ui = int(pos[0])
    urow = bundle.user_X[ui]

    idx = urow.indices
    vals = urow.data
    if idx.size == 0:
        uid = int(user_id)
        pos = np.where(bundle.user_ids == uid)[0]
        if pos.size == 0:
            return _normalize_reasons([{"feature": "u:fallback_propensity", "impact": 0.0}])
        imp = float(bundle.user_fallback_scores[int(pos[0])])
        seed = float(((uid * 1664525 + int(offer_id) * 1013904223) % 1000003) / 1000003.0 - 0.5)
        return _normalize_reasons([
            {"feature": "u:fallback_propensity", "impact": imp},
            {"feature": f"o:offer_id={int(offer_id)}", "impact": seed},
        ])

    c = c.tocsr()
    c_vals = c[:, idx].toarray().ravel()
    impacts = vals * c_vals

    if impacts.size == 0:
        uid = int(user_id)
        pos = np.where(bundle.user_ids == uid)[0]
        if pos.size == 0:
            return _normalize_reasons([{"feature": "u:fallback_propensity", "impact": 0.0}])
        imp = float(bundle.user_fallback_scores[int(pos[0])])
        seed = float(((uid * 1664525 + int(offer_id) * 1013904223) % 1000003) / 1000003.0 - 0.5)
        return _normalize_reasons([
            {"feature": "u:fallback_propensity", "impact": imp},
            {"feature": f"o:offer_id={int(offer_id)}", "impact": seed},
        ])

    order = np.argsort(-np.abs(impacts))[: int(top_k)]
    out = []
    for j in order:
        fi = int(idx[j])
        out.append(
            {
                "feature": bundle.feature_names[fi] if fi < len(bundle.feature_names) else f"u:feat_{fi}",
                "impact": float(impacts[j]),
            }
        )
    mix_map = getattr(bundle, "offer_mix_weights", {}) or {}
    scalar_map = getattr(bundle, "offer_scalar_value", {}) or {}
    token_map = getattr(bundle, "offer_text_token", {}) or {}
    cent_w, text_w, seed_w, fallback_w = mix_map.get(int(offer_id), (0.70, 0.20, 0.07, 0.03))
    scalar = float(scalar_map.get(int(offer_id), 0.0))
    seed = float(((uid * 1664525 + int(offer_id) * 1013904223) % 1000003) / 1000003.0 - 0.5)
    id_reason = {"feature": f"o:offer_id={int(offer_id)}", "impact": float(seed_w * seed + 0.25 * scalar)}

    brand_reason: Optional[Dict[str, Any]] = None
    time_reason: Optional[Dict[str, Any]] = None
    token_reason: Optional[Dict[str, Any]] = None

    offer_brand_dk = getattr(bundle, "offer_brand_dk", {}) or {}
    brand_user_signal = getattr(bundle, "brand_user_signal", {}) or {}
    br = offer_brand_dk.get(int(offer_id))
    if br is not None and int(br) in brand_user_signal:
        idx_b, val_b = brand_user_signal[int(br)]
        if idx_b.size > 0 and val_b.size > 0:
            m = np.where(idx_b == int(ui))[0]
            if m.size > 0:
                bi = float(val_b[int(m[0])])
                brand_reason = {"feature": "o:brand_affinity", "impact": float(0.8 * bi - 0.2)}

    user_last_tx_days = getattr(bundle, "user_last_tx_days", None)
    if isinstance(user_last_tx_days, np.ndarray) and user_last_tx_days.size == bundle.user_ids.size:
        days = float(np.clip(user_last_tx_days[int(ui)], 0.0, 730.0))
        decay = float(np.clip(90.0 + 70.0 * scalar, 30.0, 170.0))
        tc = float(np.exp(-days / max(1e-6, decay)))
        time_reason = {"feature": "o:time_compat", "impact": float(tc - 0.5)}

    token = str(token_map.get(int(offer_id), "")).strip()
    if token:
        tok_imp = 0.0
        off_tok = 0.0
        txt_cos = 0.0
        vocab = getattr(bundle.user_tfidf, "vocabulary_", None)
        oi = bundle.offer_id_to_idx.get(int(offer_id))
        if isinstance(vocab, dict):
            tok_i = vocab.get(token)
            if isinstance(tok_i, int) and 0 <= tok_i < bundle.user_text_X.shape[1]:
                tok_imp = float(bundle.user_text_X[ui, tok_i])
                if oi is not None and oi < bundle.offer_text_X.shape[0] and tok_i < bundle.offer_text_X.shape[1]:
                    off_tok = float(bundle.offer_text_X[oi, tok_i])
        if oi is not None and oi < bundle.offer_text_X.shape[0]:
            o = bundle.offer_text_X[oi]
            u = bundle.user_text_X[ui]
            on = float(np.sqrt(o.multiply(o).sum()))
            un = float(np.sqrt(u.multiply(u).sum()))
            if on > 0.0 and un > 0.0:
                d = u.dot(o.T)
                d0 = d.toarray().ravel() if hasattr(d, "toarray") else np.asarray(d).ravel()
                if d0.size > 0:
                    txt_cos = float(d0[0] / (un * on))
        present = 1.0 if tok_imp > 0.0 else -0.35
        tok_impact = float(0.50 * text_w * txt_cos + 0.30 * off_tok * present + 0.20 * scalar)
        token_reason = {"feature": f"t:{token}", "impact": tok_impact}

    extras: List[Dict[str, Any]] = []
    if token_reason is not None:
        extras.append(token_reason)
    extras.append(id_reason)
    if brand_reason is not None:
        extras.append(brand_reason)
    if time_reason is not None:
        extras.append(time_reason)

    desired_extra = 2 if int(top_k) >= 3 else 1
    use = extras[:desired_extra]
    if use:
        if len(out) >= int(top_k):

            rep = min(len(use), len(out))
            out[-rep:] = use[-rep:]
        else:
            for r in use:
                if len(out) >= int(top_k):
                    break
                out.append(r)
    return _normalize_reasons(out)
