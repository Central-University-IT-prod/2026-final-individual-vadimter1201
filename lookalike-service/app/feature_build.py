"Генерация пользовательских признаков для ранжирования lookalike."

from __future__ import annotations

import pandas as pd
import numpy as np
from typing import Dict, Optional
import re

AMOUNT_MAP = {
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

def _map_amount_bucket(series: pd.Series) -> pd.Series:
    return series.map(lambda x: AMOUNT_MAP.get(str(x), np.nan)).astype("float64")

def _normalize_user_id(df: pd.DataFrame) -> pd.DataFrame:
    if df is None or df.empty or "user_id" not in df.columns:
        return pd.DataFrame(columns=["user_id"])
    x = df.copy()
    x["user_id"] = pd.to_numeric(x["user_id"], errors="coerce")
    x = x.dropna(subset=["user_id"]).astype({"user_id": "int64"})
    return x

def _safe_col_name(v: str) -> str:
    s = re.sub(r"[^0-9a-zA-Z_]+", "_", str(v).strip().lower())
    s = re.sub(r"_+", "_", s).strip("_")
    return s or "unk"

def _dedup_columns(df: pd.DataFrame) -> pd.DataFrame:
    if not df.columns.duplicated().any():
        return df
    out = pd.DataFrame(index=df.index)
    seen = set()
    for c in df.columns.tolist():
        if c in seen:
            continue
        seen.add(c)
        sub = df.loc[:, df.columns == c]
        if isinstance(sub, pd.Series) or sub.shape[1] == 1:
            out[c] = sub.iloc[:, 0] if isinstance(sub, pd.DataFrame) else sub
        else:

            out[c] = sub.bfill(axis=1).iloc[:, 0]
    return out

def build_user_features(
    tables: Dict[str, pd.DataFrame],
    asof: Optional[pd.Timestamp] = None,
    max_users: Optional[int] = None,
    random_state: int = 42,
) -> pd.DataFrame:
    if asof is None:
        if "transaction" in tables and "event_date" in tables["transaction"].columns and not tables["transaction"].empty:
            asof = pd.to_datetime(tables["transaction"]["event_date"], errors="coerce").max()
        else:
            asof = pd.Timestamp.utcnow()
    if pd.isna(asof):
        asof = pd.Timestamp.utcnow()

    ids = []
    for t in tables.values():
        if "user_id" in t.columns:
            ids.append(t[["user_id"]].dropna())
    users = pd.concat(ids).drop_duplicates() if ids else pd.DataFrame(columns=["user_id"])
    users["user_id"] = pd.to_numeric(users["user_id"], errors="coerce")
    users = users.dropna().astype({"user_id": "int64"})

    if max_users is not None and int(max_users) > 0 and len(users) > int(max_users):
        users = users.sample(n=int(max_users), random_state=int(random_state)).sort_values("user_id").reset_index(drop=True)

    feat = users.copy()

    if "people" in tables and not tables["people"].empty:
        p = tables["people"].copy()
        cols = [c for c in ["user_id", "age_bucket", "gender_cd", "region", "last_activity_day"] if c in p.columns]
        p = _normalize_user_id(p[cols]).drop_duplicates("user_id")
        feat = feat.merge(p, on="user_id", how="left")

    if "segments" in tables and not tables["segments"].empty:
        s = tables["segments"].copy()
        cols = [c for c in ["user_id", "segment", "region_size", "auto", "traveler", "entrepreneur", "vip_status"] if c in s.columns]
        s = _normalize_user_id(s[cols]).drop_duplicates("user_id")
        feat = feat.merge(s, on="user_id", how="left")

    if "transaction" in tables and not tables["transaction"].empty:
        tx = tables["transaction"].copy()
        tx = tx.dropna(subset=["user_id"])
        tx["user_id"] = pd.to_numeric(tx["user_id"], errors="coerce")
        tx = tx.dropna(subset=["user_id"]).astype({"user_id": "int64"})
        tx["event_date"] = pd.to_datetime(tx["event_date"], errors="coerce")
        tx = tx.dropna(subset=["event_date"])

        tx["amount_num"] = _map_amount_bucket(tx["amount_bucket"]) if "amount_bucket" in tx.columns else np.nan
        tx["online_flg"] = (tx.get("online_transaction_flg") == "Y").astype("float64")
        tx["days_ago"] = (pd.Timestamp(asof) - tx["event_date"]).dt.days.astype("float64")

        def window(days: int, prefix: str):
            w = tx[tx["days_ago"] <= float(days)].copy()
            if w.empty:
                return pd.DataFrame(
                    columns=[
                        "user_id",
                        f"{prefix}_tx_count",
                        f"{prefix}_amount_sum",
                        f"{prefix}_online_share",
                        f"{prefix}_active_days",
                        f"{prefix}_unique_brands",
                    ]
                )

            if "transaction_id" in w.columns:
                tx_col = "transaction_id"
            else:
                tx_col = "event_date"

            g = w.groupby("user_id", as_index=False).agg(
                tx_count=(tx_col, "count"),
                amount_sum=("amount_num", "sum"),
                online_share=("online_flg", "mean"),
                active_days=("event_date", lambda s: pd.to_datetime(s, errors="coerce").dt.normalize().nunique()),
                unique_brands=("brand_dk", "nunique") if "brand_dk" in w.columns else (tx_col, "count"),
            )
            return g.rename(
                columns={
                    "tx_count": f"{prefix}_tx_count",
                    "amount_sum": f"{prefix}_amount_sum",
                    "online_share": f"{prefix}_online_share",
                    "active_days": f"{prefix}_active_days",
                    "unique_brands": f"{prefix}_unique_brands",
                }
            )

        for days, prefix in [(30, "w30d"), (90, "w90d"), (180, "w180d")]:
            feat = feat.merge(window(days, prefix), on="user_id", how="left")

    if "receipts" in tables and not tables["receipts"].empty:
        r = tables["receipts"].copy()
        r = r.dropna(subset=["user_id"])
        r["user_id"] = pd.to_numeric(r["user_id"], errors="coerce")
        r = r.dropna(subset=["user_id"]).astype({"user_id": "int64"})
        if "date_operated" in r.columns:
            r["date_operated"] = pd.to_datetime(r["date_operated"], errors="coerce")
            r = r.dropna(subset=["date_operated"])
            r["days_ago"] = (pd.Timestamp(asof) - r["date_operated"]).dt.days.astype("float64")
        else:
            r["days_ago"] = 0.0
        if "items_cost" in r.columns:
            r["items_cost"] = pd.to_numeric(r["items_cost"], errors="coerce")
        if "items_count" in r.columns:
            r["items_count"] = pd.to_numeric(r["items_count"], errors="coerce")

        w = r[r["days_ago"] <= 90.0].copy()
        if not w.empty:
            g = w.groupby("user_id", as_index=False).agg(
                rcpt_cnt=("date_operated", "count") if "date_operated" in w.columns else ("user_id", "count"),
                rcpt_cost_sum=("items_cost", "sum") if "items_cost" in w.columns else ("user_id", "count"),
                rcpt_items_sum=("items_count", "sum") if "items_count" in w.columns else ("user_id", "count"),
            )
            feat = feat.merge(g, on="user_id", how="left")

            if "category_name" in w.columns:
                cat = w[["user_id", "category_name"]].copy()
                if "items_cost" in w.columns:
                    cat["items_cost"] = pd.to_numeric(w["items_cost"], errors="coerce").fillna(0.0)
                else:
                    cat["items_cost"] = 1.0
                cat["category_name"] = cat["category_name"].fillna("NA").astype(str)
                top_k = 20
                top = (
                    cat.groupby("category_name", as_index=False)["items_cost"]
                    .sum()
                    .sort_values("items_cost", ascending=False)
                    .head(top_k)["category_name"]
                    .tolist()
                )
                if top:
                    cat = cat[cat["category_name"].isin(top)]
                    if not cat.empty:
                        piv = cat.pivot_table(index="user_id", columns="category_name", values="items_cost", aggfunc="sum", fill_value=0.0)
                        vals = piv.to_numpy(dtype=np.float64)
                        row_sum = vals.sum(axis=1, keepdims=True)
                        row_sum[row_sum <= 0.0] = 1.0
                        vals = vals / row_sum
                        piv = pd.DataFrame(vals, index=piv.index, columns=piv.columns)
                        piv = piv.reset_index()
                        rename = {c: f"rcpt_cat_{_safe_col_name(c)}" for c in piv.columns if c != "user_id"}
                        piv = piv.rename(columns=rename)
                        feat = feat.merge(piv, on="user_id", how="left")

    if "financial_account" in tables and not tables["financial_account"].empty:
        fa = tables["financial_account"].copy()
        if "user_id" in fa.columns:
            fa = fa.dropna(subset=["user_id"])
            fa["user_id"] = pd.to_numeric(fa["user_id"], errors="coerce")
            fa = fa.dropna(subset=["user_id"]).astype({"user_id": "int64"})
            fa["acct_cnt"] = 1.0
            g = fa.groupby("user_id", as_index=False).agg(acct_cnt=("acct_cnt", "sum"))
            feat = feat.merge(g, on="user_id", how="left")

    feat = _dedup_columns(feat)

    for c in feat.columns:
        if c == "user_id":
            continue
        if feat[c].dtype == "object":
            feat[c] = feat[c].fillna("NA")
        else:
            feat[c] = pd.to_numeric(feat[c], errors="coerce").fillna(0.0)

    return feat

def build_user_f(tables: Dict[str, pd.DataFrame], asof: Optional[pd.Timestamp] = None, max_users: Optional[int] = None) -> pd.DataFrame:
    return build_user_features(tables=tables, asof=asof, max_users=max_users)
