"Проверки качества данных для входящих снапшотов таблиц."

from __future__ import annotations

from typing import Any, Dict, Iterable, Set

import pandas as pd

REQUIRED_TABLES = [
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

ONLINE_ALLOWED = {"Y", "N"}

def _to_int_set(df: pd.DataFrame, col: str) -> Set[int]:
    if df is None or df.empty or col not in df.columns:
        return set()
    s = pd.to_numeric(df[col], errors="coerce").dropna().astype("int64")
    return set(s.tolist())

def _parse_ok(df: pd.DataFrame, col: str) -> bool:
    if df is None or df.empty or col not in df.columns:
        return False
    s = pd.to_datetime(df[col], errors="coerce")
    return bool(s.notna().all())

def validate_tables(tables: Dict[str, pd.DataFrame]) -> Dict[str, Any]:
    failed = []
    failed_critical = 0
    passed = 0
    total = 0

    def add(ok: bool, table: str, check: str, details: str = "", critical: bool = True) -> None:
        nonlocal total, passed, failed_critical
        total += 1
        if ok:
            passed += 1
        else:
            failed.append({"table": table, "check": check, "details": details, "critical": bool(critical)})
            if critical:
                failed_critical += 1

    for t in REQUIRED_TABLES:
        df = tables.get(t, pd.DataFrame())
        add(t in tables, t, "table_present")
        add(not df.empty, t, "non_empty", f"rows={len(df)}")

    people = tables.get("people", pd.DataFrame())
    segments = tables.get("segments", pd.DataFrame())
    tx = tables.get("transaction", pd.DataFrame())
    offer = tables.get("offer", pd.DataFrame())
    merchant = tables.get("merchant", pd.DataFrame())
    fa = tables.get("financial_account", pd.DataFrame())
    seens = tables.get("offer_seens", pd.DataFrame())
    act = tables.get("offer_activation", pd.DataFrame())
    reward = tables.get("offer_reward", pd.DataFrame())
    receipts = tables.get("receipts", pd.DataFrame())

    if not people.empty:
        add("user_id" in people.columns, "people", "has_user_id")
        if "user_id" in people.columns:
            add(people["user_id"].notna().all(), "people", "user_id_not_null")
            add(pd.to_numeric(people["user_id"], errors="coerce").notna().all(), "people", "user_id_numeric")
            add(pd.to_numeric(people["user_id"], errors="coerce").dropna().is_unique, "people", "user_id_unique")

    if not segments.empty:
        add("user_id" in segments.columns, "segments", "has_user_id")
        if "user_id" in segments.columns:
            add(segments["user_id"].notna().all(), "segments", "user_id_not_null")
        add("segment" in segments.columns, "segments", "has_segment")
        if "segment" in segments.columns:
            s = segments["segment"].astype(str)
            ok_mask = s.str.match(r"^[mutr]_\d{2}$")
            invalid_cnt = int((~ok_mask).sum())
            add(ok_mask.all(), "segments", "segment_code_format", f"invalid={invalid_cnt}", critical=False)

    if not tx.empty:
        for col in ["user_id", "brand_dk", "event_date", "online_transaction_flg"]:
            add(col in tx.columns, "transaction", f"has_{col}")
        if "user_id" in tx.columns:
            add(tx["user_id"].notna().all(), "transaction", "user_id_not_null")
            add(pd.to_numeric(tx["user_id"], errors="coerce").notna().all(), "transaction", "user_id_numeric")
        if "event_date" in tx.columns:
            add(_parse_ok(tx, "event_date"), "transaction", "event_date_parseable")
        if "online_transaction_flg" in tx.columns:
            vals = set(tx["online_transaction_flg"].dropna().astype(str).str.upper().unique().tolist())
            add(vals.issubset(ONLINE_ALLOWED), "transaction", "online_flg_allowed", f"values={sorted(vals)}")

    if not offer.empty:
        for col in ["offer_id", "merchant_id_offer", "start_date", "end_date"]:
            add(col in offer.columns, "offer", f"has_{col}")
        if "offer_id" in offer.columns:
            add(offer["offer_id"].notna().all(), "offer", "offer_id_not_null")
        if "merchant_id_offer" in offer.columns:
            add(offer["merchant_id_offer"].notna().all(), "offer", "merchant_id_offer_not_null")
        if "start_date" in offer.columns and "end_date" in offer.columns:
            s = pd.to_datetime(offer["start_date"], errors="coerce")
            e = pd.to_datetime(offer["end_date"], errors="coerce")
            add(s.notna().all() and e.notna().all(), "offer", "dates_parseable")
            add(((e >= s) | s.isna() | e.isna()).all(), "offer", "end_not_before_start")

    if not merchant.empty:
        for col in ["merchant_id_offer", "brand_dk"]:
            add(col in merchant.columns, "merchant", f"has_{col}")
        if "merchant_id_offer" in merchant.columns:
            add(merchant["merchant_id_offer"].notna().all(), "merchant", "merchant_id_offer_not_null")
            add(pd.to_numeric(merchant["merchant_id_offer"], errors="coerce").dropna().is_unique, "merchant", "merchant_id_offer_unique")

    if not fa.empty:
        add("user_id" in fa.columns, "financial_account", "has_user_id")
        if "user_id" in fa.columns:
            add(fa["user_id"].notna().all(), "financial_account", "user_id_not_null")

    for tname, df in [("offer_seens", seens), ("offer_activation", act), ("offer_reward", reward)]:
        if df.empty:
            continue
        for col in ["user_id", "offer_id"]:
            add(col in df.columns, tname, f"has_{col}")
            if col in df.columns:
                add(df[col].notna().all(), tname, f"{col}_not_null")
        if tname in ("offer_seens", "offer_reward"):
            dcol = "event_date" if tname == "offer_reward" else "start_date"
            if dcol in df.columns:
                add(_parse_ok(df, dcol), tname, f"{dcol}_parseable")

    if not receipts.empty:
        for col in ["user_id", "items_count", "items_cost"]:
            add(col in receipts.columns, "receipts", f"has_{col}")
        if "user_id" in receipts.columns:
            add(receipts["user_id"].notna().all(), "receipts", "user_id_not_null")
        if "items_count" in receipts.columns:
            s = pd.to_numeric(receipts["items_count"], errors="coerce")
            invalid_cnt = int(s.isna().sum())
            add(s.notna().all(), "receipts", "items_count_numeric", f"invalid={invalid_cnt}", critical=False)
            add((s.fillna(0) >= 0).all(), "receipts", "items_count_non_negative")
        if "items_cost" in receipts.columns:
            c = pd.to_numeric(receipts["items_cost"], errors="coerce")
            invalid_cnt = int(c.isna().sum())
            add(c.notna().all(), "receipts", "items_cost_numeric", f"invalid={invalid_cnt}", critical=False)
            add((c.fillna(0) >= 0).all(), "receipts", "items_cost_non_negative")

    people_ids = _to_int_set(people, "user_id")
    offer_ids = _to_int_set(offer, "offer_id")
    merchant_ids = _to_int_set(merchant, "merchant_id_offer")

    if people_ids:
        for tname, df in [("segments", segments), ("transaction", tx), ("financial_account", fa), ("receipts", receipts)]:
            ids = _to_int_set(df, "user_id")
            add(ids.issubset(people_ids), tname, "user_id_fk_people", f"missing={len(ids - people_ids)}", critical=False)

    if offer_ids:
        for tname, df in [("offer_seens", seens), ("offer_activation", act), ("offer_reward", reward)]:
            ids = _to_int_set(df, "offer_id")
            add(ids.issubset(offer_ids), tname, "offer_id_fk_offer", f"missing={len(ids - offer_ids)}", critical=False)

    if merchant_ids and not offer.empty:
        offer_mid = _to_int_set(offer, "merchant_id_offer")
        add(offer_mid.issubset(merchant_ids), "offer", "merchant_fk_merchant", f"missing={len(offer_mid - merchant_ids)}", critical=False)

    valid = (total > 0) and (failed_critical == 0)
    return {
        "version": "",
        "valid": valid,
        "checks_total": total,
        "checks_passed": passed,
        "checks_failed": total - passed,
        "failed_checks": failed,
    }
