"Утилиты расчёта дрейфа для online и offline пайплайнов."

from __future__ import annotations

from typing import List, Optional

import numpy as np
import pandas as pd

def compute_drift(
    reference: pd.DataFrame,
    current: pd.DataFrame,
    num_cols: Optional[List[str]] = None,
    cat_cols: Optional[List[str]] = None,
) -> float:
    "Возвращает оценку drift_share в диапазоне [0, 1]."
    ref = reference.copy()
    cur = current.copy()

    num_cols = list(num_cols or [])
    cat_cols = list(cat_cols or [])

    if not num_cols and not cat_cols:
        inter = [c for c in ref.columns if c in cur.columns and c != "user_id"]
        for c in inter:
            if pd.api.types.is_numeric_dtype(ref[c].dtype):
                num_cols.append(c)
            else:
                cat_cols.append(c)

    feature_cols = [c for c in (num_cols + cat_cols) if c in ref.columns and c in cur.columns and c != "user_id"]
    usable_cols: List[str] = []
    for c in feature_cols:
        r = ref[c]
        u = cur[c]
        if pd.api.types.is_numeric_dtype(r.dtype):
            r = pd.to_numeric(r, errors="coerce")
            u = pd.to_numeric(u, errors="coerce")
        r_non = r.dropna()
        u_non = u.dropna()
        if r_non.empty or u_non.empty:
            continue
        r_nu = int(r_non.nunique(dropna=True))
        u_nu = int(u_non.nunique(dropna=True))
        if r_nu <= 1 and u_nu <= 1:
            if str(r_non.iloc[0]) == str(u_non.iloc[0]):
                continue
        usable_cols.append(c)

    if not usable_cols:
        return 0.0

    ref = ref[usable_cols]
    cur = cur[usable_cols]

    num_set = set(num_cols)
    scores: List[float] = []
    for c in usable_cols:
        r = ref[c]
        u = cur[c]

        if c in num_set:
            r_num = pd.to_numeric(r, errors="coerce").dropna()
            u_num = pd.to_numeric(u, errors="coerce").dropna()
            if r_num.empty or u_num.empty:
                continue
            q = np.array([0.1, 0.5, 0.9], dtype=np.float64)
            rq = r_num.quantile(q).to_numpy(dtype=np.float64)
            uq = u_num.quantile(q).to_numpy(dtype=np.float64)
            denom = np.maximum(np.abs(rq), np.abs(uq))
            denom[denom < 1e-6] = 1.0
            col_score = float(np.mean(np.abs(rq - uq) / denom))
            scores.append(max(0.0, min(1.0, col_score)))
        else:
            r_cat = r.astype(str).fillna("NA")
            u_cat = u.astype(str).fillna("NA")
            rp = r_cat.value_counts(normalize=True)
            up = u_cat.value_counts(normalize=True)
            idx = rp.index.union(up.index)
            tvd = 0.5 * float(np.abs(rp.reindex(idx, fill_value=0.0) - up.reindex(idx, fill_value=0.0)).sum())
            scores.append(max(0.0, min(1.0, tvd)))

    robust_score = float(np.mean(scores)) if scores else 0.0
    robust_score = max(0.0, min(1.0, robust_score))

    try:
        from evidently.metric_preset import DataDriftPreset
        from evidently.report import Report

        report = Report(metrics=[DataDriftPreset()])
        report.run(reference_data=reference[["user_id"] + usable_cols], current_data=current[["user_id"] + usable_cols])
        d = report.as_dict()
        ev_score = None
        for m in d.get("metrics", []):
            res = m.get("result", {}) or {}
            if "drift_share" in res:
                ev_score = float(res.get("drift_share", 0.0))
                break
            if "share_of_drifted_columns" in res:
                ev_score = float(res.get("share_of_drifted_columns", 0.0))
                break
        if ev_score is not None and not pd.isna(ev_score):

            return max(0.0, min(1.0, 0.8 * robust_score + 0.2 * float(ev_score)))
    except Exception:
        pass

    return robust_score
