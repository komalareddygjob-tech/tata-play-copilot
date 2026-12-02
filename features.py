import numpy as np
import pandas as pd

AS_OF = pd.Timestamp("2026-03-31")

NUM = ["tenure_months", "age", "add_on_count", "monthly_recharge_inr",
       "hours_watched_per_week", "hd_hours_per_week", "sports_hours_per_week",
       "channels_watched", "support_calls_90d",
       "n_success_6m", "n_failed_6m", "recency_days"]
CAT = ["city", "plan_id", "payment_mode", "auto_renew"]
LEAK_NUM = ["next_cycle_recharge_inr"]
LEAK_CAT = ["closure_request_logged"]


def add_recharge_features(subs, rech):
    """Add n_success_6m, n_failed_6m and recency_days (as of 2026-03-31) to the subscribers table."""
    r = rech.copy()
    r["recharge_date"] = pd.to_datetime(r["recharge_date"])
    r = r[r["recharge_date"] <= AS_OF]
    ok = r[r["status"] == "success"]
    bad = r[r["status"] == "failed"]
    out = subs.copy()
    sid = out["subscriber_id"]
    out["n_success_6m"] = sid.map(ok.groupby("subscriber_id").size()).fillna(0).astype(int)
    out["n_failed_6m"] = sid.map(bad.groupby("subscriber_id").size()).fillna(0).astype(int)
    last = ok.groupby("subscriber_id")["recharge_date"].max()
    out["recency_days"] = (AS_OF - sid.map(last)).dt.days  # NaN if no successful recharge
    return out
