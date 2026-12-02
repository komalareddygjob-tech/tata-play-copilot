import os
import numpy as np
import pandas as pd

os.makedirs("data/clean", exist_ok=True)

# ---------- Task 3: subscribers ----------
s = pd.read_csv("data/raw/subscribers.csv")
s = s.drop_duplicates()                                   # 2,415 -> 2,400

canon_city = {
    "chennai": "Chennai", "madras": "Chennai",
    "mumbai": "Mumbai", "bombay": "Mumbai",
    "bengaluru": "Bengaluru", "bangalore": "Bengaluru",
    "delhi": "Delhi", "new delhi": "Delhi",
    "hyderabad": "Hyderabad", "hyd": "Hyderabad",
    "pune": "Pune",
    "kolkata": "Kolkata", "calcutta": "Kolkata",
}
s["city"] = s["city"].str.strip().str.lower().map(canon_city)

canon_auto = {"yes": "Yes", "y": "Yes", "no": "No", "n": "No"}
s["auto_renew"] = s["auto_renew"].str.strip().str.lower().map(canon_auto)

s.loc[~s["age"].between(10, 100), "age"] = np.nan        # impossible ages -> missing

# ---------- Task 4: recharges ----------
r = pd.read_csv("data/raw/recharges.csv")
r = r.drop_duplicates()                                   # 13,055 -> 12,995
r = r[r["subscriber_id"].isin(s["subscriber_id"])]        # orphans removed -> 12,985

r["status"] = r["status"].str.strip().str.lower()

amt = pd.to_numeric(r["amount_inr"], errors="coerce")
bad = amt.isna()
print("amounts rebuilt:", bad.sum())
amt[bad] = r.loc[bad, "subscriber_id"].map(
    s.set_index("subscriber_id")["monthly_recharge_inr"])
r["amount_inr"] = amt

r["recharge_date"] = pd.to_datetime(r["recharge_date"])

# ---------- Save ----------
s.to_csv("data/clean/subscribers.csv", index=False)
r.to_csv("data/clean/recharges.csv", index=False)
pd.read_csv("data/raw/plans.csv").to_csv("data/clean/plans.csv", index=False)

# ---------- Checks against the brief ----------
print("subscribers rows:", len(s))
print(s["city"].value_counts(dropna=False))
print(s["auto_renew"].value_counts(dropna=False))
print("missing age:", s["age"].isna().sum(), "| missing payment_mode:", s["payment_mode"].isna().sum())
print("churned:", s["churned"].sum(), f"({s['churned'].mean() * 100:.2f}%)")
print("recharge rows:", len(r))
print(r["status"].value_counts())
print("successful amount total:", r.loc[r["status"] == "success", "amount_inr"].sum())
