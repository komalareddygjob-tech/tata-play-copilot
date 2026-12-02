import os
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score

subs = pd.read_csv("data/clean/subscribers.csv")
COLS = ["tenure_months", "hours_watched_per_week", "monthly_recharge_inr"]
scaler = StandardScaler()
Xs = scaler.fit_transform(subs[COLS])

# ---- Task 1: inertia and silhouette for K = 2..8 ----
print("K   inertia   silhouette")
for k in range(2, 9):
    km = KMeans(n_clusters=k, n_init=10, random_state=42).fit(Xs)
    print("%d  %8.1f  %.3f" % (k, km.inertia_, silhouette_score(Xs, km.labels_)))

# ---- Task 2: final model ----
K = 4
kmeans = KMeans(n_clusters=K, n_init=10, random_state=42).fit(Xs)
subs["segment_id"] = kmeans.labels_

prof = subs.groupby("segment_id").agg(
    size=("subscriber_id", "count"),
    mean_tenure=("tenure_months", "mean"),
    mean_hours=("hours_watched_per_week", "mean"),
    mean_recharge=("monthly_recharge_inr", "mean"),
    churn_rate=("churned", "mean"),
).round(2)
print("\nSEGMENT PROFILE (K=%d)" % K)
print(prof.to_string())

# Names: Premium = highest recharge, At-Risk = highest churn, the rest by weekly hours
names = {}
names[prof["mean_recharge"].idxmax()] = "Premium"
names[prof["churn_rate"].idxmax()] = "At-Risk"
rest = prof.drop(index=list(names)).sort_values("mean_hours", ascending=False).index
for sid, nm in zip(rest, ["Engaged Mid-Value", "Light Viewers"] + ["Other"] * 10):
    names[sid] = nm
print("\nNames:", names)
subs["segment_name"] = subs["segment_id"].map(names)

os.makedirs("outputs", exist_ok=True)
subs[["subscriber_id", "segment_id", "segment_name"]].to_csv("outputs/segments.csv", index=False)
print("Wrote outputs/segments.csv:", len(subs), "rows")

# ---- New subscriber, assigned by hand ----
new = pd.DataFrame([[4, 15, 520]], columns=COLS)
z = scaler.transform(new)[0]
print("\nScaled new subscriber:", z.round(3))
d = np.sqrt(((kmeans.cluster_centers_ - z) ** 2).sum(axis=1))
for sid in np.argsort(d):
    print("  segment %d (%s): distance %.3f" % (sid, names[sid], d[sid]))
print("Nearest by hand:", int(np.argmin(d)), "| kmeans.predict:", int(kmeans.predict(z.reshape(1, -1))[0]))
