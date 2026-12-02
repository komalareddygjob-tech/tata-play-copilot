import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression, Ridge, Lasso
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error

subs = pd.read_csv("data/clean/subscribers.csv")
seg = pd.read_csv("outputs/segments.csv")

# ---- (a) Collinearity ----
CORR = ["hours_watched_per_week", "hd_hours_per_week", "sports_hours_per_week", "channels_watched"]
cm = subs[CORR].corr()
print("CORRELATION MATRIX\n", cm.round(3).to_string())
print("\nPairs with |corr| > 0.9:")
for i in range(len(CORR)):
    for j in range(i + 1, len(CORR)):
        if abs(cm.iloc[i, j]) > 0.9:
            print("  %s - %s: %.3f" % (CORR[i], CORR[j], cm.iloc[i, j]))

# ---- (b) Spend model (churned = 0 only) ----
F7 = ["monthly_recharge_inr", "tenure_months", "hours_watched_per_week", "hd_hours_per_week",
      "sports_hours_per_week", "channels_watched", "support_calls_90d"]
stay = subs[subs["churned"] == 0]
print("\nNaN in features/target:", int(stay[F7 + ["next_cycle_recharge_inr"]].isna().sum().sum()))
X = stay[F7]
y = stay["next_cycle_recharge_inr"]
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
print("Train/test rows:", len(X_train), len(X_test))

alphas = [0.001, 0.01, 0.1, 0.5, 1, 2, 3, 10, 30, 100]
models = {"Linear": Pipeline([("sc", StandardScaler()), ("m", LinearRegression())])}
for name, est in [("Ridge", Ridge()), ("Lasso", Lasso(max_iter=10000))]:
    pipe = Pipeline([("sc", StandardScaler()), ("m", est)])
    gs = GridSearchCV(pipe, {"m__alpha": alphas}, cv=5, scoring="r2").fit(X_train, y_train)
    models[name] = gs.best_estimator_
    print("\n%s best alpha=%s  CV R2=%.4f" % (name, gs.best_params_["m__alpha"], gs.best_score_))

models["Linear"].fit(X_train, y_train)
print("\nTEST RESULTS")
for name, m in models.items():
    p = m.predict(X_test)
    print("  %-7s R2=%.4f  MAE=%.2f  RMSE=%.2f" % (
        name, r2_score(y_test, p), mean_absolute_error(y_test, p),
        np.sqrt(mean_squared_error(y_test, p))))

# ---- (c) Lasso zeros ----
coefs = pd.Series(models["Lasso"].named_steps["m"].coef_, index=F7)
print("\nLasso coefficients:\n", coefs.round(3).to_string())
print("Exactly zero:", list(coefs[coefs == 0].index))

# ---- (d) Stability ----
idx = F7.index("hours_watched_per_week")
lin_c, rid_c = [], []
for k in range(5):
    Xs = X_train.sample(frac=0.8, random_state=k)
    ys = y_train.loc[Xs.index]
    lin = Pipeline([("sc", StandardScaler()), ("m", LinearRegression())]).fit(Xs, ys)
    rid = Pipeline([("sc", StandardScaler()), ("m", Ridge(alpha=30))]).fit(Xs, ys)
    lin_c.append(lin.named_steps["m"].coef_[idx])
    rid_c.append(rid.named_steps["m"].coef_[idx])
print("\nSTABILITY (hours_watched_per_week coefficient, np.std ddof=0)")
print("  Linear coefs:", np.round(lin_c, 2), " std=%.2f" % np.std(lin_c))
print("  Ridge  coefs:", np.round(rid_c, 2), " std=%.2f" % np.std(rid_c))

# ---- Task 4: revenue at risk ----
ts = pd.read_csv("outputs/test_scores.csv")
t = ts.merge(subs[["subscriber_id"] + F7], on="subscriber_id", how="left")
t = t.merge(seg[["subscriber_id", "segment_name"]], on="subscriber_id", how="left")
t["predicted_next_recharge_inr"] = models["Ridge"].predict(t[F7]).round(2)
t["revenue_at_risk_inr"] = (t["churn_probability"] * t["predicted_next_recharge_inr"]).round(2)
top = t.sort_values("revenue_at_risk_inr", ascending=False).head(15)
top = top[["subscriber_id", "churn_probability", "predicted_next_recharge_inr",
           "revenue_at_risk_inr", "segment_name", "churned"]]
top.to_csv("outputs/retention_priority.csv", index=False)
print("\nTOP 15 REVENUE AT RISK")
print(top.to_string(index=False))
print("Sum of revenue at risk: INR %.2f" % top["revenue_at_risk_inr"].sum())
print("Churned among the 15: %d" % top["churned"].sum())
