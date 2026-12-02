import os
import numpy as np
import pandas as pd
import joblib
from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import confusion_matrix, precision_score, recall_score, f1_score
from features import add_recharge_features, NUM, CAT

subs = pd.read_csv("data/clean/subscribers.csv")
rech = pd.read_csv("data/clean/recharges.csv")
df = add_recharge_features(subs, rech)
y = df["churned"]

X_rest, X_test, y_rest, y_test = train_test_split(df, y, test_size=0.2, stratify=y, random_state=42)
X_train, X_val, y_train, y_val = train_test_split(X_rest, y_rest, test_size=0.25, stratify=y_rest, random_state=42)
FEATS = NUM + CAT
COST_FN, COST_FP = 1200, 300


def make_pre(num, cat):
    return ColumnTransformer([
        ("num", Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler())]), num),
        ("cat", Pipeline([("imp", SimpleImputer(strategy="most_frequent")),
                          ("oh", OneHotEncoder(handle_unknown="ignore"))]), cat),
    ])


def counts(y_true, pred):
    tn, fp, fn, tp = confusion_matrix(y_true, pred, labels=[0, 1]).ravel()
    return tn, fp, fn, tp, COST_FN * fn + COST_FP * fp


models = {
    "Logistic regression": Pipeline([("pre", make_pre(NUM, CAT)),
                                     ("clf", LogisticRegression(C=100, max_iter=1000))]),
    "Random forest": Pipeline([("pre", make_pre(NUM, CAT)),
                               ("clf", RandomForestClassifier(n_estimators=100, max_depth=8,
                                                              max_features=5, random_state=42))]),
}
thresholds = np.round(np.arange(0.10, 0.901, 0.05), 2)

# ---- Task 6: choose threshold on VALIDATION only ----
chosen, val_cost = {}, {}
print("VALIDATION")
for name, pipe in models.items():
    pipe.fit(X_train[FEATS], y_train)
    pv = pipe.predict_proba(X_val[FEATS])[:, 1]
    costs = [counts(y_val, (pv >= t).astype(int))[4] for t in thresholds]
    i = int(np.argmin(costs))
    chosen[name], val_cost[name] = thresholds[i], costs[i]
    print("  %-20s best threshold=%.2f  val cost=INR %d" % (name, thresholds[i], costs[i]))

selected = min(val_cost, key=val_cost.get)
print("Selected by validation cost:", selected)

# ---- Test set: used only now ----
no_action = COST_FN * int(y_test.sum())
offer_all = COST_FP * int((y_test == 0).sum())
print("\nTEST  (no action = INR %d, offer everybody = INR %d)" % (no_action, offer_all))
for name, pipe in models.items():
    pt = pipe.predict_proba(X_test[FEATS])[:, 1]
    pred = (pt >= chosen[name]).astype(int)
    tn, fp, fn, tp, c = counts(y_test, pred)
    print("  %-20s thr=%.2f TN/FP/FN/TP=%d/%d/%d/%d prec=%.3f rec=%.3f F1=%.3f cost=INR %d (%.0f%% of no action)" % (
        name, chosen[name], tn, fp, fn, tp, precision_score(y_test, pred),
        recall_score(y_test, pred), f1_score(y_test, pred), c, 100 * c / no_action))

# ---- Task 7a: explanations ----
rf = models["Random forest"]
names = rf.named_steps["pre"].get_feature_names_out()
imp = pd.Series(rf.named_steps["clf"].feature_importances_, index=names).sort_values(ascending=False)
print("\nTop 5 random forest features:")
print(imp.head(5).round(3).to_string())

lr = models["Logistic regression"]
coef = pd.Series(lr.named_steps["clf"].coef_[0], index=lr.named_steps["pre"].get_feature_names_out())
print("\nLogistic regression coefficients:")
for f in ["num__support_calls_90d", "num__tenure_months", "num__n_failed_6m"]:
    print("  %-26s %+.2f" % (f, coef[f]))

# ---- Task 7b: persist and reload ----
os.makedirs("outputs", exist_ok=True)
best_pipe, best_t = models[selected], chosen[selected]
joblib.dump(best_pipe, "outputs/churn_model.joblib")
loaded = joblib.load("outputs/churn_model.joblib")
p_orig = best_pipe.predict_proba(X_test[FEATS])[:, 1]
p_load = loaded.predict_proba(X_test[FEATS])[:, 1]
print("\nReloaded model reproduces test predictions exactly:",
      np.array_equal(p_orig, p_load) and np.array_equal(p_orig >= best_t, p_load >= best_t))

# ---- Task 7c: test scores ----
out = pd.DataFrame({"subscriber_id": X_test["subscriber_id"].values,
                    "churn_probability": p_orig,
                    "churned": y_test.values})
out.to_csv("outputs/test_scores.csv", index=False)
print("Wrote outputs/test_scores.csv with", len(out), "rows; columns:", list(out.columns))
