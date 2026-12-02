import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score
from features import add_recharge_features, NUM, CAT

subs = pd.read_csv("data/clean/subscribers.csv")
rech = pd.read_csv("data/clean/recharges.csv")
df = add_recharge_features(subs, rech)
y = df["churned"]

X_rest, X_test, y_rest, y_test = train_test_split(df, y, test_size=0.2, stratify=y, random_state=42)
X_train, X_val, y_train, y_val = train_test_split(X_rest, y_rest, test_size=0.25, stratify=y_rest, random_state=42)
FEATS = NUM + CAT
LEAK_NUM = ["next_cycle_recharge_inr"]
LEAK_CAT = ["closure_request_logged"]


def make_pre(num, cat):
    return ColumnTransformer([
        ("num", Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler())]), num),
        ("cat", Pipeline([("imp", SimpleImputer(strategy="most_frequent")),
                          ("oh", OneHotEncoder(handle_unknown="ignore"))]), cat),
    ])


# ---- Task 1: class balance and split sizes ----
print("Class balance: %d of %d churned (%.2f%%)" % (y.sum(), len(y), 100 * y.mean()))
print("Recency_days missing:", int(df["recency_days"].isna().sum()))
print("Split sizes  train/val/test:", len(X_train), len(X_val), len(X_test))
print("Churners     train/val/test:", int(y_train.sum()), int(y_val.sum()), int(y_test.sum()))

# ---- Task 2: leakage experiment (validation set, default threshold 0.5) ----
print("\nLEAKAGE EXPERIMENT (RandomForest, n_estimators=100, random_state=42)")
leaky = Pipeline([("pre", make_pre(NUM + LEAK_NUM, CAT + LEAK_CAT)),
                  ("clf", RandomForestClassifier(n_estimators=100, random_state=42))])
leaky.fit(X_train[FEATS + LEAK_NUM + LEAK_CAT], y_train)
p = leaky.predict(X_val[FEATS + LEAK_NUM + LEAK_CAT])
print("  with leakage:    acc=%.3f  F1=%.3f" % (accuracy_score(y_val, p), f1_score(y_val, p)))

clean = Pipeline([("pre", make_pre(NUM, CAT)),
                  ("clf", RandomForestClassifier(n_estimators=100, random_state=42))])
clean.fit(X_train[FEATS], y_train)
p = clean.predict(X_val[FEATS])
print("  without leakage: acc=%.3f  F1=%.3f" % (accuracy_score(y_val, p), f1_score(y_val, p)))

# ---- Task 3: preprocessing (fitted on training rows only) ----
pre = make_pre(NUM, CAT)
pre.fit(X_train[FEATS])
Xt = pre.transform(X_train[FEATS])
if hasattr(Xt, "toarray"):
    Xt = Xt.toarray()
print("\nPREPROCESSING")
print("  output columns:", Xt.shape[1])
print("  names:", len(pre.get_feature_names_out()))
print("  learned median age: %.1f" % pre.named_transformers_["num"].named_steps["imp"].statistics_[NUM.index("age")])
print("  scaler mean tenure_months: %.2f" % pre.named_transformers_["num"].named_steps["sc"].mean_[NUM.index("tenure_months")])
print("  full-data mean tenure_months: %.2f" % df["tenure_months"].mean())
Xv = pre.transform(X_val[FEATS])
if hasattr(Xv, "toarray"):
    Xv = Xv.toarray()
print("  NaN left after transform (train):", int(np.isnan(Xt).sum()), "| (val):", int(np.isnan(Xv).sum()))
