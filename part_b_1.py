import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score
from features import add_recharge_features, NUM, CAT, LEAK_NUM, LEAK_CAT

subs = pd.read_csv("data/clean/subscribers.csv")
rech = pd.read_csv("data/clean/recharges.csv")
print("status values:", rech["status"].unique())
print("recharge date range:", rech["recharge_date"].min(), rech["recharge_date"].max())

df = add_recharge_features(subs, rech)
y = df["churned"]
print("Churners:", y.sum(), "of", len(y), f"({y.mean():.2%})")
print("recency_days missing:", df["recency_days"].isna().sum())

# Split: test first, then train/validation
X_rest, X_test, y_rest, y_test = train_test_split(df, y, test_size=0.2, stratify=y, random_state=42)
X_train, X_val, y_train, y_val = train_test_split(X_rest, y_rest, test_size=0.25, stratify=y_rest, random_state=42)
for n, yy in [("train", y_train), ("val", y_val), ("test", y_test)]:
    print(n, len(yy), yy.sum())


def make_pre(num, cat):
    """Build the ColumnTransformer: median+scale for numbers, mode+one-hot for categories."""
    return ColumnTransformer([
        ("num", Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler())]), num),
        ("cat", Pipeline([("imp", SimpleImputer(strategy="most_frequent")),
                          ("oh", OneHotEncoder(handle_unknown="ignore"))]), cat),
    ])


def run_rf(num, cat):
    """Train a random forest pipeline and return validation accuracy and churn-class F1."""
    pipe = Pipeline([("pre", make_pre(num, cat)),
                     ("rf", RandomForestClassifier(n_estimators=100, random_state=42))])
    pipe.fit(X_train[num + cat], y_train)
    p = pipe.predict(X_val[num + cat])
    return accuracy_score(y_val, p), f1_score(y_val, p)

print("\nWith leakage   (acc, F1):", run_rf(NUM + LEAK_NUM, CAT + LEAK_CAT))
print("Without leakage (acc, F1):", run_rf(NUM, CAT))

# Preprocessing fitted on train only
pre = make_pre(NUM, CAT)
Z = pre.fit_transform(X_train[NUM + CAT])
print("\nOutput columns:", Z.shape[1])
print("Learned median age:", pre.named_transformers_["num"]["imp"].statistics_[NUM.index("age")])
print("Scaler mean tenure:", round(pre.named_transformers_["num"]["sc"].mean_[0], 2),
      "| full-data mean:", round(df["tenure_months"].mean(), 2))
print("Missing after transform:", int(np.isnan(Z.toarray() if hasattr(Z, "toarray") else Z).sum()))
