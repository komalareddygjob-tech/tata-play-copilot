import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score
from features import add_recharge_features, NUM, CAT

# Same data and split as part_b_1.py
subs = pd.read_csv("data/clean/subscribers.csv")
rech = pd.read_csv("data/clean/recharges.csv")
df = add_recharge_features(subs, rech)
y = df["churned"]

X_rest, X_test, y_rest, y_test = train_test_split(df, y, test_size=0.2, stratify=y, random_state=42)
X_train, X_val, y_train, y_val = train_test_split(X_rest, y_rest, test_size=0.25, stratify=y_rest, random_state=42)

FEATS = NUM + CAT


def make_pre(num, cat):
    """ColumnTransformer: median+scale for numbers, mode+one-hot for categories."""
    return ColumnTransformer([
        ("num", Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler())]), num),
        ("cat", Pipeline([("imp", SimpleImputer(strategy="most_frequent")),
                          ("oh", OneHotEncoder(handle_unknown="ignore"))]), cat),
    ])


# 1. Majority-class baseline (always "stays")
base = DummyClassifier(strategy="most_frequent").fit(X_train[FEATS], y_train)
p = base.predict(X_val[FEATS])
print("Baseline  acc=%.3f  churn F1=%.3f" % (accuracy_score(y_val, p), f1_score(y_val, p)))

# 2. Logistic regression pipeline
lr = Pipeline([("pre", make_pre(NUM, CAT)),
               ("clf", LogisticRegression(max_iter=1000))]).fit(X_train[FEATS], y_train)
p = lr.predict(X_val[FEATS])
print("LogReg    acc=%.3f  prec=%.3f  rec=%.3f  F1=%.3f" % (
    accuracy_score(y_val, p), precision_score(y_val, p), recall_score(y_val, p), f1_score(y_val, p)))

# 3. Unrestricted decision tree and default random forest (train accuracy vs validation F1)
tree = Pipeline([("pre", make_pre(NUM, CAT)),
                 ("clf", DecisionTreeClassifier(random_state=42))]).fit(X_train[FEATS], y_train)
rf = Pipeline([("pre", make_pre(NUM, CAT)),
               ("clf", RandomForestClassifier(n_estimators=100, random_state=42))]).fit(X_train[FEATS], y_train)
for name, m in [("Tree", tree), ("Forest", rf)]:
    tr_acc = accuracy_score(y_train, m.predict(X_train[FEATS]))
    va_f1 = f1_score(y_val, m.predict(X_val[FEATS]))
    print("%-8s train acc=%.3f  val F1=%.3f" % (name, tr_acc, va_f1))

# 4. Depth sweep for the decision tree
print("\n depth  train_acc  val_F1")
for d in range(1, 11):
    m = Pipeline([("pre", make_pre(NUM, CAT)),
                  ("clf", DecisionTreeClassifier(max_depth=d, random_state=42))]).fit(X_train[FEATS], y_train)
    tr_acc = accuracy_score(y_train, m.predict(X_train[FEATS]))
    va_f1 = f1_score(y_val, m.predict(X_val[FEATS]))
    print("%6d  %9.3f  %6.3f" % (d, tr_acc, va_f1))
