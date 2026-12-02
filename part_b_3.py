import pandas as pd
from sklearn.model_selection import train_test_split, StratifiedKFold, GridSearchCV
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from features import add_recharge_features, NUM, CAT

# Same data and split as part_b_1.py and part_b_2.py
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


# Cross-validation on training rows only
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)


def run_grid(name, pipe, grid):
    """Run GridSearchCV on training rows and print the best parameters and CV F1."""
    gs = GridSearchCV(pipe, grid, scoring="f1", cv=cv, n_jobs=-1)
    gs.fit(X_train[FEATS], y_train)
    n_combos = len(gs.cv_results_["params"])
    i = gs.best_index_
    print("\n%s" % name)
    print("  combinations:", n_combos, "| model fits:", n_combos * cv.get_n_splits())
    print("  best params:", gs.best_params_)
    print("  best mean CV F1: %.3f | std: %.3f" % (
        gs.cv_results_["mean_test_score"][i], gs.cv_results_["std_test_score"][i]))
    return gs


# 1. Logistic regression: C grid
lr_grid = {"clf__C": [0.01, 0.1, 1, 10, 100]}
lr_pipe = Pipeline([("pre", make_pre(NUM, CAT)),
                    ("clf", LogisticRegression(max_iter=1000))])
run_grid("Logistic regression", lr_pipe, lr_grid)

# 2. Random forest: n_estimators, max_depth, max_features grid
rf_grid = {
    "clf__n_estimators": [50, 100, 150],
    "clf__max_depth": [3, 4, 5, 6, 8],
    "clf__max_features": [3, 4, 5],
}
rf_pipe = Pipeline([("pre", make_pre(NUM, CAT)),
                    ("clf", RandomForestClassifier(random_state=42))])
run_grid("Random forest", rf_pipe, rf_grid)
