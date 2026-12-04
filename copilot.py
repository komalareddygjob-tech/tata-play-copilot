import sqlite3

import pandas as pd
import joblib

from features import add_recharge_features, NUM, CAT
import policy_rag


DB_PATH = "data/tataplay.db"
PRIORITY_PATH = "outputs/retention_priority.csv"


def load_all_features():
    """Read subscribers and recharges from SQLite and build the full feature table."""
    con = sqlite3.connect(DB_PATH)
    subs = pd.read_sql("SELECT * FROM subscribers", con)
    rech = pd.read_sql("SELECT * FROM recharges", con)
    con.close()
    return add_recharge_features(subs, rech)


def load_top15_features():
    """Return the feature rows for the 15 subscribers in retention_priority.csv, in that order."""
    priority = pd.read_csv(PRIORITY_PATH)
    all_feats = load_all_features()
    feats = priority[["subscriber_id"]].merge(all_feats, on="subscriber_id", how="left")
    return priority, feats

import joblib

MODEL_PATH = "outputs/churn_model.joblib"
HIGH_CUT = 0.40   
MED_CUT = 0.20    


def risk_band(p):
    """Turn a churn probability into a risk band."""
    if p >= HIGH_CUT:
        return "High"
    if p >= MED_CUT:
        return "Medium"
    return "Low"


def score_top15(priority, feats):
    """Recalculate churn probability with the saved model and compare to the saved file."""
    model = joblib.load(MODEL_PATH)
    probs = model.predict_proba(feats[NUM + CAT])[:, 1]
    out = priority.copy()
    out["recalc_prob"] = probs
    out["diff"] = (out["recalc_prob"] - out["churn_probability"]).abs()
    out["risk_band"] = out["recalc_prob"].apply(risk_band)
    return out


def build_query(band, tenure, n_failed):
    """The exact search query the brief asks for."""
    return (f"retention offer for a {band} risk subscriber with "
            f"{int(tenure)} months tenure and {int(n_failed)} failed recharges")

def offer_for(band, tenure, n_failed):
    """Apply the offer rule from the brief."""
    if band != "High":
        return "No retention offer applies"
    if int(n_failed) >= 3:
        return "Auto-renew setup call and grace extension"
    if int(tenure) >= 12:
        return "15 percent loyalty discount"
    return "Free add-on pack for 2 months"


def top_policy_chunks(feats, scored, k=3):
    """Return {subscriber_id: {"query": ..., "chunks": [...]}} for each row in feats."""
    policy_rag.build_collection()
    bands = dict(zip(scored["subscriber_id"], scored["risk_band"]))
    results = {}
    for _, row in feats.iterrows():
        sid = row["subscriber_id"]
        q = build_query(bands[sid], row["tenure_months"], row["n_failed_6m"])
        results[sid] = {"query": q, "chunks": policy_rag.retrieve(q, k=k)}
    return results

def build_brief(subscriber_id):
    """Build and validate the retention brief for one subscriber from the priority list."""
    import retention_briefs  # imported here to avoid a circular import
    priority, feats = load_top15_features()
    scored = score_top15(priority, feats)
    assert (scored["diff"] < 0.0001).all(), "model and file probabilities disagree"
    i = list(feats["subscriber_id"]).index(subscriber_id)
    f, s = feats.iloc[i], scored.iloc[i]
    band = s["risk_band"]
    tenure, n_failed = int(f["tenure_months"]), int(f["n_failed_6m"])
    chunks = policy_rag.retrieve(build_query(band, tenure, n_failed), k=3)
    segment = retention_briefs.get_segments().get(subscriber_id)
    return retention_briefs.make_brief(subscriber_id, band, tenure, n_failed, segment, chunks)


if __name__ == "__main__":
    priority, feats = load_top15_features()
    scored = score_top15(priority, feats)
    results = top_policy_chunks(feats, scored, k=3)
    for sid, info in results.items():
        print(sid, "| query:", info["query"])
        for c in info["chunks"]:
            print(f"   {c['source']} ({c['similarity']:.3f}): {c['text'][:80]}")




