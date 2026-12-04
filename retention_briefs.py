import json
import pandas as pd
from pydantic import BaseModel
from typing import Literal

import copilot
import policy_rag
from llm_client import call_llm

BRIEFS_PATH = "outputs/retention_briefs.jsonl"
SEGMENTS_PATH = "outputs/segments.csv"
REAL_FILES = {"retention_offers_policy.txt", "recharge_and_refund_policy.txt",
              "plan_change_policy.txt", "cancellation_policy.txt"}


class RetentionBrief(BaseModel):
    """The shape every brief must have."""
    subscriber_id: str
    risk_band: Literal["High", "Medium", "Low"]
    recommended_action: str
    policy_source: str


SYSTEM = ("RETENTION BRIEF. Reply with one JSON object only, with the keys "
          "subscriber_id, risk_band, recommended_action, policy_source. "
          "Use only the policy context.")


def get_segments():
    """Return {subscriber_id: segment name} from outputs/segments.csv."""
    seg = pd.read_csv(SEGMENTS_PATH)
    col = "segment" if "segment" in seg.columns else seg.columns[-1]
    return dict(zip(seg["subscriber_id"], seg[col]))


def make_brief(sid, band, tenure, n_failed, segment, chunks):
    """Ask the model for one brief, validate it, retry up to 2 times if invalid."""
    context = "\n".join(f"[{c['source']}]\n{c['text']}" for c in chunks)
    user = (f"FACTS:\nsubscriber_id: {sid}\nrisk_band: {band}\n"
            f"tenure_months: {tenure}\nfailed_recharges_6m: {n_failed}\n"
            f"segment: {segment}\n\nPOLICY CONTEXT:\n{context}")
    messages = [{"role": "system", "content": SYSTEM},
                {"role": "user", "content": user}]
    last_error = None
    for attempt in range(3):
        reply = call_llm(messages)
        try:
            brief = RetentionBrief(**json.loads(reply))
            if brief.subscriber_id != sid:
                raise ValueError("subscriber_id does not match")
            if brief.risk_band != band:
                raise ValueError("risk_band does not match")
            if brief.policy_source != "retention_offers_policy.txt":
                raise ValueError("policy_source is not a real file")
            return brief
        except Exception as e:
            last_error = e
            messages.append({"role": "assistant", "content": reply})
            messages.append({"role": "user",
                             "content": f"Invalid: {e}. Reply with one valid JSON object only."})
    raise RuntimeError(f"{sid}: no valid brief ({last_error})")

def category(text):
    """Turn an offer sentence into a short label so wording differences don't matter."""
    t = text.lower()
    if "no retention" in t:
        return "none"
    if "setup call" in t or "grace" in t:
        return "setup"
    if "discount" in t:
        return "discount"
    if "add-on" in t:
        return "addon"
    return "unknown"


if __name__ == "__main__":
    priority, feats = copilot.load_top15_features()
    scored = copilot.score_top15(priority, feats)
    assert (scored["diff"] < 0.0001).all(), "model and file probabilities disagree"
    segments = get_segments()
    policy_rag.build_collection()

    lines, valid = [], 0
    for (_, f), (_, s) in zip(feats.iterrows(), scored.iterrows()):
        sid, band = f["subscriber_id"], s["risk_band"]
        tenure, n_failed = int(f["tenure_months"]), int(f["n_failed_6m"])
        query = copilot.build_query(band, tenure, n_failed)
        chunks = policy_rag.retrieve(query, k=3)
        brief = make_brief(sid, band, tenure, n_failed, segments.get(sid), chunks)
        expected = copilot.offer_for(band, tenure, n_failed)
        matches = category(brief.recommended_action) == category(expected)
        valid += 1
        lines.append({"subscriber_id": sid, "risk_band": band,
                      "tenure_months": tenure, "failed_recharges_6m": n_failed,
                      "segment": segments.get(sid),
                      "brief": brief.model_dump(),
                      "rule_expected_action": expected,
                      "matches_rule": matches})
        print(sid, band, "|", brief.recommended_action, "| rule ok:", matches)

    with open(BRIEFS_PATH, "w") as fh:
        for row in lines:
            fh.write(json.dumps(row) + "\n")
    print("valid briefs:", valid, "of", len(lines))
