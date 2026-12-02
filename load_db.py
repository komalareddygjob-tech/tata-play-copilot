import sqlite3
import pandas as pd


def load_queries(path="sql/queries.sql"):
    """Split queries.sql into a dict keyed by 'Q1'..'Q4', using the '-- Qn' header lines."""
    queries, current = {}, None
    for line in open(path):
        if line.startswith("-- Q"):
            current = line.split(":")[0].replace("-- ", "").strip()
            queries[current] = ""
        elif current:
            queries[current] += line
    return queries


con = sqlite3.connect("data/tataplay.db")

# Store the three clean tables
for name in ["subscribers", "recharges", "plans"]:
    pd.read_csv(f"data/clean/{name}.csv").to_sql(name, con, if_exists="replace", index=False)

q = load_queries()

q1 = pd.read_sql(q["Q1"], con)
print("Q1\n", q1, "\n")

q2 = pd.read_sql(q["Q2"], con)
print("Q2 rows:", len(q2), "| tenure_months = 0:", (q2["tenure_months"] == 0).sum(), "\n")

q3 = pd.read_sql(q["Q3"], con)
print("RANK() = 1 per city:\n", q3[q3["rnk"] == 1].groupby("city").size(), "\n")
print("ROW_NUMBER() = 1 per city:\n", q3[q3["rn"] == 1].groupby("city").size(), "\n")
print("Kolkata, first four rows:\n", q3[q3["city"] == "Kolkata"].sort_values("rn").head(4), "\n")

q4 = pd.read_sql(q["Q4"], con)
print("Q4\n", q4, "\n")

# Pandas check of Q1 using groupby
r = pd.read_csv("data/clean/recharges.csv")
s = pd.read_csv("data/clean/subscribers.csv")
p = pd.read_csv("data/clean/plans.csv")
m = (r[r["status"] == "success"]
     .merge(s[["subscriber_id", "plan_id"]], on="subscriber_id")
     .merge(p[["plan_id", "plan_name"]], on="plan_id"))
print("Pandas groupby, Premium:\n", m.groupby("plan_name")["amount_inr"].agg(["sum", "mean"]).loc["Premium"])

con.close()
