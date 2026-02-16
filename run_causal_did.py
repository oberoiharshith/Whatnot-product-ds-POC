from __future__ import annotations
import argparse, os
import pandas as pd
import numpy as np
from src.causal import diff_in_diff

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--metric", type=str, default="gmv_per_buyer")
    args=ap.parse_args()

    events = pd.read_csv("data/events.csv", parse_dates=["event_time"])
    os.makedirs("outputs/causal", exist_ok=True)

    e = events[events["role"]=="buyer"].copy()
    e["event_date"] = pd.to_datetime(e["event_time"]).dt.date
    g = e.groupby(["event_date","user_id","experiment_group"])["order_value"].sum(min_count=1).reset_index()
    g["order_value"] = g["order_value"].fillna(0.0)

    dates = sorted(g["event_date"].unique())
    cutoff = dates[-14]
    g["post"] = (g["event_date"] >= cutoff).astype(int)
    g["gmv_per_buyer"] = g["order_value"]

    model = diff_in_diff(g, outcome_col="gmv_per_buyer", group_col="experiment_group", post_col="post")
    coef = float(model.params.get("interaction", 0.0))
    p = float(model.pvalues.get("interaction", 1.0))

    report = "# Diff-in-Diff (Synthetic)\n\n"
    report += f"Outcome: {args.metric}\n\nPost period starts: {cutoff}\n\n"
    report += f"Interaction effect (treatment x post): {coef:.4f} (p={p:.4g})\n\n"
    report += "Notes: Add FE + parallel-trends checks in production.\n"
    with open("outputs/causal/did_report.md","w",encoding="utf-8") as f:
        f.write(report)

    print("Wrote outputs/causal/did_report.md")

if __name__ == "__main__":
    main()
