from __future__ import annotations
import argparse, os, json
import pandas as pd
import matplotlib.pyplot as plt

from src.kpis import buyer_7d_retention_user_level
from src.experimentation import ab_test, cuped_adjust, to_md

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--metric", type=str, default="buyer_7d_retention")
    ap.add_argument("--seed", type=int, default=7)
    args=ap.parse_args()

    events = pd.read_csv("data/events.csv", parse_dates=["event_time"])
    os.makedirs("outputs/experiments", exist_ok=True)
    os.makedirs("outputs/plots", exist_ok=True)

    d = buyer_7d_retention_user_level(events)

    # CUPED covariate: total sessions (proxy)
    sess = events[(events["role"]=="buyer") & (events["event_type"]=="session_start")].groupby("user_id").size().rename("sessions_total")
    d = d.merge(sess, on="user_id", how="left").fillna({"sessions_total":0})

    d["retained_7d_cuped"] = cuped_adjust(d["retained_7d"].to_numpy(float), d["sessions_total"].to_numpy(float))

    res_raw = ab_test(d, "retained_7d")
    res_cuped = ab_test(d, "retained_7d_cuped", method="cuped+welch")

    out = {"raw": res_raw.__dict__, "cuped": res_cuped.__dict__}
    with open("outputs/experiments/ab_results.json","w",encoding="utf-8") as f:
        json.dump(out, f, indent=2)

    report = "# A/B Test Report (Synthetic Whatnot Marketplace)\n\n"
    report += "Feature: New buyer experience (treatment)\n\n"
    report += to_md(res_raw) + "\n"
    report += "### CUPED-adjusted\n\n" + to_md(res_cuped) + "\n"
    report += "## Next checks\n- SRM check\n- Guardrails (GMV, seller supply)\n- Segment cuts (new vs returning, category)\n"
    with open("outputs/experiments/ab_report.md","w",encoding="utf-8") as f:
        f.write(report)

    g = d.groupby("experiment_group")["retained_7d"].mean()
    plt.figure()
    plt.bar(g.index, g.values)
    plt.title("Buyer 7-day retention by experiment group")
    plt.ylabel("Retention")
    plt.tight_layout()
    plt.savefig("outputs/plots/retention_by_group.png")
    plt.close()

    print("Wrote outputs/experiments/* and outputs/plots/retention_by_group.png")

if __name__ == "__main__":
    main()
