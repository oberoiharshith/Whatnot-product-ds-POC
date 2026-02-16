from __future__ import annotations
import os
import pandas as pd
from src.kpis import daily_marketplace_kpis, funnel_kpis

def main():
    events = pd.read_csv("data/events.csv", parse_dates=["event_time"])
    os.makedirs("outputs/kpis", exist_ok=True)
    daily_marketplace_kpis(events).to_csv("outputs/kpis/daily_marketplace_kpis.csv", index=False)
    funnel_kpis(events).to_csv("outputs/kpis/funnel_kpis.csv", index=False)
    print("Wrote outputs/kpis/*.csv")

if __name__ == "__main__":
    main()
