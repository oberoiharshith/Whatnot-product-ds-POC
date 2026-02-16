from __future__ import annotations
import pandas as pd
import numpy as np

def daily_marketplace_kpis(events: pd.DataFrame) -> pd.DataFrame:
    e = events.copy()
    e["event_date"] = pd.to_datetime(e["event_time"]).dt.date

    daily = e.groupby("event_date").agg(
        sessions=("event_type", lambda x: int((x=="session_start").sum())),
        purchases=("event_type", lambda x: int((x=="purchase").sum())),
        gmv=("order_value", lambda x: float(np.nansum(x))),
        fees=("platform_fee", lambda x: float(np.nansum(x))),
        buyers_active=("user_id", lambda x: int(pd.Series(x[e.loc[x.index,"role"]=="buyer"]).nunique())),
        sellers_live=("seller_id", lambda x: int(pd.Series(x[e.loc[x.index,"event_type"]=="stream_start"]).nunique())),
    ).reset_index()

    daily["take_rate"] = np.where(daily["gmv"]>0, daily["fees"]/daily["gmv"], 0.0)
    daily["conversion_rate"] = np.where(daily["sessions"]>0, daily["purchases"]/daily["sessions"], 0.0)
    return daily.sort_values("event_date")

def funnel_kpis(events: pd.DataFrame) -> pd.DataFrame:
    e = events[events["role"] == "buyer"].copy()
    e["event_date"] = pd.to_datetime(e["event_time"]).dt.date

    # Count events per (day, user, experiment_group) by event_type
    piv = (
        e.pivot_table(
            index=["event_date", "user_id", "experiment_group"],
            columns="event_type",
            aggfunc="size",
            fill_value=0,
        )
        .reset_index()
    )

    for c in ["session_start", "watch", "bid", "purchase"]:
        if c not in piv.columns:
            piv[c] = 0

    daily = (
        piv.groupby(["event_date", "experiment_group"])
        .agg(
            users=("user_id", "nunique"),
            watchers=("watch", lambda x: int((x > 0).sum())),
            bidders=("bid", lambda x: int((x > 0).sum())),
            purchasers=("purchase", lambda x: int((x > 0).sum())),
        )
        .reset_index()
    )

    daily["watch_rate"] = np.where(daily["users"] > 0, daily["watchers"] / daily["users"], 0.0)
    daily["bid_rate"] = np.where(daily["watchers"] > 0, daily["bidders"] / daily["watchers"], 0.0)
    daily["purchase_rate"] = np.where(daily["bidders"] > 0, daily["purchasers"] / daily["bidders"], 0.0)

    return daily.sort_values(["event_date", "experiment_group"])


def buyer_7d_retention_user_level(events: pd.DataFrame) -> pd.DataFrame:
    e = events[events["role"]=="buyer"].copy()
    e["day"] = pd.to_datetime(e["event_time"]).dt.normalize()
    first = e.groupby("user_id")["day"].min().rename("d0")
    grp = e.groupby("user_id")["experiment_group"].first().rename("experiment_group")
    last = e.groupby("user_id")["day"].max().rename("d_last")
    d = pd.concat([first, grp, last], axis=1).reset_index()
    d["retained_7d"] = ((d["d_last"] > d["d0"]) & (d["d_last"] <= d["d0"] + pd.Timedelta(days=7))).astype(int)
    return d[["user_id","experiment_group","retained_7d","d0"]]
