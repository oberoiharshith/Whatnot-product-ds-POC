from __future__ import annotations

from dataclasses import dataclass
from typing import Dict

import numpy as np
import pandas as pd


@dataclass
class GenConfig:
    days: int = 56
    n_buyers: int = 40000
    n_sellers: int = 2500
    seed: int = 7

    # activity / retention controls
    base_daily_active_rate: float = 0.08     # baseline chance a buyer is active on a given day
    return_boost_1d: float = 0.55            # extra chance if active yesterday
    return_boost_3d: float = 0.30            # extra chance if active in last 3 days (but not yesterday)
    return_boost_7d: float = 0.15            # extra chance if active in last 7 days (but not last 3)
    max_daily_active_rate: float = 0.45      # cap so it doesn't explode


def generate(cfg: GenConfig) -> Dict[str, pd.DataFrame]:
    rng = np.random.default_rng(cfg.seed)
    end = pd.Timestamp.today().normalize()
    dates = pd.date_range(end=end, periods=cfg.days, freq="D")

    buyers = pd.DataFrame(
        {
            "user_id": np.arange(cfg.n_buyers),
            "role": "buyer",
            "buyer_segment": pd.qcut(
                rng.normal(0, 1, cfg.n_buyers), 4, labels=["low", "mid", "high", "vip"]
            ).astype(str),
            "experiment_group": rng.choice(["control", "treatment"], cfg.n_buyers, p=[0.5, 0.5]),
        }
    )

    sellers = pd.DataFrame(
        {
            "user_id": np.arange(cfg.n_sellers) + 10_000_000,
            "role": "seller",
            "seller_id": np.arange(cfg.n_sellers),
        }
    )

    # streams per day
    streams = []
    stream_id = 0
    for d in dates:
        dow = d.dayofweek
        season = 1.0 + (0.10 if dow >= 5 else 0.0)
        n_live = int(max(120, rng.normal(260 * season, 35)))
        seller_ids = rng.choice(sellers["seller_id"].values, n_live, replace=False)
        for sid in seller_ids:
            stream_id += 1
            streams.append({"stream_id": stream_id, "seller_id": int(sid), "date": d})
    streams = pd.DataFrame(streams)

    seg_watch = {"low": 0.55, "mid": 0.65, "high": 0.75, "vip": 0.82}
    seg_bid = {"low": 0.10, "mid": 0.15, "high": 0.20, "vip": 0.28}
    seg_buy = {"low": 0.06, "mid": 0.085, "high": 0.11, "vip": 0.16}

    # treatment uplift
    watch_uplift, bid_uplift, buy_uplift = 1.06, 1.10, 1.06

    def sample_order_value() -> float:
        return float(np.round(rng.lognormal(mean=np.log(28), sigma=0.8), 2))

    # ---- retention state (who was active recently)
    active_yesterday = np.zeros(cfg.n_buyers, dtype=bool)
    active_last3 = np.zeros(cfg.n_buyers, dtype=bool)
    active_last7 = np.zeros(cfg.n_buyers, dtype=bool)

    events = []

    for day_idx, d in enumerate(dates):
        day_streams = streams[streams["date"] == d]
        stream_to_seller = day_streams.set_index("stream_id")["seller_id"].to_dict()

        # daily seasonality: weekends slightly different
        dow = d.dayofweek
        weekday_mult = 1.0 if dow < 5 else 0.92

        # segment-level base activity multipliers
        seg_active_mult = {"low": 0.75, "mid": 1.0, "high": 1.15, "vip": 1.35}
        seg_mult = buyers["buyer_segment"].map(seg_active_mult).astype(float).to_numpy()

        # base daily active probability
        p = cfg.base_daily_active_rate * weekday_mult * seg_mult

        # add return behavior (creates real retention)
        p = p + cfg.return_boost_1d * active_yesterday.astype(float)
        p = p + cfg.return_boost_3d * (active_last3 & ~active_yesterday).astype(float)
        p = p + cfg.return_boost_7d * (active_last7 & ~active_last3).astype(float)

        p = np.clip(p, 0.01, cfg.max_daily_active_rate)

        active_today = rng.random(cfg.n_buyers) < p
        active_buyer_ids = np.where(active_today)[0]

        # sessions per active buyer (poisson)
        # scale with segment so vip users have more sessions/day
        lam = 0.8 + 0.9 * seg_mult[active_buyer_ids]
        sessions_per_user = rng.poisson(lam=lam)
        n_sessions = int(sessions_per_user.sum())

        # pick streams for sessions
        if len(day_streams) == 0 or n_sessions == 0:
            # still emit seller stream starts (rare edge)
            pass
        else:
            stream_ids = rng.choice(day_streams["stream_id"].values, n_sessions, replace=True)

            # expand buyer ids to match sessions
            buyer_ids = np.repeat(active_buyer_ids, sessions_per_user)

            # shuffle alignment a bit
            perm = rng.permutation(n_sessions)
            buyer_ids = buyer_ids[perm]
            stream_ids = stream_ids[perm]

            for b, st in zip(buyer_ids, stream_ids):
                grp = buyers.loc[int(b), "experiment_group"]
                seg = buyers.loc[int(b), "buyer_segment"]
                seller_id = int(stream_to_seller[int(st)])
                tstamp = pd.Timestamp(d) + pd.Timedelta(minutes=int(rng.integers(0, 24 * 60)))

                # session start
                events.append(
                    {
                        "event_time": tstamp,
                        "user_id": int(b),
                        "role": "buyer",
                        "seller_id": seller_id,
                        "stream_id": int(st),
                        "event_type": "session_start",
                        "watch_time_sec": None,
                        "bid_amount": None,
                        "order_value": None,
                        "platform_fee": None,
                        "experiment_group": grp,
                    }
                )

                # watch
                p_watch = seg_watch[str(seg)] * (watch_uplift if grp == "treatment" else 1.0)
                if rng.random() < p_watch:
                    wt = int(np.clip(rng.lognormal(mean=np.log(85), sigma=0.7), 10, 1800))
                    events.append(
                        {
                            "event_time": tstamp,
                            "user_id": int(b),
                            "role": "buyer",
                            "seller_id": seller_id,
                            "stream_id": int(st),
                            "event_type": "watch",
                            "watch_time_sec": wt,
                            "bid_amount": None,
                            "order_value": None,
                            "platform_fee": None,
                            "experiment_group": grp,
                        }
                    )

                    # bid
                    p_bid = seg_bid[str(seg)] * (bid_uplift if grp == "treatment" else 1.0)
                    if rng.random() < p_bid:
                        bid_amt = float(np.round(rng.lognormal(mean=np.log(16), sigma=0.75), 2))
                        events.append(
                            {
                                "event_time": tstamp,
                                "user_id": int(b),
                                "role": "buyer",
                                "seller_id": seller_id,
                                "stream_id": int(st),
                                "event_type": "bid",
                                "watch_time_sec": None,
                                "bid_amount": bid_amt,
                                "order_value": None,
                                "platform_fee": None,
                                "experiment_group": grp,
                            }
                        )

                        # purchase
                        p_buy = seg_buy[str(seg)] * (buy_uplift if grp == "treatment" else 1.0)
                        if rng.random() < p_buy:
                            ov = sample_order_value()
                            fee = float(np.round(ov * rng.uniform(0.08, 0.12), 2))
                            events.append(
                                {
                                    "event_time": tstamp,
                                    "user_id": int(b),
                                    "role": "buyer",
                                    "seller_id": seller_id,
                                    "stream_id": int(st),
                                    "event_type": "purchase",
                                    "watch_time_sec": None,
                                    "bid_amount": None,
                                    "order_value": ov,
                                    "platform_fee": fee,
                                    "experiment_group": grp,
                                }
                            )

        # seller stream start events
        for _, r in day_streams.iterrows():
            seller_user_id = int(sellers.set_index("seller_id").loc[int(r["seller_id"]), "user_id"])
            events.append(
                {
                    "event_time": pd.Timestamp(d),
                    "user_id": seller_user_id,
                    "role": "seller",
                    "seller_id": int(r["seller_id"]),
                    "stream_id": int(r["stream_id"]),
                    "event_type": "stream_start",
                    "watch_time_sec": None,
                    "bid_amount": None,
                    "order_value": None,
                    "platform_fee": None,
                    "experiment_group": None,
                }
            )

        # ---- update retention windows
        # shift: yesterday -> last3 -> last7
        # last3 = active in last 3 days (inclusive); last7 = active in last 7 days
        # simple rolling update using boolean ORs
        active_last7 = active_last7 | active_today
        active_last3 = active_last3 | active_today

        # every 3 days, decay the last3 window; every 7 days, decay last7
        # (cheap approximation without storing per-day history)
        if day_idx % 3 == 2:
            active_last3 = active_today.copy()
        if day_idx % 7 == 6:
            active_last7 = active_today.copy()

        active_yesterday = active_today.copy()

    return {
        "buyers": buyers,
        "sellers": sellers,
        "streams": streams,
        "events": pd.DataFrame(events),
    }