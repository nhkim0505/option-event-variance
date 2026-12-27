"""Earnings straddles under alternative placebo matching (Section S10).

Matching with and without days to expiry, within segment only, and only cells with at least ten placebo eves.
Input: straddle_trades.csv, straddle_trades_placebo.csv
"""

import numpy as np
import pandas as pd
from common import P as path

rng = np.random.default_rng(0)
E = pd.read_csv(path("straddle_trades.csv"))
P = pd.read_csv(path("straddle_trades_placebo.csv"))


def boot(x, B=5000):
    x = np.asarray(x, float)
    b = [rng.choice(x, len(x)).mean() for _ in range(B)]
    return "%.1f [%.1f, %.1f]" % (100 * x.mean(), 100 * np.quantile(b, 0.025), 100 * np.quantile(b, 0.975))


K = ["segment", "wd", "gap"]
for segs, l in ((["B", "C"], "B+C"), (["A"], "A")):
    e = E[E.segment.isin(segs)].copy()
    p = P[P.segment.isin(segs)].copy()
    lo, hi = pd.concat([e.ret, p.ret]).quantile([0.01, 0.99])
    e["ret"] = e.ret.clip(lo, hi)
    p["ret"] = p.ret.clip(lo, hi)
    m4 = p.groupby(K + ["N"]).ret.agg(["mean", "size"])
    m3 = p.groupby(K).ret.mean()
    e = e.join(m4, on=K + ["N"])
    e = e.join(m3.rename("m3"), on=K)
    e["pl4"] = e["mean"].fillna(e.m3)
    p["Nb"] = pd.cut(p.N, [0, 3, 7, 15, 60])
    e["Nb"] = pd.cut(e.N, [0, 3, 7, 15, 60])
    mb = p.groupby(["segment", "Nb"], observed=True).ret.mean().rename("mb")
    e = e.join(mb, on=["segment", "Nb"])
    for g, d in [("earnings", e[e.grp == "earnings"])] + list(e[e.grp == "earnings"].groupby("event_type")):
        print(
            l,
            g,
            len(d),
            "| matched on N",
            boot(d.ret - d.pl4),
            "| not on N",
            boot(d.ret - d.m3),
            "| segment only",
            boot(d.ret - d.mb),
            "| >=10 placebo",
            (d["size"] >= 10).sum(),
            boot((d.ret - d.pl4)[d["size"] >= 10]) if (d["size"] >= 10).sum() > 4 else "",
            "| raw",
            boot(d.ret),
        )
