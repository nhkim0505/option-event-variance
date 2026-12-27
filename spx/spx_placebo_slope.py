"""Slope of realized on implied excess variance for S&P 500 events and placebo days (Section S11)."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import table9_tableS5 as x

p = argparse.ArgumentParser()
p.add_argument("--data", default=str(x.DATA / "spx"))
a = p.parse_args()
say = print
SP, es = x.load_spx(Path(a.data).resolve(), x.DERIVED / "spx_panel.csv.gz")
E, L = SP.build(es[es.event_type.isin(x.US + ["US_ELECTION"])])
M = E[~E.overlap & E.event_type.isin(x.US)].copy()
L = L.copy()
b = L.groupby("cell")[["kw", "yw"]].mean()
for c in b:
    L["x_" + c] = L[c] - L.cell.map(b[c])
L = L[L.cell.isin(M.cell)]


def sl(d):
    X = d.x_kw - d.x_kw.mean()
    return (X * d.x_yw).sum() / (X * X).sum()


rng = np.random.default_rng(1)
ms = sorted(set(M.ym) | set(L.ym))
ge = {m: g for m, g in M.groupby("ym")}
gl = {m: g for m, g in L.groupby("ym")}
B = []
for _ in range(2000):
    d = rng.choice(ms, len(ms))
    e = pd.concat([ge[m] for m in d if m in ge])
    l = pd.concat([gl[m] for m in d if m in gl])
    B.append((sl(e), sl(l)))
B = np.array(B)
say(
    "SPX slope: events %.2f [%.2f, %.2f], placebo %.2f [%.2f, %.2f], difference %.2f [%.2f, %.2f], n=%d/%d"
    % (
        sl(M),
        *np.quantile(B[:, 0], [0.025, 0.975]),
        sl(L),
        *np.quantile(B[:, 1], [0.025, 0.975]),
        sl(M) - sl(L),
        *np.quantile(B[:, 0] - B[:, 1], [0.025, 0.975]),
        len(M),
        len(L),
    )
)
for t in x.US:
    say(t, "SPX slope for events %.2f" % sl(M[M.event_type == t]), "n", (M.event_type == t).sum())
say(
    "SPX placebo eves: share k>0 %.2f, mean k %.3f; events: share k>0 %.2f"
    % ((L.k > 0).mean(), L.kw.mean(), (M.k > 0).mean())
)
g = SP.by
n = pd.Series({d: (q.N <= 30).sum() for d, q in g.items()})
say(
    "mean number of expiries with N<=30: S1 %.1f, S2 %.1f"
    % (n[(n.index >= x.START) & (n.index < "2022-05-11")].mean(), n[n.index >= "2022-05-11"].mean())
)
