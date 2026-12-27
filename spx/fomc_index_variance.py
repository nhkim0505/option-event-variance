"""FOMC event variance of the two markets in units of index variance (Section 6.7).

Implied and realized excess variance are measured in normal-day units in the paper. Here they are multiplied by the
normal-day variance rate a of the eve in the same market, so that the two markets are compared in squared percent per event.
The month bootstrap draws the same months in both markets and recomputes the placebo means.
Output: fomc_index_variance.csv
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import table9_tableS5 as x

p = argparse.ArgumentParser()
p.add_argument("--data", default=str(x.DATA / "spx"))
args = p.parse_args()
SP, es = x.load_spx(Path(args.data).resolve(), x.DERIVED / "spx_panel.csv.gz")
KO, ek = x.load_kospi()
scheduled = set(ek[ek.scheduled == "1"].id)
S, LS = SP.build(es)
K, LK = KO.build(ek)
S, K = S[~S.overlap & (S.event_type == "FOMC")], K[~K.overlap & K.id.isin(scheduled) & (K.event_type == "FOMC")]
both = sorted(set(S.id) & set(K.id))
S, K = S.set_index("id").loc[both], K.set_index("id").loc[both]
months = sorted(set(S.ym) | set(K.ym) | set(LS.ym) | set(LK.ym))
W = np.random.default_rng(2026).multinomial(len(months), np.ones(len(months)) / len(months), size=10000).astype(float)
W = np.vstack([np.ones(len(months)), W])  # the first row is the original sample
at = {m: j for j, m in enumerate(months)}


def excess(E, L, c):
    """Excess over the matched placebo mean, times a, in squared percent: one row per draw, one column per event."""
    out = np.empty((len(W), len(E)))
    for j, (cell, value, a) in enumerate(zip(E.cell, E[c], E.a)):
        l = L[L.cell == cell]
        w = W[:, l.ym.map(at).values]
        with np.errstate(invalid="ignore", divide="ignore"):
            base = (w @ l[c].values) / w.sum(1)
        out[:, j] = (value - np.where(np.isnan(base), l[c].mean(), base)) * a * 1e4
    return out


w = W[:, S.ym.map(at).values]
rows = []
for name, keep in (("all", np.ones(len(both), bool)), ("without 2026", (S.ym.str[:4] != "2026").values)):
    for c, label in (("kw", "implied"), ("yw", "realized")):
        s, k = excess(S, LS, c), excess(K, LK, c)
        mean = lambda v: (w * v)[:, keep].sum(1) / w[:, keep].sum(1)
        ms, mk = mean(s), mean(k)
        lo, hi = np.nanquantile((mk - ms)[1:], [0.025, 0.975])
        rows.append(dict(sample=name, n=int(keep.sum()), measure=label, spx=ms[0], kospi=mk[0], difference=mk[0] - ms[0], lo=lo, hi=hi,
                         spx_median=np.median(s[0, keep]), kospi_median=np.median(k[0, keep]),
                         median_ratio_of_a=np.median((K.a.values / S.a.values)[keep])))  # fmt: skip
R = pd.DataFrame(rows)
R.to_csv(x.RESULTS / "fomc_index_variance.csv", index=False)
pd.set_option("display.width", 200)
print(R.round(3).to_string(index=False))
