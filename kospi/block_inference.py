"""Dependence over time and multiple testing (Section S5).

Calendar months (or quarters) are resampled with replacement, drawing the events and placebo eves of a block together and
recomputing the placebo cell means in every draw. Statistics: AUC and mean implied excess by event type, premium, predictive
slope, and U.S. minus Bank of Korea. Holm corrections for seven event types are applied to the Mann-Whitney and the
bootstrap p-values.
Input : eve_events.csv, eve_placebo.csv, k200_index.csv.gz
Output: block_inference.csv, holm.csv
"""

import os

import numpy as np
import pandas as pd
from common import load_eves, load_index, realized_variance
from scipy import stats

B = int(os.environ.get("BOOT_B", 2000))
KEYS = ["segment", "wd", "gap"]
US = ["FOMC", "CPI", "NFP"]
TYPES = ["NFP", "SSG", "SSF", "CPI", "FOMC", "HYX", "BOK"]
rng = np.random.default_rng(2026)

i = load_index()
rvh = realized_variance(i)

ev, pl = load_eves()
ev = ev[(ev.scheduled == 1) & (ev.overlap == 0) & ev.event_type.isin(TYPES) & ev.segment.isin(["B", "C"])].copy()
pl = pl[pl.segment.isin(["B", "C"])].copy()
for d in (ev, pl):
    d["y"] = d.reaction_day.map(rvh) / d.a - 1
ev, pl = ev.dropna(subset=["k", "y"]), pl.dropna(subset=["k", "y"])
raw_k_ev, raw_k_pl = ev.k.copy(), pl.k.copy()  # rank statistics use the values before winsorizing, as in Table 5
for c in ("k", "y"):
    lo, hi = pd.concat([ev[c], pl[c]]).quantile([0.01, 0.99])
    ev[c + "w"] = ev[c].clip(lo, hi)
    pl[c + "w"] = pl[c].clip(lo, hi)
ev["k_raw"], pl["k_raw"] = raw_k_ev, raw_k_pl


def blocks(d, freq):
    return d.reaction_day.dt.to_period(freq).astype(str)


def stats_once(e, p):
    """All statistics for one (original or resampled) sample."""
    base = p.groupby(KEYS)[["kw", "yw"]].mean()
    x = e.join(base, on=KEYS, rsuffix="_pl").dropna(subset=["kw_pl"])
    x["kx"] = x.kw - x.kw_pl
    x["yx"] = x.yw - x.yw_pl
    x["prem"] = x.kx - x.yx
    out = {}
    pk = p.set_index(KEYS).index
    for t in TYPES:
        a = e[e.event_type == t]
        m = p[pk.isin(list(a.set_index(KEYS).index))]
        if len(a) > 2 and len(m) > 2:
            out[("auc", t)] = stats.mannwhitneyu(a.k_raw, m.k_raw).statistic / (len(a) * len(m))
        xt = x[x.event_type == t]
        out[("kx", t)] = xt.kx.mean() if len(xt) else np.nan
        out[("prem", t)] = xt.prem.mean() if len(xt) else np.nan
    out[("prem", "ALL")] = x.prem.mean()
    out[("kx", "ALL")] = x.kx.mean()
    xv = x.kx.values
    yv = x.yx.values
    out[("mz_slope", "ALL")] = np.cov(xv, yv)[0, 1] / np.var(xv, ddof=1) if len(x) > 3 else np.nan
    out[("us_minus_bok", "k")] = x[x.event_type.isin(US)].kx.mean() - x[x.event_type == "BOK"].kx.mean()
    out[("us_minus_bok", "y")] = x[x.event_type.isin(US)].yx.mean() - x[x.event_type == "BOK"].yx.mean()
    return out


def boot(freq, B):
    e_b, p_b = blocks(ev, freq), blocks(pl, freq)
    ids = np.array(sorted(set(e_b) | set(p_b)))
    eg = {k: g for k, g in ev.groupby(e_b)}
    pg = {k: g for k, g in pl.groupby(p_b)}
    res = []
    for _ in range(B):
        draw = rng.choice(ids, len(ids), replace=True)
        e = pd.concat([eg[k] for k in draw if k in eg], ignore_index=True)
        p = pd.concat([pg[k] for k in draw if k in pg], ignore_index=True)
        res.append(stats_once(e, p))
    return pd.DataFrame(res), len(ids)


def iid_boot(B):
    """Observation-level bootstrap for comparison."""
    res = []
    for _ in range(B):
        e = ev.sample(frac=1, replace=True, random_state=rng.integers(1 << 31))
        p = pl.sample(frac=1, replace=True, random_state=rng.integers(1 << 31))
        res.append(stats_once(e, p))
    return pd.DataFrame(res)


est = stats_once(ev, pl)
FREQ = {"month": "M", "quarter": "Q"}
draws = {}
for lab, seed in (("iid", 1), ("month", 2), ("quarter", 3)):
    rng = np.random.default_rng(seed)
    draws[lab] = iid_boot(B) if lab == "iid" else boot(FREQ[lab], B)[0]
    print(lab, "drawn", len(draws[lab]), flush=True)
nblk = {lab: len(set(blocks(ev, FREQ[lab])) | set(blocks(pl, FREQ[lab]))) for lab in FREQ}
print(
    "Blocks: %d months, %d quarters / %d events, %d placebo eves / %d draws"
    % (nblk["month"], nblk["quarter"], len(ev), len(pl), B)
)

rows = []
for key, val in est.items():
    r = dict(stat=key[0], group=key[1], estimate=val)
    for lab, D in draws.items():
        s = D[key].dropna()
        r[f"se_{lab}"] = s.std()
        r[f"lo_{lab}"], r[f"hi_{lab}"] = s.quantile(0.025), s.quantile(0.975)
        if key[0] == "auc":
            r[f"p_{lab}"] = (s <= 0.5).mean()  # one-sided: AUC > 0.5
        else:
            r[f"p_{lab}"] = 2 * min((s <= 0).mean(), (s >= 0).mean())
    rows.append(r)
res = pd.DataFrame(rows)
res["se_ratio_month_iid"] = res.se_month / res.se_iid
res.to_csv("block_inference.csv", index=False)


def holm(p):
    p = np.asarray(p, float)
    n = len(p)
    o = np.argsort(p)
    adj = np.empty(n)
    run = 0
    for r_, j in enumerate(o):
        run = max(run, (n - r_) * p[j])
        adj[j] = min(1, run)
    return adj


# Mann-Whitney p as in Table 5
mw = {}
pk = pl.set_index(KEYS).index
for t in TYPES:
    a = ev[ev.event_type == t]
    m = pl[pk.isin(list(a.set_index(KEYS).index))]
    mw[t] = stats.mannwhitneyu(a.k_raw, m.k_raw, alternative="greater").pvalue
h = pd.DataFrame(
    {
        "event_type": TYPES,
        "n": [int((ev.event_type == t).sum()) for t in TYPES],
        "auc": [est[("auc", t)] for t in TYPES],
        "p_mw": [mw[t] for t in TYPES],
    }
)
h["p_mw_holm"] = holm(h.p_mw)
sub = res[res.stat == "auc"].set_index("group")
h["p_auc_block"] = h.event_type.map(sub.p_month)
h["p_auc_block_holm"] = holm(h.p_auc_block.clip(lower=1 / B))
h["p_auc_block_q"] = h.event_type.map(sub.p_quarter)
sk = res[res.stat == "kx"].set_index("group")
h["kx"] = h.event_type.map(sk.estimate)
h["kx_lo_block"] = h.event_type.map(sk.lo_month)
h["kx_hi_block"] = h.event_type.map(sk.hi_month)
h["p_kx_block"] = h.event_type.map(sk.p_month)
h["p_kx_block_holm"] = holm(h.p_kx_block.clip(lower=1 / B))
h.to_csv("holm.csv", index=False)

pd.set_option("display.width", 250)
print("\n[1] Pricing by event type: AUC and p-values")
print(h.round(3).to_string(index=False))
print("\n[2] Main statistics: estimates and 95% CIs (iid, month blocks, quarter blocks), ratio of standard errors")
show = res[
    res.stat.isin(["prem", "mz_slope", "us_minus_bok"]) & res.group.isin(["ALL", "k", "y", "FOMC", "NFP", "CPI", "BOK"])
]
print(
    show[
        [
            "stat",
            "group",
            "estimate",
            "lo_iid",
            "hi_iid",
            "lo_month",
            "hi_month",
            "lo_quarter",
            "hi_quarter",
            "p_month",
            "se_ratio_month_iid",
        ]
    ]
    .round(3)
    .to_string(index=False)
)
print(
    "\nRatio of standard errors (month blocks / iid): median %.2f, range %.2f to %.2f"
    % (res.se_ratio_month_iid.median(), res.se_ratio_month_iid.min(), res.se_ratio_month_iid.max())
)
