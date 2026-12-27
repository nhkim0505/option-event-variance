"""U.S. releases versus Bank of Korea decisions, and Bank of Korea decisions by outcome (Sections 6.3 and S12).

1) Pooled regression of k and y on dummies for U.S. releases, Bank of Korea decisions, and earnings, with volatility
   controls, fixed effects, and month-clustered s.e.; Wald test of U.S. = Bank of Korea
2) Bank of Korea decisions: hikes, holds, and cuts; surprises measured by three-year KTB futures; overnight and
   intraday realized variance
Input : eve_events.csv, eve_placebo.csv, panel_atm.csv.gz, k200_index.csv.gz, ktb3_futures.csv.gz
Output: us_vs_bok.csv, bok_decisions.csv, bok_decision_events.csv
"""

import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from common import P, load_eves, load_index, load_panel

KEYS = ["segment", "wd", "gap"]
US = ["FOMC", "CPI", "NFP"]
EARN = ["SSG", "SSF", "HYX"]
TYPES = US + ["BOK"] + EARN
# Bank of Korea base rate changes by effective date (Bank of Korea website). The change effective 2020-03-17 was decided on 2020-03-16
CHANGES = {
    "2010-07-09": 2.25,
    "2010-11-16": 2.50,
    "2011-01-13": 2.75,
    "2011-03-10": 3.00,
    "2011-06-10": 3.25,
    "2012-07-12": 3.00,
    "2012-10-11": 2.75,
    "2013-05-09": 2.50,
    "2014-08-14": 2.25,
    "2014-10-15": 2.00,
    "2015-03-12": 1.75,
    "2015-06-11": 1.50,
    "2016-06-09": 1.25,
    "2017-11-30": 1.50,
    "2018-11-30": 1.75,
    "2019-07-18": 1.50,
    "2019-10-16": 1.25,
    "2020-03-17": 0.75,
    "2020-05-28": 0.50,
    "2021-08-26": 0.75,
    "2021-11-25": 1.00,
    "2022-01-14": 1.25,
    "2022-04-14": 1.50,
    "2022-05-26": 1.75,
    "2022-07-13": 2.25,
    "2022-08-25": 2.50,
    "2022-10-12": 3.00,
    "2022-11-24": 3.25,
    "2023-01-13": 3.50,
    "2024-10-11": 3.25,
    "2024-11-28": 3.00,
    "2025-02-25": 2.75,
    "2025-05-29": 2.50,
    "2026-07-16": 2.75,
    "2026-08-27": 3.00,
    "2026-11-26": 3.25,
}
RATE_KNOWN_UNTIL = "2026-12-20"  #

# ---------- data ----------
i = load_index()
gap2 = np.log(i.O / i.C.shift()) ** 2
gk = 0.5 * np.log(i.H / i.L) ** 2 - (2 * np.log(2) - 1) * np.log(i.C / i.O) ** 2
r2 = np.log(i.C / i.C.shift()) ** 2
ret = np.log(i.C / i.C.shift())
rv5 = (ret**2).rolling(5).mean() * 252
rv22 = (ret**2).rolling(22).mean() * 252

panel = load_panel()
panel["cd"] = panel.tau * 365


def iv30(g):
    g = g.sort_values("cd")
    lo, hi = g[g.cd <= 30], g[g.cd >= 30]
    if len(lo) and len(hi):
        a, b = lo.iloc[-1], hi.iloc[0]
        w = a.w if b.cd == a.cd else a.w + (b.w - a.w) * (30 - a.cd) / (b.cd - a.cd)
    else:
        r = g.iloc[(g.cd - 30).abs().argmin()]
        w = r.w * 30 / r.cd
    return np.sqrt(w / (30 / 365))


iv = panel.groupby("date").apply(iv30, include_groups=False)

ev, pl = load_eves()
ev = ev[(ev.scheduled == 1) & (ev.overlap == 0) & ev.event_type.isin(TYPES)].copy()
for d in (ev, pl):
    d["y"] = (d.reaction_day.map(gap2) + d.reaction_day.map(gk)) / d.a - 1
    d["y_r2"] = d.reaction_day.map(r2) / d.a - 1
    d["g_gap"] = d.reaction_day.map(gap2) / d.a
    d["g_gk"] = d.reaction_day.map(gk) / d.a
    d["liv30"] = np.log(d.eve_day.map(iv))
    d["lrv5"] = np.log(d.eve_day.map(rv5))
    d["lrv22"] = np.log(d.eve_day.map(rv22))
    d["ym"] = d.reaction_day.dt.strftime("%Y%m")
ev = ev.dropna(subset=["y", "liv30", "lrv5", "lrv22"])
pl = pl.dropna(subset=["y", "liv30", "lrv5", "lrv22"])
for c in ("k", "y", "y_r2", "g_gap", "g_gk"):
    lo, hi = pd.concat([ev[c], pl[c]]).quantile([0.01, 0.99])
    ev[c] = ev[c].clip(lo, hi)
    pl[c] = pl[c].clip(lo, hi)
rng = np.random.default_rng(0)


def boot(x, n=10000):
    x = np.asarray(x)
    b = np.array([rng.choice(x, len(x)).mean() for _ in range(n)])
    return x.mean(), np.quantile(b, 0.025), np.quantile(b, 0.975)


# ---------- 1) U.S. releases versus Bank of Korea decisions ----------
def grp(t):
    return "US" if t in US else ("BOK" if t == "BOK" else "EARN")


out7 = []
for sgs, lab in ((["B", "C"], "B+C"), (["A"], "A"), (["A", "B", "C"], "ALL")):
    df = pd.concat(
        [ev[ev.segment.isin(sgs)].assign(g=lambda x: x.event_type.map(grp)), pl[pl.segment.isin(sgs)].assign(g="PL")],
        ignore_index=True,
    )
    for g in ("US", "BOK", "EARN"):
        df[g] = (df.g == g).astype(int)
    fe = "C(wd) + C(gap) + C(N_min)" + (" + C(segment)" if len(sgs) > 1 else "")
    for dep in ("k", "y"):
        m = smf.ols(f"{dep} ~ US + BOK + EARN + liv30 + lrv5 + lrv22 + {fe}", df).fit(
            cov_type="cluster", cov_kwds={"groups": pd.factorize(df.ym)[0]}
        )
        w = m.t_test("US - BOK = 0")
        out7.append(
            dict(
                segment=lab,
                dep=dep,
                n_us=int(df.US.sum()),
                n_bok=int(df.BOK.sum()),
                coef_us=m.params["US"],
                p_us=m.pvalues["US"],
                coef_bok=m.params["BOK"],
                p_bok=m.pvalues["BOK"],
                coef_earn=m.params["EARN"],
                p_earn=m.pvalues["EARN"],
                us_minus_bok=float(np.squeeze(w.effect)),
                p_us_eq_bok=float(np.squeeze(w.pvalue)),
            )
        )
e7 = pd.DataFrame(out7)
e7.to_csv("us_vs_bok.csv", index=False)

# ---------- 2) Bank of Korea decisions ----------
ch = {pd.Timestamp(k): v for k, v in CHANGES.items()}
dates = sorted(ch)


def rate_on(d):
    prev = [x for x in dates if x <= d]
    return ch[prev[-1]] if prev else 2.00  # 2.00% from 2009-02-12 to 2010-07-08


bok = ev[ev.event_type == "BOK"].copy()
# the meeting day is the reaction day; decision = rate on the reaction day minus rate on the eve
bok["rate_before"] = bok.eve_day.map(rate_on)
bok["rate_after"] = bok.reaction_day.map(rate_on)
bok["decision"] = np.select(
    [bok.rate_after > bok.rate_before, bok.rate_after < bok.rate_before], ["hike", "cut"], "hold"
)
bok.loc[bok.reaction_day > pd.Timestamp(RATE_KNOWN_UNTIL), "decision"] = "n/a"

kt = pd.read_csv(P("ktb3_futures.csv.gz"), dtype=str)
kt = kt[(kt.MKT_NM == "정규") & kt.ISU_NM.str.contains(" F ")].copy()
kt["date"] = pd.to_datetime(kt.BAS_DD)
for c in ("SETL_PRC", "ACC_TRDVOL"):
    kt[c] = pd.to_numeric(kt[c].str.replace(",", ""), errors="coerce")
front = kt.sort_values("ACC_TRDVOL").groupby("date").tail(1).set_index("date").ISU_CD
px = kt.set_index(["date", "ISU_CD"]).SETL_PRC


def dktb(eve, react):
    c = front.get(eve)
    if c is None:
        return np.nan
    a, b = px.get((eve, c)), px.get((react, c))
    return (b - a) if (a is not None and b is not None) else np.nan


for d in (bok, pl):
    d["dktb"] = [dktb(a, b) for a, b in zip(d.eve_day, d.reaction_day)]
    d["adktb"] = d.dktb.abs()
pl_all = pl.copy()
base = pl_all.groupby(KEYS)[["k", "y", "g_gap", "g_gk", "adktb"]].mean()
bok = bok.join(base, on=KEYS, rsuffix="_pl")
for c in ("k", "y", "g_gap", "g_gk", "adktb"):
    bok[c + "_x"] = bok[c] - bok[c + "_pl"]
q = bok.adktb.quantile([1 / 3, 2 / 3]).values
bok["surprise"] = np.select([bok.adktb <= q[0], bok.adktb <= q[1]], ["small", "medium"], "large")
bok.to_csv("bok_decision_events.csv", index=False)

rows = []
for lab, d in (
    [("ALL", bok)]
    + [(f"decision: {x}", bok[bok.decision == x]) for x in ("hike", "hold", "cut")]
    + [(f"surprise: {x}", bok[bok.surprise == x]) for x in ("small", "medium", "large")]
    + [(f"segment: {x}", bok[bok.segment.isin(list(x.replace("+", "")))]) for x in ("A", "B+C")]
):
    d = d.dropna(subset=["k_x"])
    if len(d) < 5:
        continue
    r = dict(group=lab, n=len(d))
    for c, nm in (
        ("k_x", "implied_k"),
        ("y_x", "realized"),
        ("g_gap_x", "overnight_gap"),
        ("g_gk_x", "intraday_gk"),
        ("adktb_x", "ktb3_abs_move"),
    ):
        mu, lo, hi = boot(d[c].dropna(), 5000)
        r[nm] = mu
        r[nm + "_lo"] = lo
        r[nm + "_hi"] = hi
    rows.append(r)
e8 = pd.DataFrame(rows)
f = smf.ols("y_x ~ adktb_x", bok.dropna(subset=["y_x", "adktb_x"])).fit(cov_type="HC1")
e8.to_csv("bok_decisions.csv", index=False)

pd.set_option("display.width", 250)
print("[1] U.S. releases versus Bank of Korea decisions")
print(e7.round(3).to_string(index=False))
print("\n[2] Bank of Korea decisions (excess over placebo days, normal-day units)")
print(bok.decision.value_counts().to_dict(), "surprise cutoffs", np.round(q, 3))
print(e8.round(3).to_string(index=False))
print(
    "realized excess on |KTB futures move| excess: slope %.2f (s.e. %.2f, p %.3f)"
    % (f.params["adktb_x"], f.bse["adktb_x"], f.pvalues["adktb_x"])
)
