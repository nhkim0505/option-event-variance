"""Table S6: rate news and the response of the index (Sections 6.3 and S12).

The benchmark rate is the three-year KTB futures price for Bank of Korea decisions and the two-year Treasury yield for U.S.
releases. Also reported: tests of equal slopes, and the effect of rate volatility before the meeting.
Input : rate_shocks.py, eve_events.csv, eve_placebo.csv, k200_index.csv.gz, rates_daily.csv
Output: tableS6.csv
"""

import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from common import P, load_eves, load_index, realized_variance

K = ["segment", "wd", "gap"]
T = ["BOK", "FOMC", "CPI", "NFP"]
T7 = T + ["SSG", "SSF", "HYX"]
own = {"BOK": "ktbf", "FOMC": "us_2y", "CPI": "us_2y", "NFP": "us_2y"}
num = lambda s: pd.to_numeric(s.astype(str).str.replace(",", ""), errors="coerce")
i = load_index()
ret = np.log(i.C / i.C.shift())
RV = realized_variance(i)
import contextlib
import io

with contextlib.redirect_stdout(io.StringIO()):  # shocks before winsorizing
    import rate_shocks
Z, S = rate_shocks.Z, rate_shocks.S
r = pd.read_csv(P("rates_daily.csv"), encoding="utf-8-sig")
r["date"] = pd.to_datetime(r.date.astype(str))
q = r.set_index("date").ktb1y.dropna().diff()
u = np.log(q.rolling(22).std() / q.rolling(250, min_periods=100).std())
E0, P0 = load_eves()
E0 = E0[(E0.scheduled == 1) & (E0.overlap == 0) & E0.event_type.isin(T7)]
rng = np.random.default_rng(2323)


def ci(v):
    v = np.asarray(v, float)
    v = v[~np.isnan(v)]
    b = v[rng.integers(0, len(v), (10000, len(v)))].mean(1)
    return v.mean(), *np.quantile(b, [0.025, 0.975])


fm = lambda c: "%.2f [%.2f, %.2f]" % c
rows = []
for lab, sg in (("2010-2026", ["A", "B", "C"]), ("2019-2026", ["B", "C"])):
    for clip in (True, False):
        e, p = E0[E0.segment.isin(sg)].copy(), P0[P0.segment.isin(sg)].copy()
        for d in (e, p):
            d["y"] = d.reaction_day.map(RV) / d.a - 1
            d["rs"] = d.reaction_day.map(ret) / np.sqrt(d.a)
            d["u"] = d.eve_day.map(u)
            for s in ("ktbf", "us_2y"):
                d["z_" + s] = d.reaction_day.map(Z[s])
                d["v_" + s] = d["z_" + s] ** 2
        e, p = e.dropna(subset=["y"]), p.dropna(subset=["y"])
        if clip:
            for c in ("k", "y"):
                lo, hi = pd.concat([e[c], p[c]]).quantile([0.01, 0.99])
                e[c] = e[c].clip(lo, hi)
                p[c] = p[c].clip(lo, hi)
            for c in ("rs", "z_ktbf", "z_us_2y", "v_ktbf", "v_us_2y"):
                lo, hi = pd.concat([e[e.event_type.isin(T)][c], p[c]]).quantile([0.01, 0.99])
                e[c] = e[c].clip(lo, hi)
                p[c] = p[c].clip(lo, hi)
        base = p.groupby(K)[["k", "y", "v_ktbf", "v_us_2y"]].mean()
        X = e.join(base, on=K, rsuffix="_pl").dropna(subset=["y_pl"])
        print(f"\n== {lab} winsorized={clip}")
        for t in T:
            d = X[X.event_type == t]
            s = own[t]
            d = d.dropna(subset=["z_" + s])
            big = d["z_" + s].abs() > d["z_" + s].abs().median()
            yx = d.y - d.y_pl
            m = smf.ols(f"rs ~ z_{s}", d).fit(cov_type="HC1")
            c = m.conf_int().loc["z_" + s]
            mk = smf.ols("rs ~ z_ktbf", d).fit(cov_type="HC1")
            ck = mk.conf_int().loc["z_ktbf"]
            R = dict(
                period=lab,
                clip=clip,
                event=t,
                n=len(d),
                n_all=int((X.event_type == t).sum()),
                rate=fm(ci(d["v_" + s] - d["v_" + s + "_pl"])),
                ktb=fm(ci(d.v_ktbf - d.v_ktbf_pl)),
                index=fm(ci(yx)),
                large=fm(ci(yx[big])),
                small=fm(ci(yx[~big])),
                k=fm(ci(d.k - d.k_pl)),
                slope="%.2f [%.2f, %.2f]" % (m.params.iloc[1], *c),
                r2=round(m.rsquared, 3),
                slope_ktb="%.2f [%.2f, %.2f]" % (mk.params.iloc[1], *ck),
                r2_ktb=round(mk.rsquared, 3),
            )
            rows.append(R)
        d = X[X.event_type.isin(["BOK", "FOMC"])].copy()
        d["g"] = (d.event_type == "FOMC").astype(int)
        m = smf.ols("rs ~ z_ktbf*g", d.dropna(subset=["z_ktbf"])).fit(cov_type="HC1")
        print(" equal slopes, KTB futures for both: p = %.4f" % m.pvalues["z_ktbf:g"])
        d["z"] = np.where(d.g == 1, d.z_us_2y, d.z_ktbf)
        m = smf.ols("rs ~ z*g", d.dropna(subset=["z"])).fit(cov_type="HC1")
        print(" equal slopes, own rate: p = %.4f" % m.pvalues["z:g"])
        b = X[X.event_type == "BOK"].dropna(subset=["z_ktbf"])
        f = X[X.event_type == "FOMC"].dropna(subset=["z_us_2y"])
        print(
            " FOMC slope applied to Bank of Korea shocks: KTB futures %.3f, own rate %.3f"
            % (
                np.polyfit(f.z_ktbf, f.rs, 1)[0] ** 2 * (b.z_ktbf**2).mean(),
                np.polyfit(f.z_us_2y, f.rs, 1)[0] ** 2 * (b.z_ktbf**2).mean(),
            )
        )
        g = pd.concat([e[e.event_type == "BOK"].assign(B=1), p.assign(B=0)])
        for dep in ("v_ktbf", "k"):
            m = smf.ols(f"{dep} ~ u*B + C(wd) + C(gap)" + (" + C(segment)"), g.dropna(subset=["u", dep])).fit(
                cov_type="HC1"
            )
            print(
                f" pre-meeting rate volatility on {dep}: placebo {m.params.u:.2f} (p {m.pvalues.u:.4f}), additional for BOK {m.params['u:B']:.2f} (se {m.bse['u:B']:.2f}, p {m.pvalues['u:B']:.4f}) n={int(m.nobs)}"
            )
        for t, s in (("BOK", "ktb3y"), ("FOMC", "us_2y")):
            a, c = e[e.event_type == t].reaction_day.map(S[s]).abs(), p.reaction_day.map(S[s]).abs()
            print(f"  |Δ{s}| {t} {a.mean():.1f}bp, placebo {c.mean():.1f}bp")
R = pd.DataFrame(rows)
R.to_csv("tableS6.csv", index=False)
pd.set_option("display.width", 260)
pd.set_option("display.max_columns", 30)
print(R.to_string(index=False))
