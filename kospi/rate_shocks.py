"""Rate shocks around Bank of Korea decisions and U.S. releases (Section 6.3): event-level data.

Shocks from the eve E to the reaction day R:
  ktbf              three-year KTB futures, settlement price, sign reversed (positive = higher rates)
  ktb3y, ktb1y, msb91   three-year and one-year KTB yields, 91-day monetary stabilization bond
  us_2y, us_3m      U.S. Treasury yields: last U.S. observation before R minus last observation before E
  z                 shock / s.d. of daily changes over the previous 250 trading days
  rs                index return on R / sqrt(a)
Input : eve_events.csv, eve_placebo.csv, k200_index.csv.gz, ktb3_futures.csv.gz, rates_daily.csv
Output: rate_shock_events.csv, rate_shock_size.csv, rate_shock_slope.csv
"""

import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from common import P, load_eves, load_index

rng = np.random.default_rng(23)
K = ["segment", "wd", "gap"]
num = lambda s: pd.to_numeric(s.astype(str).str.replace(",", ""), errors="coerce")
i = load_index()
days = i.index
ret, gap, day = np.log(i.C / i.C.shift()), np.log(i.O / i.C.shift()), np.log(i.C / i.O)
RV = gap**2 + 0.5 * np.log(i.H / i.L) ** 2 - (2 * np.log(2) - 1) * day**2
kt = pd.read_csv(P("ktb3_futures.csv.gz"), dtype=str, encoding="utf-8-sig")
kt = kt[(kt.MKT_NM == "정규") & kt.ISU_NM.str.contains(" F ")].copy()
kt["date"] = pd.to_datetime(kt.BAS_DD)
for c in ("SETL_PRC", "ACC_TRDVOL", "TDD_OPNPRC", "TDD_CLSPRC"):
    kt[c] = num(kt[c])
kt = kt.drop_duplicates(["date", "ISU_CD"])
front = kt.sort_values("ACC_TRDVOL").groupby("date").tail(1).set_index("date").ISU_CD
px = kt.set_index(["date", "ISU_CD"])
S = {}
f = pd.Series(index=days, dtype=float)
fi = f.copy()
for a, b in zip(days[:-1], days[1:]):
    c = front.get(a)
    if c is None:
        continue
    if (b, c) in px.index and (a, c) in px.index:
        f[b] = -(px.loc[(b, c), "SETL_PRC"] - px.loc[(a, c), "SETL_PRC"])
    c2 = front.get(b)
    if c2 is not None:
        fi[b] = -(px.loc[(b, c2), "TDD_CLSPRC"] - px.loc[(b, c2), "TDD_OPNPRC"])
S["ktbf"], S["ktbf_day"] = f, fi
r = pd.read_csv(P("rates_daily.csv"), encoding="utf-8-sig")
r["date"] = pd.to_datetime(r.date.astype(str))
r = r.set_index("date").sort_index()
for c in ("ktb3y", "ktb1y", "msb91"):
    S[c] = r[c].dropna().reindex(days).diff() * 100
for c in ("us_2y", "us_3m"):
    x = r[c].dropna()
    lv = pd.Series([x.iloc[k - 1] if (k := x.index.searchsorted(d)) > 0 else np.nan for d in days], index=days)
    S[c] = lv.diff() * 100
Z = {c: s / s.shift(1).rolling(250, min_periods=100).std() for c, s in S.items()}
E, PL = load_eves()
T = ["BOK", "FOMC", "CPI", "NFP"]
E = E[(E.scheduled == 1) & (E.overlap == 0) & E.event_type.isin(T)].copy()
PL["event_type"] = "placebo"
A = pd.concat([E, PL], ignore_index=True)
prev = pd.Series(days[:-1], index=days[1:])
A = A[A.reaction_day.map(prev) == A.eve_day].copy()
for c in S:
    A[c] = A.reaction_day.map(S[c])
    A["z_" + c] = A.reaction_day.map(Z[c])
for n, s in (("rs", ret), ("gs", gap), ("ds", day)):
    A[n] = A.reaction_day.map(s) / np.sqrt(A.a)
A["y"] = A.reaction_day.map(RV) / A.a - 1
for c in S:
    A["v_" + c] = A["z_" + c] ** 2
VC = ["v_" + c for c in S] + ["y"]
for c in VC:
    lo, hi = A[c].quantile([0.01, 0.99])
    A[c] = A[c].clip(lo, hi)
for c in ["rs", "gs", "ds"] + ["z_" + c for c in S]:
    lo, hi = A[c].quantile([0.005, 0.995])
    A[c] = A[c].clip(lo, hi)


def ci(v):
    v = v.dropna().values
    b = v[rng.integers(0, len(v), (5000, len(v)))].mean(1)
    return v.mean(), *np.quantile(b, [0.025, 0.975])


rows, sl = [], []
for lab, sg in (("2010-2026", "ABC"), ("2019-2026", "BC"), ("2010-2019", "A")):
    B = A[A.segment.isin(list(sg))]
    p = B[B.event_type == "placebo"]
    base = p.groupby(K)[VC].mean()
    for t in T:
        e = B[B.event_type == t].join(base, on=K, rsuffix="_pl")
        for c in VC:
            m, lo, hi = ci(e[c] - e[c + "_pl"])
            rows.append(dict(period=lab, event=t, n=e[c + "_pl"].notna().sum(), var=c, excess=m, lo=lo, hi=hi))
    for t in T + ["placebo"]:
        e = B[B.event_type == t]
        for yv, xs in (("rs", ["ktbf", "ktb3y", "ktb1y", "us_2y", "us_3m"]), ("gs", ["us_2y"]), ("ds", ["ktbf_day"])):
            for x in xs:
                d = e[[yv, "z_" + x]].dropna()
                if len(d) < 20:
                    continue
                m = smf.ols(f"{yv} ~ z_{x}", d).fit(cov_type="HC1")
                c_ = m.conf_int().loc["z_" + x]
                sl.append(
                    dict(
                        period=lab,
                        event=t,
                        dep=yv,
                        shock=x,
                        n=len(d),
                        slope=m.params["z_" + x],
                        lo=c_[0],
                        hi=c_[1],
                        p=m.pvalues["z_" + x],
                        r2=m.rsquared,
                    )
                )
R, L = pd.DataFrame(rows), pd.DataFrame(sl)
R.to_csv("rate_shock_size.csv", index=False)
L.to_csv("rate_shock_slope.csv", index=False)
A.to_csv("rate_shock_events.csv", index=False)
pd.set_option("display.width", 220)
print("[1] Excess variance (normal-day units, relative to placebo days)")
R["s"] = R.apply(lambda q: f"{q.excess:.2f} [{q.lo:.2f}, {q.hi:.2f}]", axis=1)
print(
    R.pivot_table(index=["period", "event", "n"], columns="var", values="s", aggfunc="first")[
        ["v_ktbf", "v_ktbf_day", "v_ktb3y", "v_ktb1y", "v_msb91", "v_us_2y", "v_us_3m", "y"]
    ].to_string()
)
print("\n[2] Index return rs on the rate shock z")
print(L.round(3).to_string(index=False))
