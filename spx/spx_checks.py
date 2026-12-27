"""Further checks (Section S11).

1) Samsung final results as a falsification test: placebo eves in U.S. earnings weeks, dates next to FOMC decisions
2) FOMC decisions by month  3) CI of the premium without placebo days  4) both markets with the same estimator and maturities
5) slopes with type fixed effects  6) one-day variance without a fitted model
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import table9_tableS5 as x
from scipy import stats

p = argparse.ArgumentParser()
p.add_argument("--data", default=str(x.DATA / "spx"))
a = p.parse_args()
say = print
SP, es = x.load_spx(Path(a.data).resolve(), x.DERIVED / "spx_panel.csv.gz")
KO, ek = x.load_kospi()
E, L = SP.build(es)
M = E[~E.overlap]
bt = x.Boot(
    set(E.ym) | set(L.ym) | set(KO.by and [d.strftime("%Y-%m") for d in KO.by if d >= x.START - pd.Timedelta(days=5)])
)


def line(lab, A, Lp=L):
    A = A[A.cell.isin(Lp.cell)]
    m = Lp[Lp.cell.isin(A.cell)]
    b = bt.mean(A, Lp, ["kw", "yw", "yp1w"])
    base = m.groupby("cell")[["kw", "yw", "yp1w"]].mean()
    v = [(A[c] - A.cell.map(base[c])).mean() for c in ("kw", "yw", "yp1w")]
    q = [x.ci(b[:, j]) for j in range(3)]
    z = x.ci(b[:, 0] - b[:, 1])
    say(
        f"{lab}: n={len(A)} placebo={len(m)} median k {A.k.median():.3f}/{m.k.median():.3f} p={stats.mannwhitneyu(A.k, m.k, alternative='greater').pvalue:.4f} | implied {v[0]:.3f} [{q[0][0]:.2f},{q[0][1]:.2f}] realized {v[1]:.3f} [{q[1][0]:.2f},{q[1][1]:.2f}] next day {v[2]:.3f} [{q[2][0]:.2f},{q[2][1]:.2f}] premium {v[0]-v[1]:.3f} [{z[0]:.2f},{z[1]:.2f}]"
    )


fo = set(es[es.event_type == "FOMC"].reaction)
nb = lambda d, h: SP.cal[SP.pos[d] + h] if SP.pos[d] + h < len(SP.cal) else None
S = M[(M.event_type == "SSF") & (M.mixed == 0)]
say("[1] Samsung final results")
say(
    "day of the month",
    S.reaction_day.dt.day.min(),
    S.reaction_day.dt.day.max(),
    "month",
    sorted(S.reaction_day.dt.month.unique()),
)
near = S.reaction_day.map(lambda d: any(nb(d, h) in fo for h in (-1, 1)))
say("dates one day before or after an FOMC decision", int(near.sum()), "/", len(S))
line("ALL", S)
line("without dates next to FOMC", S[~near.values])
season = lambda d: d.month in (1, 4, 7, 10) and d.day >= 20
Ls = L[L.reaction_day.map(season)]
line("placebo eves in earnings weeks", S, Ls)
line("placebo eves in earnings weeks, without dates next to FOMC", S[~near.values], Ls)
kr = set(es[es.event_type.isin(x.KR)].reaction)
Q = Ls[~Ls.reaction_day.isin(kr)]
O = L[~L.reaction_day.map(season)]
line("(reference) days without events in earnings weeks against other placebo eves", Q.assign(event_type="q"), O)
say("\n[2] FOMC decisions by month")
F = M[M.event_type == "FOMC"]
s = F.reaction_day.dt.month.isin([1, 4, 7, 10])
line("January, April, July, October", F[s])
line("other meetings", F[~s])
line("U.S. three, without earnings weeks", M[M.event_type.isin(x.US) & ~M.reaction_day.map(season)])
say("\n[3] Premium without subtracting placebo days (k - y)")
for lab, mk, EE, LL in (("SPX", SP, M, L),) + ((lambda r: (("KOSPI", KO, r[0][~r[0].overlap], r[1]),))(KO.build(ek))):
    for t in x.US + ["all three"]:
        A = EE[EE.event_type.isin(x.US) if t == "all three" else EE.event_type == t]
        d = A.kw - A.yw
        g = d.groupby(A.ym).agg(["sum", "size"]).reindex(bt.m).fillna(0).values
        b = (bt.W @ g[:, 0]) / (bt.W @ g[:, 1])
        q = x.ci(b)
        pl = (LL.kw - LL.yw).mean()
        say(f"{lab} {t}: {d.mean():.3f} [{q[0]:.2f},{q[1]:.2f}]  mean on all placebo days {pl:.3f}")
say("\n[4] Pairs: main-text estimator in both markets, SPX with KOSPI maturities")
kg = {d: sorted(g[g.N <= 30].N.unique()) for d, g in KO.by.items()}
kd = np.array(sorted(kg), dtype="datetime64[ns]")
gr = {
    d: kg[pd.Timestamp(kd[np.searchsorted(kd, np.datetime64(d), side="right") - 1])]
    for d in SP.cal
    if d >= pd.Timestamp("2017-01-03")
}
E2, L2 = SP.build(es[es.event_type.isin(x.US + ["US_ELECTION"])], step=False, grids=gr)
Ek, Lk = KO.build(ek)
Ek = Ek[~Ek.overlap]
for t in x.US + ["all three"]:
    A = E2[~E2.overlap & (E2.event_type.isin(x.US) if t == "all three" else E2.event_type == t)]
    B = Ek[Ek.id.isin(A.id)]
    A = A[A.id.isin(B.id)]
    b1, b2 = bt.mean(A, L2, ["kw", "yw"]), bt.mean(B, Lk, ["kw", "yw"])
    q = x.ci(b2[:, 0] - b1[:, 0])
    r = x.ci(b2[:, 1] - b1[:, 1])
    say(
        f"{t}: n={len(A)} implied SPX {A.x_kw.mean():.3f} KOSPI {B.x_kw.mean():.3f} difference {B.x_kw.mean()-A.x_kw.mean():.3f} [{q[0]:.2f},{q[1]:.2f}] | realized, difference {B.x_yw.mean()-A.x_yw.mean():.3f} [{r[0]:.2f},{r[1]:.2f}]"
    )
say("\n[5] Slopes with type fixed effects: sensitivity")
Pm = (
    M[M.event_type.isin(x.US)]
    .set_index("id")[["event_type", "ym", "x_kw", "x_yw", "reaction_day"]]
    .join(Ek.set_index("id")[["x_kw", "x_yw"]], rsuffix="_k", how="inner")
)
for lab, d in (
    ("ALL", Pm),
    ("without 2022", Pm[Pm.reaction_day.dt.year != 2022]),
    ("without 2020", Pm[Pm.reaction_day.dt.year != 2020]),
    ("without the top 5% of SPX implied", Pm[Pm.x_kw < Pm.x_kw.quantile(0.95)]),
):
    say(
        lab,
        *[
            "%s %.2f (%.2f)" % (n, *x.ols_fe(d, y, z)[:2])
            for n, y, z in (
                ("SPX realized on SPX implied", "x_yw", "x_kw"),
                ("KOSPI implied on SPX implied", "x_kw_k", "x_kw"),
                ("KOSPI realized on SPX implied", "x_yw_k", "x_kw"),
                ("KOSPI realized on KOSPI implied", "x_yw_k", "x_kw_k"),
            )
        ],
        "n=%d" % len(d),
    )
say(
    "\n[6] Comparison without a fitted model: variance of the option that expires on the reaction day against the average daily"
)
say("    variance implied by the following expiries (up to eight trading days), minus one")


def one_day_ratio(day):
    c = SP.by[day]
    c = c[c.N <= 8].sort_values("N")
    if len(c) < 2 or c.N.iloc[0] != 1:
        return np.nan
    first, last = c.iloc[0], c.iloc[-1]
    return first.w / ((last.w - first.w) / (last.N - first.N)) - 1


Q = L.assign(q=L.eve_day.map(one_day_ratio)).dropna(subset=["q"])
for t in x.US:
    A = M[M.event_type == t]
    A = A.assign(q=A.eve_day.map(one_day_ratio)).dropna(subset=["q"])
    m = Q[Q.cell.isin(A.cell)]
    say(
        f"{t}: n={len(A)} placebo={len(m)} median {A.q.median():.2f} against {m.q.median():.2f}, p={stats.mannwhitneyu(A.q, m.q, alternative='greater').pvalue:.1e}"
    )
