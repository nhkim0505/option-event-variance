"""Event variance on the eve of scheduled events (Section 6.1, Table 5).

On each eve, w(N) = a*N + e is fitted by least squares to all expiries with N <= 30 trading days
(N <= 45 in segment A), and k = e/a. Events are compared with placebo eves matched on segment, weekday, and the
calendar gap to the next trading day: difference in means (month-block bootstrap) and one-sided Mann-Whitney test. A placebo eve is a trading day whose next
trading day is not within one trading day of any event.
Input : panel_atm.csv.gz, event_calendar.csv, k200_index.csv.gz
Output: eve_events.csv, eve_placebo.csv (one row per event or placebo eve), table5.csv
"""

import numpy as np
import pandas as pd
from common import EVENT_TYPES, P, fit_line, load_panel, mean_tests
from scipy import stats

TYPES = ["BOK", "FOMC", "CPI", "NFP", "SSG", "SSF", "HYX", "KR_ELECTION", "US_ELECTION"]

panel = load_panel()
by_date = {d: g for d, g in panel.groupby("date")}
idx = pd.read_csv(P("k200_index.csv.gz"), dtype=str)
idx = idx[idx.IDX_NM == "코스피 200"]
cal = sorted(pd.to_datetime(idx.BAS_DD.unique()))
nxt = {cal[i]: cal[i + 1] for i in range(len(cal) - 1)}
pos = {d: i for i, d in enumerate(cal)}


def seg(d):
    return "A" if d < pd.Timestamp("2019-09-23") else ("B" if d < pd.Timestamp("2023-07-31") else "C")


def fit(d, nmax):
    g = by_date.get(d)
    if g is None:
        return None
    g = g[g.N <= nmax]
    if g.N.nunique() < 2:
        return None
    a, e = fit_line(g.N, g.w)
    if a <= 0:
        return None
    return dict(a=a, e=e, k=e / a, n_exp=len(g), N_min=int(g.N.min()))


ec = pd.read_csv(P("event_calendar.csv"), dtype=str)
ec = ec[ec.reaction_day.notna()].copy()
for c in ("reaction_day", "eve_day"):
    ec[c] = pd.to_datetime(ec[c])
ec["n_types_same_day"] = ec.n_types_same_day.astype(int)
near = set()
for s in ec.reaction_day:
    i = pos[s]
    near.update(cal[max(0, i - 1) : i + 2])


def run(nmax_bc=30, nmax_a=45):
    ev = []
    for _, r in ec.iterrows():
        sg = seg(r.reaction_day)
        f = fit(r.eve_day, nmax_a if sg == "A" else nmax_bc)
        if f is None:
            continue
        ev.append(
            dict(
                event_type=r.event_type,
                scheduled=int(r.scheduled),
                reaction_day=r.reaction_day,
                eve_day=r.eve_day,
                segment=sg,
                overlap=int(r.n_types_same_day > 1),
                **f
            )
        )
    ev = pd.DataFrame(ev)
    pl = []
    for d in cal[:-1]:
        s = nxt[d]
        if s in near:
            continue
        sg = seg(s)
        f = fit(d, nmax_a if sg == "A" else nmax_bc)
        if f is None:
            continue
        pl.append(dict(reaction_day=s, eve_day=d, segment=sg, **f))
    pl = pd.DataFrame(pl)
    for df_ in (ev, pl):
        df_["wd"] = df_.eve_day.dt.weekday
        df_["gap"] = (df_.reaction_day - df_.eve_day).dt.days
    return ev, pl


def compare(a, pl, keys=("segment", "wd", "gap")):
    keys = list(keys)
    m = pl[pl.set_index(keys).index.isin(list(a.set_index(keys).index))]
    if len(a) < 3 or len(m) < 3:
        return dict(
            n=len(a),
            k_med=a.k.median() if len(a) else np.nan,
            k_pos=(a.k > 0).mean() if len(a) else np.nan,
            n_pl=len(m),
            k_med_pl=m.k.median() if len(m) else np.nan,
            k_pos_pl=(m.k > 0).mean() if len(m) else np.nan,
            p=np.nan,
        )
    p = stats.mannwhitneyu(a.k, m.k, alternative="greater").pvalue
    return dict(
        n=len(a),
        k_med=a.k.median(),
        k_pos=(a.k > 0).mean(),
        n_pl=len(m),
        k_med_pl=m.k.median(),
        k_pos_pl=(m.k > 0).mean(),
        p=p,
    )


if __name__ == "__main__":
    ev, pl = run()
    ev.to_csv("eve_events.csv", index=False)
    pl.to_csv("eve_placebo.csv", index=False)
    out = []
    main = ev[(ev.scheduled == 1) & (ev.overlap == 0)]
    for t in TYPES:
        for sgs, lab in ((["A"], "A"), (["B"], "B"), (["C"], "C"), (["B", "C"], "B+C")):
            a = main[(main.event_type == t) & main.segment.isin(sgs)]
            out.append(dict(event_type=t, segment=lab, **compare(a, pl)))
    res = pd.DataFrame(out)
    tested = main[main.event_type.isin(EVENT_TYPES)]
    means = []
    for sgs, lab in ((["A"], "A"), (["B"], "B"), (["C"], "C"), (["B", "C"], "B+C")):
        m = mean_tests(tested[tested.segment.isin(sgs)], pl[pl.segment.isin(sgs)], ["segment", "wd", "gap"])
        means.append(m.assign(segment=lab))
    res = res.merge(pd.concat(means), on=["event_type", "segment"], how="left")
    res.to_csv("table5.csv", index=False)
    pd.set_option("display.width", 200)
    print("Placebo eves by segment:", pl.segment.value_counts().to_dict())
    print(res.round(3).to_string(index=False))
    u = ev[ev.scheduled == 0]
    print("\nUnscheduled events:")
    print(u[["event_type", "reaction_day", "segment", "k", "n_exp"]].round(3).to_string(index=False))
