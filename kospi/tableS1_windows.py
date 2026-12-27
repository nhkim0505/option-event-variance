"""Table S1: maturity cap, placebo matching, 2020, and overlapping events (segments B+C).

For each variant: mean excess k with the one-sided p-value of the month-block bootstrap, and the Mann-Whitney p-value.
"""

import pandas as pd
import table5_eve_variance as E
from common import EVENT_TYPES, mean_tests

KEYS = ["segment", "wd", "gap"]
rows = []


def add(variant, events, placebo, keys=KEYS):
    m = mean_tests(events, placebo, keys)
    m["p_mw"] = [E.compare(events[events.event_type == t], placebo, keys)["p"] for t in m.event_type]
    m["n"] = [(events.event_type == t).sum() for t in m.event_type]
    rows.append(m.assign(variant=variant))


for nmax in (20, 25, 30, 40):
    ev, pl = E.run(nmax_bc=nmax)
    ev, pl = ev[(ev.scheduled == 1) & ev.segment.isin(["B", "C"])], pl[pl.segment.isin(["B", "C"])]
    ev = ev[ev.event_type.isin(EVENT_TYPES)]
    main = ev[ev.overlap == 0]
    add(f"N<={nmax}", main, pl)
    if nmax == 30:
        add("matched on days to first expiry", main, pl, KEYS + ["N_min"])
        add("without 2020", main[main.reaction_day.dt.year != 2020], pl[pl.reaction_day.dt.year != 2020])
        add("with overlapping events", ev, pl)
        eves = pd.to_datetime(pd.Series(sorted(set(E.ec.reaction_day))))
        add("eve is not an event day", main[~main.eve_day.isin(eves)], pl)
res = pd.concat(rows)
res.to_csv("tableS1.csv", index=False)
pd.set_option("display.width", 220)
for c in ("mean", "p_mean", "p_mw", "n"):
    print(c)
    print(res.pivot(index="variant", columns="event_type", values=c)[EVENT_TYPES].round(3).to_string())
