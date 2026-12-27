"""Map the event calendar to U.S. trading days (Section S11).

Employment reports and CPI releases (08:30 ET) and FOMC decisions (14:00 ET): the release day, or the next trading day if the
market is closed. Korean events, used as a falsification test: news from the morning of Korean date D reaches the U.S. market
after the close of D-1, so the reaction day is the first U.S. trading day on or after D. eve = previous U.S. trading day.
Input : data/event_calendar.csv, calendar.csv in the folder --data
Output: data/derived/spx_events.csv
"""

import argparse
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "kospi"))
from common import DATA, DERIVED, P  # noqa: E402

p = argparse.ArgumentParser()
p.add_argument("--data", default=str(DATA / "spx"))
a = p.parse_args()
D = Path(a.data).resolve()
ec = pd.read_csv(P("event_calendar.csv"), dtype=str)
cal = sorted(pd.to_datetime(pd.read_csv(D / "calendar.csv").date))
cal = [d for d in cal if d >= pd.Timestamp("2017-01-03")]
S = pd.Series(range(len(cal)), index=cal)
US = {"NFP": "before the open", "CPI": "before the open", "FOMC": "intraday"}
KR = ["BOK", "SSG", "SSF", "HYX"]
ec = ec[ec.event_type.isin(list(US) + KR + ["US_ELECTION"]) & (ec.scheduled == "1")].copy()
ec["ann"] = pd.to_datetime(ec.announce_date_local)
ec = ec[(ec.ann >= "2017-01-04") & (ec.ann <= cal[-1])]
rows = []
for r in ec.itertuples():
    base = r.ann + pd.Timedelta(days=1) if r.event_type == "US_ELECTION" else r.ann  # votes are counted after the close
    i = S.index.searchsorted(base)
    if i == 0 or i >= len(cal):
        continue
    rows.append(
        dict(
            event_type=r.event_type,
            market="US" if r.event_type in US or r.event_type == "US_ELECTION" else "KR",
            announce_date=r.ann.date(),
            us_timing=US.get(r.event_type, "after the close"),
            holiday_shift=int(cal[i] != base),
            spx_eve=cal[i - 1].date(),
            spx_reaction=cal[i].date(),
            kospi_eve=r.eve_day,
            kospi_reaction=r.reaction_day,
            kospi_segment=r.segment,
            kospi_n_types=r.n_types_same_day,
        )
    )
o = pd.DataFrame(rows)
us = o[o.market == "US"].groupby("spx_reaction").event_type.nunique()
o["spx_n_us_types"] = o.spx_reaction.map(us).fillna(0).astype(int)
o = o.sort_values(["announce_date", "event_type"])
o.to_csv(DERIVED / "spx_events.csv", index=False)
print(
    o.groupby("event_type")
    .agg(
        n=("announce_date", "size"),
        first=("announce_date", "min"),
        last=("announce_date", "max"),
        moved=("holiday_shift", "sum"),
        overlaps=("spx_n_us_types", lambda v: (v > 1).sum()),
    )
    .to_string()
)
e = o[o.event_type.isin(list(US))]
assert (pd.to_datetime(e.spx_eve) < pd.to_datetime(e.announce_date)).all()
z = e.dropna(subset=["kospi_eve"])
z = z[pd.to_datetime(z.spx_eve) > pd.to_datetime(z.kospi_eve)]
print(
    f"Releases whose KOSPI eve is earlier than the SPX eve because of a Korean holiday: {len(z)}:",
    z[["event_type", "announce_date", "spx_eve", "kospi_eve", "kospi_reaction"]].astype(str).values.tolist(),
)
print(
    "U.S. events moved because of a holiday:",
    e[e.holiday_shift == 1][["event_type", "announce_date", "spx_reaction"]].astype(str).values.tolist(),
)
