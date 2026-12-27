"""Event counts by segment (Table 2) and descriptive statistics of the panel (Section 4.2).

Input : event_calendar.csv, panel_atm.csv.gz, k200_index.csv.gz
Output: table2.csv
"""

import pandas as pd
from common import P, load_index, load_panel

calendar = pd.read_csv(P("event_calendar.csv"), dtype=str)
scheduled = calendar[(calendar.scheduled == "1") & calendar.reaction_day.notna()]
order = ["BOK", "FOMC", "CPI", "NFP", "SSG", "SSF", "HYX", "KR_ELECTION", "US_ELECTION"]
table = pd.crosstab(scheduled.event_type, scheduled.segment).reindex(order)
table.to_csv("table2.csv")
print("events: %d, scheduled with a reaction day: %d" % (len(calendar), len(scheduled)))
print(table.to_string())

panel = load_panel()
index = load_index()
print("\ntrading days: %d, %s to %s" % (len(index), index.index[0].date(), index.index[-1].date()))
print(
    "date-expiry observations: %d, median at-the-money volatility: %.1f%%" % (len(panel), 100 * panel.atm_iv.median())
)
print("mean ratio of the forward to the index close: %.3f" % (panel.F / panel.date.map(index.C)).mean())
count = panel[panel.N <= 30].groupby("date").size()
segment = pd.cut(
    count.index, pd.to_datetime(["1990-01-01", "2019-09-22", "2023-07-30", "2100-01-01"]), labels=list("ABC")
)
print(
    "mean number of expiries within 30 trading days:", count.groupby(segment, observed=True).mean().round(1).to_dict()
)
