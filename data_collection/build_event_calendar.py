"""Map the announcement dates in data/event_calendar_raw.csv to KRX trading days (data/event_calendar.csv).

- reaction_day: first trading day on which the news can enter prices. News before or during the session is
  assigned to the same day (or the next trading day if the market is closed), news after the close or on a
  holiday to the next trading day
- eve_day: trading day before reaction_day; its closing prices give the pre-event estimate
- segment: A monthly expiries only (to 2019-09-20), B with Thursday weeklies (from 2019-09-23), C with Monday
  weeklies (from 2023-07-31)
- same_day_types, n_types_same_day: other event types with the same reaction day
If data/earnings_dart.csv exists, it replaces the earnings rows of the raw file.
"""

import csv
import glob
import gzip
import os
import sys
from bisect import bisect_left, bisect_right

HERE = os.path.dirname(os.path.abspath(__file__))
os.chdir(os.path.join(os.path.dirname(HERE), "data"))


def trading_days():
    days = set()
    p = os.path.join("processed", "k200_index.csv.gz")
    if os.path.exists(p):
        with gzip.open(p, "rt", encoding="utf-8-sig") as f:
            for r in csv.DictReader(f):
                days.add(r["BAS_DD"])
    for fn in glob.glob(os.path.join("raw", "index", "*.csv.gz")):
        days.add(os.path.basename(fn)[:8])
    days = sorted(f"{d[:4]}-{d[4:6]}-{d[6:8]}" for d in days if d.isdigit() and len(d) == 8)
    if not days:
        sys.exit("No trading days found. Run combine_krx.py first.")
    return days


def load_raw():
    with open("event_calendar_raw.csv", encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f))
    if os.path.exists("earnings_dart.csv"):
        with open("earnings_dart.csv", encoding="utf-8-sig") as f:
            dart = list(csv.DictReader(f))
        rows = [r for r in rows if r["event_type"] not in ("SSG", "HYX", "SSF")]
        for d in dart:
            t = {"samsung_guidance": "SSG", "samsung_final": "SSF", "hynix": "HYX"}[d["kind"]]
            name = {
                "SSG": "Samsung Electronics earnings guidance",
                "SSF": "Samsung Electronics final results",
                "HYX": "SK hynix earnings release",
            }[t]
            dd = f"{d['rcept_dt'][:4]}-{d['rcept_dt'][4:6]}-{d['rcept_dt'][6:]}"
            rows.append(
                dict(
                    event_type=t,
                    event_name=name,
                    announce_date_local=dd,
                    announce_tz="Asia/Seoul",
                    announce_time_local="before the open or morning session",
                    info_date_kst=dd,
                    timing="before the Korean open",
                    scheduled="1",
                    source=f"DART {d['rcept_no']} {d['report_nm']}",
                    note="",
                )
            )
        print(f"Earnings rows replaced by {len(dart)} DART filings.")
    return rows


def main():
    days = trading_days()
    dset = set(days)
    lo, hi = days[0], days[-1]
    rows = load_raw()
    for r in rows:
        info, tm = r["info_date_kst"], r["timing"]
        r["reaction_day"] = r["eve_day"] = r["segment"] = ""
        r["check"] = ""
        if r["event_type"] == "KR_ELECTION" and info in dset:
            r["check"] = "election day is a trading day: check the date"
        if info < lo or info > hi:
            r["check"] = (r["check"] + " " if r["check"] else "") + "outside the range of trading days"
            continue
        after = ("after the Korean close" in tm) or ("holiday" in tm)
        i = bisect_right(days, info) if after else bisect_left(days, info)
        if i >= len(days) or i == 0:
            r["check"] = "reaction day or eve outside the range of trading days"
            continue
        r["reaction_day"], r["eve_day"] = days[i], days[i - 1]
        rd = days[i]
        r["segment"] = "A" if rd < "2019-09-23" else ("B" if rd < "2023-07-31" else "C")
    by = {}
    for r in rows:
        if r["reaction_day"]:
            by.setdefault(r["reaction_day"], set()).add(r["event_type"])
    for r in rows:
        s = sorted(by.get(r["reaction_day"], set()) - {r["event_type"]})
        r["same_day_types"] = "|".join(s)
        r["n_types_same_day"] = str(len(s) + 1) if r["reaction_day"] else ""
    rows.sort(key=lambda r: (r["reaction_day"] or r["info_date_kst"], r["event_type"]))
    cols = [
        "event_type",
        "event_name",
        "scheduled",
        "announce_date_local",
        "announce_tz",
        "announce_time_local",
        "info_date_kst",
        "timing",
        "eve_day",
        "reaction_day",
        "segment",
        "n_types_same_day",
        "same_day_types",
        "source",
        "note",
    ]
    with open("event_calendar.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)
    ok = [r for r in rows if r["reaction_day"]]
    print(f"Trading days {lo} ~ {hi} ({len(days)} days), {len(rows)} events, with a reaction day: {len(ok)}")
    cnt = {}
    for r in ok:
        cnt.setdefault(r["event_type"], {}).setdefault(r["segment"], 0)
        cnt[r["event_type"]][r["segment"]] += 1
    print("Events by type and segment:")
    for t, c in sorted(cnt.items()):
        print(f"  {t}: A {c.get('A', 0)} / B {c.get('B', 0)} / C {c.get('C', 0)}")
    print(
        "Rows that share the reaction day with another type:", sum(1 for r in ok if int(r["n_types_same_day"]) > 1), ""
    )
    warn = [r for r in rows if r["check"] and "outside the range" not in r["check"]]
    for r in warn:
        print("  check:", r["event_type"], r["info_date_kst"], r["check"])
    print("Saved: event_calendar.csv")


if __name__ == "__main__":
    main()
