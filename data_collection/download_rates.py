"""Download interest rates into data/processed/rates_daily.csv (percent).

1) Bank of Korea ECOS, daily market rates: 91-day CD, 91-day monetary stabilization bond, one-year and
   three-year Korea Treasury Bonds, KOFR. A free key (https://ecos.bok.or.kr/api) goes in data/keys/ecos_key.txt.
2) U.S. Treasury par yield curve: two years (us_2y) and three months (us_3m). No key needed. If DGS2.csv and
   DGS3MO.csv from FRED are in data/raw, they are used instead.
"""

import csv
import io
import json
import os
import sys
import time
import urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
os.chdir(os.path.join(os.path.dirname(HERE), "data"))
START, END = "20100101", time.strftime("%Y%m%d")
ECOS = "https://ecos.bok.or.kr/api"
TABLE = "817Y002"  # daily market rates; looked up by name if the code has changed
WANT = {  # column name: text to find in the item name
    "cd91": "CD(91일)",
    "msb91": "통안증권(91일)",
    "ktb1y": "국고채(1년)",
    "ktb3y": "국고채(3년)",
    "kofr": "KOFR",
}


def get(url):
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(req, timeout=60) as r:
        return r.read().decode("utf-8")


def ecos_json(path):
    js = json.loads(get(f"{ECOS}/{path}"))
    if "RESULT" in js:
        return None, js["RESULT"].get("MESSAGE", "")
    return js, ""


def find_table(key):
    js, msg = ecos_json(f"StatisticTableList/{key}/json/kr/1/10000")
    if js is None:
        sys.exit("ECOS error: " + msg)
    for r in js["StatisticTableList"]["row"]:
        if r.get("STAT_NAME", "").replace(" ", "").endswith("시장금리(일별)") and r.get("CYCLE") == "D":
            return r["STAT_CODE"]
    sys.exit("The daily market rate table was not found in ECOS.")


def ecos_series(key):
    table = TABLE
    js, msg = ecos_json(f"StatisticItemList/{key}/json/kr/1/1000/{table}")
    if js is None:
        table = find_table(key)
        js, msg = ecos_json(f"StatisticItemList/{key}/json/kr/1/1000/{table}")
        if js is None:
            sys.exit("ECOS error: " + msg)
    items = js["StatisticItemList"]["row"]
    out = {}
    for col, word in WANT.items():
        hit = [it for it in items if word.replace(" ", "") in it.get("ITEM_NAME", "").replace(" ", "")]
        if not hit:
            print(f"  ECOS: '{word}' is not in table {table}, skipped.")
            continue
        it = hit[0]
        data, msg = ecos_json(f"StatisticSearch/{key}/json/kr/1/100000/{table}/D/{START}/{END}/{it['ITEM_CODE']}")
        if data is None:
            print(f"  ECOS: {word} failed ({msg})")
            continue
        rows = data["StatisticSearch"]["row"]
        out[col] = {r["TIME"]: r["DATA_VALUE"] for r in rows}
        print(f"  ECOS {word} ({it['ITEM_CODE']}): {len(rows)} days")
        time.sleep(0.3)
    return out


TREASURY = (
    "https://home.treasury.gov/resource-center/data-chart-center/interest-rates/daily-treasury-rates.csv/"
    "{y}/all?type=daily_treasury_yield_curve&field_tdr_date_value={y}&page&_format=csv"
)
US_COLS = {"us_2y": ("2 Yr", "DGS2"), "us_3m": ("3 Mo", "DGS3MO")}


def read_fred_file(path):
    rd = csv.reader(io.StringIO(open(path, encoding="utf-8-sig").read()))
    next(rd)
    return {d.replace("-", ""): v for d, v in rd if len(d) == 10 and d >= "2010-01-01" and v not in (".", "")}


def us_series():
    out = {c: {} for c in US_COLS}
    for col, (_, fred_id) in US_COLS.items():
        if os.path.exists(os.path.join("raw", fred_id + ".csv")):
            out[col] = read_fred_file(os.path.join("raw", fred_id + ".csv"))
            print(f"  U.S. {col}: using {fred_id}.csv ({len(out[col])} days)")
    need = [c for c in US_COLS if not out[c]]
    if need:
        for y in range(2010, int(END[:4]) + 1):
            text = None
            for attempt in range(3):
                try:
                    req = urllib.request.Request(
                        TREASURY.format(y=y), headers={"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64)"}
                    )
                    with urllib.request.urlopen(req, timeout=120) as r:
                        text = r.read().decode("utf-8-sig")
                    break
                except Exception as e:
                    print(f"  U.S. Treasury {y}, attempt {attempt + 1} failed: {e!r}")
                    time.sleep(5)
            if text is None:
                continue
            for row in csv.DictReader(io.StringIO(text)):
                m, d, yy = row["Date"].split("/")
                key = f"{yy}{m}{d}"
                for c in need:
                    v = (row.get(US_COLS[c][0]) or "").strip()
                    if v:
                        out[c][key] = v
            time.sleep(0.3)
        for c in need:
            print(f"  U.S. Treasury {US_COLS[c][0]} ({c}): {len(out[c])} days")
    return {c: v for c, v in out.items() if v}


def main():
    series = {}
    if os.path.exists(os.path.join("keys", "ecos_key.txt")):
        key = open(os.path.join("keys", "ecos_key.txt"), encoding="utf-8-sig").read().strip()
        series.update(ecos_series(key))
    else:
        print("No ecos_key.txt, Korean rates skipped.")
    series.update(us_series())
    if not series:
        sys.exit("No data.")
    dates = sorted({d for s in series.values() for d in s})
    os.makedirs("processed", exist_ok=True)
    cols = list(series)
    with open(os.path.join("processed", "rates_daily.csv"), "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(["date"] + cols)
        for d in dates:
            w.writerow([d] + [series[c].get(d, "") for c in cols])
    print(f"Saved: rates_daily.csv ({len(dates)} days, columns: {', '.join(cols)}, percent)")


if __name__ == "__main__":
    main()
