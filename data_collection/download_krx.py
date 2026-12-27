"""Download daily KOSPI 200 option, futures, index, and stock data from the KRX Open API.

Standard library only (Python 3.8+).

Usage
  python download_krx.py --test                          check the connection with one day
  python download_krx.py --start 20100104 --end 20261218
  python download_krx.py --apis stock --start 20100104   stock prices (needs a separate service approval)

The API key is read from data/keys/krx_key.txt (one line) or the environment variable KRX_API_KEY.
Files are stored by day in data/raw/{option,future,index,stock}/YYYYMMDD.csv.gz. Days that are
already on disk are skipped, so an interrupted download can be resumed.
"""

import argparse
import csv
import datetime as dt
import gzip
import json
import os
import sys
import time
import urllib.error
import urllib.request

BASE = "https://data-dbg.krx.co.kr/svc/apis/"
APIS = {
    "option": "drv/opt_bydd_trd",  # derivatives: options, daily
    "future": "drv/fut_bydd_trd",  # derivatives: futures, daily
    "index": "idx/kospi_dd_trd",  # indices: KOSPI series, daily
    "stock": "sto/stk_bydd_trd",  # stocks: KOSPI market, daily (only with --apis stock)
}
DEFAULT_APIS = ["option", "future", "index"]
HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(os.path.dirname(HERE), "data")
OUT = os.path.join(DATA, "raw")
DAILY_LIMIT = 9500  # slightly below the KRX limit of 10,000 calls a day
PAUSE = 0.15  # seconds between calls


def load_key():
    key = os.environ.get("KRX_API_KEY", "").strip()
    if key:
        return key
    path = os.path.join(DATA, "keys", "krx_key.txt")
    if os.path.exists(path):
        with open(path, encoding="utf-8-sig") as f:
            key = f.read().strip()
        if key:
            return key
    sys.exit("No API key. Put it in data/keys/krx_key.txt (one line) or in KRX_API_KEY.")


def fetch(key, api, day):
    """Return the rows of one day, or (None, error message)."""
    url = BASE + APIS[api] + "?basDd=" + day
    req = urllib.request.Request(url, headers={"AUTH_KEY": key, "User-Agent": "Mozilla/5.0"})
    err = None
    for attempt in range(3):
        try:
            with urllib.request.urlopen(req, timeout=60) as r:
                body = r.read().decode("utf-8")
            data = json.loads(body)
            if "OutBlock_1" in data:
                return data["OutBlock_1"], None
            return None, "no data in the response: " + body[:300]
        except urllib.error.HTTPError as e:
            msg = e.read().decode("utf-8", "replace")[:300]
            if e.code in (401, 403):
                return None, (
                    "HTTP %d: the key is wrong or this service has not been approved for it. %s" % (e.code, msg)
                )
            err = "HTTP %d: %s" % (e.code, msg)
        except Exception as e:  # network errors and the like
            err = repr(e)
        time.sleep(2 * (attempt + 1))
    return None, err


def norm(v):
    return str(v).replace(" ", "").upper()


def keep_rows(api, rows):
    """Keep only the KOSPI 200 option products (regular, weekly, mini). Keep everything if no name matches."""
    if api != "option" or not rows:
        return rows
    sel = [r for r in rows if any(("코스피200" in norm(v)) or ("KOSPI200" in norm(v)) for v in r.values())]
    return sel if sel else rows


def save(api, day, rows):
    d = os.path.join(OUT, api)
    os.makedirs(d, exist_ok=True)
    if not rows:
        open(os.path.join(d, day + ".empty"), "w").close()  # marks a holiday
        return
    cols = list(rows[0].keys())
    with gzip.open(os.path.join(d, day + ".csv.gz"), "wt", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)


def done(api, day):
    d = os.path.join(OUT, api)
    return os.path.exists(os.path.join(d, day + ".csv.gz")) or os.path.exists(os.path.join(d, day + ".empty"))


def weekdays(start, end):
    s = dt.datetime.strptime(start, "%Y%m%d").date()
    e = dt.datetime.strptime(end, "%Y%m%d").date()
    while s <= e:
        if s.weekday() < 5:
            yield s.strftime("%Y%m%d")
        s += dt.timedelta(days=1)


def run_test(key, day, apis):
    lines = ["KRX Open API connection check (%s)" % day, ""]
    for api in apis:
        rows, err = fetch(key, api, day)
        if err:
            lines.append("[%s] failed: %s" % (api, err))
            continue
        lines.append("[%s] ok: %d rows" % (api, len(rows)))
        if rows:
            lines.append("  fields: " + ", ".join(rows[0].keys()))
            for k in rows[0].keys():
                if api != "stock" and ("NM" in k.upper() or "TP" in k.upper()):
                    vals = sorted({str(r.get(k, "")) for r in rows})
                    if len(vals) <= 40:
                        lines.append("  values of %s: %s" % (k, " | ".join(vals)))
            if api == "option":
                kept = keep_rows(api, rows)
                lines.append("  KOSPI 200 rows to keep: %d" % len(kept))
                lines.append("  example: " + json.dumps(kept[0], ensure_ascii=False)[:600])
            if api == "stock":
                ex = [r for r in rows if str(r.get("ISU_CD", "")).endswith(("005930", "000660"))]
                lines.append("  example: " + json.dumps(ex[0] if ex else rows[0], ensure_ascii=False)[:600])
        lines.append("")
        time.sleep(PAUSE)
    text = "\n".join(lines)
    print(text)
    out = "test_result.txt" if apis == DEFAULT_APIS else "test_result_%s.txt" % "_".join(apis)
    os.makedirs(OUT, exist_ok=True)
    with open(os.path.join(OUT, out), "w", encoding="utf-8") as f:
        f.write(text)
    print("\nSaved to %s." % out)


def run_all(key, start, end, apis):
    days = list(weekdays(start, end))
    calls, fails = 0, []
    print("%s to %s, %d weekdays, services %s" % (start, end, len(days), ",".join(apis)))
    for i, day in enumerate(days, 1):
        for api in apis:
            if done(api, day):
                continue
            if calls >= DAILY_LIMIT:
                print("\nClose to the daily call limit. Run the script again tomorrow to continue.")
                return finish(fails)
            rows, err = fetch(key, api, day)
            calls += 1
            if err:
                fails.append("%s %s %s" % (day, api, err))
                if "approved" in err or "key is wrong" in err:
                    print("\n" + err)
                    return finish(fails)
            else:
                save(api, day, keep_rows(api, rows))
            time.sleep(PAUSE)
        if i % 20 == 0 or i == len(days):
            print("  %d/%d days done (%s), %d calls" % (i, len(days), day, calls))
    finish(fails)


def finish(fails):
    if fails:
        with open(os.path.join(OUT, "failed.txt"), "w", encoding="utf-8") as f:
            f.write("\n".join(fails))
        print("%d failures are listed in failed.txt. Run the script again to retry them." % len(fails))
    else:
        print("Done.")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--test", action="store_true", help="check the connection with one day")
    ap.add_argument("--start", default="20100104")
    ap.add_argument("--end", default=(dt.date.today() - dt.timedelta(days=1)).strftime("%Y%m%d"))
    ap.add_argument("--test-day", default="20251128")
    ap.add_argument("--apis", default=",".join(DEFAULT_APIS), help="comma-separated: option,future,index,stock")
    a = ap.parse_args()
    apis = [x.strip() for x in a.apis.split(",") if x.strip()]
    bad = [x for x in apis if x not in APIS]
    if bad:
        sys.exit("Unknown service: %s (available: %s)" % (", ".join(bad), ", ".join(APIS)))
    key = load_key()
    if a.test:
        run_test(key, a.test_day, apis)
    else:
        run_all(key, a.start, a.end, apis)


if __name__ == "__main__":
    main()
