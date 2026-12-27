"""Combine data/raw/{option,future,index,stock}/YYYYMMDD.csv.gz into the analysis files in data/processed.

  k200_options_regular.csv.gz   KOSPI 200 monthly, Thursday weekly, and Monday weekly options, regular session
  k200_futures.csv.gz           KOSPI 200 futures (day and night sessions, without mini futures)
  k200_index.csv.gz             KOSPI 200 family of indices
  ktb3_futures.csv.gz           three-year Korea Treasury Bond futures
  stocks_005930_000660.csv.gz   Samsung Electronics and SK hynix (if data/raw/stock exists)

Usage: python combine_krx.py [--start 20100104 --end 20261218]
"""

import argparse
import glob
import os

import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(os.path.dirname(HERE), "data")
RAW = os.path.join(DATA, "raw")
OUT = os.path.join(DATA, "processed")

OPT_PRODUCTS = {"코스피200 옵션", "코스피200 위클리(목) 옵션", "코스피200 위클리(월) 옵션"}
OPT_COLS = [
    "BAS_DD",
    "PROD_NM",
    "RGHT_TP_NM",
    "ISU_CD",
    "ISU_NM",
    "TDD_CLSPRC",
    "IMP_VOLT",
    "NXTDD_BAS_PRC",
    "ACC_TRDVOL",
    "ACC_OPNINT_QTY",
]


def read_days(api, start, end, filt=None):
    """Read the daily files and filter each one immediately to save memory."""
    frames = []
    for path in sorted(glob.glob(os.path.join(RAW, api, "*.csv.gz"))):
        day = os.path.basename(path)[:8]
        if start <= day <= end:
            df = pd.read_csv(path, dtype=str, encoding="utf-8-sig")
            frames.append(filt(df) if filt else df)
    if not frames:
        raise SystemExit("No data in raw/%s for %s to %s." % (api, start, end))
    return pd.concat(frames, ignore_index=True)


def options(start, end):
    unknown = set()

    def filt(o):
        names = o.PROD_NM.str.strip()
        unknown.update(set(names) - OPT_PRODUCTS - {"미니코스피200 옵션"})
        o = o[names.isin(OPT_PRODUCTS)]
        o = o[
            ~o.ISU_NM.str.contains(r"\(야간\)", na=False)
        ]  # older files have no session label and are regular session
        return o[[c for c in OPT_COLS if c in o.columns]]

    o = read_days("option", start, end, filt)
    if unknown:
        print("  note: option products not used:", ", ".join(sorted(unknown)))
    return o


def futures(start, end):
    return read_days("future", start, end, lambda f: f[f.PROD_NM.str.strip() == "코스피200 선물"])


def index(start, end):
    return read_days("index", start, end, lambda i: i[i.IDX_NM.str.contains(r"코스피 ?200", na=False)])


def ktb3(start, end):
    return read_days("future", start, end, lambda f: f[f.PROD_NM.str.strip() == "3년국채 선물"])


STOCK_CODES = ("005930", "000660")  # Samsung Electronics, SK hynix


def stocks(start, end):
    return read_days("stock", start, end, lambda s: s[s.ISU_CD.astype(str).str.strip().str[-6:].isin(STOCK_CODES)])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--start", default="19000101")
    ap.add_argument("--end", default="99991231")
    a = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)
    jobs = [("k200_options_regular", options), ("k200_futures", futures), ("k200_index", index), ("ktb3_futures", ktb3)]
    if glob.glob(os.path.join(RAW, "stock", "*.csv.gz")):
        jobs.append(("stocks_005930_000660", stocks))
    else:
        print("  note: data/raw/stock not found, stock file skipped.")
    for name, fn in jobs:
        df = fn(a.start, a.end).sort_values("BAS_DD", kind="stable")
        if df.empty:
            print("%s: no rows." % name)
            continue
        path = os.path.join(OUT, name + ".csv.gz")
        df.to_csv(path, index=False, encoding="utf-8-sig", compression="gzip")
        print("%s: %d rows, %s to %s, %d days" % (name, len(df), df.BAS_DD.min(), df.BAS_DD.max(), df.BAS_DD.nunique()))


if __name__ == "__main__":
    main()
