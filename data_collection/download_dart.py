"""Download the filing dates of preliminary earnings from OpenDART into data/earnings_dart.csv.

A free key (https://opendart.fss.or.kr) goes in data/keys/dart_key.txt.
- Samsung Electronics: the first preliminary filing of a quarter is the earnings guidance, the second the final results
- SK hynix: the first preliminary filing of a quarter is the earnings release
- Corrected filings are dropped
"""

import csv
import json
import os
import sys
import time
import urllib.parse
import urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
os.chdir(os.path.join(os.path.dirname(HERE), "data"))
CORPS = {"samsung": "00126380", "hynix": "00164779"}
START, END = 2010, 2026
# quarters in which the original filing is missing from the list; dates taken from corrected or amended filings or from the firm
MANUAL = [
    (
        "samsung",
        "samsung_guidance",
        "20100107",
        "20100107800009",
        "[attachment added] original filing missing from the list",
    ),
    ("samsung", "samsung_final", "20100129", "20100129800039", "[corrected] original filing missing from the list"),
    ("samsung", "samsung_final", "20201029", "20201029800055", "[corrected] original filing missing from the list"),
    ("hynix", "hynix", "20100121", "", "not in the DART list; SK hynix newsroom, 2010-01-21"),
    ("hynix", "hynix", "20151022", "20151022800031", "[attachment added] original filing missing from the list"),
    ("hynix", "hynix", "20220128", "20220128800072", "[attachment added] original filing missing from the list"),
]


def key():
    p = os.path.join("keys", "dart_key.txt")
    if not os.path.exists(p):
        sys.exit("No dart_key.txt. Save the OpenDART key in data/keys/dart_key.txt.")
    return open(p, encoding="utf-8").read().strip()


def fetch(k, corp, y):
    out, page = [], 1
    while True:
        q = dict(
            crtfc_key=k,
            corp_code=corp,
            bgn_de=f"{y}0101",
            end_de=f"{y}1231",
            pblntf_ty="I",
            page_no=page,
            page_count=100,
        )
        url = "https://opendart.fss.or.kr/api/list.json?" + urllib.parse.urlencode(q)
        with urllib.request.urlopen(url, timeout=30) as r:
            js = json.loads(r.read().decode("utf-8"))
        st = js.get("status")
        if st == "013":
            return out
        if st != "000":
            sys.exit(f"OpenDART error {st}: {js.get('message')}")
        out += js.get("list", [])
        if page >= int(js.get("total_page", 1)):
            return out
        page += 1
        time.sleep(0.2)


def main():
    k = key()
    rows, allrows = [], []
    for name, corp in CORPS.items():
        for y in range(START, END + 1):
            lst = fetch(k, corp, y)
            for it in lst:
                nm = it["report_nm"].replace(" ", "")
                if "잠정" in nm and "earnings" in nm:
                    allrows.append(
                        dict(
                            corp=name,
                            rcept_dt=it["rcept_dt"],
                            rcept_no=it["rcept_no"],
                            report_nm=it["report_nm"].strip(),
                        )
                    )
                if "영업(잠정)실적" in nm and not nm.startswith("["):
                    rows.append(
                        dict(
                            corp=name,
                            rcept_dt=it["rcept_dt"],
                            rcept_no=it["rcept_no"],
                            report_nm=it["report_nm"].strip(),
                        )
                    )
            print(f'{name} {y}: {sum(1 for r in rows if r["corp"] == name)} filings so far')
            time.sleep(0.2)
    rows.sort(key=lambda r: (r["corp"], r["rcept_dt"]))
    seen = {}
    for r in rows:
        q = (r["corp"], r["rcept_dt"][:4], (int(r["rcept_dt"][4:6]) - 1) // 3)
        n = seen.get(q, 0)
        seen[q] = n + 1
        if r["corp"] == "samsung":
            r["kind"] = "samsung_guidance" if n == 0 else ("samsung_final" if n == 1 else "samsung_extra")
        else:
            r["kind"] = "hynix" if n == 0 else "hynix_extra"
    extra = [r for r in rows if r["kind"].endswith("extra")]
    rows = [r for r in rows if not r["kind"].endswith("extra")]
    got = {(r["kind"], r["rcept_dt"][:4], (int(r["rcept_dt"][4:6]) - 1) // 3) for r in rows}
    for c, k, d, no, nm in MANUAL:
        if (k, d[:4], (int(d[4:6]) - 1) // 3) not in got:
            rows.append(dict(corp=c, kind=k, rcept_dt=d, rcept_no=no, report_nm=nm))
    rows.sort(key=lambda r: (r["corp"], r["rcept_dt"], r["kind"]))
    with open("earnings_dart.csv", "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=["corp", "kind", "rcept_dt", "rcept_no", "report_nm"])
        w.writeheader()
        w.writerows(rows)
    print(f"Saved: earnings_dart.csv ({len(rows)})")
    allrows.sort(key=lambda r: (r["corp"], r["rcept_dt"]))
    with open("earnings_dart_all.csv", "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=["corp", "rcept_dt", "rcept_no", "report_nm"])
        w.writeheader()
        w.writerows(allrows)
    print(f"Saved: earnings_dart_all.csv (all preliminary earnings filings, corrections included: {len(allrows)})")
    have = {(r["kind"], r["rcept_dt"][:4], (int(r["rcept_dt"][4:6]) - 1) // 3) for r in rows}
    for kind in ("samsung_guidance", "samsung_final", "hynix"):
        miss = [f"{y}Q{q + 1}" for y in range(START, END + 1) for q in range(4) if (kind, str(y), q) not in have]
        print(f'  {kind}: quarters without a filing: {len(miss)} {" ".join(miss)}')
    for r in extra:
        print("  third or later filing in a quarter (dropped):", r["corp"], r["rcept_dt"], r["report_nm"])


if __name__ == "__main__":
    main()
