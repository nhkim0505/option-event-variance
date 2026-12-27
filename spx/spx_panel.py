"""At-the-money total variance of S&P 500 weekly options (SPXW) by date and expiry (Section S11).

The definitions follow kospi/build_panel.py.
Input (folder --data, not included; see data/README.md)
  clean/SPXW/YYYY-MM-DD.parquet   bid and ask at 15:59 ET
  calendar.csv, rates_continuous.csv, spx_index_price.csv
Output (data/derived): spx_panel.csv.gz, spx_panel_quality.csv, spx_panel_log.txt
  price : midquote (bid > 0, ask >= bid)
  F     : median of the put-call parity forwards of the six strikes with the smallest |C - P|
  w     : Black (1976) total variance of the put below and the call above F, interpolated linearly to F
  N     : NYSE trading days to expiry (1 to 45)
Usage: python spx_panel.py --data FOLDER
"""

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import ndtr

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "kospi"))
from common import DATA, DERIVED  # noqa: E402

NMAX = 45
TENORS = np.array([1 / 12, 0.25, 0.5, 1.0, 2.0])
RATES = ["DGS1MO", "DGS3MO", "DGS6MO", "DGS1", "DGS2"]
# NYSE holidays after the end of calendar.csv, needed only to count days to expiry
HOLIDAYS_AFTER = {"2026-12-25", "2027-01-01", "2027-01-18", "2027-02-15"}


def black_std(price, F, K, df, call, it=60):
    """Total standard deviation by vectorized bisection; NaN if there is no solution."""
    lo, hi = np.full(len(price), 1e-6), np.full(len(price), 3.0)
    sg = np.where(call, 1.0, -1.0)

    def f(s):
        d1 = np.log(F / K) / s + 0.5 * s
        return df * sg * (F * ndtr(sg * d1) - K * ndtr(sg * (d1 - s)))

    ok = (price > df * np.maximum(sg * (F - K), 0) + 1e-9) & (price < f(hi))
    for _ in range(it):
        m = (lo + hi) / 2
        up = f(m) > price
        hi = np.where(up, m, hi)
        lo = np.where(up, lo, m)
    return np.where(ok, (lo + hi) / 2, np.nan)


def day_panel(path, pos, curve):
    d = pd.Timestamp(path.stem)
    x = pd.read_parquet(path, columns=["root", "expiry", "cp", "strike", "bid", "ask"])
    x = x[x.root == "SPXW"]
    x["expiry"] = pd.to_datetime(x.expiry)
    exps = pd.DatetimeIndex(x.expiry.unique())
    j = (
        np.searchsorted(pos, exps.values, side="right") - 1
    )  # an expiry on a holiday is counted at the previous trading day
    N = pd.Series(j - np.searchsorted(pos, np.datetime64(d)), index=exps)
    N = N[(N >= 1) & (N <= NMAX)]
    x = x[x.expiry.isin(N.index)]
    raw = len(x)
    x = x[(x.bid > 0) & (x.ask >= x.bid)].copy()
    x["mid"] = (x.bid + x.ask) / 2
    x["spr"] = (x.ask - x.bid) / x.mid
    m = x.pivot_table(index=["expiry", "strike"], columns="cp", values=["mid", "spr"])
    m.columns = [a + b for a, b in m.columns]
    m = m.dropna().reset_index()
    tau = (m.expiry - d).dt.days.values / 365.0
    m["tau"] = tau
    m["r"] = np.interp(tau, TENORS, curve)
    m["df"] = np.exp(-m.r * tau)
    m["fk"] = m.strike + (m.midC - m.midP) / m.df
    m["ad"] = (m.midC - m.midP).abs()
    near = m.sort_values(["expiry", "ad"]).groupby("expiry").head(6)
    F = near.groupby("expiry").fk.agg(["median", "size", lambda v: v.max() - v.min()])
    F.columns = ["F", "nF", "F_range"]
    F = F[F.nF >= 3]
    m = m.merge(F, left_on="expiry", right_index=True)
    lo = m[m.strike <= m.F].sort_values("strike").groupby("expiry").tail(1).set_index("expiry")
    hi = m[m.strike >= m.F].sort_values("strike").groupby("expiry").head(1).set_index("expiry")
    e = lo.index.intersection(hi.index)
    lo, hi = lo.loc[e], hi.loc[e]
    w1 = black_std(lo.midP.values, lo.F.values, lo.strike.values, lo.df.values, np.zeros(len(e), bool)) ** 2
    w2 = black_std(hi.midC.values, hi.F.values, hi.strike.values, hi.df.values, np.ones(len(e), bool)) ** 2
    k1, k2, f = lo.strike.values, hi.strike.values, lo.F.values
    same = k2 == k1
    w = np.where(same, (w1 + w2) / 2, w1 + (w2 - w1) * (f - k1) / np.where(same, 1, k2 - k1))
    out = pd.DataFrame(
        dict(
            date=d,
            expiry=e,
            N=N.reindex(e).values,
            tau=lo.tau.values,
            F=f,
            w=w,
            r=lo.r.values,
            n_k=m.groupby("expiry").size().reindex(e).values,
            gap_k=k2 - k1,
            spr=np.maximum(lo.sprP.values, hi.sprC.values),
            F_range_bp=lo.F_range.values / f * 1e4,
        )
    )
    out = out[np.isfinite(out.w) & (out.w > 0)].sort_values("N")
    return out, raw


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data", default=str(DATA / "spx"), help="folder with the inputs described in data/README.md")
    a = p.parse_args()
    D, O = Path(a.data).resolve(), DERIVED
    files = sorted((D / "clean" / "SPXW").glob("*.parquet"))
    if not files:
        sys.exit(f'SPXW data not found: {D / "clean" / "SPXW"}\n  give the folder with --data.')
    cal = pd.to_datetime(pd.read_csv(D / "calendar.csv").date)
    ext = [
        d for d in pd.bdate_range(cal.max() + pd.Timedelta(days=1), periods=80) if str(d.date()) not in HOLIDAYS_AFTER
    ]
    pos = np.array(sorted(set(cal) | set(ext)), dtype="datetime64[ns]")
    rates = pd.read_csv(D / "rates_continuous.csv", index_col=0, parse_dates=True)[RATES].sort_index().ffill()
    t0, rows, q = time.time(), [], []
    for i, f in enumerate(files, 1):
        d = pd.Timestamp(f.stem)
        try:
            g, raw = day_panel(f, pos, rates[rates.index <= d].iloc[-1].values)
        except Exception as ex:  # a failed day is recorded and does not stop the run
            q.append(dict(date=d, raw=-1, error=repr(ex)[:200]))
            continue
        rows.append(g)
        b = g[g.N <= 30]
        q.append(
            dict(
                date=d,
                raw=raw,
                n_exp30=len(b),
                N_min=g.N.min(),
                spr_med=b.spr.median(),
                spr_max=b.spr.max(),
                F_range_max=b.F_range_bp.max(),
                w_drop=int((np.diff(b.w.values) < 0).sum()),
                F0=g.F.iloc[0] if len(g) else np.nan,
                error="",
            )
        )
        if i % 200 == 0 or i == len(files):
            print(f"{i}/{len(files)}  {f.stem}  expiries {len(b)}  {time.time() - t0:.0f} s", flush=True)
    P = pd.concat(rows, ignore_index=True)
    P["atm_iv"] = np.sqrt(P.w / P.tau)
    P.to_csv(O / "spx_panel.csv.gz", index=False, float_format="%.10g")
    Q = pd.DataFrame(q)
    px = D / "spx_index_price.csv"
    if px.exists():  # forward of the nearest expiry against the index close
        c = pd.read_csv(px, parse_dates=["date"]).set_index("date").Close
        Q["F0_vs_close_bp"] = (Q.F0 / Q.date.map(c) - 1) * 1e4
    Q.to_csv(O / "spx_panel_quality.csv", index=False)
    ok = Q[Q.error == ""]
    lines = [
        f"days {len(files)}, processed {len(ok)}, failed {len(Q) - len(ok)}, panel {len(P)} rows, {P.date.min().date()} ~ {P.date.max().date()}",
        "Medians by year (N <= 30):",
        ok.groupby(ok.date.dt.year)[
            ["n_exp30", "N_min", "spr_med", "F_range_max", "w_drop"]
            + (["F0_vs_close_bp"] if "F0_vs_close_bp" in ok else [])
        ]
        .median()
        .round(4)
        .to_string(),
        "Days on which total variance falls with maturity: %d" % (ok.w_drop > 0).sum(),
        "Five largest differences between forward and index close:",
        (
            ok.assign(z=ok.F0_vs_close_bp.abs())
            .nlargest(5, "z")[["date", "F0", "F0_vs_close_bp", "spr_med"]]
            .to_string(index=False)
            if "F0_vs_close_bp" in ok
            else ""
        ),
        "ATM implied volatility: " + P[P.N <= 30].atm_iv.describe().round(4).to_dict().__repr__(),
    ]
    if len(Q) - len(ok):
        lines += ["Failed days:", Q[Q.error != ""][["date", "error"]].to_string(index=False)]
    txt = "\n".join(lines)
    (O / "spx_panel_log.txt").write_text(txt, encoding="utf-8")
    print(txt)


if __name__ == "__main__":
    pd.set_option("mode.chained_assignment", None)
    main()
