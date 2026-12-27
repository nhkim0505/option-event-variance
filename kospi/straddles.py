"""Delta-hedged at-the-money straddles sold on the eve (Section S10).

On the eve, the straddle with the shortest maturity that survives the reaction day is sold at the strike closest to the
forward, its delta is hedged with the forward of the same maturity, and the position is closed at the reaction-day close.
  P&L = (C_t + P_t) - (C_s + P_s) + delta_t*(F_s - F_t), delta_t = N(d1_call) + N(d1_put) - 1; return = P&L / (C_t + P_t)
Prices follow the rule of build_panel.py. Costs are half a tick per option leg and side. Placebo eves are matched also on
the trading days to expiry. The return is split into the reaction-day move and the repricing of the remaining maturity.
Input : k200_options_regular.csv.gz, k200_index.csv.gz, panel_atm.csv.gz, eve_events.csv, eve_placebo.csv
Output: straddle_trades.csv, straddle_trades_placebo.csv, straddle_summary.csv
"""

import datetime as dt

import numpy as np
import pandas as pd
from common import P, load_eves, load_panel
from scipy.special import ndtr

KEYS = ["segment", "wd", "gap"]
US = ["FOMC", "CPI", "NFP"]
EARN = ["SSG", "SSF", "HYX"]
TYPES = US + ["BOK"] + EARN
GRP = {**{t: "U.S. releases" for t in US}, "BOK": "BOK", **{t: "earnings" for t in EARN}}
rng = np.random.default_rng(0)

panel = load_panel()
ev, pl = load_eves()
ev = ev[(ev.scheduled == 1) & (ev.overlap == 0) & ev.event_type.isin(TYPES)].copy()
need = set(ev.eve_day) | set(ev.reaction_day) | set(pl.eve_day) | set(pl.reaction_day)

# ---------- options and expiries ----------
o = pd.read_csv(
    P("k200_options_regular.csv.gz"),
    dtype=str,
    usecols=["BAS_DD", "PROD_NM", "ISU_NM", "TDD_CLSPRC", "NXTDD_BAS_PRC", "ACC_TRDVOL"],
)
o["prod"] = o.PROD_NM.map({"코스피200 옵션": "M", "코스피200 위클리(목) 옵션": "WT", "코스피200 위클리(월) 옵션": "WM"})
parts = o.ISU_NM.str.extract(r"^(\S+)\s+([CP])\s+(\S+)\s+([\d.,]+)")
o["kind"], o["code"] = parts[1], parts[2]
o["K"] = pd.to_numeric(parts[3].str.replace(",", ""), errors="coerce")
o = o.dropna(subset=["prod", "kind", "code", "K"])
emp = o.groupby(["prod", "code"]).BAS_DD.max()  # last listing day by product and code
o["date"] = pd.to_datetime(o.BAS_DD)
o = o[o.date.isin(need)].copy()
for c in ("TDD_CLSPRC", "NXTDD_BAS_PRC", "ACC_TRDVOL"):
    o[c] = pd.to_numeric(o[c].str.replace(",", ""), errors="coerce")
o["traded"] = (o.ACC_TRDVOL > 0) & o.TDD_CLSPRC.notna()
o["price"] = np.where(o.traded, o.TDD_CLSPRC, o.NXTDD_BAS_PRC)

idx = pd.read_csv(P("k200_index.csv.gz"), dtype=str)
cal = [d.date() for d in sorted(pd.to_datetime(idx.BAS_DD.unique()))]
last_data = cal[-1]
extra = [
    d.date()
    for d in pd.bdate_range(pd.Timestamp(last_data) + pd.Timedelta(days=1), "2029-12-31")
    if d.strftime("%m%d") not in ("1225", "1231", "0101")
]
cal_set = set(cal + extra)


def nth_weekday(y, m, weekday, n):
    d = dt.date(y, m, 1)
    d += dt.timedelta(days=(weekday - d.weekday()) % 7)
    d += dt.timedelta(weeks=n - 1)
    return d if d.month == m else None


def rule_expiry(prod, code):
    try:
        if prod == "M":
            d = nth_weekday(int(code[:4]), int(code[4:6]), 3, 2)
        else:
            d = nth_weekday(2000 + int(code[:2]), int(code[2:4]), 3 if prod == "WT" else 0, int(code[5:]))
    except ValueError:
        return None
    if d is None:
        return None
    step = 1 if prod == "WM" else -1
    while d not in cal_set:
        d += dt.timedelta(days=step)
    return d


ex = []
for (prod, code), last in emp.items():
    last = pd.Timestamp(last).date()
    ex.append((prod, code, pd.Timestamp(last if last < last_data else rule_expiry(prod, code))))
ex = pd.DataFrame(ex, columns=["prod", "code", "expiry"]).dropna()
o = o.merge(ex, on=["prod", "code"])
o = o.merge(panel[["date", "expiry", "prod", "N", "tau", "F", "r", "w"]], on=["date", "expiry", "prod"], how="left")

# check 1: every (date, expiry, product) of the panel is found in the option data
pk = set(map(tuple, panel[panel.date.isin(need)][["date", "expiry", "prod"]].values))
ok_ = set(map(tuple, o[["date", "expiry", "prod"]].drop_duplicates().values))
print("[check 1] %d panel rows, found in the option data: %d" % (len(pk), len(pk & ok_)))
assert len(pk & ok_) / len(pk) > 0.999

o = o.dropna(subset=["F"])
book = {(d, e): g for (d, e), g in o.groupby(["date", "expiry"])}
exps = o.groupby("date").expiry.apply(lambda s: sorted(s.unique())).to_dict()


def tot_std(price, F, K, call):
    """Black total standard deviation from an undiscounted price, by bisection."""
    intr = max(F - K, 0) if call else max(K - F, 0)
    if not np.isfinite(price) or price <= intr + 1e-9:
        return np.nan
    lo, hi = 1e-5, 2.0
    for _ in range(60):
        m = 0.5 * (lo + hi)
        d1 = (np.log(F / K) + 0.5 * m * m) / m
        c = F * ndtr(d1) - K * ndtr(d1 - m)
        v = c if call else c - F + K
        lo, hi = (lo, m) if v > price else (m, hi)
    return 0.5 * (lo + hi)


def tick(p):
    return np.where(p < 10, 0.01, 0.05)


def straddle(t, s, e, a_=np.nan, k_=np.nan):
    """Short delta-hedged straddle for eve t, reaction day s, expiry e."""
    g0, g1 = book.get((t, e)), book.get((s, e))
    if g0 is None or g1 is None:
        return None
    F0, F1, df0 = g0.F.iloc[0], g1.F.iloc[0], np.exp(-g0.r.iloc[0] * g0.tau.iloc[0])
    c0 = g0[g0.kind == "C"].groupby("K").first()
    p0 = g0[g0.kind == "P"].groupby("K").first()
    c1 = g1[g1.kind == "C"].groupby("K").first()
    p1 = g1[g1.kind == "P"].groupby("K").first()
    ks = sorted(set(c0.index) & set(p0.index) & set(c1.index) & set(p1.index))
    if not ks:
        return None
    K = min(ks, key=lambda k: abs(k - F0))
    if abs(K - F0) / F0 > 0.03:
        return None
    C0, P0, C1, P1 = c0.price[K], p0.price[K], c1.price[K], p1.price[K]
    if min(C0, P0) <= 0:
        return None
    sc, sp = tot_std(C0 / df0, F0, K, True), tot_std(P0 / df0, F0, K, False)
    if not (np.isfinite(sc) and np.isfinite(sp)):
        return None
    dc = ndtr((np.log(F0 / K) + 0.5 * sc * sc) / sc)
    dp = ndtr((np.log(F0 / K) + 0.5 * sp * sp) / sp) - 1
    delta = dc + dp
    S0, S1 = C0 + P0, C1 + P1
    pnl = (S0 - S1) + delta * (F1 - F0)
    # Decomposition: under w = a*N + e, the total variance left at the reaction-day close is w_t - a*(1 + k).
    # With S1_hat the reaction-day price at that variance:
    #   move      = (S0 - S1_hat) + delta*(F1 - F0)   priced one-day variance against the actual move
    #   repricing = S1_hat - S1                      remaining maturity priced above or below the term structure
    s0 = np.sqrt(0.5 * (sc * sc + sp * sp))
    w_rem = s0 * s0 - a_ * (1 + k_) if np.isfinite(a_) else np.nan
    if np.isfinite(w_rem) and w_rem > 0:
        sr = np.sqrt(w_rem)
        d1 = (np.log(F1 / K) + 0.5 * sr * sr) / sr
        c_h = F1 * ndtr(d1) - K * ndtr(d1 - sr)
        S1_hat = (2 * c_h - F1 + K) * df0
    else:
        S1_hat = np.nan
    cost = float(0.5 * (tick(C0) + tick(P0) + tick(C1) + tick(P1)))
    return dict(
        expiry=e,
        N=int(g0.N.iloc[0]),
        K=K,
        F0=F0,
        F1=F1,
        C0=C0,
        P0=P0,
        C1=C1,
        P1=P1,
        S0=S0,
        S1=S1,
        delta=delta,
        w_atm=g0.w.iloc[0],
        parity_err=(C0 - P0) / df0 - (F0 - K),
        all_traded=bool(c0.traded[K] and p0.traded[K] and c1.traded[K] and p1.traded[K]),
        pnl=pnl,
        ret=pnl / S0,
        ret_move=((S0 - S1_hat) + delta * (F1 - F0)) / S0,
        ret_vega=(S1_hat - S1) / S0,
        ret_net=(pnl - cost) / S0,
        unhedged_ret=(S0 - S1) / S0,
    )


def run(df):
    out = []
    for _, r in df.iterrows():
        es = [e for e in exps.get(r.eve_day, []) if e > r.reaction_day]
        rec = r.to_dict()
        a = straddle(r.eve_day, r.reaction_day, es[0], r.a, r.k) if es else None
        b = straddle(r.eve_day, r.reaction_day, es[1]) if len(es) > 1 else None
        if a is None:
            continue
        rec.update(a)
        rec["ret_next"] = b["ret"] if b else np.nan
        rec["N_next"] = b["N"] if b else np.nan
        out.append(rec)
    return pd.DataFrame(out)


E, Pl = run(ev), run(pl)
print("Observations: events %d / %d, placebo %d / %d" % (len(E), len(ev), len(Pl), len(pl)))

# ---------- checks ----------
allx = pd.concat([E.assign(src="ev"), Pl.assign(src="pl")])
print(
    "[check 2] put-call parity error (index points): median %.3f, 95%% of |error| %.3f"
    % (allx.parity_err.median(), allx.parity_err.abs().quantile(0.95))
)
ratio = allx.S0 / (allx.F0 * np.sqrt(allx.w_atm) * np.sqrt(2 / np.pi) * 2 / 2)
print(
    "[check 3] straddle / (F*sqrt(w)*sqrt(2/pi)): median %.3f, 5th and 95th percentile %.3f, %.3f"
    % (
        (allx.S0 / (allx.F0 * np.sqrt(allx.w_atm) * np.sqrt(2 / np.pi))).median(),
        (allx.S0 / (allx.F0 * np.sqrt(allx.w_atm) * np.sqrt(2 / np.pi))).quantile(0.05),
        (allx.S0 / (allx.F0 * np.sqrt(allx.w_atm) * np.sqrt(2 / np.pi))).quantile(0.95),
    )
)
print(
    "[check 4] delta: median %.3f, 5th and 95th percentile %.3f, %.3f"
    % (allx.delta.median(), allx.delta.quantile(0.05), allx.delta.quantile(0.95))
)
print(
    "[check 5] return: 1%% %.2f, median %.3f, 99%% %.2f, min %.2f, max %.2f"
    % (allx.ret.quantile(0.01), allx.ret.median(), allx.ret.quantile(0.99), allx.ret.min(), allx.ret.max())
)
print(
    "          all four legs traded: events %.2f, placebo %.2f / s.d. hedged %.3f, unhedged %.3f"
    % (E.all_traded.mean(), Pl.all_traded.mean(), allx.ret.std(), allx.unhedged_ret.std())
)
print("[check 6] five largest losses:")
print(
    allx.nsmallest(5, "ret")[
        ["src", "event_type", "eve_day", "reaction_day", "N", "delta", "ret"]
    ]
    .round(3)
    .to_string(index=False)
)

chk = allx.dropna(subset=["ret_move", "ret_vega"])
print(
    "[check 7] max |return - (move + repricing)| %.2e, share with a decomposition %.3f"
    % ((chk.ret - chk.ret_move - chk.ret_vega).abs().max(), len(chk) / len(allx))
)
E["grp"] = E.event_type.map(GRP)
E.to_csv("straddle_trades.csv", index=False)
Pl.assign(event_type="placebo").to_csv("straddle_trades_placebo.csv", index=False)


# ---------- summary ----------
def boot(x, B=5000):
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    if len(x) < 5:
        return (np.nan,) * 3
    b = np.array([rng.choice(x, len(x)).mean() for _ in range(B)])
    return x.mean(), np.quantile(b, 0.025), np.quantile(b, 0.975)


K2 = KEYS + ["N"]
rows = []
for samp, fE, fP in (("ALL", E, Pl), ("All four legs traded", E[E.all_traded], Pl[Pl.all_traded])):
    for segs, slab in ((["B", "C"], "B+C"), (["A"], "A")):
        e_, p_ = fE[fE.segment.isin(segs)].copy(), fP[fP.segment.isin(segs)].copy()
        # winsorized at the 1st and 99th percentiles of the pooled distribution
        for c in ("ret", "ret_net", "ret_next", "ret_move", "ret_vega"):
            lo, hi = pd.concat([e_[c], p_[c]]).quantile([0.01, 0.99])
            e_[c] = e_[c].clip(lo, hi)
            p_[c] = p_[c].clip(lo, hi)
        e_["spread"] = e_.ret - e_.ret_next
        p_["spread"] = p_.ret - p_.ret_next
        b1 = p_.groupby(K2)[["ret", "ret_net", "spread", "ret_move", "ret_vega"]].mean()
        b2 = p_.groupby(KEYS)[["ret", "ret_net", "spread", "ret_move", "ret_vega"]].mean()
        e_ = e_.join(b1, on=K2, rsuffix="_pl")
        fb = e_.join(b2, on=KEYS, rsuffix="_pl2")
        for c in ("ret", "ret_net", "spread", "ret_move", "ret_vega"):
            e_[c + "_pl"] = e_[c + "_pl"].fillna(fb[c + "_pl2"])
        e_ = e_.dropna(subset=["ret_pl"])
        for g in ["ALL", "U.S. releases", "BOK", "earnings"] + TYPES:
            d = (
                e_
                if g == "ALL"
                else (e_[e_.grp == g] if g in ("U.S. releases", "BOK", "earnings") else e_[e_.event_type == g])
            )
            if len(d) < 5:
                continue
            m_ev = boot(d.ret)
            m_pl = d.ret_pl.mean()
            dd = boot(d.ret - d.ret_pl)
            dn = boot(d.ret_net - d.ret_net_pl)
            ds = boot(d.spread - d.spread_pl)
            dm = boot(d.ret_move - d.ret_move_pl)
            dv = boot(d.ret_vega - d.ret_vega_pl)
            rows.append(
                dict(
                    sample=samp,
                    segment=slab,
                    group=g,
                    n=len(d),
                    N_med=d.N.median(),
                    ret_event=m_ev[0],
                    ret_event_lo=m_ev[1],
                    ret_event_hi=m_ev[2],
                    ret_placebo=m_pl,
                    diff=dd[0],
                    diff_lo=dd[1],
                    diff_hi=dd[2],
                    diff_net=dn[0],
                    diff_net_lo=dn[1],
                    diff_net_hi=dn[2],
                    spread_diff=ds[0],
                    spread_lo=ds[1],
                    spread_hi=ds[2],
                    move_diff=dm[0],
                    move_lo=dm[1],
                    move_hi=dm[2],
                    vega_diff=dv[0],
                    vega_lo=dv[1],
                    vega_hi=dv[2],
                    win_rate_event=(d.ret > 0).mean(),
                    ret_event_net=d.ret_net.mean(),
                )
            )
        if samp == "ALL" and slab == "B+C":
            print(
                "\nPlacebo (B+C): mean return from selling the straddle %.3f [%.3f, %.3f], after costs %.3f, share positive %.2f"
                % (*boot(p_.ret), p_.ret_net.mean(), (p_.ret > 0).mean())
            )
res = pd.DataFrame(rows)
res.to_csv("straddle_summary.csv", index=False)
pd.set_option("display.width", 250)
cols = [
    "sample",
    "segment",
    "group",
    "n",
    "N_med",
    "ret_event",
    "ret_event_lo",
    "ret_event_hi",
    "ret_placebo",
    "diff",
    "diff_lo",
    "diff_hi",
    "diff_net",
    "spread_diff",
    "spread_lo",
    "spread_hi",
    "move_diff",
    "move_lo",
    "move_hi",
    "vega_diff",
    "vega_lo",
    "vega_hi",
]
print(res[cols].round(3).to_string(index=False))
