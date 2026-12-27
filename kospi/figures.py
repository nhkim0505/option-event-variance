"""Figures 1 to 4 and Figure S1.

 1  the decomposition w = a*N + e on an employment-report eve and on a matched placebo eve
 2  (a) expiries on a typical event eve in each segment, (b) trading days to the first and second expiry on all event eves
 3  simulation: (a) event variance recovered by three estimators, (b) AUC by expiry grid
 4  distribution of k for segment C events and placebo eves on four expiry grids
 S1 trading-day implied volatility of the shortest surviving maturity around the reaction day
Usage : python figures.py [1 2 3 4 S1]
Input : panel_atm.csv.gz, eve_events.csv, eve_placebo.csv, k200_index.csv.gz, table3.csv
Output: results/figures/Figure_1.pdf to Figure_4.pdf, Figure_S1.pdf
"""

import matplotlib
import numpy as np
import pandas as pd
from common import RESULTS, P, fit_line, load_eves, load_panel

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy import stats

BLUE, ORANGE, AQUA, GRAY = "#257de0", "#f47230", "#00b894", "#8a8a8a"
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 8,
        "axes.edgecolor": INK2,
        "axes.labelcolor": INK,
        "xtick.color": INK2,
        "ytick.color": INK2,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.color": GRID,
        "grid.linewidth": 0.6,
        "axes.axisbelow": True,
        "legend.frameon": False,
        "pdf.fonttype": 42,
        "savefig.dpi": 300,
        "savefig.bbox": "tight",
        "lines.linewidth": 1.6,
    }
)
B_START, C_START = pd.Timestamp("2019-09-23"), pd.Timestamp("2023-07-31")
PROD = {"M": ("Monthly", BLUE), "WT": ("Thursday weekly", ORANGE), "WM": ("Monday weekly", AQUA)}
OUT = RESULTS / "figures"
OUT.mkdir(exist_ok=True)


def save(fig, number):
    f = f"Figure_{number}.pdf"  # vector PDF with embedded fonts
    fig.savefig(OUT / f)
    plt.close(fig)
    print("saved", f)


panel = load_panel()
EV, PL = load_eves()
EV = EV[(EV.scheduled == 1) & (EV.overlap == 0)]


def seg_lines(ax, label=True):
    for d, t in ((B_START, "Thursday weeklies"), (C_START, "Monday weeklies")):
        ax.axvline(d, color=INK2, lw=0.8, ls=(0, (3, 2)))
        if label:
            ax.text(d, 1.0, " " + t, transform=ax.get_xaxis_transform(), va="top", ha="left", fontsize=7, color=INK2)


# ---------------- Figure 2 ----------------
def eve_expiries():
    """N of the expiries used in the fit on each event eve (N <= 45 in segment A, N <= 30 in B and C)."""
    bd = {d: g for d, g in panel.groupby("date")}
    rows = []
    for r in EV.itertuples():
        g = bd.get(r.eve_day)
        if g is None:
            continue
        g = g[g.N <= (45 if r.segment == "A" else 30)].sort_values("N")
        if g.N.nunique() < 2:
            continue
        rows.append(
            dict(
                segment=r.segment,
                event_type=r.event_type,
                eve=r.eve_day,
                reaction=r.reaction_day,
                N1=g.N.iloc[0],
                N2=g.N.unique()[1],
                g=g,
            )
        )
    return pd.DataFrame(rows)


def figure2():
    d = eve_expiries()
    med = d.groupby("segment")[["N1", "N2"]].median()
    SEG = [
        ("A", "Segment A (monthly only)"),
        ("B", "Segment B (+ Thursday weeklies)"),
        ("C", "Segment C (+ Monday weeklies)"),
    ]
    fig, axs = plt.subplots(1, 2, figsize=(6.5, 2.7), gridspec_kw={"width_ratios": [1.55, 1], "wspace": 0.08})
    # (a) example: the eve whose first two expiries are closest to the segment medians (U.S. releases first, most recent)
    ax = axs[0]
    for i, (sg, lab) in enumerate(SEG):
        y = 2 - i
        c = d[d.segment == sg].copy()
        c["dist"] = (c.N1 - med.loc[sg, "N1"]).abs() + (c.N2 - med.loc[sg, "N2"]).abs()
        c["us"] = c.event_type.isin(["NFP", "CPI", "FOMC"])
        r = c.sort_values(["dist", "us", "eve"], ascending=[True, False, False]).iloc[0]  # closest to the medians
        ax.plot([0, 45], [y, y], color=GRID, lw=1.0, zorder=1)
        for pr in ["M", "WT", "WM"]:
            q = r.g[r.g["prod"] == pr]
            ax.scatter(q.N, [y] * len(q), s=46, color=PROD[pr][1], edgecolor="white", linewidth=1.0, zorder=3)
        ax.text(0, y + 0.22, "%s: eve %s" % (lab, r.eve.date()), fontsize=7, color=INK, va="bottom")
    ax.axvline(1, color=INK2, lw=0.8, ls=(0, (3, 2)))
    ax.text(1.5, 2.62, "reaction day (N = 1)", fontsize=7, color=INK2, va="top")
    ax.set_ylim(-1.0, 2.7)
    ax.set_yticks([])
    ax.set_xlim(-0.5, 46)
    ax.spines["left"].set_visible(False)
    ax.grid(axis="y", visible=False)
    ax.set_xlabel("Trading days to expiry on the eve, N")
    ax.set_title("(a) Listed expiries on a typical event eve", loc="left", fontsize=8.5, color=INK)
    hs = [
        plt.Line2D([], [], ls="", marker="o", ms=6, color=PROD[pr][1], markeredgecolor="white")
        for pr in ["M", "WT", "WM"]
    ]
    ax.legend(
        hs,
        [PROD[pr][0] for pr in ["M", "WT", "WM"]],
        loc="lower left",
        bbox_to_anchor=(0.0, -0.02),
        fontsize=7,
        handletextpad=0.2,
        ncol=3,
        columnspacing=1.2,
    )
    # (b) all event eves: median and interquartile range
    ax = axs[1]
    for i, (sg, lab) in enumerate(SEG):
        y = 2 - i
        x = d[d.segment == sg]
        for col, c, dy in (("N1", BLUE, 0.12), ("N2", ORANGE, -0.12)):
            q1, q2, q3 = x[col].quantile([0.25, 0.5, 0.75])
            ax.plot([q1, q3], [y + dy] * 2, color=c, lw=2.0, solid_capstyle="round")
            ax.scatter([q2], [y + dy], s=40, color=c, edgecolor="white", linewidth=1.0, zorder=3)
            ax.text(max(q3, q2 + 0.6) + 1.0, y + dy, "%d" % q2, fontsize=7, color=INK, va="center")
        ax.text(-0.5, y + 0.3, "%s (n = %d)" % (sg, len(x)), fontsize=7, color=INK, va="bottom")
    hb = [
        plt.Line2D([], [], ls="-", lw=2, marker="o", ms=5.5, color=c, markeredgecolor="white") for c in (BLUE, ORANGE)
    ]
    ax.legend(
        hb,
        ["First expiry", "Second expiry"],
        loc="lower left",
        bbox_to_anchor=(0.0, -0.02),
        fontsize=7,
        handletextpad=0.3,
        ncol=2,
        columnspacing=1.2,
    )
    ax.set_ylim(-1.0, 2.7)
    ax.set_yticks([])
    ax.set_xlim(-0.5, 42)
    ax.spines["left"].set_visible(False)
    ax.grid(axis="y", visible=False)
    ax.set_xlabel("Trading days to expiry on the eve")
    ax.set_title("(b) All event eves: median and IQR", loc="left", fontsize=8.5, color=INK)
    save(fig, 2)
    print(med)


# ---------------- Figure 1 ----------------
def figure1():
    bd = {d: g for d, g in panel[panel.N <= 30].groupby("date")}
    e0 = EV[(EV.event_type == "NFP") & (EV.eve_day == "2024-04-05")].iloc[0]  # k is close to the segment C median
    pl = PL[
        (PL.segment == "C") & (PL.wd == e0.wd) & (PL.gap == e0.gap) & (PL.k.abs() <= 0.1) & (PL.n_exp == e0.n_exp)
    ].copy()
    p0 = pl.iloc[(pl.eve_day - e0.eve_day).abs().argsort().iloc[0]]
    fig, axs = plt.subplots(1, 2, figsize=(6.5, 2.7), sharey=True, gridspec_kw={"wspace": 0.08})
    for ax, r, ttl in ((axs[0], e0, "(a) Eve of employment report, %s"), (axs[1], p0, "(b) Matched placebo eve, %s")):
        g = bd[r.eve_day]
        a, e = fit_line(g.N, g.w)
        # (w - a*N)/a: under w = a*N + e every maturity lies at k = e/a
        ax.axhline(0, color=INK2, lw=0.7)
        ax.plot([0, g.N.max() + 1], [e / a] * 2, color=INK, lw=1.2)
        ax.text(
            0.3 if e > 0.1 * a else 6.5,
            e / a + 0.05,
            ("fitted k = e/a = %.2f" % (e / a)).replace("-", "\u2212"),
            ha="left",
            va="bottom",
            fontsize=7.5,
            color=INK,
        )
        for pr in ["M", "WT", "WM"]:
            q = g[g["prod"] == pr]
            if len(q):
                ax.scatter(
                    q.N, (q.w - a * q.N) / a, s=34, color=PROD[pr][1], edgecolor="white", linewidth=1.0, zorder=3
                )
        ax.set_xlim(0, g.N.max() + 1.5)
        ax.set_xlabel("Trading days to expiry, N")
        ax.set_title(ttl % r.eve_day.date(), loc="left", fontsize=8.5, color=INK)
    axs[0].set_ylabel("(w \u2212 aN) / a\n(normal trading days)")
    axs[0].set_ylim(-0.6, 1.4)
    hs = [
        plt.Line2D([], [], ls="", marker="o", ms=6, color=PROD[pr][1], markeredgecolor="white")
        for pr in ["M", "WT", "WM"]
    ]
    axs[1].legend(hs, [PROD[pr][0] for pr in ["M", "WT", "WM"]], loc="upper right", fontsize=7, handletextpad=0.2)
    save(fig, 1)
    return e0, p0


# ---------------- Figure 3 ----------------
def figure3():
    r = pd.read_csv(P("table3.csv"))
    fig, (a, b) = plt.subplots(1, 2, figsize=(6.6, 2.7))
    a.plot([0, 1], [0, 1], color=GRAY, lw=1, ls=(0, (4, 3)), label="Added variance", zorder=1)
    for name, label, color, marker in (
        ("Least squares, unrestricted", "Unrestricted", BLUE, "o"),
        ("Two shortest expiries", "Two shortest expiries", AQUA, "^"),
        ("Least squares, non-negative", "Non-negative", ORANGE, "s"),
    ):
        d = r[r.estimator == name]
        a.plot(d.delta, d.recovered, color=color, marker=marker, ms=4, label=label)
    a.set_ylabel("Event variance recovered (normal days)")
    for name, color, marker in (
        ("Monthly + Thursday + Monday", BLUE, "o"),
        ("Monthly + Monday", AQUA, "^"),
        ("Monthly + Thursday", ORANGE, "s"),
        ("Monthly only", GRAY, "D"),
    ):
        d = r[r.estimator == "Segment C: " + name]
        b.plot(d.delta, d.auc, color=color, marker=marker, ms=4, label=name)
    b.set_ylim(0.48, 0.9)
    b.set_ylabel("AUC")
    for ax, title in ((a, "(a) Estimators"), (b, "(b) Expiry grids")):
        ax.set_xlabel("Event variance added (normal days)")
        ax.set_title(title, loc="left", fontsize=8.5, color=INK)
        ax.legend(loc="upper left")
    fig.tight_layout(w_pad=2)
    save(fig, 3)


# ---------------- Figure S1 ----------------
def iv_path(rows, lags=range(-4, 3)):
    """Log change in trading-day IV relative to the eve (-1), times 100; nearest expiry after the reaction day."""
    cal = sorted(panel.date.unique())
    pos = {d: i for i, d in enumerate(cal)}
    key = panel.set_index(["date", "expiry"])
    sig = np.sqrt(key.w / key.N)
    out = []
    for r in rows.itertuples():
        if r.reaction_day not in pos:
            continue
        g = panel[(panel.date == r.eve_day) & (panel.expiry > r.reaction_day)]
        if g.empty:
            continue
        E = g.expiry.min()
        k0 = pos[r.reaction_day]
        base = sig.get((r.eve_day, E), np.nan)
        rec = {}
        for L in lags:
            j = k0 + L
            if 0 <= j < len(cal):
                rec[L] = 100 * np.log(sig.get((cal[j], E), np.nan) / base)
        out.append(rec)
    return pd.DataFrame(out)


def figure_s1():
    types = [
        ("CPI", "U.S. CPI"),
        ("FOMC", "FOMC decision"),
        ("NFP", "U.S. employment report"),
        ("BOK", "Bank of Korea decision"),
    ]
    bc = lambda d: d[d.segment.isin(["B", "C"])]
    rng = np.random.default_rng(3)
    pp = iv_path(bc(PL))
    pm = pp.mean()
    fig, axs = plt.subplots(
        2, 2, figsize=(6.5, 4.4), sharex=True, sharey=True, gridspec_kw={"hspace": 0.35, "wspace": 0.12}
    )
    for ax, (t, lab) in zip(axs.flat, types):
        d = iv_path(bc(EV[EV.event_type == t]))
        m = d.mean()
        lo, hi = [], []
        for c in d.columns:
            v = d[c].dropna().values
            b = v[rng.integers(0, len(v), (3000, len(v)))].mean(1)
            lo.append(np.quantile(b, 0.025))
            hi.append(np.quantile(b, 0.975))
        ax.fill_between(d.columns, lo, hi, color=BLUE, alpha=0.15, lw=0)
        ax.plot(pm.index, pm.values, color=GRAY, lw=1.4, marker="o", ms=3)
        ax.plot(m.index, m.values, color=BLUE, lw=1.8, marker="o", ms=3.5)
        ax.axvline(0, color=INK2, lw=0.7, ls=(0, (3, 2)))
        ax.axhline(0, color=INK2, lw=0.6)
        ax.set_title("%s (n = %d)" % (lab, len(d)), loc="left", fontsize=8.5, color=INK)
        ax.text(2.1, m.values[-1], "Event", color=INK, fontsize=7, va="center")
        ax.text(2.1, pm.values[-1], "Placebo", color=INK2, fontsize=7, va="center")
    for ax in axs[1]:
        ax.set_xlabel("Trading days relative to reaction day")
        ax.set_xticks(list(range(-4, 3)))
    for ax in axs[:, 0]:
        ax.set_ylabel("Change in log IV since eve (%)")
    axs[0, 0].set_xlim(-4.3, 3.0)
    save(fig, "S1")


# ---------------- Figure 4 ----------------
def figure4():
    GR = [
        ("All expiries\n(segment C grid)", {"M", "WT", "WM"}, 30),
        ("Without Thursday\nweekly", {"M", "WM"}, 30),
        ("Without Monday\nweekly (segment B)", {"M", "WT"}, 30),
        ("Monthly only\n(segment A grid)", {"M"}, 45),
    ]
    bd = {d: g for d, g in panel.groupby("date")}
    TY = ["BOK", "FOMC", "CPI", "NFP", "SSG", "SSF", "HYX"]
    evC = EV[(EV.segment == "C") & EV.event_type.isin(TY)]
    plC = PL[PL.segment == "C"]

    def kk(d, prods, nmax):
        g = bd.get(d)
        if g is None:
            return np.nan
        g = g[g["prod"].isin(prods) & (g.N <= nmax)]
        if g.N.nunique() < 2:
            return np.nan
        a, e = fit_line(g.N, g.w)
        return e / a if a > 0 else np.nan

    fig, axs = plt.subplots(1, 4, figsize=(6.5, 2.3), sharey=True, gridspec_kw={"wspace": 0.12})
    for ax, (lab, prods, nmax) in zip(axs, GR):
        ke = evC.eve_day.map(lambda d: kk(d, prods, nmax))
        kp = plC.eve_day.map(lambda d: kk(d, prods, nmax))
        e = evC.assign(k=ke).dropna(subset=["k"])
        p = plC.assign(k=kp).dropna(subset=["k"])
        m = p[p.set_index(["wd", "gap"]).index.isin(list(e.set_index(["wd", "gap"]).index))]
        auc = stats.mannwhitneyu(e.k, m.k).statistic / (len(e) * len(m))
        for s, col, z in ((m.k, GRAY, 2), (e.k, BLUE, 3)):
            x = np.sort(s.values)
            y = np.arange(1, len(x) + 1) / len(x)
            ax.step(np.r_[x[0], x], np.r_[0, y], where="post", color=col, lw=1.6, zorder=z)
        ax.set_xscale("symlog", linthresh=0.1)
        ax.set_xlim(-5, 10)
        ax.set_xticks([-1, 0, 1, 10])
        ax.set_xticklabels(["\u22121", "0", "1", "10"])
        ax.set_title(lab, loc="left", fontsize=7.5, color=INK)
        ax.text(0.97, 0.06, "AUC %.2f" % auc, transform=ax.transAxes, ha="right", fontsize=7.5, color=INK)
        ax.set_xlabel("k (normal days)")
    axs[0].set_ylabel("Cumulative share")
    axs[0].text(0.36, 0.20, "Events", color=BLUE, fontsize=7.5, transform=axs[0].transAxes)
    axs[0].text(0.10, 0.66, "Placebo", color=GRAY, fontsize=7.5, transform=axs[0].transAxes)
    save(fig, 4)


if __name__ == "__main__":
    import sys

    which = sys.argv[1:] or ["1", "2", "3", "4", "S1"]
    for w in which:
        r = {"1": figure1, "2": figure2, "3": figure3, "4": figure4, "S1": figure_s1}[w]()
        if w == "1":
            print(
                "Figure 1 example: event",
                r[0].eve_day.date(),
                "k=%.2f" % r[0].k,
                "/ placebo",
                r[1].eve_day.date(),
                "k=%.2f" % r[1].k,
            )
