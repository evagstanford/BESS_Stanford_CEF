"""
Charts for the sizing stage, drawn from saved CSVs (no LP runs).

    python charts.py            # redraw all five from the committed results folders

  buildout_timeline.png  results_buildout_2025   best phased fleet per duration as a timeline, with NPV
  buildout_fleet.png     results_buildout_2025   installed MW by year, best phased vs build-once (step chart)
  lifetime_npv.png       results_lifetime_2025   lifetime NPV vs MW at three EIA growth rates
  sweep_npv.png          results_sweep_2025      15-yr NPV vs MW at fixed load multipliers
  tornado.png            results_lifetime_2025   one-at-a-time sensitivity of the best battery's NPV
  timeline_15x8.png      results_finalists_2025  simplified 2027-2041 timeline of 15 MW x 8h (milestones, savings, NPV)
  savings_by_year.png    results_finalists_2025  nominal savings per year for 15 MW x 8h
Lifetime, tornado, savings and timeline use the 2023-25 weather average from weather_avg.py when present.

buildout.py, lifetime.py and size_sweep.py call the same functions, so a re-run gives the same charts.
"""
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import FancyBboxPatch, Patch

# reference categorical palette (dataviz skill), fixed per duration across every chart
DUR_COL = {2.0: "#257de0", 4.0: "#f47230", 8.0: "#00b894"}
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
UP, DOWN = "#257de0", "#f47230"          # tornado: raises / lowers NPV
LIFE = 15                                # battery life, yr (m.Econ().years)


def _style(ax, grid_axis="both"):
    ax.grid(axis=grid_axis, color=GRID, lw=.6); ax.set_axisbelow(True)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)


def _best_legend(ax, entries, loc, title):
    """Key for the best sizes: a colored star per duration, text in ink."""
    handles = [Line2D([], [], ls="", marker="*", ms=12, color=DUR_COL.get(h, "#888888"), mec="white")
               for h, _ in entries]
    lg = ax.legend(handles, [t for _, t in entries], loc=loc, fontsize=7.5, title=title, title_fontsize=7.5,
                   frameon=True, framealpha=1, edgecolor=GRID, handletextpad=.3, borderpad=.6)
    lg._legend_box.align = "left"
    return lg


# ---------------------------------------------------------------- build-out timeline
def _parse_schedule(lbl):
    """'15 MW 2027 + 25 MW 2041 (8 h)' -> [(2027, 15.0), (2041, 25.0)]"""
    out = []
    for part in lbl.split(" (")[0].split(" + "):
        P, y = part.split(" MW ")
        out.append((int(y), float(P)))
    return out


def plot_buildout_timeline(best: pd.DataFrame, sched: pd.DataFrame, out_png, start=2027, ramp_end=2041,
                           growth_end=1.3, year=2025):
    """best/sched: buildout_best.csv / buildout_schedules.csv. Base variant only."""
    base_v = best.variant.iloc[0]
    b = best[best.variant == base_v].set_index("hours")
    hours = sorted(b.index, reverse=True)                     # 8 h (recommended) first
    plans = {h: _parse_schedule(b.loc[h, "best_schedule"]) for h in hours}
    end = max(y for p in plans.values() for y, _ in p) + LIFE  # first year after the last retirement
    x0, x1 = start - 0.6, end + 0.6

    fig = plt.figure(figsize=(12, 1.6 + 2.45 * len(hours) + 0.9))
    gs = fig.add_gridspec(1 + len(hours), 1, height_ratios=[0.9] + [max(len(p), 2) + 1.6 for p in plans.values()],
                          hspace=0.55)

    # load path strip (its own axis: multiplier, not MW)
    axl = fig.add_subplot(gs[0])
    yrs = np.arange(start, end + 1)
    g = 1 + (growth_end - 1) * np.clip((yrs - start) / (ramp_end - start), 0, 1)
    axl.fill_between(yrs, 1.0, g, color="#d9d9d9", lw=0)
    axl.plot(yrs, g, color=INK2, lw=2)
    axl.set_xlim(x0, x1); axl.set_ylim(0.98, growth_end + 0.06)
    axl.set_yticks([1.0, growth_end]); axl.set_yticklabels([f"x1.0", f"x{growth_end:g}"], fontsize=8, color=INK2)
    axl.set_ylabel("campus\nload", fontsize=8.5, color=INK, rotation=0, ha="right", va="center")
    axl.tick_params(axis="x", labelbottom=False, length=0)
    _style(axl, "x")
    axl.spines["left"].set_visible(False)
    axl.text(ramp_end, growth_end + 0.03, f"  load reaches x{growth_end:g} in {ramp_end}, flat after",
             fontsize=7.5, color=INK2, va="bottom")

    for k, h in enumerate(hours):
        ax = fig.add_subplot(gs[k + 1], sharex=axl)
        col = DUR_COL.get(h, "#888888")
        row = b.loc[h]
        plan = sorted(plans[h])
        n = len(plan)
        # one lane per tranche, top to bottom in install order
        for lane, (y, P) in enumerate(plan):
            yc = n - lane
            ax.add_patch(FancyBboxPatch((y, yc - 0.32), LIFE, 0.64, boxstyle="round,pad=0,rounding_size=0.18",
                                        fc=col, ec="none", alpha=0.22))
            ax.add_patch(FancyBboxPatch((y, yc - 0.32), 0.35, 0.64, boxstyle="round,pad=0,rounding_size=0.1",
                                        fc=col, ec="none"))
            ax.text(y + 0.7, yc, f"{P:g} MW x {h:g} h  ({P * h:g} MWh)", va="center", fontsize=9.5,
                    color=INK, fontweight="bold")
            ax.text(y + LIFE - 0.4, yc, f"installed {y}, retires after {y + LIFE - 1}", va="center",
                    ha="right", fontsize=8, color=INK2)
        # fleet total by period
        yrs_ = np.arange(start, end)
        fleet = np.array([sum(P for y, P in plan if y <= t < y + LIFE) for t in yrs_])
        brk = [0] + [i for i in range(1, len(fleet)) if fleet[i] != fleet[i - 1]] + [len(fleet)]
        for i0, i1 in zip(brk[:-1], brk[1:]):
            if fleet[i0] == 0:
                continue
            ax.plot([yrs_[i0] + .08, yrs_[i1 - 1] + 1 - .08], [0, 0], color=INK2, lw=2.5, solid_capstyle="butt")
            lab = f"{fleet[i0]:g} MW" if i1 - i0 > 1 else f"{fleet[i0]:g}"
            ax.text((yrs_[i0] + yrs_[i1 - 1] + 1) / 2, -0.28, lab, ha="center", va="top", fontsize=7.5, color=INK)
        ax.text(x0, 0, "fleet  ", ha="right", va="center", fontsize=8, color=INK2)
        ax.set_ylim(-0.85, n + 0.6)
        ax.set_yticks([])
        _style(ax, "x")
        ax.spines["left"].set_visible(False)
        ax.tick_params(axis="x", labelbottom=True, labelsize=8.5, colors=INK)

        # headline numbers
        s = sched[(sched.variant == base_v) & (sched.schedule == row.best_schedule)]
        once = row.best_once.split(" (")[0]
        title = (f"{h:g}-hour batteries{' (recommended)' if k == 0 else ''}:  NPV {row.best_npv:+.1f} \\$M,  "
                 f"\\${row.best_eav:.1f}M/yr equivalent annual value  ({row.best_horizon})")
        ax.set_title(title, loc="left", fontsize=10.5, color=INK, pad=30)
        sub = (f"vs. building {once} once: NPV {row.once_npv:+.1f} \\$M, \\${row.once_eav:.1f}M/yr ({row.once_horizon}).")
        if len(s):
            s = s.iloc[0]
            sub += (f"\nPV of benefits: avoided RA \\${s.pv_ra:.0f}M, avoided shedding at VOLL \\${s.pv_reliability:.0f}M, "
                    f"demand charge \\${s.pv_demand:.0f}M, energy \\${s.pv_energy:.0f}M;  costs: capex \\${-s.pv_capex:.0f}M, "
                    f"top-ups \\${-s.pv_augmentation:.0f}M, O&M \\${-s.pv_om:.0f}M")
        ax.text(0, 1.02, sub, transform=ax.transAxes, fontsize=7.5, color=INK2, va="bottom")
    ax.set_xlim(x0, x1)

    fig.suptitle(f"Best phased battery build-out from {start}  ({year} prices and load shape, "
                 f"load x1.0 -> x{growth_end:g} by {ramp_end})", fontsize=12, color=INK, x=.01, ha="left", y=.995)
    fig.text(.01, .008,
             "NPV and equivalent annual value (EAV = NPV x capital recovery factor) at 5 % nominal, 2027 dollars. Each battery runs 15 yr "
             "at nameplate (day-1 oversize + 5-yr top-ups, PNNL). Capex on the NREL 2025 mid cost path, no ITC.\n"
             "Schedules end in different years, so compare EAV, not NPV. VOLL \\$15k/MWh; RA \\$38 Jul-Sep / \\$14 other. "
             "Searched: first battery in 2027 + up to two additions in 5 MW steps, fleet <= 50 MW.",
             fontsize=7, color=INK2)
    fig.subplots_adjust(left=.085, right=.985, top=.9, bottom=.09)
    fig.savefig(out_png, dpi=160); plt.close(fig)


# ---------------------------------------------------------------- build-out: installed MW step chart (original view)
def plot_buildout_fleet(best: pd.DataFrame, out_png, start=2027, ramp_end=2041, growth_end=1.3, year=2025):
    """Installed MW by year for the best phased and best build-once schedule per duration, plus the load path."""
    base_v = best.variant.iloc[0]
    hours = sorted(best.hours.unique())
    growth_at = lambda y: 1 + (growth_end - 1) * min(max((y - start) / (ramp_end - start), 0.0), 1.0)
    fig, (ax, axg) = plt.subplots(2, 1, figsize=(9, 6.2), sharex=True, gridspec_kw=dict(height_ratios=[3, 1.2]))
    last_ret = max(y for lbl in best.best_schedule for y, _ in _parse_schedule(lbl)) + LIFE
    yrs = np.arange(start, last_ret + 1)
    for h in hours:
        col = DUR_COL.get(h, "#888888")
        bb = best[(best.hours == h) & (best.variant == base_v)].iloc[0]
        for sched_lbl, ls, npv_ in ((bb.best_schedule, "-", bb.best_npv), (bb.best_once, ":", bb.once_npv)):
            sch = _parse_schedule(sched_lbl)
            fl = [sum(P for k, P in sch if k <= y < k + LIFE) for y in yrs]
            ax.step(yrs, fl, where="post", ls=ls, color=col, lw=2,
                    label=f"{h:g} h {'best phased' if ls == '-' else 'best build-once'}: "
                          f"{sched_lbl.split(' (')[0]}  (NPV {npv_:+.1f} \\$M)")
    ax.set_ylabel("installed MW", color=INK)
    ax.legend(fontsize=7.5, frameon=False, loc="upper left")
    axg.plot(yrs, [growth_at(y) for y in yrs], color=INK2, lw=2)
    axg.set_ylabel("load multiplier", color=INK)
    for x in (ax, axg):
        _style(x)
    fig.suptitle(f"Battery build-out from {start}: installed MW by year ({year} prices, load x1.0 -> x{growth_end:g} by {ramp_end})",
                 fontsize=10.5, color=INK)
    fig.text(.01, .01, "Each tranche runs 15 yr at nameplate: oversize + 5-yr DC-block top-ups for linear fade (PNNL LFP, 40 % per 3,840 cycles); "
             "O&M \\$4.59/kW-yr excl. augmentation (PNNL).\nCapex, O&M and top-ups on the NREL 2025 mid cost path. No ITC. "
             "VOLL \\$15k/MWh; RA \\$38 Jul-Sep / \\$14 other. Cash flows until the last tranche retires.",
             fontsize=7, color=INK2)
    fig.tight_layout(rect=(0, .05, 1, .95))
    fig.savefig(out_png, dpi=150); plt.close(fig)


# ---------------------------------------------------------------- simplified life timeline for one battery
def plot_battery_timeline(sby: pd.DataFrame, life_best: pd.DataFrame, tornado: pd.DataFrame, bo_best: pd.DataFrame,
                          out_png, battery="15 MW x 8h", rate=0.0125, weather=None):
    """Milestones of one battery's life (install, top-ups, payback, end of life) with savings and NPV.
    sby: results_finalists_2025/savings_by_year.csv; life_best: lifetime_best.csv; tornado: tornado.csv;
    bo_best: buildout_best.csv (for the follow-on battery). Type sizes match heatwave_compare_15x8.png."""
    P, h = float(battery.split(" MW")[0]), float(battery.split("x ")[1].rstrip("h"))
    y = sby[sby.battery == battery].sort_values("year").copy()
    y["gross"] = y[["energy", "demand", "ra", "reliability"]].sum(axis=1)
    op = y[y.capex == 0]
    start, end = int(op.year.min()), int(op.year.max())
    capex = -y.capex.sum() / 1e6
    tops = [(int(r.year), -r.augmentation / 1e6) for r in op.itertuples() if r.augmentation < -1]
    cum = y.net.cumsum()
    payback = int(y.year[cum >= 0].iloc[0]) if (cum >= 0).any() else None
    lb = life_best[(life_best.rate.round(4) == round(rate, 4))]
    if "npv" in y.columns:
        npv = float(y.npv.iloc[0])
    else:
        lbb = lb[lb.best_battery == battery]
        npv = float(lbb.best_npv.iloc[0]) if len(lbb) else None
    g0, g1 = (float(lb.load_2027.iloc[0]), float(lb.load_2041.iloc[0])) if len(lb) else (None, None)
    itc = tornado[tornado.input.str.startswith("ITC")]
    npv_itc = float(itc.npv_b.iloc[0]) if len(itc) else None
    nxt = None
    b8 = bo_best[(bo_best.hours == h) & bo_best.variant.str.startswith("base")]
    if len(b8):
        later = [(yy, PP) for yy, PP in _parse_schedule(b8.best_schedule.iloc[0]) if yy > start]
        if later:
            nxt = later[-1]
    nm = battery.replace(" x ", " × ")
    TOP = "#ee7fac"
    col = DUR_COL.get(h, "#00b894")

    with plt.rc_context({"font.size": 13}):
        fig, ax = plt.subplots(figsize=(11, 4.25))
        ax.set_xlim(start - .4, end + 1.4); ax.set_ylim(.215, .825); ax.axis("off")
        # life bar
        bar_y, bar_h = .50, .11
        ax.add_patch(plt.Rectangle((start, bar_y - bar_h / 2), end + 1 - start, bar_h, fc=col, ec="none", alpha=.22))
        ax.text((start + end + 1) / 2, bar_y, f"{nm}  ·  {P * h:g} MWh  ·  Operating {start}–{end}",
                ha="center", va="center", fontsize=14.5, fontweight="bold", color=INK)
        for yr in range(start, end + 2):
            ax.plot([yr, yr], [bar_y - bar_h / 2, bar_y - bar_h / 2 - .025], color=INK2, lw=1)
            if (yr - start) % 2 == 0 and yr <= end:
                ax.text(yr, bar_y - bar_h / 2 - .035, str(yr), ha="center", va="top", fontsize=12, color=INK2)
        # milestones, all on one row: (x, year, event, detail, marker color)
        ms = [(start, start, "Install", f"Capex \\${capex:.1f}M", INK)]
        for i, (yr, amt) in enumerate(tops):
            ms.append((yr, yr, f"Top-Up {i + 1}", f"\\${amt:.1f}M Modules", TOP))
        if payback:
            ms.append((payback + .5, payback, "Pays Back", "Breakeven", col))
        end_detail = "End of Life"
        if nxt:
            end_detail = f"Next: ~{nxt[1]:g} MW × {h:g}h\nif Load Grows"
        ms.append((end + 1, end, "Retire", end_detail, INK))
        y_year, y_event, y_det = .815, .765, .72
        for x, yr, ev, det, c in sorted(ms, key=lambda t: t[0]):
            n_det = det.count("\\n") + 1
            ax.plot([x, x], [bar_y + bar_h / 2, y_det - .046 * n_det - .012], color=c, lw=1.6)
            ax.plot(x, bar_y + bar_h / 2, marker="D", ms=11, color=c, mec="white", mew=1.5, zorder=5)
            ha = "left" if x <= start else ("right" if x >= end + 1 else "center")
            ax.text(x, y_year, str(yr), ha=ha, va="top", fontsize=17, fontweight="bold", color=INK)
            ax.text(x, y_event, ev, ha=ha, va="top", fontsize=14.5, fontweight="bold", color=INK)
            ax.text(x, y_det, det, ha=ha, va="top", fontsize=13, color=INK, linespacing=1.15)
        # savings and load under the bar
        s0, s1 = op.gross.iloc[0] / 1e6, op.gross.iloc[-1] / 1e6
        ay = .305
        ax.annotate("", xy=(end + 1, ay), xytext=(start, ay),
                    arrowprops=dict(arrowstyle="-|>", color=col, lw=3, mutation_scale=22))
        ax.text(start, ay + .018, f"Savings \\${s0:.1f}M/yr", ha="left", va="bottom", fontsize=15, fontweight="bold",
                color=INK)
        ax.text(end + 1, ay + .018, f"\\${s1:.1f}M/yr", ha="right", va="bottom", fontsize=15, fontweight="bold",
                color=INK)
        if g0:
            ax.text((start + end + 1) / 2, ay + .018, f"Campus Load ×{g0:.2f} → ×{g1:.2f} ({rate:.2%}/yr)",
                    ha="center", va="bottom", fontsize=13, color=INK2)
        if npv is not None:
            txt = f"Lifetime NPV \\${npv:.1f}M"
            if npv_itc is not None:
                txt += f"  ·  \\${npv_itc:.1f}M with 30% ITC"
            ax.text(start, ay - .02, txt, ha="left", va="top", fontsize=16, fontweight="bold", color=INK)
        fig.suptitle(f"{nm} Battery: Timeline {start}–{end}" + (f" ({weather} Weather)" if weather else ""),
                     x=.012, ha="left", fontsize=18, y=.975)
        fig.subplots_adjust(left=.02, right=.98, top=.885, bottom=.01)
        fig.savefig(out_png, dpi=170); plt.close(fig)


# ---------------------------------------------------------------- savings by year, one battery
STREAMS = [("energy", "Energy (LMP)", "#257de0"), ("demand", "B-20 Demand Charge", "#6a4ce2"),
           ("ra", "Avoided RA", "#00b894"), ("reliability", "Avoided Unserved Load (VOLL)", "#f2a600"),
           ("om", "O&M", "#f47230"), ("augmentation", "Augmentation Top-Ups", "#ee7fac")]


def plot_savings_by_year(sby: pd.DataFrame, out_png, battery="15 MW x 8h", rate=0.0125, weather="2025",
                         escalation=0.025, npv=None):
    """Stacked nominal savings per year for one battery, bold yearly totals, capex / payback / NPV headline.
    sby: savings_by_year*.csv (lifetime_npv by_year rows, column battery; optional column npv)."""
    y = sby[sby.battery == battery].sort_values("year")
    op = y[y.capex == 0]
    cum = y.net.cumsum()
    pb = y.year[cum >= 0]
    payback = f"Pays Back in {int(pb.iloc[0])}" if len(pb) else "No Payback in 15 Years"
    if npv is None and "npv" in y.columns:
        npv = float(y.npv.iloc[0])
    with plt.rc_context({"font.size": 13}):
        fig, ax = plt.subplots(figsize=(13, 7.6))
        up = np.zeros(len(op)); dn = np.zeros(len(op))
        for k, lab, c in STREAMS:
            v = op[k].values / 1e6
            ax.bar(op.year, np.clip(v, 0, None), bottom=up, color=c, edgecolor="white", lw=1.2, width=.78, label=lab)
            ax.bar(op.year, np.clip(v, None, 0), bottom=dn, color=c, edgecolor="white", lw=1.2, width=.78)
            up += np.clip(v, 0, None); dn += np.clip(v, None, 0)
        for x_, u, d_ in zip(op.year, up, dn):      # yearly totals, bold
            ax.text(x_, u + .12, f"\\${u:.1f}M", ha="center", va="bottom", fontsize=12.5, fontweight="bold", color=INK)
            if d_ < -1:                               # top-up years
                ax.text(x_, d_ - .12, f"−\\${-d_:.1f}M", ha="center", va="top", fontsize=12.5, fontweight="bold",
                        color=INK)
        ax.axhline(0, color=INK, lw=1); _style(ax, "y")
        ax.set_ylim(dn.min() - 1.0, up.max() + 1.0)
        ax.set_xticks(op.year[::2])
        ax.tick_params(labelsize=14, colors=INK)
        ax.set_ylabel("Savings per Year (Nominal \\$M)", fontsize=15)
        head = f"Capex \\${-y.capex.sum() / 1e6:.1f}M in {int(op.year.min())}   ·   {payback}"
        if npv is not None:
            head += f"   ·   Lifetime NPV \\${npv:.1f}M"
        ax.set_title(head, loc="left", fontsize=15.5, fontweight="bold", color=INK, pad=12)
        h, l = ax.get_legend_handles_labels()
        fig.legend(h[:len(STREAMS)], l[:len(STREAMS)], loc="upper right", ncol=3, frameon=True, fancybox=False,
                   edgecolor=INK2, framealpha=1, fontsize=13.5, bbox_to_anchor=(.985, .875), borderpad=.7,
                   borderaxespad=0, columnspacing=1.6)
        fig.suptitle(f"What Stanford Saves Each Year with {battery.replace(' x ', ' × ')}",
                     x=.012, ha="left", fontsize=18, y=.985)
        fig.text(.012, .925, f"{rate:.2%}/yr Load Growth · {weather} Weather · Prices Escalated {escalation:.1%}/yr",
                 ha="left", va="top", fontsize=14, color=INK2)
        fig.subplots_adjust(left=.075, right=.985, top=.685, bottom=.075)
        fig.savefig(out_png, dpi=160); plt.close(fig)


# ---------------------------------------------------------------- lifetime NPV vs MW
def plot_lifetime_npv(curves: pd.DataFrame, best: pd.DataFrame, out_png, year=2025, weather=None):
    """Lifetime NPV vs MW, one panel per load-growth rate, stacked vertically.
    Type sizes and boxed key match results_finalists_2025/heatwave_compare_15x8.png."""
    rates = sorted(curves.rate.unique())
    hours = sorted(curves.hours.unique())
    with plt.rc_context({"font.size": 13}):
        fig, axs = plt.subplots(len(rates), 1, figsize=(7.2, 3.9 * len(rates) + 3.2), sharex=True, sharey=True,
                                squeeze=False)
        for ax, r in zip(axs[:, 0], rates):
            entries = []
            for h in hours:
                col = DUR_COL.get(h, "#888888")
                c = curves[(curves.rate == r) & (curves.hours == h)].sort_values("power_mw")
                ax.plot(c.power_mw, c.npv, "-o", color=col, lw=2.2, ms=7)
                bb = best[(best.rate == r) & (best.hours == h)].iloc[0]
                ax.plot(bb.best_mw, bb.best_npv, marker="*", ms=32, color=col, mec="white", mew=1.6, zorder=6)
                sign = "+" if bb.best_npv >= 0 else "−"
                # NPV in bold (mathtext; default fontset is DejaVu Sans, same as the text)
                entries.append((h, f"{h:g}-Hour: {bb.best_mw:g} MW, " + r"$\mathbf{" + sign + r"\$" +
                                f"{abs(bb.best_npv):.1f}M" + "}$"))
            lg = ax.legend([Line2D([], [], ls="", marker="*", ms=22, color=DUR_COL.get(h, "#888888"), mec="white")
                            for h, _ in entries], [t for _, t in entries], loc="lower left", fontsize=12.5,
                           title="Best Size (★)", title_fontsize=12.5, frameon=True, fancybox=False, framealpha=1,
                           edgecolor=INK2, handletextpad=.3, borderpad=.6)
            lg._legend_box.align = "left"
            ax.axhline(0, color=INK, lw=.9)
            _style(ax)
            ax.tick_params(labelsize=14, colors=INK)
            ax.set_ylabel("Lifetime NPV (\\$M)", fontsize=15, color=INK)
            bb = best[best.rate == r].iloc[0]
            # panel label inside the plot (top left) so the rows can sit flush
            ax.text(.02, .965, f"{r:.2%}/yr Load Growth", transform=ax.transAxes, ha="left", va="top",
                    fontsize=18, fontweight="bold", color=INK, bbox=dict(fc="white", ec="none", pad=1.5))
            ax.text(.02, .80, f"×{bb.load_2027:.2f} in 2027 → ×{bb.load_2041:.2f} in 2041", transform=ax.transAxes,
                    ha="left", va="top", fontsize=13, color=INK, bbox=dict(fc="white", ec="none", pad=1.5))
        lo, hi = curves.npv.min(), curves.npv.max()
        axs[0, 0].set_ylim(lo - .06 * (hi - lo), hi + .48 * (hi - lo))   # headroom for the in-plot panel label
        axs[-1, 0].set_xlabel("Battery Power (MW)", fontsize=15, color=INK)
        handles = [Line2D([], [], color=DUR_COL[h], lw=2.2, marker="o", ms=7, label=f"{h:g}-Hour Battery") for h in hours]
        handles.append(Line2D([], [], ls="", marker="*", ms=22, color=INK2, mec="white", label="Best Size per Duration"))
        fh = fig.get_figheight()
        fig.legend(handles=handles, loc="upper center", ncol=2, frameon=True, fancybox=False,
                   edgecolor=INK2, framealpha=1, fontsize=13.5, bbox_to_anchor=(.5, 1 - 1.0 / fh),
                   handlelength=2.0, columnspacing=1.6, borderpad=.7)
        fig.text(.012, 1 - 0.62 / fh, f"Installed 2027 · {weather or year} Weather", fontsize=14, color=INK2,
                 ha="left", va="top")
        fig.suptitle("Lifetime NPV by Battery Size", fontsize=18, color=INK,
                     x=.012, ha="left", y=1 - 0.12 / fh)
        fig.subplots_adjust(left=.15, right=.975, top=1 - 2.25 / fh, bottom=1.0 / fh, hspace=.05)
        fig.savefig(out_png, dpi=170); plt.close(fig)


# ---------------------------------------------------------------- sweep NPV vs MW
def plot_sweep_npv(t: pd.DataFrame, ra_base: str, out_png, year=2025):
    """t: sweep_npv.csv rows (all RA schemes); only ra_base is drawn."""
    base = t[t.ra_scheme == ra_base]
    growth = sorted(base.growth.unique())
    hours = sorted(base.hours.unique())
    nc = 2 if len(growth) > 1 else 1
    nr = int(np.ceil(len(growth) / nc))
    fig, axs = plt.subplots(nr, nc, figsize=(6.2 * nc, 3.9 * nr + 1.4), squeeze=False)
    for ax in axs.flat[len(growth):]:
        ax.set_visible(False)
    for ax, gs in zip(axs.flat, growth):
        entries = []
        for h in hours:
            col = DUR_COL.get(h, "#888888")
            for itc, ls, mfc in ((0.0, "-", col), (0.3, "--", "white")):
                s_ = base[(base.growth == gs) & (base.hours == h) & (base.itc == itc)].sort_values("power_mw")
                ax.plot(s_.power_mw, s_.npv, ls, color=col, lw=2, marker="o", ms=6, mfc=mfc, mec=col, mew=1.5)
                if itc == 0.0 and len(s_):
                    bb = s_.loc[s_.npv.idxmax()]
                    ax.plot(bb.power_mw, bb.npv, marker="*", ms=16, color=col, mec="white", mew=1.2, zorder=6)
                    entries.append((h, f"{h:g} h: {bb.power_mw:g} MW, {bb.npv:+.1f} \\$M"))
        _best_legend(ax, entries, "lower left" if gs < 1.25 else "lower right", "best, no ITC (★)")
        ax.axhline(0, color=INK, lw=.8)
        _style(ax)
        ax.set_xlabel("battery power (MW)", color=INK)
        ax.set_ylabel("15-yr NPV (\\$M)", color=INK)
        ax.set_title(f"load x{gs:.1f}" + ("  (today's load)" if gs == 1.0 else ""), fontsize=10, color=INK)
    handles = []
    for h in hours:
        handles.append(Line2D([], [], color=DUR_COL[h], lw=2, marker="o", ms=6, label=f"{h:g} h, no ITC"))
        handles.append(Line2D([], [], color=DUR_COL[h], lw=2, ls="--", marker="o", ms=6, mfc="white",
                              mec=DUR_COL[h], mew=1.5, label=f"{h:g} h, 30 % ITC"))
    fh = fig.get_figheight()
    fig.legend(handles=handles, loc="upper center", ncol=len(handles), fontsize=8, frameon=False,
               bbox_to_anchor=(.5, 1 - 0.95 / fh))
    fig.suptitle(f"15-year NPV by battery size at fixed load levels ({year} prices, RA "
                 f"{ra_base.replace('$', chr(92) + '$')}/kW-mo)", fontsize=11, color=INK, y=1 - 0.12 / fh)
    fig.text(.5, 1 - 0.55 / fh, "Color = duration; solid = no ITC, dashed hollow = 30 % ITC. Each dot is one size; the star "
             "is the best no-ITC size per duration. Y-axes differ by panel: at x1.2-1.3 avoided shedding at VOLL dominates.",
             ha="center", fontsize=8, color=INK2)
    fig.text(.01, .01, "Capex \\$217/kWh + \\$335/kW incl. day-1 oversize for fade; fade 40 % per 3,840 full cycles (PNNL LFP); "
             "top-ups every 5 yr hold nameplate MWh, DC block at NREL mid-case \\$/kWh (no ITC on top-ups).\nFixed O&M \\$4.59/kW-yr "
             "excl. augmentation (PNNL). 5 % nominal discount, 2.5 % escalation. Load held at the panel's level for all 15 years.",
             fontsize=7, color=INK2)
    fig.tight_layout(rect=(0, .05, 1, 1 - 1.25 / fh))
    fig.savefig(out_png, dpi=150); plt.close(fig)


# ---------------------------------------------------------------- tornado
def plot_tornado(tor: pd.DataFrame, base: float, battery: str, rate: float, out_png, year=2025, weather=None):
    """tor: tornado.csv (input, low_label, npv_a, high_label, npv_b). Bars colored by direction."""
    tor = tor.assign(span=(tor.npv_a - tor.npv_b).abs()).sort_values("span", ascending=True)
    fig, ax = plt.subplots(figsize=(9.5, 0.55 * len(tor) + 2.3))
    y = np.arange(len(tor))
    for yi, rw in zip(y, tor.itertuples(index=False)):
        for v, lab in ((rw.npv_a, rw.low_label), (rw.npv_b, rw.high_label)):
            width = abs(v - base)
            if width < 0.05:      # this side is the base case itself: no bar
                continue
            right = v >= base
            ax.barh(yi, width, left=min(base, v), height=.6, color=UP if right else DOWN, edgecolor="white", lw=1.5)
            ax.text(v + (0.4 if right else -0.4), yi, f"{lab}: {v:+.1f}", va="center",
                    ha="left" if right else "right", fontsize=7.5, color=INK)
    ax.axvline(base, color=INK, lw=1.2)
    ax.text(base, len(tor) - 0.35, f"base case {base:+.1f}", ha="center", va="bottom", fontsize=8, color=INK,
            bbox=dict(fc="white", ec="none", pad=1.5))
    ax.set_yticks(y); ax.set_yticklabels(tor.input, fontsize=8.5, color=INK)
    ax.set_xlabel("lifetime NPV (\\$M)", color=INK)
    lo_x, hi_x = min(tor.npv_a.min(), tor.npv_b.min(), base), max(tor.npv_a.max(), tor.npv_b.max(), base)
    pad = (hi_x - lo_x) * 0.45 + 1
    ax.set_xlim(min(lo_x - pad, -1), hi_x + pad)
    ax.set_ylim(-0.6, len(tor) + 0.2)
    ax.axvline(0, color=INK2, lw=.6, ls=":")
    _style(ax, "x")
    ax.spines["left"].set_visible(False)
    ax.set_title(f"What moves the NPV of {battery}?\nInstalled 2027, load +{rate:.2%}/yr, "
                 f"{(weather + ' weather') if weather else (str(year) + ' prices')}: "
                 f"base {base:+.1f} \\$M", fontsize=10.5, color=INK)
    ax.legend(handles=[Patch(color=UP, label="raises NPV"), Patch(color=DOWN, label="lowers NPV")],
              frameon=False, fontsize=8, loc="lower right")
    fig.text(.01, .01, "Each row changes one input to the labeled value(s), all else at base; a row with one bar has the base case "
             "as its other value. Largest effect at top.\nRA bars revalue the base dispatch (tuned for \\$38/\\$14). "
             + ("Weather-year bar: one year's load and prices instead of the average.\n"
                "Heat-wave bar: 2022 load with 2023–25 prices (heatwave_stress.py)." if weather else
                "Price-year bar re-dispatches with that year's prices and load shape (2022-2025 tested; 2025 is the lowest)."),
             fontsize=7, color=INK2)
    fig.tight_layout(rect=(0, .08, 1, 1))
    fig.savefig(out_png, dpi=150); plt.close(fig)


if __name__ == "__main__":
    import os
    import npv_report
    W = "2023_25"                       # weather_avg.py output suffix; base case = average of 2023-2025 weather
    WL = "2023–25"
    have = lambda p: os.path.exists(p)
    bo = "results_buildout_2025"
    plot_buildout_timeline(pd.read_csv(f"{bo}/buildout_best.csv"), pd.read_csv(f"{bo}/buildout_schedules.csv"),
                           f"{bo}/buildout_timeline.png")
    plot_buildout_fleet(pd.read_csv(f"{bo}/buildout_best.csv"), f"{bo}/buildout_fleet.png")
    lt, fi, sw = "results_lifetime_2025", "results_finalists_2025", "results_sweep_2025"
    avg = have(f"{lt}/lifetime_curves_{W}.csv") and have(f"{lt}/lifetime_best_{W}.csv")
    curves = pd.read_csv(f"{lt}/lifetime_curves_{W}.csv" if avg else f"{lt}/lifetime_curves.csv")
    best = pd.read_csv(f"{lt}/lifetime_best_{W}.csv" if avg else f"{lt}/lifetime_best.csv")
    plot_lifetime_npv(curves, best, f"{lt}/lifetime_npv.png", weather=WL if avg else None)
    rates = sorted(best.rate.unique()); mid = rates[len(rates) // 2]
    tor_p = f"{lt}/tornado_{W}.csv" if have(f"{lt}/tornado_{W}.csv") else f"{lt}/tornado.csv"
    tor = pd.read_csv(tor_p)
    tbat = "15 MW x 8h"
    base = float(tor[tor.input.str.startswith("ITC")].npv_a.iloc[0])      # the 0% ITC side is the base case
    plot_tornado(tor, base, tbat, mid, f"{lt}/tornado.png", weather=WL if W in tor_p else None)
    plot_sweep_npv(pd.read_csv(f"{sw}/sweep_npv.csv"), npv_report.RA_BASE, f"{sw}/sweep_npv.png")
    sby_p = f"{fi}/savings_by_year_{W}.csv" if have(f"{fi}/savings_by_year_{W}.csv") else f"{fi}/savings_by_year.csv"
    sby = pd.read_csv(sby_p)
    wl = WL if W in sby_p else "2025"
    plot_savings_by_year(sby, f"{fi}/savings_by_year.png", battery=tbat, rate=mid, weather=wl)
    plot_battery_timeline(sby, best, tor, pd.read_csv(f"{bo}/buildout_best.csv"), f"{fi}/timeline_15x8.png",
                          weather=wl)
    print("charts redrawn")
