from __future__ import annotations

import math
from typing import Literal

import numpy as np
import pandas as pd
import torch
from torch import nn, Tensor
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset
from sklearn.preprocessing import StandardScaler
import matplotlib
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation
from matplotlib.collections import LineCollection
from matplotlib.patches import (ConnectionPatch, Ellipse, FancyArrowPatch,
                                FancyBboxPatch, PathPatch, Rectangle)
from matplotlib.path import Path as LinePath

from final_report_data_utils import (DATA_DIR, SEED, SPLIT_RATIOS, HOURS_PER_DAY, _ar1,
                                     generate_realistic_series, split_parts)

device = (
    "cuda"
    if torch.cuda.is_available()
    else "mps"
    if torch.backends.mps.is_available()
    else "cpu"
)

# colors and style shared by every figure
INK, INK2, MUTED, GRID = "#0b0b0b", "#52514e", "#8a8984", "#e4e3df"
SURFACE = "#fcfcfb"
SERIES = ["#2a78d6", "#eb6834", "#1baf7a"]   # one color per channel or model
HILITE = "#eda100"                           # highlighted time steps


###################### Plotting/Animation utilities ######################
def tidy(ax, grid=True):
    """Recessive axes: no top/right spines, light horizontal grid."""
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    if grid:
        ax.grid(axis="y", color=GRID, lw=1)
    ax.set_axisbelow(True)


def make_csu_weather_series_plot(csu_weather: pd.DataFrame):
    start = pd.Timestamp("2023-06-12 00:00")
    week = csu_weather.loc[start: start + pd.Timedelta(hours=167)]
    t_star = pd.Timestamp("2023-06-15 14:00")          # the one time step we highlight

    channels = [("Temp", "Temperature", "°F"), ("RH", "Relative humidity", "%"),
                ("Solar", "Solar radiation", "W/m²")]

    fig = plt.figure(figsize=(12, 6.0))
    gs = fig.add_gridspec(3, 2, width_ratios=[2.15, 1], wspace=0.08, hspace=0.42,
                        left=0.06, right=0.99, top=0.80, bottom=0.14)
    axes = [fig.add_subplot(gs[i, 0]) for i in range(3)]

    for ax, (col, label, unit), color in zip(axes, channels, SERIES):
        ax.plot(week.index, week[col], color=color, lw=2, solid_capstyle="round")
        ax.axvspan(t_star - pd.Timedelta(minutes=40), t_star + pd.Timedelta(minutes=40),
                color=HILITE, alpha=0.35, lw=0)
        ax.scatter([t_star], [week.loc[t_star, col]], s=40, color=color,
                edgecolor=SURFACE, linewidth=2, zorder=3)
        ax.set_title(f"{label} ({unit})", loc="left", color=INK, fontsize=10,
                    fontweight="bold", pad=3)
        ax.grid(axis="y", color=GRID, lw=1)
        ax.set_xlim(week.index[0], week.index[-1])
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
        ax.margins(y=0.12)
        if ax is not axes[-1]:
            ax.tick_params(labelbottom=False)

    axes[-1].xaxis.set_major_locator(matplotlib.dates.DayLocator())
    axes[-1].xaxis.set_major_formatter(matplotlib.dates.DateFormatter("%a\n%b %d"))
    axes[-1].set_xlabel("time  →  one value per hour, 168 hours shown", color=INK2)

    # The time-step label above the top panel.
    axes[0].annotate("one time step  $t$\nall channels at once: $x_t \\in \\mathbb{R}^M$",
                    xy=(matplotlib.dates.date2num(t_star), axes[0].get_ylim()[1]), xycoords="data",
                    xytext=(0, 22), textcoords="offset points",
                    ha="center", va="bottom", color=INK, fontsize=9.5,
                    annotation_clip=False)

    # ---- the same numbers as a table ---------------------------------------------
    tax = fig.add_subplot(gs[:, 1])
    tax.set_axis_off(); tax.set_xlim(0, 1); tax.set_ylim(0, 1); tax.autoscale(False)
    rows = csu_weather.loc[t_star - pd.Timedelta(hours=3): t_star + pd.Timedelta(hours=3)]
    cols = ["Temp", "RH", "Solar"]
    n_rows = len(rows) + 2                         # header + "…" row
    row_h = 1.0 / (n_rows + 1)
    col_x = [0.03, 0.42, 0.61, 0.80, 0.97]          # time, 3 channels, "…"

    def cell_y(i):  # top of table = row 0
        return 1 - (i + 1) * row_h

    tax.text(col_x[0], cell_y(0), "timestamp", fontweight="bold", color=INK, va="center")
    for j, c in enumerate(cols):
        tax.text(col_x[j + 1], cell_y(0), c, ha="left", fontweight="bold", color=INK, va="center")
        tax.plot([col_x[j + 1], col_x[j + 1] + 0.085], [cell_y(0) - row_h * 0.38] * 2, color=SERIES[j],
                lw=3, solid_capstyle="round", transform=tax.transAxes)
    tax.text(col_x[4], cell_y(0), "…", color=MUTED, va="center")

    for i, (stamp, r) in enumerate(rows.iterrows(), start=1):
        y = cell_y(i)
        if stamp == t_star:
            tax.add_patch(Rectangle((0, y - row_h / 2), 1, row_h, color=HILITE, alpha=0.35,
                                    lw=0, transform=tax.transAxes))
            hl_row_y = y
        tax.text(col_x[0], y, stamp.strftime("%b %d  %H:%M"), color=INK2, va="center",
                family="monospace", fontsize=9.5)
        for j, c in enumerate(cols):
            tax.text(col_x[j + 1], y, f"{r[c]:.1f}", color=INK, va="center",
                    family="monospace", fontsize=9.5)
        tax.text(col_x[4], y, "…", color=MUTED, va="center")
    tax.text(col_x[0], cell_y(n_rows - 1), "⋮", color=MUTED, va="center")
    for j in range(3):
        tax.text(col_x[j + 1], cell_y(n_rows - 1), "⋮", color=MUTED, va="center")

    # Column highlight: one channel = one univariate series.
    tax.add_patch(Rectangle((col_x[1] - 0.03, cell_y(n_rows - 1) - row_h / 2), 0.16,
                            (n_rows - 1) * row_h + row_h * 1.0, fill=False,
                            edgecolor=SERIES[0], lw=2, transform=tax.transAxes))
    tax.text(col_x[1] + 0.05, cell_y(n_rows - 1) - row_h * 0.95,
            "one channel  $x^{(i)}$\none column of the table", ha="center", va="top",
            color=INK, fontsize=9.5)
    tax.text(0.5, 1.01, "the same numbers as an array\nof shape (n_steps, M) = (52,608, 10)\n3 of the 10 channels shown",
            ha="center", va="bottom", transform=tax.transAxes, color=INK2, fontsize=9.5)

    # Connector from the highlighted row back to the highlighted moment in the plot.
    con = ConnectionPatch(xyA=(0, hl_row_y), coordsA=tax.transAxes,
                        xyB=(matplotlib.dates.date2num(t_star), float(week.loc[t_star, "RH"])), coordsB=axes[1].transData,
                        color=MUTED, lw=1, arrowstyle="-", linestyle="-")
    fig.add_artist(con)

    fig.suptitle("A multivariate time series: M channels sharing one clock",
                x=0.06, y=0.975, ha="left", fontsize=13, fontweight="bold", color=INK)
    return fig, axes


def make_column_to_plot_animation(csu_weather: pd.DataFrame) -> FuncAnimation:
    hours = csu_weather.loc["2023-06-15 06:00":"2023-06-15 17:00"]
    vals = hours["Temp"].to_numpy()
    n = len(vals)                                       # 12 hourly readings
    lo, hi = vals.min(), vals.max()
    rise_to = lambda v: 1.0 + 3.8 * (v - lo) / (hi - lo)  # plot height for a value

    F_TABLE, F_ROT, F_RISE, F_HOLD = 10, 22, 22, 16
    ease = lambda u: 0.5 - 0.5 * np.cos(np.pi * np.clip(u, 0, 1))

    fig = plt.figure(figsize=(9, 5.2), dpi=80)
    ax = fig.add_axes([0, 0, 1, 1])
    RATIO = 5.2 / 9                                     # keeps cells square while the view pans

    def view(r):
        """Camera: zoomed out on the tall column, then onto the horizontal plot."""
        w = 30.0 + r * (14.2 - 30.0)
        cx, cy = 5.0 + r * (5.5 - 5.0), -4.6 + r * (2.6 - -4.6)
        ax.set_xlim(cx - w / 2, cx + w / 2)
        ax.set_ylim(cy - w * RATIO / 2, cy + w * RATIO / 2)

    def caption(text):
        ax.text(0.03, 0.95, text, transform=ax.transAxes, ha="left", va="top",
                fontsize=12, color=INK, wrap=True)

    def frame(f):
        ax.clear(); ax.set_axis_off()
        r = ease((f - F_TABLE) / F_ROT)                 # rotation progress 0 -> 1
        s = ease((f - F_TABLE - F_ROT) / F_RISE)        # rise progress 0 -> 1
        view(r)
        theta = r * np.pi / 2

        # the neighbouring columns of the table fade away as the column turns
        if r < 1:
            for j, c in enumerate(["RH", "Solar"]):
                x = 1.25 * (j + 1)
                ax.text(x, 0.9, c, ha="center", fontsize=9, color=INK2, alpha=1 - r)
                for i, v in enumerate(hours[c]):
                    ax.text(x, -i, f"{v:.0f}", ha="center", va="center",
                            fontsize=8, color=MUTED, alpha=1 - r)
            ax.text(0, 0.9, "Temp", ha="center", fontsize=9, color=INK, fontweight="bold",
                    alpha=1 - r)
            for i, stamp in enumerate(hours.index):
                ax.text(-0.75, -i, stamp.strftime("%H:%M"), ha="right", va="center",
                        fontsize=8, color=INK2, alpha=1 - r)

        xs, ys = [], []
        for i, v in enumerate(vals):
            x, y = i * np.sin(theta), -i * np.cos(theta)  # rotate the column 90 degrees
            y += s * rise_to(v)                           # then lift each value to its height
            xs.append(x); ys.append(y)
            size = 0.86 * (1 - s)
            if size > 0.04:
                ax.add_patch(Rectangle((x - size / 2, y - size / 2), size, size,
                                    facecolor=SURFACE, edgecolor=SERIES[0], lw=1.5))
            if s < 0.6:
                ax.text(x, y, f"{v:.1f}", ha="center", va="center", fontsize=7.5 + 0.5 * r,
                        color=INK, alpha=1 - s / 0.6)
        if s > 0:
            ax.plot(xs, ys, color=SERIES[0], lw=2, alpha=s, solid_capstyle="round")
            ax.scatter(xs, ys, s=30 * s, color=SERIES[0], edgecolor=SURFACE, lw=1.5, zorder=3)
            for i, stamp in enumerate(hours.index):
                if i % 2 == 0:
                    ax.text(i, -0.55, stamp.strftime("%H:%M"), ha="center", va="top",
                            fontsize=8, color=INK2, alpha=s)
            ax.plot([-0.5, n - 0.5], [0, 0], color=GRID, lw=1, alpha=s)
            ax.text(n - 0.4, -0.55, "time →", ha="left", va="top", fontsize=9, color=INK2, alpha=s)
            for v in (lo, hi):
                ax.text(-0.7, rise_to(v), f"{v:.1f} °F", ha="right", va="center",
                        fontsize=8, color=INK2, alpha=s)

        if f < F_TABLE:
            caption("In the file, time runs DOWN the rows.\nThe temperature channel is one column.")
        elif f < F_TABLE + F_ROT:
            caption("Turn that column on its side ...")
        else:
            caption("... and let each value set a height:\nthe usual time series plot, time running left to right.")

    anim = FuncAnimation(fig, frame, frames=F_TABLE + F_ROT + F_RISE + F_HOLD, interval=1000 / 10)
    plt.close(fig)
    return anim


def make_seasonal_decomposition_plot(synthetic_series):
    labels = {"trend": "trend: a slow, steady change",
          "season (24 steps)": "daily season: repeats every 24 steps",
          "season (168 steps)": "weekly season: repeats every 168 steps",
          "noise": "noise: random, different every step",
          "series": "the series we actually observe = sum of all parts"}
    names = list(labels)
    t = np.arange(len(synthetic_series["series"]))

    fig, axes = plt.subplots(len(names), 1, figsize=(10, 7.2), sharex=True,
                            gridspec_kw={"height_ratios": [1, 1, 1, 1, 1.7], "hspace": 0.55})
    for k, (ax, name) in enumerate(zip(axes, names)):
        observed = name == "series"
        ax.plot(t, synthetic_series[name], color=SERIES[0] if observed else INK2,
                lw=1.2 if name in ("noise", "series") else 2)
        ax.set_title(("" if k == 0 else ("= " if observed else "+ ")) + labels[name],
                    loc="left", fontsize=10, color=INK, fontweight="bold", pad=3)
        if not observed:
            ax.set_ylim(-4, 7)
        tidy(ax)
    axes[-1].set_xticks(np.arange(0, len(t) + 1, 168))
    axes[-1].set_xticklabels([f"{d} days" for d in range(0, 29, 7)])
    axes[-1].set_xlabel("time (hourly steps)")
    fig.suptitle("Synthetic series built from decomposed parts", x=0.125, ha="left",
                fontsize=13, fontweight="bold", color=INK)

    return fig, axes


def make_csu_weather_seasonal_decomp_plot(csu_weather: pd.DataFrame):
    temp = csu_weather["Temp"]
    month = slice("2023-06-01", "2023-06-30 23:00")
    days = slice("2023-06-14", "2023-06-16 23:00")

    fig, axes = plt.subplots(3, 1, figsize=(10, 7.4), gridspec_kw={"hspace": 0.6})

    ax = axes[0]
    ax.plot(temp.index, temp, color=SERIES[0], lw=0.4, alpha=0.45, rasterized=True)
    ax.plot(temp.index, temp.rolling(24 * 30, center=True).mean(), color=SERIES[0], lw=2)
    ax.axvspan(pd.Timestamp(month.start), pd.Timestamp(month.stop), color=HILITE, alpha=0.35, lw=0)
    ax.set_title("6 years: a yearly season (8,760 hourly steps), no trend (every year averages 50 to 53 °F)",
                loc="left", fontsize=10, fontweight="bold", pad=3)

    ax = axes[1]
    m = temp.loc[month]
    ax.plot(m.index, m, color=SERIES[0], lw=1.5)
    ax.axvspan(pd.Timestamp(days.start), pd.Timestamp(days.stop), color=HILITE, alpha=0.35, lw=0)
    ax.set_title("June 2023: a daily season (24 steps), changing on multi-day weather swings",
                loc="left", fontsize=10, fontweight="bold", pad=3)
    ax.xaxis.set_major_formatter(matplotlib.dates.DateFormatter("%b %d"))

    ax = axes[2]
    d = temp.loc[days]
    ax.plot(d.index, d, color=SERIES[0], lw=1.5, marker="o", ms=3)
    ax.set_title("3 days: one point per hour, consecutive hours are very close with little noise",
                loc="left", fontsize=10, fontweight="bold", pad=3)
    ax.xaxis.set_major_locator(matplotlib.dates.HourLocator(byhour=[0, 12]))
    ax.xaxis.set_major_formatter(matplotlib.dates.DateFormatter("%b %d\n%H:%M"))

    for ax in axes:
        ax.set_ylabel("°F")
        tidy(ax)
    fig.suptitle("CSU temperature at three zoom levels (shaded span is the next panel)",
                x=0.125, ha="left", fontsize=13, fontweight="bold", color=INK)
    return fig, axes


def make_ltsf_overview_plot():
    """
    The LTSF setup in one picture: the model reads a lookback window of L steps
    and outputs all T future steps in one call.
    """
    with plt.rc_context({"svg.fonttype": "path"}):    # keep the text inside its boxes
        fig, axes = plt.subplots(figsize=(10.5, 1.9))

        def box(x, y, w, h, text, face, edge=None, fs=9.5, color=INK):
            axes.add_patch(Rectangle((x, y), w, h, facecolor=face, edgecolor=edge or face, lw=1.2))
            axes.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs, color=color)

        def arrow(x0, y0, x1, y1):
            axes.annotate("", xy=(x1, y1), xytext=(x0, y0),
                          arrowprops=dict(arrowstyle="-|>", color=INK2, lw=1.2))

        y = 0.2
        axes.text(0, y + 1.25, "Long-term time series forecasting",
                  fontsize=11, fontweight="bold", color=INK)
        box(0.4, y, 4.6, 0.7, r"$x_1 \dots x_L$", SERIES[0] + "33")
        box(5.4, y, 0.9, 0.7, "model", SURFACE, INK2)
        arrow(5.0, y + 0.35, 5.4, y + 0.35)
        arrow(6.3, y + 0.35, 6.7, y + 0.35)
        box(6.7, y, 3.6, 0.7, r"$\hat{x}_{L+1} \quad \hat{x}_{L+2} \quad \dots \quad \hat{x}_{L+T}$", SERIES[1])

        # name the two windows under their boxes
        axes.text(2.8, y - 0.15, "lookback window (L steps)", ha="center", va="top", fontsize=9, color=INK2)
        axes.text(8.5, y - 0.15, "prediction window (T steps)", ha="center", va="top", fontsize=9, color=INK2)
        axes.text(10.6, y + 0.35, "one call; no output\nis ever fed back", fontsize=9, color=INK2, va="center")

        axes.set_xlim(0, 13)
        axes.set_ylim(-0.4, 1.7)
        axes.set_axis_off()
    return fig, axes


def make_ltsf_training_data_animation(csu_weather: pd.DataFrame) -> FuncAnimation:
    L_demo, T_demo = 48, 24                      # small, so a window fits on screen
    seg = csu_weather["Temp"].loc["2023-06-12":"2023-06-16"]   # 5 days = 120 hours
    hours = np.arange(len(seg))
    n_examples = 24                               # animate the first 24 window positions

    fig, (ax, bx) = plt.subplots(2, 1, figsize=(9.5, 5.6), dpi=72, sharex=True,
                                gridspec_kw={"height_ratios": [1, 1.25], "hspace": 0.45})
    ax.plot(hours, seg.values, color=MUTED, lw=1.2)
    look_line, = ax.plot([], [], color=SERIES[0], lw=2.4)
    targ_line, = ax.plot([], [], color=SERIES[1], lw=2.4)
    look_span = ax.axvspan(0, 1, color=SERIES[0], alpha=0.10, lw=0)
    targ_span = ax.axvspan(0, 1, color=SERIES[1], alpha=0.12, lw=0)
    look_txt = ax.text(0, 1.02, "look-back: L = 48 inputs", transform=ax.get_xaxis_transform(),
                    ha="center", va="bottom", fontsize=9.5, color=SERIES[0], fontweight="bold")
    targ_txt = ax.text(0, 1.02, "target: T = 24", transform=ax.get_xaxis_transform(),
                    ha="center", va="bottom", fontsize=9.5, color=SERIES[1], fontweight="bold")
    ax.set_ylabel("°F")
    tidy(ax)

    bx.set_ylim(n_examples - 0.5, -0.8)            # example 0 at the top, like row 0 of an array
    bx.set_xlim(-2, len(seg) + 1)
    bx.set_ylabel("training sample index")
    bx.set_xlabel("hour")
    tidy(bx, grid=False)
    rows = []
    for k in range(n_examples):
        a = bx.add_patch(Rectangle((k, k - 0.36), L_demo, 0.72, color=SERIES[0], alpha=0.35, lw=0))
        b = bx.add_patch(Rectangle((k + L_demo, k - 0.36), T_demo, 0.72, color=SERIES[1], lw=0))
        a.set_visible(False); b.set_visible(False)
        rows.append((a, b))
    caption = bx.text(0.0, 1.03, "", transform=bx.transAxes, ha="left", va="bottom", fontsize=9.5, color=INK)
    bx.text(0.0, 1.13, "each window position becomes one training sample (X[k], Y[k])",
            transform=bx.transAxes, ha="left", va="bottom", fontsize=9.5, color=INK2)

    def draw(frame):
        k = min(frame, n_examples - 1)
        lo, mid, hi = k, k + L_demo, k + L_demo + T_demo
        look_line.set_data(hours[lo:mid + 1], seg.values[lo:mid + 1])
        targ_line.set_data(hours[mid:hi], seg.values[mid:hi])
        look_span.set_x(lo); look_span.set_width(L_demo)
        targ_span.set_x(mid); targ_span.set_width(T_demo)
        look_txt.set_x(lo + L_demo / 2); targ_txt.set_x(mid + T_demo / 2)
        for j, (a, b) in enumerate(rows):
            a.set_visible(j <= k); b.set_visible(j <= k)
        caption.set_text(f"sample {k}: X = hours {lo}-{mid - 1},  Y = hours {mid}-{hi - 1}")
        return []

    anim = FuncAnimation(fig, draw, frames=n_examples + 4, interval=250)   # last frames hold
    plt.close(fig)
    return anim


SPLIT_COLORS = {"train": SERIES[0], "validation": SERIES[1], "test": SERIES[2]}


def make_split_timeline_plot(cases: list[tuple[pd.Series, str, str]]):
    """One panel per (series, unit, title): daily means, coloured by split."""
    fig, axes = plt.subplots(len(cases), 1, figsize=(10, 3.3 * len(cases)), gridspec_kw={"hspace": 0.75})
    for ax, (series, unit, title) in zip(axes, cases):
        ranges = []
        for name, part in split_parts(series).items():
            daily = part.resample("D").mean()
            ax.plot(daily.index, daily, color=SPLIT_COLORS[name], lw=1.6)
            ax.axvspan(part.index[0], part.index[-1], color=SPLIT_COLORS[name], alpha=0.07, lw=0)
            mid = part.index[0] + (part.index[-1] - part.index[0]) / 2
            ax.text(mid, 1.0, name, transform=ax.get_xaxis_transform(),
                    ha="center", va="bottom", fontsize=9.5, color=SPLIT_COLORS[name], fontweight="bold")
            ranges.append(f"{name} {part.index[0]:%b %Y} – {part.index[-1]:%b %Y}")
        ax.set_title(title, loc="left", fontsize=10, fontweight="bold", pad=34)
        ax.text(0, 1.0, "   ·   ".join(ranges), transform=ax.transAxes, ha="left", va="bottom",
                fontsize=9, color=INK2)
        ax.texts[-1].set_position((0, 1.11))
        ax.set_ylabel(f"daily mean {unit}")
        tidy(ax)
    fig.suptitle("A chronological 70/10/20 split on two datasets",
                 x=0.125, y=1.0, ha="left", fontsize=13, fontweight="bold", color=INK)
    return fig, axes


def make_split_histogram_plot(cases: list[tuple[pd.Series, str]], lookback_size=128):
    """
    Train vs. test values in two rows:
      top:    standardized with the training mean and std (StandardScaler, which every model gets);
      bottom: then each look-back window minus its own last value (NLinear's per-window normalization).
    """
    fig, axes = plt.subplots(2, len(cases), figsize=(10, 6.4), sharey="row",
                             gridspec_kw={"wspace": 0.25, "hspace": 0.55})
    bins = np.linspace(-4, 4, 61)

    def hist(ax, values: dict[str, np.ndarray]):
        for name, z in values.items():
            ax.hist(z, bins=bins, density=True, histtype="stepfilled", alpha=0.18, color=SPLIT_COLORS[name])
            ax.hist(z, bins=bins, density=True, histtype="step", lw=2, color=SPLIT_COLORS[name], label=name)
        ax.text(0.97, 0.95, f"test mean = {values['test'].mean():+.2f}\ntest std = {values['test'].std():.2f}",
                transform=ax.transAxes, ha="right", va="top", fontsize=9.5, color=INK)
        ax.set_yticks([])
        tidy(ax, grid=False)

    for col, (series, title) in enumerate(cases):
        parts = split_parts(series)
        mean, std = parts["train"].mean(), parts["train"].std()
        scaled = {name: ((parts[name] - mean) / std).to_numpy() for name in ("train", "test")}

        # Every look-back window of each split, minus that window's last value.
        per_window = {}
        for name, z in scaled.items():
            windows = np.lib.stride_tricks.sliding_window_view(z, lookback_size)
            per_window[name] = (windows - windows[:, -1:]).ravel()

        hist(axes[0, col], scaled)
        hist(axes[1, col], per_window)
        axes[0, col].set_title(title, loc="left", fontsize=10, fontweight="bold")

    for row, label in enumerate(["Standardized with training statistics (every model)",
                                 f"Then each look-back window minus its last value (NLinear), L = {lookback_size}"]):
        pos = axes[row, 0].get_position()
        fig.text(pos.x0, pos.y1 + (0.075 if row == 0 else 0.035), label,
                 fontsize=10.5, fontweight="bold", color=INK2, ha="left")
    axes[0, 0].legend(frameon=False, loc="upper left")
    fig.supxlabel("value in training standard deviations", fontsize=10, color=INK2, y=0.0)
    fig.suptitle("Train vs. test values, before and after per-window normalization",
                 x=0.125, y=1.04, ha="left", fontsize=13, fontweight="bold", color=INK)
    return fig, axes


def make_split_strategies_plot(L=8, T=4, n=100):
    """Schematic of three ways to split a series into train and test examples."""

    def example(ax, y, start, color):
        # one example: look-back of L steps (light), then its target of T steps (solid)
        ax.add_patch(Rectangle((start, y - 0.16), L, 0.32, color=color, alpha=0.35, lw=0))
        ax.add_patch(Rectangle((start + L, y - 0.16), T, 0.32, color=color, lw=0))

    def block(ax, y, start, stop, name):
        if name == "gap":
            ax.add_patch(Rectangle((start, y - 0.09), stop - start, 0.18, facecolor=SURFACE,
                                   edgecolor=MUTED, hatch="////", lw=0.8))
        else:
            ax.add_patch(Rectangle((start, y - 0.09), stop - start, 0.18, color=SPLIT_COLORS[name], lw=0))
        ax.text((start + stop) / 2, y - 0.16, name, ha="center", va="top", fontsize=8.5, color=INK2)

    def row_label(ax, y, text):
        ax.text(-2, y, text, ha="right", va="center", fontsize=10, fontweight="bold", color=INK)

    fig, ax = plt.subplots(figsize=(11, 5.4))

    # A. chronological
    y = 4.0
    block(ax, y, 0, 70, "train"); block(ax, y, 70, 80, "validation"); block(ax, y, 80, 100, "test")
    example(ax, y + 0.45, 74, SPLIT_COLORS["test"])
    ax.text(73, y + 0.45, "test example: look-back may come from validation data,\nthe target never does",
            ha="right", va="center", fontsize=8.5, color=INK)
    row_label(ax, y, "A. Chronological")

    # B. shuffled windows: one thin bar per window start, coloured by its random split
    y = 2.2
    names = np.random.default_rng(3).choice(["train", "validation", "test"], size=n, p=SPLIT_RATIOS)
    names[36], names[40] = "test", "train"          # the two examples drawn above the bar
    for start, name in enumerate(names):
        ax.add_patch(Rectangle((start, y - 0.09), 1, 0.18, color=SPLIT_COLORS[name], lw=0))
    ax.text(n / 2, y - 0.16, "each window randomly assigned to train, validation or test", ha="center", va="top",
            fontsize=8.5, color=INK2)
    example(ax, y + 0.45, 40, SPLIT_COLORS["train"])
    ax.text(53, y + 0.45, "train example", ha="left", va="center", fontsize=8.5, color=INK)
    example(ax, y + 0.95, 36, SPLIT_COLORS["test"])
    ax.text(35, y + 0.95, "test example", ha="right", va="center", fontsize=8.5, color=INK)
    ax.add_patch(Rectangle((43.8, y + 0.22), 4.4, 0.96, fill=False, edgecolor=INK, lw=1.5))
    ax.text(60, y + 1.0, "overlap: the test target is part\nof a training example's input",
            ha="left", va="center", fontsize=8.5, color=INK)
    row_label(ax, y, "B. Shuffled windows")

    # C. blocked folds with gaps of at least L + T steps
    y = 0.7
    for a, b, name in [(0, 22, "train"), (22, 34, "gap"), (34, 46, "test"), (46, 58, "gap"), (58, 100, "train")]:
        block(ax, y, a, b, name)
    ax.text(28, y + 0.22, "gap ≥ L + T", ha="center", va="bottom", fontsize=8.5, color=INK2)
    row_label(ax, y, "C. Blocks with gaps")

    ax.annotate("", xy=(n, -0.1), xytext=(0, -0.1), arrowprops=dict(arrowstyle="->", color=INK2, lw=1))
    ax.text(n / 2, -0.17, "time", ha="center", va="top", fontsize=9.5, color=INK2)
    ax.text(0, 5.0, "one example = look-back of L steps (light) + target of T steps (solid)",
            fontsize=9.5, color=INK2)
    ax.set_xlim(-24, 104); ax.set_ylim(-0.5, 5.2); ax.set_axis_off()
    fig.suptitle("Three ways to split a time series", x=0.06, ha="left",
                 fontsize=13, fontweight="bold", color=INK)
    return fig, ax


def plot_training_losses(
    train_losses: list[float],
    val_losses: list[float],
    title: str = ""
):
    epochs_axis = range(1, len(train_losses) + 1)
    fig, ax_loss = plt.subplots(figsize=(4, 2.4))

    l1 = ax_loss.plot(epochs_axis, train_losses, label='training loss')
    l2 = ax_loss.plot(epochs_axis, val_losses, label='validation loss')
    ax_loss.set_xlabel('epoch')
    ax_loss.set_ylabel('loss')

    lines = l1 + l2
    ax_loss.legend(lines, [ln.get_label() for ln in lines], bbox_to_anchor=(1.3, 1), loc='upper left')
    plt.title(title)
    return fig, ax_loss


def plot_linear_projection_forecast(n_history=7, n_future=4):
    """Draw L history timesteps fully connected to T future timesteps.

    Returns (fig, ax). Pass `ax` to draw into an existing axes (it will be
    switched to an equal-aspect, axis-off pixel-like coordinate system).
    """
    NAVY = "#25325a"

    def _curly_brace(ax, x0, x1, y_end, r, direction, **kwargs):
        """Horizontal curly brace from x0 to x1.

        The two ends sit at y_end; the tip points up (direction=+1) or down (-1).
        r is the corner radius, so the brace is 2*r tall.
        """
        k = 0.5523  # Bezier constant for a quarter circle
        xm, d, ye = (x0 + x1) / 2, direction, y_end
        verts = [
            (x0, ye),
            (x0, ye + d * r * k), (x0 + r - r * k, ye + d * r), (x0 + r, ye + d * r),
            (xm - r, ye + d * r),
            (xm - r + r * k, ye + d * r), (xm, ye + d * (2 * r - r * k)), (xm, ye + 2 * d * r),
            (xm, ye + d * (2 * r - r * k)), (xm + r - r * k, ye + d * r), (xm + r, ye + d * r),
            (x1 - r, ye + d * r),
            (x1 - r + r * k, ye + d * r), (x1, ye + d * r * k), (x1, ye),
        ]
        M, L, C = LinePath.MOVETO, LinePath.LINETO, LinePath.CURVE4
        codes = [M, C, C, C, L, C, C, C, C, C, C, L, C, C, C]
        ax.add_patch(PathPatch(LinePath(verts, codes), fc="none", **kwargs))

    dx = 35.7                          # spacing between neighbouring nodes
    node_w, node_h = 26, 22
    hist_y, fut_y = 133, 293

    hist_x = 125 + dx * np.arange(n_history)
    fut_x = hist_x[-1] + 39 + dx * np.arange(n_future)
    split = (hist_x[-1] + fut_x[0]) / 2            # dashed divider

    box_l, box_r = hist_x[0] - 37, fut_x[-1] + 42
    box_b, box_t = 108, 318
    x_min, x_max, y_min, y_max = box_l - 88, box_r + 98, 0, 400

    fig, ax = plt.subplots(figsize=((x_max - x_min) / 100, (y_max - y_min) / 100))
    ax.set_xlim(x_min, x_max)
    ax.set_ylim(y_min, y_max)
    ax.set_aspect("equal")
    ax.axis("off")

    segments = [[(hx, hist_y), (fx, fut_y)] for hx in hist_x for fx in fut_x]
    ax.add_collection(LineCollection(segments, colors=NAVY, linewidths=0.9, alpha=0.85, zorder=1))

    # Nodes
    for xs, y, fc in [(hist_x, hist_y, "#dcdfe5"), (fut_x, fut_y, "#d8e0f0")]:
        for x in xs:
            ax.add_patch(Ellipse((x, y), node_w, node_h, fc=fc, ec=NAVY, lw=1.6, zorder=3))

    ax.plot([split, split], [hist_y - 11, fut_y + 15], color="k", lw=3,
            linestyle=(0, (2.5, 1.2)), dash_capstyle="butt", zorder=4)

    text_kw = dict(ha="center", va="center", color=NAVY, fontsize=20,
                   fontfamily="STIXGeneral", math_fontfamily="stix")

    f0, f1 = split + 5, fut_x[-1] + 10
    _curly_brace(ax, f0, f1, box_t, r=12, direction=+1, ec=NAVY, lw=1.8)
    ax.text((f0 + f1) / 2, box_t + 52, r"Future $T$ timesteps", **text_kw)

    h0, h1 = hist_x[0] - 7, split - 5
    _curly_brace(ax, h0, h1, box_b, r=14, direction=-1, ec=NAVY, lw=1.8)
    ax.text((h0 + h1) / 2, box_b - 60, r"History $L$ timesteps", **text_kw)

    fig.text(
        0.5, 0.02,
        "Figure from Zeng et al.",
        ha="center",
        fontsize=10,
        style="italic"
    )

    return fig, ax


@torch.no_grad()
def show_series_prediction(
        models: nn.Module | list[nn.Module],
        loader: DataLoader[TensorDataset],
        scaler: StandardScaler,
        channel_idx: int = 0,
        channel_labels: list[str] = [],
        patch_size: int | None = None,
        stride: int | None = None,
        prediction_zoom_window: list[int] | None = None,
        random_time_override: int | None = None) -> int:
    """
    Plot a lookback window, its true future, and each model's prediction for a randomly
    selected time step from the `DataLoader`.

    For each SeasonalNaive model, the season it copies (the last `model.period` steps
    of the lookback) is shaded in that model's prediction color.

    If `patch_size` and `stride` are given, a strip below the x-axis shows the extent
    of every patch the lookback window is split into, matching `Patcher`: patches
    start every `stride` steps, and the series is replicate-padded by `stride` steps
    at the end (the padded part of a patch is drawn hatched).

    `random_time_override` picks which sample of `loader.dataset` to plot; a random one when
    None. The index used is returned, so a later call (e.g. a zoomed-in
    `prediction_zoom_window` plot) can pass it back to show the same sample.
    """
    if (patch_size is None) != (stride is None):
        raise ValueError("Pass both patch_size and stride, or neither.")
    if not isinstance(models, list):
        models = [models]

    random_time = random_time_override \
        if random_time_override is not None \
        else np.random.randint(0, len(loader.dataset))

    X, Y = loader.dataset[random_time]  # (channels, lookback/pred_size)

    # The scaler expects items in the shape (time, num_channels).
    sample = Tensor(scaler.inverse_transform(X.T).T[channel_idx])
    truth = Tensor(scaler.inverse_transform(Y.T).T[channel_idx])

    show_patches = prediction_zoom_window is None and patch_size is not None
    if show_patches:
        num_patches = (len(sample) - patch_size) // stride + 2   # same as PatchTST

        # Overlapping patches go on alternating rows so each bar's extent is visible.
        rows = max(1, math.ceil(patch_size / stride))
        _, (ax, ax_patch) = plt.subplots(
            2, 1, figsize=(10, 4 + 0.25 * rows), sharex=True,
            gridspec_kw={"height_ratios": [4, 0.25 * rows + 0.2], "hspace": 0.08})
    else:
        _, ax = plt.subplots(figsize=(10, 4))

    prediction_xticks = np.arange(len(sample), len(sample) + len(truth))
    if prediction_zoom_window is None:
        l1 = ax.plot(sample, label='lookback window')
        l2 = ax.plot(prediction_xticks, truth,
                    label='true future series')
        lines = l1 + l2
    else:
        ax.plot([], [])  # Consumes blue (C0) without drawing anything
        start, stop = prediction_zoom_window
        prediction_xticks = prediction_xticks[start:stop]
        l2 = ax.plot(prediction_xticks, truth[start:stop],
                label='true future series')
        lines = l2

    for model in models:
        single_sample_batch = X.unsqueeze(0)
        model = model.to(device)
        model.eval()
        all_preds = model(single_sample_batch.to(device)).cpu()
        if prediction_zoom_window is not None:
            start, stop = prediction_zoom_window
            all_preds = all_preds[..., start:stop]

        preds = scaler.inverse_transform(all_preds[0].T).T[channel_idx]
        line = ax.plot(prediction_xticks, preds,
                    label=f'predicted future series ({model})')
        lines += line

        # SeasonalNaive: shade the stretch of the lookback it copies forward.
        # Don't reference the class directly here since it's defined in our notebook.
        if "SeasonNaive" in str(model):
            period = model.periods if isinstance(model.periods, int) else model.periods[channel_idx]
            season_start = len(sample) - period
            # The shaded span doubles as a square legend swatch.
            lines.append(ax.axvspan(season_start, len(sample), color=line[0].get_color(), alpha=0.12,
                                    label=f'copied season (last {period} steps)'))

    if channel_labels:
        ax.set_title(channel_labels[channel_idx])
    ax.legend(lines, [ln.get_label() for ln in lines], bbox_to_anchor=(1.05, 1), loc='upper left');

    if show_patches:
        lookback_size = len(sample)
        bar_colors = ["#4B5563", "#9CA3AF"]
        for k in range(num_patches):
            start, end = k * stride, k * stride + patch_size
            row = k % rows
            color = bar_colors[(k // rows) % 2]   # alternate shades along each row
            # Part of the patch inside the lookback window.
            real_end = min(end, lookback_size)
            if real_end > start:
                ax_patch.barh(row, real_end - start, left=start, height=0.55,
                              color=color, edgecolor="white", linewidth=0.5)
            # Part that comes from Patcher's replication padding.
            if end > lookback_size:
                pad_start = max(start, lookback_size)
                ax_patch.barh(row, end - pad_start, left=pad_start, height=0.55,
                              color="white", edgecolor=color, hatch="////", linewidth=0.5)
        ax_patch.axvline(lookback_size, color="gray", ls=":", lw=1)
        ax_patch.set_ylim(rows - 0.5, -0.5)
        ax_patch.set_yticks([])
        ax_patch.set_ylabel(f"{num_patches} patches\nP={patch_size}, S={stride}\n(final patch is padded)",
                            rotation=0, ha="right", va="center", fontsize=8)
        for side in ("top", "right", "left"):
            ax_patch.spines[side].set_visible(False)

    return random_time


def show_example_realistic_synthetic_series(noise_levels: list[float]):
    zoom = 240

    fig, axes = plt.subplots(len(noise_levels), 1, figsize=(10, 1.6 * len(noise_levels)), sharex=True, sharey=True)
    for ax, noise in zip(axes, noise_levels):
        series = generate_realistic_series(noise=noise)
        ax.plot(series[:zoom, 0], lw=1)
        ax.set_title(f"noise = {noise}", fontsize=9, loc="left")
    axes[-1].set_xlabel("time step")
    fig.tight_layout()
    fig.suptitle("\"Realistic\" synthetic time series")

    return fig, axes


def show_frequency_modulation_example(period, fm_depth, fm_cycles):
    fm_span = slice(0, fm_cycles * period)  # one full speed-up-and-slow-down swing
    t = np.arange(50_000)
    inst_freq = 1.0 + fm_depth * np.sin(2 * np.pi * t / (fm_cycles * period))  # same formula as the generator

    plain = generate_realistic_series(noise=0.1, period=period)
    modulated = generate_realistic_series(noise=0.1, period=period,
                                        frequency_modulation_depth=fm_depth,
                                        frequency_modulation_cycles=fm_cycles)

    fig, axes = plt.subplots(3, 1, figsize=(10, 6), sharex=True, gridspec_kw={"height_ratios": [1, 1, 0.8]})
    axes[0].plot(t[fm_span], plain[fm_span, 0], lw=0.5)
    axes[0].set_title("No frequency modulation", fontsize=9, loc="left")
    axes[1].plot(t[fm_span], modulated[fm_span, 0], lw=0.5, color="C1")
    axes[1].set_title(f"With frequency modulation",
                    fontsize=9, loc="left")
    axes[2].plot(t[fm_span], period / inst_freq[fm_span], color="C1")
    axes[2].set_title("One frequency modulation cycle", fontsize=9, loc="left")
    axes[2].set_ylabel("instantaneous\nperiod of series\n(steps)")
    axes[-1].set_xlabel("time step")
    fig.tight_layout()

    return fig, axes


def animate_patch_flattening(
    patched_X: Tensor,
    mode: Literal["independent", "mixed"] = "independent",
    channel_labels: list[str] | None = None,
    mask_style: Literal["joint", "per_channel"] = "per_channel",
    fps: int = 8,
    dpi: int = 80,
):
    """
    Animate what the transformer blocks see after flattening `patched_X`
    (shape B x M x N x P: batch, channels, patches, patch_size).

    mode="independent": patched_X.flatten(start_dim=0, end_dim=1) -> (B*M) x N x P
        Every channel of every sample becomes its own sequence of N tokens, so
        self-attention can only relate patches of the *same* channel.
    mode="mixed":       patched_X.flatten(start_dim=1, end_dim=2) -> B x (M*N) x P
        All channels of a sample are concatenated into one sequence of M*N tokens,
        so self-attention relates patches *across* channels.

    mask_style="joint":       one (M*N) x (M*N) "who can attend to whom" matrix for batch item=0.
    mask_style="per_channel": (independent mode only) M separate N x N matrices, one per
        batch item=0 sequence, all computed with the same shared transformer weights.

    Each token is drawn with a sparkline of its N raw values. Attention arcs use
    illustrative weights softmax(q.k / sqrt(N)) on the raw patches (no learned
    projections) - the point is *which* tokens can interact, not the values.
    """
    if mask_style == "per_channel" and mode != "independent":
        raise ValueError('mask_style="per_channel" only makes sense with mode="independent"')
    X = patched_X.detach().cpu().float()
    B, M, N, P = X.shape
    S = M * N  # tokens per sample
    labels = channel_labels or [f"ch {m}" for m in range(M)]
    palette = ["#2563EB", "#D97706", "#059669", "#DC2626", "#7C3AED", "#0891B2", "#DB2777", "#65A30D"]
    colors = [palette[m % len(palette)] for m in range(M)]

    # ---- token geometry -------------------------------------------------------------
    w, h, gx, gy = 1.0, 0.62, 0.15, 0.55       # token width/height, x/y gaps
    dx, dy = w + gx, h + gy
    block_gap = 1.0                              # gap between batch blocks in 4D layout

    def pos_4d(b, m, p):
        # batch items side by side; channels are rows; patches are columns
        return b * (N * dx + block_gap) + p * dx, -(m * dy)

    if mode == "independent":
        def pos_flat(b, m, p):
            # (B*M) rows, row index = b*M + m, each row P tokens long
            return p * dx, -((b * M + m) * dy)
        n_seq, seq_len = B * M, N
        code = "patched_X.flatten(start_dim=0, end_dim=1)"
        new_shape = f"(B · M) × N × P = ({B*M}, {N}, {P})"
    else:
        def pos_flat(b, m, p):
            # B rows, each row M*P tokens long (channel-major, like flatten(1, 2))
            return (m * N + p) * dx, -(b * (M + 0.4) * dy)
        n_seq, seq_len = B, S
        code = "patched_X.flatten(start_dim=1, end_dim=2)"
        new_shape = f"B × (M · N) × P = ({B}, {M*N}, {P})"

    tokens = [(b, m, p) for b in range(B) for m in range(M) for p in range(N)]

    # ---- illustrative attention weights for batch item b=0 ----------------------------
    # mask[i, j] = True if token i (query) can attend to token j (key), tokens ordered
    # (m, p) channel-major, i.e. the order in which flatten(1, 2) would lay them out.
    flat0 = X[0].reshape(S, P)
    flat0 = (flat0 - flat0.mean(-1, keepdim=True)) / (flat0.std(-1, keepdim=True) + 1e-6)
    scores = flat0 @ flat0.T / P
    chan = torch.arange(S) // N
    mask = torch.ones(S, S, dtype=torch.bool) if mode == "mixed" else (chan[:, None] == chan[None, :])
    weights = F.softmax(scores.masked_fill(~mask, float("-inf")), dim=-1)

    # ---- frame schedule -----------------------------------------------------------
    queries = [m * N + p for m in range(M) for p in sorted({0, N - 1})]
    hold0, move, hold1, per_q, hold2 = 8, 16, 8, 8, 4
    n_frames = hold0 + move + hold1 + len(queries) * per_q + hold2

    def phase(f):
        if f < hold0:
            return "input", 0.0, None
        f -= hold0
        if f < move:
            t = f / (move - 1)
            return "move", t * t * (3 - 2 * t), None          # smoothstep easing
        f -= move
        if f < hold1:
            return "flat", 1.0, None
        f -= hold1
        if f < len(queries) * per_q:
            return "attn", 1.0, queries[f // per_q]
        return "attn", 1.0, queries[-1]

    # ---- figure ---------------------------------------------------------------------
    fig = plt.figure(figsize=(14, 6.4), dpi=dpi)
    fig.patch.set_facecolor("white")
    ax = fig.add_axes([0.10, 0.04, 0.60, 0.78])
    if mask_style == "joint":
        mask_axes = [fig.add_axes([0.75, 0.12, 0.22, 0.22 * 14 / 6.4])]
    else:
        # one small P x P mask per channel, stacked top to bottom like the b=0 rows
        top, bottom, gap = 0.80, 0.06, 0.08
        mh = (top - bottom - gap * (M - 1)) / M
        mask_axes = [fig.add_axes([0.80, top - (m + 1) * mh - m * gap, 0.17, mh]) for m in range(M)]
        # bracket + label tying the masks together: they all come from one set of weights
        shared_txt = fig.text(0.755, (top + bottom) / 2, "", rotation=90, ha="center", va="center",
                              fontsize=9.5, fontweight="bold", color="#374151")
        bracket = fig.add_artist(plt.Line2D([0.772, 0.767, 0.767, 0.772], [top, top, bottom, bottom],
                                            color="#374151", lw=1.2))
    axm = mask_axes[0]
    ax.axis("off")

    xs = [pos_4d(*t)[0] for t in tokens] + [pos_flat(*t)[0] for t in tokens]
    ys = [pos_4d(*t)[1] for t in tokens] + [pos_flat(*t)[1] for t in tokens]
    ax.set_xlim(min(xs) - 0.4, max(xs) + w + 0.4)
    ax.set_ylim(min(ys) - 0.9, max(ys) + h + 0.5)
    ax.set_aspect("equal", adjustable="box")

    title = fig.text(0.5, 0.955, "", ha="center", va="center", fontsize=14, fontweight="bold")
    subtitle = fig.text(0.5, 0.900, "", ha="center", va="center", fontsize=11, family="monospace", color="#374151")

    # per-channel min/max so sparklines are comparable within a channel
    lo = X.amin(dim=(0, 2, 3)); hi = X.amax(dim=(0, 2, 3))
    token_artists = []
    for (b, m, p) in tokens:
        box = FancyBboxPatch((0, 0), w, h, boxstyle="round,pad=0,rounding_size=0.08",
                             facecolor=colors[m], edgecolor="white", lw=1.0, alpha=0.9, zorder=3)
        ax.add_patch(box)
        vals = ((X[b, m, p] - lo[m]) / (hi[m] - lo[m] + 1e-8)).numpy()
        (line,) = ax.plot([], [], color="white", lw=1.2, zorder=4)
        token_artists.append((box, line, vals))

    dyn = []  # artists redrawn every frame (labels, arcs)

    def clear_dyn():
        while dyn:
            dyn.pop().remove()

    def place_tokens(t):
        for (b, m, p), (box, line, vals) in zip(tokens, token_artists):
            x0, y0 = pos_4d(b, m, p)
            x1, y1 = pos_flat(b, m, p)
            x, y = x0 + (x1 - x0) * t, y0 + (y1 - y0) * t
            box.set_x(x); box.set_y(y)
            line.set_data(x + 0.08 + np.linspace(0, w - 0.16, P), y + 0.08 + vals * (h - 0.16))

    def token_center(b, m, p):
        x, y = pos_flat(b, m, p)
        return x + w / 2, y + h / 2

    def draw_labels(stage):
        if stage == "input":
            for b in range(B):
                x0, _ = pos_4d(b, 0, 0)
                dyn.append(ax.text(x0 + (N * dx - gx) / 2, h + 0.25, f"batch item b={b}",
                                   ha="center", fontsize=10, fontweight="bold", color="#111827"))
                for p in range(N):
                    xp, _ = pos_4d(b, 0, p)
                    dyn.append(ax.text(xp + w / 2, -(M - 1) * dy - 0.3, f"p{p}", ha="center",
                                       fontsize=8, color="#6B7280"))
            for m in range(M):
                dyn.append(ax.text(-0.25, -(m * dy) + h / 2, labels[m], ha="right", va="center",
                                   fontsize=9, color=colors[m], fontweight="bold"))
        elif stage in ("flat", "attn"):
            for s in range(n_seq):
                if mode == "independent":
                    b, m = divmod(s, M)
                    x0, y0 = pos_flat(b, m, 0)
                    txt, c = f"seq {s}  (b={b}, {labels[m]})", colors[m]
                else:
                    x0, y0 = pos_flat(s, 0, 0)
                    txt, c = f"seq {s}  (b={s}, all channels)", "#111827"
                if mode == "independent":   # label to the left of the row
                    lx, ly, ha, va = x0 - 0.25, y0 + h / 2, "right", "center"
                else:                       # rows are long: label above the row
                    lx, ly, ha, va = x0 - 0.1, y0 + h + 0.15, "left", "bottom"
                dyn.append(ax.text(lx, ly, txt, ha=ha, va=va, fontsize=9, color=c, fontweight="bold"))
                frame = Rectangle((x0 - 0.1, y0 - 0.1), seq_len * dx - gx + 0.2, h + 0.2, fill=False,
                                  ls="--", lw=1.0, edgecolor="#9CA3AF", zorder=2)
                ax.add_patch(frame); dyn.append(frame)

    def draw_attention(q):
        # arcs from query token q (of batch item b=0) to every key it can attend to
        qm, qp = divmod(q, N)
        qx, qy = token_center(0, qm, qp)
        for k in range(S):
            if not mask[q, k]:
                continue
            km, kp = divmod(k, N)
            kx, ky = token_center(0, km, kp)
            if k == q:
                continue
            wt = (weights[q, k] / weights[q].max()).item()  # relative weight in [0, 1]
            arc = FancyArrowPatch((qx, qy - h / 2), (kx, ky - h / 2),
                                  connectionstyle=f"arc3,rad={0.45 if kx > qx else -0.45}",
                                  arrowstyle="-|>", mutation_scale=8, lw=0.8 + 2.7 * wt,
                                  color=colors[km], alpha=0.4 + 0.6 * wt,
                                  zorder=5)
            ax.add_patch(arc); dyn.append(arc)
        ring = Rectangle(pos_flat(0, qm, qp), w, h, fill=False, lw=2.5, edgecolor="#111827", zorder=6)
        ax.add_patch(ring); dyn.append(ring)

    def draw_mask(q):
        axm.clear()
        # colour allowed (query, key) cells by the key's channel; blocked cells light grey
        img = np.ones((S, S, 3)) * 0.93
        for i in range(S):
            for j in range(S):
                if mask[i, j]:
                    c = colors[j // N]
                    img[i, j] = [int(c[k:k + 2], 16) / 255 for k in (1, 3, 5)]
        if q is not None:
            img[[i for i in range(S) if i != q]] = 0.55 * img[[i for i in range(S) if i != q]] + 0.45
        axm.imshow(img, interpolation="nearest")
        for m in range(1, M):
            axm.axhline(m * N - 0.5, color="white", lw=1.5); axm.axvline(m * N - 0.5, color="white", lw=1.5)
        ticks = [m * N + (N - 1) / 2 for m in range(M)]
        axm.set_xticks(ticks, labels, fontsize=7, rotation=30)
        axm.set_yticks(ticks, labels, fontsize=7)
        axm.tick_params(length=0)
        axm.set_xlabel("key (b=0 tokens)", fontsize=8)
        axm.set_ylabel("query (b=0 tokens)", fontsize=8)
        allowed = mask.float().mean().item()
        axm.set_title(f"who can attend to whom\n{allowed:.0%} of batch item b=0 token pairs", fontsize=9)

    def hex_rgb(c):
        return np.array([int(c[k:k + 2], 16) / 255 for k in (1, 3, 5)])

    def draw_mask_per_channel(q):
        # Sequence m of b=0 is just P tokens, so its mask is a full P x P block: every
        # patch can attend to every patch *of that channel*, and nothing else exists.
        qm, qp = divmod(q, N) if q is not None else (None, None)
        for m, a in enumerate(mask_axes):
            a.clear()
            img = np.tile(hex_rgb(colors[m]), (N, N, 1))
            if qm is not None and m != qm:
                img = 0.35 * img + 0.65                 # mask not in use for this query
            elif qm is not None:
                rows = [i for i in range(N) if i != qp]
                img[rows] = 0.55 * img[rows] + 0.45     # highlight the query's row
            a.imshow(img, interpolation="nearest")
            for k in range(1, N):
                a.axhline(k - 0.5, color="white", lw=0.8); a.axvline(k - 0.5, color="white", lw=0.8)
            a.set_xticks(range(N), [f"p{k}" for k in range(N)], fontsize=7)
            a.set_yticks(range(N), [f"p{k}" for k in range(N)], fontsize=7)
            a.tick_params(length=0)
            for side in a.spines.values():
                side.set_edgecolor("#111827" if m == qm else "#D1D5DB")
                side.set_linewidth(2.0 if m == qm else 0.8)
            a.set_ylabel("query", fontsize=7, labelpad=1)
            a.set_title(f"seq {m}: b=0, {labels[m]}  ({N}×{N})", fontsize=8.5, color=colors[m],
                        fontweight="bold", pad=3)
        mask_axes[-1].set_xlabel("key", fontsize=7, labelpad=1)
        shared_txt.set_text("one shared transformer: same W_Q, W_K, W_V, FFN for all")

    mode_name = "Channel independence" if mode == "independent" else "Channel mixing (hypothetical)"

    def update(f):
        stage, t, q = phase(f)
        clear_dyn()
        place_tokens(t)
        if stage == "input":
            draw_labels("input")
            title.set_text(f"{mode_name}: the input patched_X")
            subtitle.set_text(f"patched_X.shape = (B, M, N, P) = ({B}, {M}, {N}, {P})")
        elif stage == "move":
            title.set_text(f"{mode_name}: flattening")
            subtitle.set_text(f"{code}  →  {new_shape}")
        else:
            draw_labels("flat")
            subtitle.set_text(f"{code}  →  {new_shape}")
            title.set_text(f"{mode_name}: {n_seq} sequences of {seq_len} tokens enter the transformer")
        if stage == "attn":
            qm, qp = divmod(q, N)
            where = "only its own channel" if mode == "independent" else "every channel"
            title.set_text(f"Self-attention: each query attends to {where}")
            draw_attention(q)
        show_masks = stage in ("flat", "attn")
        for a in mask_axes:
            a.set_visible(show_masks)
        if mask_style == "per_channel":
            shared_txt.set_visible(show_masks); bracket.set_visible(show_masks)
        if show_masks:
            draw_mask(q) if mask_style == "joint" else draw_mask_per_channel(q)
        return []

    anim = FuncAnimation(fig, update, frames=n_frames, interval=1000 / fps, blit=False)
    plt.close(fig)

    return anim


###################### Channel independence experiment ######################
ADDER_LAG = 24                      # y copies a + b from 24 steps (one day) earlier
ADDER_CHANNELS = ["a", "b", "y", "daily"]


def make_adder_series(n_steps: int = 24_000, n_noise: int = 0, seed: int = SEED) -> np.ndarray:
    """
    Synthetic multivariate series of shape (n_steps, 4 + n_noise) with a known relationship:
      a, b    : random wandering signals, unpredictable a day ahead
      y       : a + b from one day earlier, plus small noise: predictable only from a and b
      daily   : a daily sine plus noise: predictable from its own past
      noise_k : pure noise channels, related to nothing
    """
    rng = np.random.default_rng(seed)
    # a, b: random wandering signals with unit variance. Each step keeps 90% of the last one plus new
    # noise, scaled by sqrt(1 - phi²) so the variance is 1. Drawn in this order so the series (and the
    # saved sweep results) are unchanged.
    phi = 0.9
    a = _ar1(rng.standard_normal(n_steps + ADDER_LAG) * np.sqrt(1 - phi ** 2), phi)
    b = _ar1(rng.standard_normal(n_steps + ADDER_LAG) * np.sqrt(1 - phi ** 2), phi)
    y = (a + b)[:-ADDER_LAG] + 0.1 * rng.standard_normal(n_steps)
    a, b = a[ADDER_LAG:], b[ADDER_LAG:]
    daily = np.sin(2 * np.pi * np.arange(n_steps) / HOURS_PER_DAY) + 0.3 * rng.standard_normal(n_steps)
    noise = [rng.standard_normal(n_steps) for _ in range(n_noise)]
    return np.stack([a, b, y, daily] + noise, axis=1)


@torch.no_grad()
def per_channel_mse(model: nn.Module, data_loader: DataLoader) -> np.ndarray:
    """Test MSE of each channel separately, on the standardized data."""
    model.eval()
    sq_err, count = 0.0, 0
    for X, y in data_loader:
        X, y = X.to(device), y.to(device)
        sq_err = sq_err + (model(X) - y).pow(2).sum(dim=(0, 2))
        count += y.shape[0] * y.shape[2]
    return (sq_err / count).cpu().numpy()


def make_adder_series_plot(series: np.ndarray, n_show: int = 400):
    """The first `n_show` steps of a, b, y, daily and one noise channel, one panel each."""
    x = (series - series.mean(0)) / series.std(0)
    names = ["Drifting series a", "Drifting series b", "Combined a + b", "Daily periodic", "Pure noise\n(n copies)"]
    colors = [SERIES[0], SERIES[0], SERIES[1], SERIES[2], MUTED]
    # a fixed band at the top, in inches, for the title and subtitle (as in make_token_design_plot).
    # Grow `header` if lines are added to the subtitle.
    header = 1.3
    height = 5.6 + header
    fig, axes = plt.subplots(5, 1, figsize=(11, height), sharex=True,
                             gridspec_kw={"hspace": 0.25, "top": 1 - header / height})
    descriptions = ["smoothed random signal: drifts slowly, unpredictable a day ahead",
                    "a second, independent smoothed random signal",
                    "a + b from one day earlier: predictable only from a and b",
                    "daily cycle plus noise: predictable from its own past",
                    "pure noise: predicts nothing, not even itself"]
    for ax, name, values, color, text in zip(axes, names, x[:n_show].T, colors, descriptions):
        ax.plot(values, color=color, lw=1.1)
        ax.text(0.0, 1.02, text, transform=ax.transAxes, fontsize=9, color=INK2, va="bottom")
        ax.set_ylabel(name, rotation=0, ha="right", va="center", fontsize=11, color=INK)
        ax.set_yticks([])
        tidy(ax, grid=False)
    a_plus_b = x[:, 0] + x[:, 1]
    axes[2].plot(np.arange(ADDER_LAG, n_show), (a_plus_b / a_plus_b.std())[:n_show - ADDER_LAG],
                 color=INK, lw=1, ls="--", label="a + b, one day earlier")
    axes[2].legend(loc="lower right", bbox_to_anchor=(1, 0.92), frameon=False, fontsize=9)
    axes[-1].set_xlabel("time step (hours)")
    fig.suptitle("Synthetic channels with a known relationship",
                 x=0.125, y=1 - 0.08 / height, va="top", ha="left", fontsize=13, fontweight="bold", color=INK)
    fig.text(0.125, 1 - 0.38 / height,
             f"Combined a + b is the sum of drifting series a and b from {ADDER_LAG} steps (one day) earlier, "
             "plus a little noise.\n"
             "Its next day is already visible in a and b, so a model can predict it only by looking across channels\n"
             "if it is allowed to.",
             ha="left", va="top", fontsize=9.5, color=INK2, linespacing=1.4)
    return fig, axes


def make_token_design_animation(series: np.ndarray, start: int = 100) -> FuncAnimation:
    """Three ways to turn the channels a, b, y of one short look-back window into transformer tokens."""
    from matplotlib.colors import to_rgba

    Ld, P, S = 48, 16, 8                    # a short window so the tokens stay visible
    Nd = (Ld - P) // S + 1                  # 5 patches per channel (no end padding, for clarity)
    x = (series - series.mean(0)) / series.std(0)
    demo = x[start:start + Ld, :3]
    demo = demo - demo.mean(axis=0)
    demo = 1.7 * demo / np.abs(demo).max(axis=0)   # each channel centred in its own band, so rows never overlap
    names = ["Drifting\nseries a", "Drifting\nseries b", "Combined\na + b"]   # row labels, as in the first plot
    short = ["a", "b", "a+b"]                                            # token labels, which must fit in a token
    ch_colors = [SERIES[0], HILITE, SERIES[1]]
    offsets = [0, -4.2, -8.4]

    fig = plt.figure(figsize=(10, 6.2), dpi=72)
    gs = fig.add_gridspec(2, 1, height_ratios=[2.1, 1.2], hspace=0.12, left=0.11, right=0.98, top=0.86, bottom=0.03)
    ax, tx = fig.add_subplot(gs[0]), fig.add_subplot(gs[1])
    caption = fig.text(0.03, 0.945, "", fontsize=12, fontweight="bold", color=INK)
    sub = fig.text(0.03, 0.885, "", fontsize=9.5, color=INK2, linespacing=1.4)

    for c in range(3):
        ax.plot(np.arange(Ld), demo[:, c] + offsets[c], color=ch_colors[c], lw=1.6, marker="o", ms=2.5)
        ax.text(-1.5, offsets[c], names[c], ha="right", va="center", fontsize=12, fontweight="bold", color=ch_colors[c])
    ax.set_xlim(-3, Ld + 0.5); ax.set_ylim(-11.5, 2.8); ax.set_axis_off()
    box = ax.add_patch(Rectangle((0, 0), 1, 1, facecolor=to_rgba(INK, 0.06), edgecolor=INK, lw=2, visible=False))

    # token area, on the same x scale as the series above
    tx.set_xlim(-3, Ld + 0.5); tx.set_ylim(3.3, -1.3); tx.set_axis_off()
    tok_title = tx.text(-3, -0.8, "", fontsize=10, fontweight="bold", color=INK)
    row_labels = [tx.text(-0.8, c + 0.4, "", ha="right", va="center", fontsize=9, color=INK2) for c in range(3)]
    # design 1: channel-independent, 3 sequences of Nd patch tokens
    ci_cells = [[tx.add_patch(Rectangle((n * 9.6, c), 9, 0.8, lw=1)) for n in range(Nd)] for c in range(3)]
    ci_txt = [[tx.text(n * 9.6 + 4.5, c + 0.4, "", ha="center", va="center", fontsize=8.5, color="white")
               for n in range(Nd)] for c in range(3)]
    # design 3: channel-mixing by time step, 1 sequence of Ld tokens with 3 values each
    st_cells = [[tx.add_patch(Rectangle((t, 0.27 * c), 0.9, 0.27, edgecolor="none")) for c in range(3)] for t in range(Ld)]
    # design 2: channel-mixing by patch, 1 sequence of 3 * Nd single-channel patch tokens
    pt_cells = [tx.add_patch(Rectangle((k * 3.2, 0), 3.0, 0.8, edgecolor="none")) for k in range(3 * Nd)]
    pt_txt = [tx.text(k * 3.2 + 1.5, 0.4, "", ha="center", va="center", fontsize=8, color="white") for k in range(3 * Nd)]

    def show(cells, visible):
        for cell in np.ravel(np.array(cells, dtype=object)):
            cell.set_visible(visible)

    schedule = [("intro", None)] * 2
    schedule += [("ci", k) for k in range(3 * Nd)] + [("ci", 3 * Nd)] * 4
    schedule += [("patch", k) for k in range(1, 3 * Nd + 1)] + [("patch", 3 * Nd)] * 4
    schedule += [("step", t) for t in range(4, Ld + 1, 4)] + [("step", Ld)] * 5   # last design holds longest

    def draw(i):
        kind, k = schedule[i]
        show(ci_cells, kind in ("intro", "ci")); show(ci_txt, kind == "ci")
        show(st_cells, kind == "step"); show(pt_cells, kind == "patch"); show(pt_txt, kind == "patch")
        box.set_visible(False)
        for c in range(3):
            row_labels[c].set_text(f"sequence {c + 1}" if kind in ("intro", "ci") else
                                   ("sequence 1" if c == 0 else ""))
        if kind == "intro":
            caption.set_text("Three channels of one look-back window: how do they become tokens?")
            sub.set_text("Three designs. They differ in what one token holds, and in which tokens attention can compare.")
            tok_title.set_text("")
            for c in range(3):
                for n in range(Nd):
                    ci_cells[c][n].set_facecolor(SURFACE); ci_cells[c][n].set_edgecolor(GRID)
        elif kind == "ci":
            caption.set_text("1. Channel-independent (PatchTST): a token is a patch of ONE channel")
            sub.set_text(f"Each channel is its own sequence of {Nd} tokens; one shared model reads them separately.\n"
                         f"Attention never compares channels: 3 x {Nd}² = {3 * Nd * Nd} attention scores per window.")
            tok_title.set_text(f"3 sequences x {Nd} tokens, a token = {P} values of one channel")
            for j in range(3 * Nd):
                c, n = divmod(j, Nd)
                done = j < k
                ci_cells[c][n].set_facecolor(ch_colors[c] if done else SURFACE)
                ci_cells[c][n].set_edgecolor(ch_colors[c] if done else GRID)
                ci_txt[c][n].set_text(f"{P} values" if done else "")
            if k < 3 * Nd:
                c, n = divmod(k, Nd)
                box.set_visible(True); box.set_bounds(n * S - 0.4, offsets[c] - 1.9, P - 0.2, 3.8)
        elif kind == "step":
            caption.set_text("3. Channel-mixing by time step (Informer, Autoformer): a token is ONE step of ALL channels")
            sub.set_text(f"One sequence of {Ld} tokens with 3 values each: channels are mixed inside every token.\n"
                         f"{Ld}² = {Ld * Ld:,} attention scores per window, and no patches.")
            tok_title.set_text(f"1 sequence x {Ld} tokens, a token = 3 values, one per channel")
            for t in range(Ld):
                for c in range(3):
                    st_cells[t][c].set_visible(t < k); st_cells[t][c].set_facecolor(ch_colors[c])
            if k < Ld or i == schedule.index(("step", Ld)):
                box.set_visible(True); box.set_bounds(k - 1 - 0.45, -10.4, 0.9, 12.6)
        else:
            caption.set_text("2. Channel-mixing by patch: ALL channels' patches in ONE sequence")
            sub.set_text(f"Tokens are single-channel patches again, but attention can link any patch of any channel.\n"
                         f"(3 x {Nd})² = {(3 * Nd) ** 2} attention scores per window; a channel embedding is needed "
                         "to tell the channels apart.")
            tok_title.set_text(f"1 sequence x {3 * Nd} tokens, a token = {P} values of one channel")
            for j in range(3 * Nd):
                c, n = divmod(j, Nd)
                pt_cells[j].set_visible(j < k); pt_cells[j].set_facecolor(ch_colors[c])
                pt_txt[j].set_text(f"{short[c]}{n}" if j < k else "")
            if k <= 3 * Nd and schedule[i - 1] != ("patch", 3 * Nd):
                c, n = divmod(k - 1, Nd)
                box.set_visible(True); box.set_bounds(n * S - 0.4, offsets[c] - 1.9, P - 0.2, 3.8)
        return []

    anim = FuncAnimation(fig, draw, frames=len(schedule), interval=450, blit=False)
    plt.close(fig)
    return anim


def sincos_positions(n_tokens: int, d_model: int) -> Tensor:
    """The fixed sine/cosine position encoding from 'Attention Is All You Need', shape (n_tokens, d_model)."""
    pos = torch.arange(n_tokens)[:, None]
    freq = torch.exp(-math.log(10_000.0) * torch.arange(0, d_model, 2) / d_model)
    enc = torch.zeros(n_tokens, d_model)
    enc[:, 0::2], enc[:, 1::2] = torch.sin(pos * freq), torch.cos(pos * freq)
    return enc


class TokenDesignTransformer(nn.Module):
    """
    A small transformer whose only option is how it turns M channels into tokens:
      "independent": a token is a patch of one channel; each channel is its own sequence (PatchTST)
      "step":        a token is one time step of all channels; one sequence of L tokens (Informer-style)
      "patch":       a token is a patch of one channel; all channels' patches in one sequence,
                     plus a learned channel embedding to tell the channels apart
    Everything else (width, depth, heads, training) is the same for all three.
    """
    def __init__(self, design: str, num_channels: int, lookback_size: int, prediction_size: int,
                 patch_len: int = 16, stride: int = 8, d_model: int = 64, heads: int = 4, layers: int = 2):
        super().__init__()
        self.design, self.patch_len, self.stride = design, patch_len, stride
        self.num_channels, self.prediction_size = num_channels, prediction_size
        if design == "step":
            n_tokens = lookback_size
            self.embed = nn.Linear(num_channels, d_model)                 # all channels' values at one step
            self.head = nn.Linear(n_tokens * d_model, num_channels * prediction_size)
        else:
            n_tokens = (lookback_size - patch_len) // stride + 1           # patches per channel
            self.embed = nn.Linear(patch_len, d_model)                     # one channel's patch
            self.head = nn.Linear(n_tokens * d_model, prediction_size)     # shared by every channel
            if design == "patch":
                self.channel_embedding = nn.Parameter(torch.randn(num_channels, d_model))
        self.register_buffer("positions", sincos_positions(n_tokens, d_model))
        layer = nn.TransformerEncoderLayer(d_model, heads, dim_feedforward=2 * d_model,
                                           dropout=0.1, batch_first=True)
        self.encoder = nn.TransformerEncoder(layer, layers)

    def __str__(self):
        return f"TokenTransformer({self.design}, M={self.num_channels})"

    def forward(self, X: Tensor) -> Tensor:
        """(batch, num_channels, lookback_size) -> (batch, num_channels, prediction_size)"""
        B, M, _ = X.shape
        if self.design == "step":
            h = self.encoder(self.embed(X.transpose(1, 2)) + self.positions)            # (B, L, D)
            return self.head(h.flatten(1)).view(B, M, self.prediction_size)
        patches = X.unfold(-1, self.patch_len, self.stride)                             # (B, M, N, P)
        h = self.embed(patches) + self.positions                                        # (B, M, N, D)
        N, D = h.shape[2], h.shape[3]
        if self.design == "independent":
            h = self.encoder(h.reshape(B * M, N, D))           # channels folded into the batch
        else:
            h = h + self.channel_embedding[:, None, :]
            h = self.encoder(h.reshape(B, M * N, D))           # one sequence of every channel's patches
        return self.head(h.reshape(B, M, N * D))


TOKEN_DESIGN_COLORS = {"independent": MUTED, "mixing by time step": SERIES[1], "mixing by patch": SERIES[2]}


def make_token_design_plot(sweep: dict[tuple[int, int], dict[str, np.ndarray]]):
    """
    Test MSE of the drifting series (a and b averaged), the combined a + b and the daily periodic
    channel for each token design, as pure-noise channels are added (rows: training length).
    """
    # plot and legend order follows the token design animation; TOKEN_DESIGNS keeps its order because
    # it sets the training order, and so which shuffles of the training data each design sees
    designs = ["independent", "mixing by patch", "mixing by time step"]
    columns = [("Drifting series a, b (mean test MSE)", [0, 1]),
               ("Combined a + b", [2]),
               ("Daily periodic", [3])]
    noise_counts = sorted({k for k, _ in sweep})
    lengths = sorted({n for _, n in sweep})
    # a fixed band at the top, in inches, for the title, subtitle and column titles: the plots keep their
    # size however long the subtitle gets. Grow `header` if lines are added to the subtitle.
    header = 2.1
    height = 3.0 * len(lengths) + header
    fig, axes = plt.subplots(len(lengths), 3, figsize=(12, height), sharex=True,
                             gridspec_kw={"hspace": 0.4, "wspace": 0.25, "top": 1 - header / height})
    for r, n in enumerate(lengths):
        for c, (channel, idx) in enumerate(columns):
            ax = axes[r, c]
            for name in designs:
                ax.plot(noise_counts, [sweep[k, n][name][idx].mean() for k in noise_counts], lw=2, marker="o", ms=4,
                        color=TOKEN_DESIGN_COLORS[name], ls="--" if name == "independent" else "-",
                        label="channel independence" if name == "independent" else name)
            if r == 0:
                ax.set_title(channel, loc="left", fontsize=10.5, fontweight="bold")
            ax.set_ylim(0, None)
            ax.set_xticks(noise_counts)
            tidy(ax)
            if r == len(lengths) - 1:
                ax.set_xlabel("pure-noise channels added")
        axes[r, 0].set_ylabel(f"{n:,} time steps\ntest MSE")
    axes[0, 0].legend(title="Tokenization scheme", frameon=False, fontsize=9, title_fontsize=9)
    fig.suptitle("Effect of tokenization design on MSE",
                 x=0.125, y=1 - 0.08 / height, va="top", ha="left", fontsize=13, fontweight="bold", color=INK)
    fig.text(0.125, 1 - 0.38 / height,
             "Three tokenization designs, same transformer, applied to different series.\n"
             f"Test MSE (lower is better) of each tokenization scheme on multivariate series of "
             f"{lengths[0]:,} (top row) and {lengths[-1]:,} (bottom row) time steps,\n"
             "as an increasing number of pure-noise channels are added as variates in the series.\n"
             "Upward trend in loss with more noisy channels indicates the tokenization scheme is susceptible "
             "to disruption from noise, weakening\nthe transformer's predictive power.\n"
             "Drifting series a and b are generated the same way, so the first column averages them to even out "
             "chance differences between the two.",
             ha="left", va="top", fontsize=9.5, color=INK2, linespacing=1.4)
    return fig, axes


###################### Self-supervised rendering utils ######################
# ---------------------------------------------------------------------------
# Figures
# ---------------------------------------------------------------------------
SELF_SUPERVISED_RESULTS_PATH = DATA_DIR / "self_supervised_results.json"
SELF_SUPERVISED_TRAIN_SIZES = [100, 400, 1600]      # labeled training windows per target channel
SELF_SUPERVISED_MODELS = ["from scratch", "pretrained, linear probe", "pretrained, fine-tuned", "NLinear"]
SELF_SUPERVISED_MODEL_COLORS = {"from scratch": MUTED, "pretrained, linear probe": "#8fb8ea",
                   "pretrained, fine-tuned": SERIES[0], "NLinear": SERIES[1]}

# ---------------------------------------------------------------------------
# Shapes used throughout this section
# ---------------------------------------------------------------------------
SELF_SUPERVISED_L, SELF_SUPERVISED_T, SELF_SUPERVISED_P = 336, 96, 12        # look-back, horizon, patch length (= stride: patches don't overlap)


def make_pretraining_data_plot(pool, target, n_show=600):
    fig, axes = plt.subplots(5, 1, figsize=(11, 6), sharex=True, gridspec_kw={"hspace": 0.3})
    for k, ax in enumerate(axes):
        is_target = k == 4
        ax.plot((target[0] if is_target else pool[k])[:n_show], color=SERIES[1] if is_target else SERIES[0], lw=1)
        ax.set_ylabel("target" if is_target else f"pool {k}", rotation=0, ha="right", va="center", fontsize=10)
        ax.set_yticks([])
        tidy(ax, grid=False)
    axes[-1].set_xlabel("time step")
    fig.suptitle("Pretraining pool (blue) and a channel we want to forecast (orange)",
                 x=0.125, y=0.95, ha="left", fontsize=13, fontweight="bold", color=INK)
    return fig, axes


def make_pretraining_scores_plot(results):
    scores = results["scores"]
    fig, ax = plt.subplots(figsize=(9, 4))
    for name, color in SELF_SUPERVISED_MODEL_COLORS.items():
        ax.plot(SELF_SUPERVISED_TRAIN_SIZES, scores[name], color=color, lw=2.2, marker="o", ms=5)
    label_y = []                                    # direct labels, nudged apart so they don't overlap
    for value, name in sorted((scores[name][-1], name) for name in SELF_SUPERVISED_MODEL_COLORS):
        y = value if not label_y or value - label_y[-1] > 0.022 else label_y[-1] + 0.022
        label_y.append(y)
        ax.text(SELF_SUPERVISED_TRAIN_SIZES[-1] * 1.1, y, name, va="center", fontsize=9, color=SELF_SUPERVISED_MODEL_COLORS[name])
    ax.set_xscale("log")
    ax.minorticks_off()
    ax.set_xticks(SELF_SUPERVISED_TRAIN_SIZES, [f"{n:,}" for n in SELF_SUPERVISED_TRAIN_SIZES])
    ax.set_xlim(80, 5000)
    ax.set_ylim(0, None)
    ax.set_xlabel("training windows per target channel")
    ax.set_ylabel("test MSE")
    tidy(ax)
    fig.suptitle("Pretraining pays off when labeled data is scarce",
                 x=0.125, y=1.0, ha="left", fontsize=13, fontweight="bold", color=INK)
    return fig, ax


def make_masking_animation(results) -> FuncAnimation:
    """One test window of a target channel: three random masks and their reconstructions, then a forecast."""
    L, T, P = SELF_SUPERVISED_L, SELF_SUPERVISED_T, SELF_SUPERVISED_P
    from matplotlib.colors import to_rgba
    a = results["animation"]
    x_win, y_win, forecast = np.array(a["x"]), np.array(a["y"]), np.array(a["forecast"])
    masks, recons = [np.array(m) for m in a["masks"]], [np.array(r) for r in a["recons"]]
    N, mean, t = L // P, x_win.mean(), np.arange(L)

    fig, ax = plt.subplots(figsize=(11, 4.4), dpi=72)
    fig.subplots_adjust(top=0.8, left=0.06, right=0.98, bottom=0.12)
    caption = fig.text(0.06, 0.92, "", fontsize=12, fontweight="bold", color=INK)
    sub = fig.text(0.06, 0.86, "", fontsize=9.5, color=INK2)
    for k in range(N + 1):
        ax.axvline(k * P - 0.5, color=GRID, lw=0.8, zorder=0)
    seen, = ax.plot([], [], color=SERIES[0], lw=1.5)
    hidden_true, = ax.plot([], [], color=MUTED, lw=1.2, ls="--")
    recon_line, = ax.plot([], [], color=SERIES[1], lw=2)
    future_true, = ax.plot([], [], color=MUTED, lw=1.2)
    future_pred, = ax.plot([], [], color=SERIES[1], lw=2)
    shades = [ax.axvspan(k * P - 0.5, (k + 1) * P - 0.5, color=to_rgba(HILITE, 0.18), lw=0, visible=False)
              for k in range(N)]
    ax.set_xlim(-5, L + T + 5)
    ax.set_ylim(min(x_win.min(), y_win.min()) - 0.5, max(x_win.max(), y_win.max()) + 0.5)
    ax.set_xlabel("time step")
    tidy(ax)

    def masked_series(values, mask, fill):
        out = values.copy()
        for k in np.where(mask)[0]:
            out[k * P:(k + 1) * P] = fill
        return out

    def only_masked(values, mask):
        out = np.full(L, np.nan)
        for k in np.where(mask)[0]:
            out[k * P:(k + 1) * P] = values[k * P:(k + 1) * P]
        return out

    schedule = []
    for r in range(3):
        schedule += [("patches", r)] * (2 if r == 0 else 1) + [("mask", r)] * 2 + [("recon", r)] * 3
    schedule += [("forecast", None)] * 5

    def draw(i):
        kind, r = schedule[i]
        for f in (seen, hidden_true, recon_line, future_true, future_pred):
            f.set_data([], [])
        for k, s in enumerate(shades):
            s.set_visible(kind in ("mask", "recon") and masks[r][k])
        if kind == "patches":
            caption.set_text(f"Pretraining: cut the look-back into {N} patches of {P} steps (no overlap)")
            sub.set_text("No labels needed: the series itself is the training signal.")
            seen.set_data(t, x_win)
        elif kind == "mask":
            caption.set_text(f"Hide {masks[r].sum()} random patches (40%): the model sees zeros there")
            sub.set_text("After RevIN a zero is the window's mean, so a hidden patch looks like a flat line. "
                         f"Mask {r + 1} of 3: a new random mask every time.")
            seen.set_data(t, masked_series(x_win, masks[r], mean))
        elif kind == "recon":
            caption.set_text("Reconstruct the hidden patches from the visible ones")
            sub.set_text("Orange: the pretrained model's guess. Dashed: the true values it never saw. "
                         "The loss is measured only on the hidden patches.")
            seen.set_data(t, masked_series(x_win, masks[r], np.nan))
            hidden_true.set_data(t, only_masked(x_win, masks[r]))
            recon_line.set_data(t, only_masked(recons[r], masks[r]))
        else:
            caption.set_text("Then swap the reconstruction head for a forecasting head")
            sub.set_text(f"Fine-tuned on only 100 windows per channel: forecast of the next {T} steps "
                         "(orange) against the truth (grey).")
            seen.set_data(t, x_win)
            future_true.set_data(np.arange(L, L + T), y_win)
            future_pred.set_data(np.arange(L, L + T), forecast)
        return []

    anim = FuncAnimation(fig, draw, frames=len(schedule), interval=700, blit=False)
    plt.close(fig)
    return anim


def make_robustness_plot(results):
    corruptions = ["clean", "30% missing", "2% spikes"]
    fig, axes = plt.subplots(1, 2, figsize=(12, 4), sharey=True, gridspec_kw={"wspace": 0.08})
    for ax, n in zip(axes, (100, 1600)):
        for j, name in enumerate(SELF_SUPERVISED_MODELS):
            vals = [results["robustness"][f"{n}|{c}"][name] for c in corruptions]
            ax.bar(np.arange(3) + (j - 1.5) * 0.2, vals, width=0.19, color=SELF_SUPERVISED_MODEL_COLORS[name],
                   label=name if n == 100 else None)
        ax.set_xticks(range(3), corruptions)
        ax.set_title(f"trained on {n:,} windows per channel", loc="left", fontsize=10.5, fontweight="bold")
        tidy(ax)
    axes[0].set_ylabel("test MSE")
    axes[0].legend(frameon=False, fontsize=9, loc="upper left")
    fig.suptitle("Corrupted look-back windows at test time",
                 x=0.125, y=1.02, ha="left", fontsize=13, fontweight="bold", color=INK)
    return fig, axes
