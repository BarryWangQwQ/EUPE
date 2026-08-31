"""Redraw every figure in assets/ from the measured JSON in this directory.

    python assets/plot.py

Kept in the repo because the figures have to be redrawn whenever a number or a
label changes, and a PNG cannot be edited after the fact.

Style, palette and the layout helpers below all follow
Mamba3/scripts/bench_figures.py, and figstyle is imported rather than copied, so
the two projects cannot drift apart. Three conventions do most of the work:

  * A figure gets a bold title, at most one line under it, and one pale setup
    line at the bottom. Nothing else. A caption long enough to explain a figure
    is a caption the reader skips along with the figure; the explaining belongs
    in the README, which is right there.

  * The quantity and its unit go in the panel title, not on the y axis. That
    frees the axis of text, and a reader who looks at one panel knows what they
    are looking at without tracing a rotated label.

  * Every left edge lines up: the title, the panel titles and the leftmost tick
    label. The axes are inset by whatever the tick labels need, which differs
    per figure, so the alignment has to be measured.

Colour is semantic and constant across the nine. SLATE is whatever is being
compared against -- the official repo, the per-block rebuild, the full backbone.
BLUE is the side the figure is about. CORAL marks worse rather than different:
a case that came out slower, bf16 rounding. TEAL appears only where two things
are peers rather than better and worse: the two backbones, the two compile
modes.

Source is ASCII only. This file gets edited by tools that do not always write
UTF-8, and a silently mangled multiplication sign is easy to miss, so non-ASCII
glyphs go in as escapes.
"""

from __future__ import annotations

import json
import sys
import textwrap
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np
from matplotlib.colors import to_rgb
from matplotlib.patches import Rectangle

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "Mamba3" / "scripts"))

from figstyle import (  # noqa: E402
    BLUE, CORAL, FAINT, FOOT, GRID, INK, LABEL, META, MUTED, NAVY, NOTE, SEMI,
    SLATE, SUB, TEAL, TITLE, card, use_style,
)

use_style()

SQ = "\u00b2"        # squared, for 512^2
X = "\u00d7"         # multiplication sign
TO = "\u2192"        # arrow
DOT = "\u00b7"       # separator
PM = "\u00b1"        # plus-minus
NEG = "\u2212"       # true minus, not a hyphen
DELTA = "\u0394"

# Narrow canvas, large type: the image is nearly always scaled down to a column
# width, and that shrinks the text with it. See figstyle.
WIDTH = 6.4


def _style(ax, *, log=False):
    ax.set_axisbelow(True)
    ax.yaxis.grid(True, color=GRID, linewidth=1.0, which="major")
    if log:
        ax.yaxis.grid(True, color=GRID, linewidth=0.6, which="minor")
    ax.xaxis.grid(False)


def _single(height=4.2):
    return plt.subplots(figsize=(WIDTH, height))


def _rows(n, height, ratios=None, share_x=False):
    """`n` panels one above the other.

    Stacking keeps the image close to square, so a phone that scales it to the
    device width does not shrink the type as much as a side-by-side layout.
    """
    fig, axes = plt.subplots(n, 1, figsize=(WIDTH, height), sharex=share_x,
                             gridspec_kw={"height_ratios": ratios or [1] * n})
    fig.subplots_adjust(hspace=0.34 if share_x else 0.52)
    return fig, axes


def _left(fig) -> float:
    """Left edge of the axes including their tick labels, in figure fractions.

    Headings sit here rather than at the canvas edge. The axes are inset by
    whatever the y tick labels need, which varies per figure, so a heading at
    x=0 lands a ragged distance to the left of the plot it belongs to.
    """
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    return min(ax.get_tightbbox(renderer).x0 for ax in fig.axes) / fig.bbox.width


def _top(fig, axes_title=True, subtitle=True):
    """Fraction of the canvas left to the axes once the heading has its band.

    Split out of _heading because the architecture figure has to know the shape
    of its axes before it draws: it draws feature maps to scale, and a square in
    data units is only square if the ratio of the two units is known.
    """
    return 1.0 - (0.40 + 0.40 * axes_title + 0.26 * bool(subtitle)) \
        / fig.get_figheight()


def _heading(fig, title, subtitle="", *, axes_title=True):
    """Title, and at most one line under it, above the axes.

    The reserved band includes room for the first panel's own title, which is
    drawn above its axes and would otherwise land on the subtitle.
    """
    h = fig.get_figheight()
    fig.subplots_adjust(top=_top(fig, axes_title, bool(subtitle)))
    x = _left(fig)

    # Panel titles default to the spine, which is inset from the tick labels the
    # heading lines up with. Pull them out so every left edge is the same one.
    for ax in fig.axes:
        label = ax.get_title(loc="left")
        if label:
            pos = ax.get_position()
            ax.set_title(label, loc="left", x=(x - pos.x0) / pos.width)

    fig.text(x, 1.0 - 0.04 / h, title, fontsize=TITLE, fontweight="bold",
             color=INK, va="top")
    if subtitle:
        fig.text(x, 1.0 - 0.35 / h, subtitle, fontsize=SUB, color=MUTED,
                 va="top")


def _footer(fig, setup):
    """The setup needed to read the numbers: hardware and shape.

    Deliberately the quietest thing on the canvas. Placed under whatever the
    bottom axes actually ends at, measured rather than assumed: a panel with an
    x label reaches further down than one with only tick labels, and a fixed
    offset that clears the first collides with the second.

    Wrapped to the width of the axes, because savefig crops to the widest thing
    on the canvas -- a footer allowed to overrun does not spill, it shrinks the
    figure it belongs to.
    """
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    boxes = [ax.get_tightbbox(renderer) for ax in fig.axes]
    y = min(b.y0 for b in boxes) / fig.bbox.height - 0.26 / fig.get_figheight()
    width = max(b.x1 for b in boxes) - min(b.x0 for b in boxes)
    x = _left(fig)

    line = fig.text(x, y, setup, fontsize=META, color=FAINT, va="top")
    if line.get_window_extent(renderer).width <= width * 1.06:
        return
    line.remove()
    probe = fig.text(0.0, -1.0, setup, fontsize=META)
    per_char = len(setup) / max(1.0, probe.get_window_extent(renderer).width)
    probe.remove()
    for i, part in enumerate(textwrap.wrap(setup, int(width * per_char))):
        fig.text(x, y - i * 0.14 / fig.get_figheight(), part, fontsize=META,
                 color=FAINT, va="top")


def _save(fig, name):
    fig.savefig(HERE / name)
    plt.close(fig)
    print("  " + name)


def _bar_values(ax, bars, values, fmt="{:.2f}", pad=0.02, color=INK,
                weight=None, side=0):
    """The number each bar stands for, on top of it.

    `side` pushes the label away from the seam between a pair of bars: -1 for
    the left bar, +1 for the right one. Two bars of a pair that are nearly
    equal -- which is the finding in most of these figures -- put two centred
    labels a bar-width apart, and four digits do not fit in a bar width. Nor is
    it enough to make them merely not overlap: "10.51" and "10.58" set flush
    against each other read as one number. So each is set back from the seam by
    a visible gap, which leaves it over its own bar and unmistakably one of two.
    """
    span = ax.get_ylim()[1]
    for rect, value in zip(bars, values):
        w = rect.get_width()
        if side:
            seam = rect.get_x() + (w if side < 0 else 0)
            x = seam + side * 0.30 * w
        else:
            x = rect.get_x() + w / 2
        ax.text(x, value + span * pad, fmt.format(value),
                ha={-1: "right", 0: "center", 1: "left"}[side], va="bottom",
                fontsize=NOTE, color=color, fontweight=weight or SEMI)


MAIN = json.loads((HERE / "results.json").read_text())
EXTRA = json.loads((HERE / "results_extra.json").read_text())
OPT = json.loads((HERE / "results_opt.json").read_text())

ARCHES = ["ConvNeXt-T", "ViT-T/16", "ViT-S/16", "ViT-B/16"]
CASES = ["bs1 512x512 fp32", "bs1 512x512 bf16", "bs8 256x256 bf16"]
GPU = MAIN["gpu"]


def case_title(case):
    """'bs1 512x512 fp32' -> 'batch 1 . 512^2 . fp32', for a panel title."""
    batch, size, dtype = case.split()
    return ("batch " + batch[2:] + "  " + DOT + "  " + size.split("x")[0] + SQ
            + "  " + DOT + "  " + dtype)


def case_short(case):
    """'bs1 512x512 fp32' -> 'bs1 512^2 fp32', for a tick label."""
    batch, size, dtype = case.split()
    return batch + " " + size.split("x")[0] + SQ + " " + dtype


def row(arch, case):
    return next(r for r in MAIN["rows"]
                if r["arch_label"] == arch and r["case"] == case)


# --- 1. two backbones behind one API ---------------------------------------

def plot_architecture():
    """What the two backbones hand back, drawn rather than described.

    The earlier version of this figure was a table with rounded corners: two
    symmetric columns of six text boxes, every fact spelled out in words. It
    could be read, but not seen -- and the one thing worth seeing here is the
    asymmetry the shared API has to cover. ConvNeXt returns four feature maps at
    four resolutions; a ViT returns as many as you ask for, all at one. That is
    a picture, so it is drawn as one: squares to scale, bottoms aligned, the
    fill darkening as the channel count grows. The staircase and the row of
    identical chips say it in no words at all, which is also why feature_strides
    is a constant on a ViT and a real progression on a ConvNeXt.
    """
    height = 5.2
    fig, ax = _single(height=height)
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 100)
    ax.axis("off")
    fig.subplots_adjust(left=0.015, right=0.985, bottom=0.05)

    # A square in inches is not a square in data units: the axes is wider than
    # it is tall, so a chip's height in y units is its width in x units times
    # the ratio of the two. Measured off the box the heading will leave.
    box_w = (0.985 - 0.015) * WIDTH
    box_h = (_top(fig, axes_title=False) - 0.05) * height
    ratio = box_w / box_h

    def text(x, y, s, size=FOOT, color=INK, weight="normal", ha="center"):
        ax.text(x, y, s, ha=ha, va="center", fontsize=size, color=color,
                fontweight=weight, zorder=5)

    def arrow(x0, y0, x1, y1, color=MUTED):
        ax.annotate("", xy=(x1, y1), xytext=(x0, y0), zorder=1, arrowprops=dict(
            arrowstyle="-|>", mutation_scale=13, color=color, lw=1.5,
            shrinkA=0, shrinkB=0))

    def chip(x, bottom, side, color, strength):
        """One feature map: a square to scale, darker the wider it is."""
        r, g, b = to_rgb(color)
        fill = tuple(1.0 - strength + strength * c for c in (r, g, b))
        ax.add_patch(Rectangle((x, bottom), side, side * ratio, facecolor=fill,
                               edgecolor=color, linewidth=1.3, zorder=2))

    BASE, GAP, FLOOR = 13.0, 2.2, 54.0

    def stair():
        """Four maps, halving, bottoms aligned: the descending staircase."""
        out, x = [], 0.0
        for i in range(4):
            side = BASE / 2 ** i
            out.append((x, 0.0, side, 0.16 + 0.24 * i))
            x += side + GAP
        return out

    def deck(n=6, step=(3.0, 1.7)):
        """N identical maps as a receding stack.

        A second bottoms-aligned row would leave a hole the height of the
        staircase above four small chips, and would say nothing the staircase
        does not already say by contrast. A stack fills that space with the
        claim itself: same square, as many as asked for. Far card first, so the
        nearest one ends up on top.

        It descends to the right like the staircase beside it, not up: both
        glyphs then read left to right as going deeper, and the only thing that
        differs between them is whether the square shrinks. A stack rising the
        other way is a more distinct silhouette, but it invites the one reading
        that would be wrong here -- that something is growing.

        The diagonal is shallower than it is wide because the height is what is
        constrained -- the stack has to end up no taller than the staircase it
        is being compared with -- while the width is what balances the two
        columns.
        """
        side = BASE / 4
        return [(i * step[0], (n - 1 - i) * step[1] * ratio, side, 0.55)
                for i in reversed(range(n))]

    # 512^2 in: ConvNeXt strides 4/8/16/32 give 128/64/32/16, so its third map
    # is the size of every ViT map. One scale across both columns, which is what
    # makes the comparison mean anything.
    columns = [
        (TEAL, 3.0, "ConvNeXt-T / S / B", stair(),
         "stride 4 " + TO + " 32   " + DOT + "   channels double each stage",
         "four scales: a real pyramid"),
        (BLUE, 53.0, "ViT-T / S / B", deck(),
         "stride 16 always   " + DOT + "   channels constant",
         "one scale, N semantic depths"),
    ]

    text(50, 95, "x   (B, 3, H, W)", LABEL, INK, SEMI)
    ax.plot([50, 50], [91.5, 88.0], color=MUTED, lw=1.5, zorder=1)
    ax.plot([25, 75], [88.0, 88.0], color=MUTED, lw=1.5, zorder=1)
    ax.plot([25, 75], [34.0, 34.0], color=MUTED, lw=1.5, zorder=1)
    arrow(50, 34.0, 50, 28.6)

    for color, x0, head, chips, spec, verdict in columns:
        cx = x0 + 22.0
        arrow(cx, 88.0, cx, 84.0, color)
        text(cx, 80.0, head, LABEL, color, SEMI)

        span = max(dx + side for dx, _, side, _ in chips)
        left = x0 + (44.0 - span) / 2
        for dx, dy, side, strength in chips:
            chip(left + dx, FLOOR + dy, side, color, strength)

        text(cx, 47.5, spec, META, MUTED)
        text(cx, 41.0, verdict, FOOT, color, SEMI)
        ax.plot([cx, cx], [37.0, 34.0], color=color, lw=1.5, zorder=1)

    card(ax, 3, 4, 97, 28, NAVY, 1.8)
    text(50, 20.6, "get_feature_maps(x, layers)   " + TO
         + "   list[(B, C, h, w)]", LABEL, INK, SEMI)
    text(50, 13.2, "feature_channels()    " + DOT + "    feature_strides()    "
         + DOT + "    forward_features(x)", FOOT, MUTED)

    _heading(fig, "Two backbones, one downstream API",
             "Swap ViT for ConvNeXt without touching the head",
             axes_title=False)
    _footer(fig, "Feature maps to scale for a 512" + SQ + " input  " + DOT
            + "  darker = more channels  " + DOT + "  official module and "
            "argument names throughout")
    _save(fig, "architecture.png")


# --- 2 and 3. latency and peak memory -------------------------------------

def _paired(name, title, subtitle, setup, ref_key, ours_key, unit, fmt, top):
    fig, axes = _rows(3, 8.0, share_x=True)
    x = np.arange(len(ARCHES))
    w = 0.38

    for ax, case in zip(axes, CASES):
        rows = [row(arch, case) for arch in ARCHES]
        ref = [r[ref_key] for r in rows]
        ours = [r[ours_key] for r in rows]
        ax.set_ylim(0, top)
        b1 = ax.bar(x - w / 2, ref, w, color=SLATE, label="Official repo",
                    zorder=2)
        b2 = ax.bar(x + w / 2, ours, w, color=BLUE, label="Single file",
                    zorder=2)
        _bar_values(ax, b1, ref, fmt, side=-1)
        _bar_values(ax, b2, ours, fmt, side=1)
        _style(ax)
        ax.set_xticks(x)
        ax.set_xticklabels(ARCHES)
        ax.set_xlim(-0.6, len(ARCHES) - 0.4)
        ax.set_title(case_title(case) + "   (" + unit + ")", loc="left")
    axes[0].legend(loc="upper left", ncol=2, columnspacing=1.2,
                   handlelength=1.5)

    _heading(fig, title, subtitle)
    _footer(fig, setup)
    _save(fig, name)


def plot_latency():
    _paired(
        "latency.png",
        "The consolidation costs nothing",
        f"Twelve cases, mean {NEG}1.0%: single file against official repo",
        f"{GPU}  {DOT}  CUDA events, 15 warmup / 20 paired rounds / 20 iters, "
        "alternating order  " + DOT + "  eval shortcuts off",
        "ref_ms", "ours_ms", "ms", "{:.2f}", top=13.4,
    )


def plot_memory():
    _paired(
        "memory.png",
        "Peak memory is unchanged too",
        "The single file allocates what the official repo allocates",
        f"{GPU}  {DOT}  torch.cuda.max_memory_allocated over a single forward",
        "mem_ref_mb", "mem_ours_mb", "MiB", "{:.0f}", top=1180,
    )


# --- 4. paired relative latency -------------------------------------------

def plot_relative_diff():
    fig, ax = _single(height=6.4)
    fig.subplots_adjust(left=0.30)

    rows = [row(arch, case) for arch in ARCHES for case in CASES]
    labels = [r["arch_label"] + "  " + case_short(r["case"]) for r in rows]
    y = np.arange(len(rows))

    ax.axvspan(-3, 3, color="#EBEEF3", lw=0, zorder=0)
    for i, r in enumerate(rows):
        value = r["rel_pct"]
        ax.barh(i, value, 0.54, color=BLUE if value < 0 else CORAL, zorder=2)
        ax.errorbar(value, i, xerr=r["ci95"], fmt="none", ecolor=MUTED,
                    elinewidth=1.2, capsize=3.5, capthick=1.2, zorder=3)
        # Outside the error bar, on the side it does not reach into.
        right = value >= 0
        tip = value + (r["ci95"] if right else -r["ci95"])
        ax.text(tip + (0.35 if right else -0.35), i,
                ("+" if right else NEG) + f"{abs(value):.2f}", va="center",
                ha="left" if right else "right", fontsize=FOOT, color=MUTED)

    ax.axvline(0, color=SLATE, lw=1.2, zorder=1)
    _style(ax)
    ax.yaxis.grid(False)
    ax.set_yticks(y)
    ax.set_yticklabels(labels, fontsize=11.4)
    # A row of headroom for the band label. Every legend position collides with
    # a bar here: the bars cluster on zero, so the middle of the panel is full
    # and the sides are where the numbers are. The colours need no legend once
    # the axis is signed, and the footer names the sign.
    ax.set_ylim(len(rows) - 0.5, -1.4)
    ax.text(2.7, -1.25, PM + "3%", ha="right", va="top", fontsize=FOOT,
            color=MUTED)
    ax.set_xlim(-8.5, 8.5)
    ax.set_xticks([-6, -3, 0, 3, 6])
    ax.set_xticklabels([NEG + "6", NEG + "3", "0", "+3", "+6"])
    ax.set_title("Relative latency difference   (%)", loc="left")

    _heading(fig, "No case is significantly slower",
             "Blue is faster; a bar shorter than its error bar is noise")
    _footer(fig, f"{GPU}  {DOT}  mean {PM} 95% CI over 20 paired rounds  "
            + DOT + "  negative = single file is faster")
    _save(fig, "relative_diff.png")


# --- 5. resolution sweep --------------------------------------------------

def plot_resolution():
    fig, axes = _rows(2, 6.4, share_x=True)
    sizes = [r["size"] for r in EXTRA["resolution_sweep"]
             if r["arch_label"] == "ConvNeXt-T"]

    for ax, arch in zip(axes, ["ConvNeXt-T", "ViT-B/16"]):
        rows = [r for r in EXTRA["resolution_sweep"] if r["arch_label"] == arch]
        # Dashed over solid: two curves this close cannot both be solid, or the
        # second simply erases the first and the figure shows one line.
        ax.plot(sizes, [r["ref_ms"] for r in rows], color=SLATE, lw=2.4,
                marker="o", ms=6.5, label="Official repo", zorder=2)
        ax.plot(sizes, [r["ours_ms"] for r in rows], color=BLUE, lw=2.0,
                ls=(0, (3.2, 2.2)), marker="s", ms=5.8, label="Single file",
                zorder=3)
        _style(ax)
        ax.set_xscale("log", base=2)
        ax.set_xticks(sizes)
        ax.set_xticklabels([f"{s}{SQ}" for s in sizes])
        ax.set_ylim(0, max(r["ref_ms"] for r in rows) * 1.30)
        ax.yaxis.set_major_locator(mticker.MaxNLocator(4))
        ax.set_title(arch + "   (ms)", loc="left")

    axes[0].legend(loc="upper left", ncol=2, columnspacing=1.2,
                   handlelength=1.8)
    axes[-1].set_xlabel("Input resolution, batch 1 fp32")
    last = [r for r in EXTRA["resolution_sweep"] if r["arch_label"] == "ViT-B/16"][-1]
    axes[-1].annotate("max |" + DELTA + "| = 0 at every size",
                      (last["size"], last["ours_ms"]),
                      textcoords="offset points", xytext=(-8, 14), ha="right",
                      color=BLUE, fontsize=NOTE, fontweight="bold")

    _heading(fig, "Agreement holds as the input grows",
             "256" + SQ + " to 768" + SQ + ", the two curves stay on top of "
             "each other")
    _footer(fig, f"{GPU}  {DOT}  CUDA events, 10 warmup / 12 paired rounds / "
            "15 iters, alternating order")
    _save(fig, "resolution.png")


# --- 6. the implementation gap --------------------------------------------

def plot_numerics():
    fig, ax = _single(height=4.8)
    rows = [next(r for r in EXTRA["numerics"] if r["arch_label"] == a)
            for a in ARCHES]
    x = np.arange(len(rows))
    w = 0.27
    floor, stub = 1e-9, 2.4e-9

    ax.bar(x - w, [r["precision"] for r in rows], w, color=CORAL,
           label="bf16 vs fp32, same code", zorder=2)
    ax.bar(x + w, [r["signal"] for r in rows], w, color=SLATE,
           label="output magnitude", zorder=2)
    # Zero has no length on a log axis, so it gets a stub and a label. The stub
    # is the point: there is nothing for it to grow into.
    ax.bar(x, [stub - floor] * len(rows), w, bottom=floor, color=BLUE,
           label="official vs single file", zorder=2)
    for i in x:
        ax.text(i, stub * 1.5, "0", ha="center", va="bottom", fontsize=NOTE + 1,
                color=BLUE, fontweight="bold")

    _style(ax, log=True)
    ax.set_yscale("log")
    ax.set_ylim(floor, 3e6)
    ax.set_yticks([1e-8, 1e-6, 1e-4, 1e-2, 1e0, 1e2, 1e4])
    ax.set_xticks(x)
    ax.set_xticklabels(ARCHES)
    ax.set_xlim(-0.6, len(rows) - 0.4)
    ax.set_title("max |" + DELTA + "|   (log scale)", loc="left")
    ax.legend(loc="upper left", ncol=2, columnspacing=1.2, handlelength=1.4,
              fontsize=11.4)

    _heading(fig, "The implementation gap is exactly zero",
             "bf16 moves the output by 0.5" + NEG + "0.7%; changing "
             "implementation moves it by nothing")
    _footer(fig, f"{GPU}  {DOT}  batch 1, 512" + SQ + "  " + DOT
            + "  ViT patch tokens, ConvNeXt unnormalized stage maps")
    _save(fig, "numerics.png")


# --- 7 and 8. what the eval shortcuts buy ---------------------------------

def _shortcut(ax, rows, labels, before_label, after_label, callout):
    x = np.arange(len(rows))
    w = 0.38
    before = [r["before_ms"] for r in rows]
    after = [r["after_ms"] for r in rows]
    span = max(before) * 1.40
    ax.set_ylim(0, span)
    b1 = ax.bar(x - w / 2, before, w, color=SLATE, label=before_label, zorder=2)
    b2 = ax.bar(x + w / 2, after, w, color=BLUE, label=after_label, zorder=2)
    _bar_values(ax, b1, before, side=-1)
    _bar_values(ax, b2, after, side=1)
    # Directly above the improved bar's own number rather than on a shared band
    # near the top: the band is where the legend is, and a callout that tracks
    # its bar also points at what it is a ratio of.
    for i, (r, value) in enumerate(zip(rows, after)):
        note, color = callout(r)
        ax.text(i + w / 2, value + span * 0.10, note, ha="center", va="bottom",
                fontsize=NOTE, color=color, fontweight="bold")
    _style(ax)
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_xlim(-0.6, len(rows) - 0.4)


def plot_rope():
    fig, axes = _rows(2, 6.9)
    span = max(r["speedup"] for r in OPT["rope_forward"])

    for ax, arch in zip(axes, ["ViT-S/16", "ViT-B/16"]):
        rows = [r for r in OPT["rope_forward"] if r["arch_label"] == arch]
        _shortcut(ax, rows, [case_short(r["case"]) for r in rows],
                  "Rebuilt per block", "Cached per forward",
                  lambda r: (f"{r['speedup']:.2f}{X}", BLUE))
        ax.set_title(arch + "   (ms)", loc="left")
    axes[0].legend(loc="upper left", ncol=2, columnspacing=1.2,
                   handlelength=1.5, fontsize=11.4)

    _heading(fig, "RoPE tables: once per forward, not once per block",
             f"Up to {span:.2f}{X} on forward_features, and the same tensor "
             "out")
    _footer(fig, f"{GPU}  {DOT}  CUDA events, 15 warmup / 7 paired rounds / "
            f"40 iters  {DOT}  max |{DELTA}| = 0 in all eight cases")
    _save(fig, "rope.png")


def plot_early_exit():
    fig, axes = _rows(2, 6.9, ratios=[1, 1.15])

    def saved(r):
        # Every group gets a number, including the full request that saves
        # nothing: a blank where its neighbours have callouts reads as missing
        # data, and "0%" is the claim being made about that case. Only the
        # colour distinguishes a saving from a wash.
        pct = round(100 * (r["after_ms"] / r["before_ms"] - 1))
        return (f"{NEG}{abs(pct)}%" if pct else "0%"), FAINT if pct > -2 else BLUE

    panels = [("ConvNeXt-T  " + DOT + "  requested stages", "ConvNeXt-T"),
              ("ViT-B/16  " + DOT + "  requested blocks", "ViT-B/16")]
    for ax, (head, arch) in zip(axes, panels):
        rows = [r for r in OPT["early_exit"] if r["arch_label"] == arch]
        labels = ["last 4" if r["n"] == "4" else r["n"] for r in rows]
        _shortcut(ax, rows, labels, "Full backbone, then select",
                  "Early stop", saved)
        ax.set_title(head + "   (ms)", loc="left")
    axes[0].legend(loc="upper left", ncol=2, columnspacing=1.2,
                   handlelength=1.5, fontsize=11.4)

    _heading(fig, "Partial requests skip the layers they do not need",
             "A shallow request gets proportionally cheaper; a full one does "
             "not change")
    _footer(fig, f"{GPU}  {DOT}  ConvNeXt-T at 512{SQ}, ViT-B/16 at 224{SQ}, "
            f"batch 1 fp32  {DOT}  max |{DELTA}| = 0")
    _save(fig, "early_exit.png")


# --- 9. torch.compile -----------------------------------------------------

def plot_compile():
    rows = OPT["compile"]
    fig, ax = _single(height=4.8)
    x = np.arange(len(rows))
    w = 0.38

    # Grey would be wrong for "default": elsewhere grey is the side being
    # compared against, and here that is eager. Default is a real 1.4x, so the
    # two modes are peers.
    ax.set_ylim(0, 2.15)
    for side, key, color, label in ((-1, "compile_ms", TEAL, "default"),
                                    (1, "reduce_overhead_ms", BLUE,
                                     "reduce-overhead")):
        values = [r["eager_ms"] / r[key] for r in rows]
        bars = ax.bar(x + side * w / 2, values, w, color=color, label=label,
                      zorder=2)
        # Bare numbers: the panel title carries the unit, and five characters
        # per label is what makes the labels of adjacent groups touch.
        _bar_values(ax, bars, values, color=color, side=side)
    # No label on the line: the panel title already says the axis is a ratio to
    # eager, so 1.0 needs no naming, and every position for the label is over a
    # bar.
    ax.axhline(1.0, color=SLATE, lw=1.4, ls=(0, (4, 3)), zorder=3)

    _style(ax)
    ax.yaxis.set_major_locator(mticker.MultipleLocator(0.5))
    ax.set_xticks(x)
    # fp32 throughout, so the dtype goes in the footer rather than five times
    # across the axis, where it is what makes the labels touch.
    ax.set_xticklabels([r["arch_label"] + "\n"
                        + case_short(r["case"]).replace(" fp32", "")
                        for r in rows], fontsize=11.4)
    ax.set_xlim(-0.6, len(rows) - 0.4)
    ax.set_title("Speedup over the eager single file   (" + X + ")", loc="left")
    ax.legend(loc="upper left", ncol=2, columnspacing=1.2, handlelength=1.5)

    warm = ([r["compile_warm_s"] for r in rows]
            + [r["reduce_overhead_warm_s"] for r in rows])
    worst = max(max(r["compile_max_abs_diff"], r["reduce_overhead_max_abs_diff"])
                for r in rows)
    lo = min(r["eager_ms"] / r["reduce_overhead_ms"] for r in rows)
    hi = max(r["eager_ms"] / r["reduce_overhead_ms"] for r in rows)
    _heading(fig, "torch.compile on top of the fixed eager path",
             f"Kernel launch overhead is what is left: {lo:.1f}{NEG}{hi:.1f}"
             + X + " more")
    _footer(fig, f"{GPU}  {DOT}  fp32, CUDA events, 15 warmup / 40 iters  "
            f"{DOT}  first call per shape pays "
            f"{min(warm):.1f}{NEG}{max(warm):.1f} s  "
            f"{DOT}  compiled output is not bit-identical (max |{DELTA}| "
            f"{worst:.0e})".replace("e-0", "e" + NEG + "0"))
    _save(fig, "compile.png")


if __name__ == "__main__":
    print("writing figures to " + str(HERE))
    plot_architecture()
    plot_latency()
    plot_memory()
    plot_relative_diff()
    plot_resolution()
    plot_numerics()
    plot_rope()
    plot_early_exit()
    plot_compile()
