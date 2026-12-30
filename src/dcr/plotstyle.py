"""Shared matplotlib style for the report figures (print / IEEE two-column).

Colour roles follow one fixed categorical order (never cycled); identity is also carried by
marker shape and direct labels, so no figure relies on colour alone. Sequential data uses a
single blue ramp, signed differences a blue <-> red ramp around a neutral grey."""
import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap

SERIES = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948"]
MARKERS = ["o", "s", "^", "D", "v", "P", "X", "*"]
INK, INK2, MUTED = "#0b0b0b", "#52514e", "#898781"
GRID, AXIS, SURFACE = "#e1e0d9", "#c3c2b7", "#ffffff"

BLUES = LinearSegmentedColormap.from_list(
    "seq_blue", ["#fcfcfb", "#cde2fb", "#9ec5f4", "#6da7ec", "#3987e5", "#256abf", "#184f95", "#0d366b"])
DIVERGING = LinearSegmentedColormap.from_list(
    "div_blue_red", ["#184f95", "#3987e5", "#9ec5f4", "#f0efec", "#f4a9a8", "#e34948", "#a32525"])

COL_W, PAGE_W = 3.5, 7.16  # IEEE single / double column width (inches)


def setup():
    mpl.rcParams.update({
        "figure.dpi": 150, "savefig.dpi": 300, "savefig.bbox": "tight", "savefig.pad_inches": 0.02,
        "font.family": "sans-serif", "font.sans-serif": ["Segoe UI", "DejaVu Sans", "Arial"],
        "font.size": 7.5, "axes.titlesize": 8, "axes.labelsize": 7.5, "legend.fontsize": 6.5,
        "xtick.labelsize": 6.5, "ytick.labelsize": 6.5,
        "text.color": INK, "axes.labelcolor": INK2, "xtick.color": MUTED, "ytick.color": MUTED,
        "axes.edgecolor": AXIS, "axes.linewidth": 0.6, "axes.spines.top": False, "axes.spines.right": False,
        "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.5, "grid.linestyle": "-",
        "axes.axisbelow": True, "axes.facecolor": SURFACE, "figure.facecolor": SURFACE,
        "lines.linewidth": 1.4, "lines.markersize": 4.5, "lines.solid_capstyle": "round",
        "lines.solid_joinstyle": "round", "legend.frameon": False, "axes.prop_cycle": mpl.cycler(color=SERIES),
    })


def save(fig, path):
    fig.savefig(str(path) + ".pdf")
    fig.savefig(str(path) + ".png")
    plt.close(fig)
