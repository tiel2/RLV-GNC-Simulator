"""Headless figure style for simulator analyses."""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

NAVY, ORANGE, GREEN, RED = "#1F4E79", "#B8690B", "#1B7F4B", "#A62B2B"
TEAL, PURPLE, GREY = "#0E6E6E", "#6A3D9A", "#7F7F7F"
CYCLE = [NAVY, ORANGE, GREEN, RED, TEAL, PURPLE, "#8C6D1F", "#2E8B8B", "#C44E9B", GREY]
W1, W2 = 3.4, 7.0               # single / double column widths [in]

plt.rcParams.update({
    "font.family": "serif", "font.serif": ["Latin Modern Roman", "DejaVu Serif"],
    "mathtext.fontset": "cm", "font.size": 8, "axes.titlesize": 8.5,
    "axes.labelsize": 8, "legend.fontsize": 6.8, "xtick.labelsize": 7,
    "ytick.labelsize": 7, "axes.linewidth": 0.6, "lines.linewidth": 1.0,
    "axes.prop_cycle": matplotlib.cycler(color=CYCLE), "axes.grid": True,
    "grid.alpha": 0.25, "grid.linewidth": 0.4, "legend.frameon": False,
    "figure.dpi": 150, "savefig.bbox": "tight", "savefig.pad_inches": 0.02,
    "axes.spines.top": False, "axes.spines.right": False,
})
