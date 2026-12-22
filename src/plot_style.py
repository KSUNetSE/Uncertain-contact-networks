import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
from matplotlib.patheffects import withStroke


BRICK, NAVY, GRAY = "#a4544a", "#264653", "#9aa5ae"
SLATE, LIGHT, DARK = "#6f8798", "#c3cad0", "#444444"
TRUE, SINGLE, BINARY, WEIGHTED = "True network", "Single estimated network", "Uncertain binary networks", "Uncertain weighted networks"

plt.rcParams.update({
    "font.family": "serif", "font.serif": ["Times New Roman", "Times", "DejaVu Serif"], "mathtext.fontset": "stix",
    "font.size": 13, "axes.titlesize": 14, "legend.fontsize": 13, "legend.frameon": False,
    "axes.edgecolor": DARK, "axes.linewidth": 0.8, "axes.spines.top": False, "axes.spines.right": False,
    "xtick.color": DARK, "ytick.color": DARK, "xtick.labelcolor": "black", "ytick.labelcolor": "black",
    "lines.linewidth": 1.4, "lines.markersize": 6, "errorbar.capsize": 2.5, "pdf.fonttype": 42,
})


def bars(ax, x, height, width, error, **options):
    drawn = ax.bar(x, height, width, yerr=error, error_kw=dict(ecolor="black", elinewidth=1), **options)
    _, caps, lines = drawn.errorbar.lines
    # The white edge keeps error bars visible on dark bars.
    for line in (*caps, *lines):
        line.set_path_effects([withStroke(linewidth=2.8, foreground="white")])


def save(fig, folder, name):
    fig.savefig(folder / f"{name}.pdf", bbox_inches="tight", facecolor="white")
    plt.close(fig)
