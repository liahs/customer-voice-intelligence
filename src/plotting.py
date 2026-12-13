"""Shared chart setup: one style and palette for every stage, and a single way to save a chart."""
import matplotlib

matplotlib.use("Agg")  # render to files; no display needed
import matplotlib.pyplot as plt

from config import CHARTS

plt.rcParams.update({"figure.dpi": 130, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.titleweight": "bold", "font.size": 9})
BLUE, RED, GREY = "#2f6db5", "#c4453a", "#9aa3ad"
REF_GREY = "grey"  # reference lines (overall rate, chosen k, OR = 1)


def save_chart(fig, filename):
    """Tighten the layout, write the chart to outputs/charts/ and free its memory."""
    fig.tight_layout()
    fig.savefig(CHARTS / filename)
    plt.close(fig)
