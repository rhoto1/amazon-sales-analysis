"""
Shared plotting utilities — consistent styling across all notebooks.
"""
import os
import matplotlib.pyplot as plt
import matplotlib as mpl
import seaborn as sns
import plotly.io as pio

# ── Paths ──────────────────────────────────────────────────────────────
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CHARTS_DIR = os.path.join(BASE_DIR, "outputs", "charts")
INTERACTIVE_DIR = os.path.join(BASE_DIR, "outputs", "interactive")

# ── Color Palette ──────────────────────────────────────────────────────
PALETTE = {
    "primary":   "#2563EB",  # blue
    "secondary": "#7C3AED",  # violet
    "success":   "#059669",  # emerald
    "warning":   "#D97706",  # amber
    "danger":    "#DC2626",  # red
    "info":      "#0891B2",  # cyan
    "neutral":   "#6B7280",  # gray
    "accent":    "#DB2777",  # pink
}

CATEGORICAL_COLORS = [
    "#2563EB", "#DC2626", "#059669", "#D97706",
    "#7C3AED", "#DB2777", "#0891B2", "#6B7280",
    "#F59E0B", "#10B981", "#6366F1", "#EF4444",
]

SEQUENTIAL_PALETTE = "YlOrRd"
DIVERGING_PALETTE = "RdBu_r"

# ── Figure Sizes ───────────────────────────────────────────────────────
SINGLE = (10, 6)
WIDE   = (14, 6)
TALL   = (10, 10)
DASHBOARD = (16, 12)

# ── Matplotlib Style ──────────────────────────────────────────────────
def set_style():
    """Apply consistent matplotlib/seaborn styling."""
    sns.set_theme(style="whitegrid", font_scale=1.1)
    mpl.rcParams.update({
        "figure.figsize": SINGLE,
        "figure.dpi": 100,
        "savefig.dpi": 300,
        "axes.titlesize": 14,
        "axes.titleweight": "bold",
        "axes.labelsize": 12,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "legend.frameon": False,
        "font.family": "sans-serif",
    })
    sns.set_palette(CATEGORICAL_COLORS)

# ── Save Helpers ──────────────────────────────────────────────────────
def save_chart(fig, name):
    """Save a matplotlib figure as PNG and SVG."""
    for ext in ("png", "svg"):
        path = os.path.join(CHARTS_DIR, f"{name}.{ext}")
        fig.savefig(path, bbox_inches="tight", facecolor="white")
    print(f"  ✓ Saved: {name}.png / .svg")


def save_interactive(fig, name):
    """Save a Plotly figure as standalone HTML."""
    path = os.path.join(INTERACTIVE_DIR, f"{name}.html")
    fig.write_html(path, include_plotlyjs="cdn")
    print(f"  ✓ Saved: {name}.html")


# ── Plotly Template ───────────────────────────────────────────────────
def get_plotly_template():
    """Return a consistent Plotly layout dict."""
    return dict(
        template="plotly_white",
        font=dict(family="Arial, sans-serif", size=13),
        title_font_size=16,
        colorway=CATEGORICAL_COLORS,
        margin=dict(l=60, r=30, t=60, b=50),
    )


# Auto-apply style on import
set_style()
