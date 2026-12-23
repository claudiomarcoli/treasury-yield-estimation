"""
Save the figures and tables used in the paper.

AI assistance: Claude (Anthropic).
"""

from config import FIGURES_DIR, TABLES_DIR

# One colour per type of security, the same in every chart.
TYPE_COLORS = {"Bill": "#00b894", "Note": "#257de0", "Bond": "#f47230"}


def save_figure(fig, name):
    """Save a figure as a PDF, e.g. name = "eda/bonds_by_maturity"."""

    path = FIGURES_DIR / f"{name}.pdf"
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, bbox_inches="tight")


def save_table(table, name, decimals=2):
    """Save a table as LaTeX, escaping symbols such as % and _."""

    TABLES_DIR.mkdir(parents=True, exist_ok=True)
    table.to_latex(
        TABLES_DIR / f"{name}.tex",
        index=False,
        escape=True,
        float_format=f"%.{decimals}f",
    )
