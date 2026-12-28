"""Local publication figures. No project discovery, network or automatic data processing."""
from .style import paper_style, make_panels
from .palette import resolve_colors, palette_report
from .panels import curves, distribution, comparison, heatmap
from .export import check_figure, export_figure

__all__ = ["paper_style", "make_panels", "resolve_colors", "palette_report",
           "curves", "distribution", "comparison", "heatmap", "check_figure", "export_figure"]
__version__ = "0.1.0"
