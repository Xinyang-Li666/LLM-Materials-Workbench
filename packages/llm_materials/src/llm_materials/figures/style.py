from contextlib import contextmanager
import matplotlib as mpl
from matplotlib import font_manager

FONT = "Times New Roman"
PANEL_RATIO = 1.1  # physical width / height, independent of data limits


@contextmanager
def paper_style(width_mm=183):
    if width_mm <= 0:
        raise ValueError("positive width required")
    font_manager.findfont(FONT, fallback_to_default=False)
    with mpl.rc_context({
        "font.family": FONT, "font.size": 12, "axes.labelsize": 13,
        "legend.loc": "upper left", "legend.frameon": False, "legend.fontsize": 12,
        "legend.borderaxespad": .25, "legend.borderpad": .2, "legend.handlelength": 1.3,
        "legend.handletextpad": .4, "legend.labelspacing": .22,
        "xtick.major.pad": 7.5, "ytick.major.pad": 5,
        "axes.linewidth": .7, "axes.grid": False, "axes.spines.top": True,
        "axes.spines.right": True, "axes.spines.bottom": True, "axes.spines.left": True,
        "xtick.top": False, "ytick.right": False, "lines.linewidth": 1,
        "svg.fonttype": "none", "mathtext.fontset": "custom", "mathtext.rm": FONT,
        "mathtext.it": FONT + ":italic", "mathtext.bf": FONT + ":bold",
        "mathtext.fallback": None, "savefig.bbox": None, "savefig.dpi": 600,
        "figure.facecolor": "white", "axes.facecolor": "white",
        "figure.figsize": (width_mm/25.4, width_mm*.78/25.4),
        **{f"{a}tick.{k}": v for a in "xy" for k, v in
           {"direction":"in", "major.size":3, "major.width":.7, "labelsize":12}.items()},
    }):
        yield


def make_panels(rows=1, cols=1, *, height_mm=None, labels=None, ratio=PANEL_RATIO, **kwargs):
    from matplotlib import pyplot as plt
    width, height = mpl.rcParams["figure.figsize"]
    if labels is not None and len(labels) != rows*cols:
        raise ValueError("one label per panel")
    if ratio is not None:
        if ratio <= 0:
            raise ValueError("positive panel width/height ratio required")
        if height_mm is None:
            height_mm = rows*(max(1, width*25.4/cols-21)/ratio + (27 if labels else 21))
    fig, axes = plt.subplots(rows, cols, squeeze=False, layout="constrained",
                             figsize=(width, height_mm/25.4 if height_mm else height*rows/cols),
                             **kwargs)
    if ratio is not None:
        for ax in axes.flat:
            ax.set_box_aspect(1/ratio)
    if labels:
        for ax, t in zip(axes.flat, labels):
            ax.set_title(t, loc="left", x=0, fontsize=15, fontweight="normal")
    return fig, axes
