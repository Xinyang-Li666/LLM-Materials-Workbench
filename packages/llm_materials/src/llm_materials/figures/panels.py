"""Plot only supplied observations. No smoothing, averaging or unit conversion."""
import numpy as np
from .palette import resolve_colors

MARKERS = "os^DvPX<>*"


def curves(ax, series, mapping=None, *, labels=None, **kwargs):
    colors = resolve_colors(series, mapping)
    for key, (x,y) in series.items():
        idx = list(colors).index(key)
        opts = dict(marker=MARKERS[idx%len(MARKERS)], markersize=4,
                    color=colors[key], label=(labels or {}).get(key,key))
        ax.plot(x, y, **{**opts, **kwargs})
    return colors


def distribution(ax, categories, values, *, colors=None, horizontal=False):
    if len(categories) != len(values) or len(set(categories)) != len(categories):
        raise ValueError("one value per distinct category")
    plot = ax.barh if horizontal else ax.bar
    return plot(categories, values, color=colors if colors is not None else "#397988",
                edgecolor="#293744", linewidth=.45)


def comparison(axes, groups, mapping=None):
    if axes.size != len(groups):
        raise ValueError("group count differs from panel count")
    keys = sorted(set().union(*[set(g) for g in groups]))
    colors = resolve_colors(keys,mapping)
    for ax, group in zip(axes.flat, groups):
        curves(ax, group, colors)
    return colors


def heatmap(ax, values, *, extent, unit, limits, center=None):
    from matplotlib.colors import Normalize, TwoSlopeNorm
    a = np.asarray(values, dtype=float)
    lo, hi = limits
    if not unit or a.ndim != 2 or not lo < hi or not np.isfinite(a).any():
        raise ValueError("specify a matrix, a unit and increasing bounds")
    norm = Normalize(lo,hi) if center is None else TwoSlopeNorm(center,lo,hi)
    im = ax.imshow(a, origin="lower", aspect="auto", interpolation="nearest",
                   extent=extent, cmap="viridis" if center is None else "PuOr_r", norm=norm)
    low, high = int((a<lo).sum()), int((a>hi).sum())
    extend = ("both" if low and high else "min" if low else "max" if high else "neither")
    ax.figure.colorbar(im, ax=ax, label=unit, extend=extend)
    im.materials_scale = dict(limits=list(limits), center=center, unit=unit,
                              below=low, above=high, missing=int((~np.isfinite(a)).sum()))
    return im
