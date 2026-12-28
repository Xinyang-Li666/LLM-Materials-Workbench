from hashlib import sha256
import json
from pathlib import Path
import warnings
import xml.etree.ElementTree as ET

import matplotlib as mpl
from matplotlib.text import Text
from matplotlib.legend import Legend
from matplotlib import font_manager

from .palette import palette_report
from .style import FONT


def check_figure(fig, placed_mm=None):
    width, height = fig.get_size_inches()*25.4
    ratio = (width if placed_mm is None else placed_mm)/width
    if ratio <= 0:
        raise ValueError("positive placement required")
    with warnings.catch_warnings(record=True) as messages:
        warnings.simplefilter("always")
        fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    errors, notes, boxes, sizes = [], [], [], set()
    for m in messages:
        (errors if "missing from font" in str(m.message) else notes).append(str(m.message))
    # Locators keep extra ticks just outside the visible interval.
    unused = set()
    for ax in fig.axes:
        for axis in (ax.xaxis, ax.yaxis):
            low, high = sorted(axis.get_view_interval())
            margin = (high-low)*1e-10
            for tick in axis.get_major_ticks()+axis.get_minor_ticks():
                if not axis.get_visible() or not tick.get_visible() or not low-margin <= tick.get_loc() <= high+margin:
                    unused.update((tick.label1,tick.label2))
    for obj in fig.findobj(lambda a: isinstance(a,(Text,Legend))):
        if obj in unused or not obj.get_visible() or (obj.axes is not None and not obj.axes.get_visible()):
            continue
        if isinstance(obj,Text):
            if not obj.get_text().strip():
                continue
            name = obj.get_text()[:64]
            face = font_manager.findfont(obj.get_fontproperties(),fallback_to_default=False)
            if font_manager.get_font(face).family_name != FONT:
                errors.append("unexpected font: "+name)
            sizes.add(round(float(obj.get_fontsize()*ratio),2))
        else:
            name = "legend"
        box = obj.get_window_extent(renderer)
        if isinstance(obj, Legend) and obj.axes is not None:
            frame = obj.axes.bbox
            if (abs(box.x0-frame.x0) > frame.width*.1 or
                    abs(frame.y1-box.y1) > frame.height*.1):
                notes.append("review legend position: prefer upper left unless data would be obscured")
        if box.width <= 0 or box.height <= 0:
            continue
        if (box.x0 < -1 or box.y0 < -1 or box.x1 > fig.bbox.width+1 or box.y1 > fig.bbox.height+1):
            errors.append("outside canvas: "+name)
        if isinstance(obj,Text):
            for other, old in boxes:
                if old.overlaps(box.shrunk(.96,.96)):
                    notes.append(f"inspect text overlap: {other} / {name}")
            boxes.append((name,box))
    return dict(size_mm=[round(float(width),3),round(float(height),3)],
                placed_mm=float(width*ratio), effective_pt=sorted(sizes),
                errors=sorted(set(errors)), warnings=sorted(set(notes)),
                heatmaps=[im.materials_scale for ax in fig.axes for im in ax.images
                          if hasattr(im,"materials_scale")], visual_review="pending")


def export_figure(fig, stem, provenance, *, colors=None, placed_mm=None):
    """Reserve a new version directory. Only receipt.json denotes complete export."""
    from . import __version__
    stem = Path(stem)
    report = check_figure(fig,placed_mm)
    if report["errors"]:
        raise ValueError(report["errors"])
    def digest(path):
        return sha256(Path(path).read_bytes()).hexdigest()
    sources = {ref:digest(path) for ref,path in provenance.items()}
    if not sources:
        raise ValueError("source references required")
    report.update(version=__version__, matplotlib=mpl.__version__, sources=sources,
                  library={p.name:digest(p) for p in Path(__file__).parent.glob("*.py")},
                  colors=colors or {}, palette_warnings=palette_report(colors or {}), dpi=600)
    stem.mkdir(parents=True,exist_ok=False)
    png, svg = stem/"figure.png", stem/"figure.svg"
    with mpl.rc_context({"svg.fonttype":"none","savefig.bbox":None}):
        fig.savefig(png,dpi=600)
        fig.savefig(svg,metadata={"Date":None})
    if not ET.parse(svg).findall(".//{http://www.w3.org/2000/svg}text"):
        raise ValueError("no editable SVG text")
    if sources != {r:digest(p) for r,p in provenance.items()}:
        raise ValueError("source changed during export")
    report["outputs"] = {p.name:digest(p) for p in (png,svg)}
    (stem/"receipt.json").write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding="utf8")
    return report
