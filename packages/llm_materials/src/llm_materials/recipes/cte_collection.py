"""Replay the CTE NPT log reduction on one verified task's collected files."""
from hashlib import sha256
from math import fsum, hypot, isfinite
import re

from .cte_reuse import run


def _read(raw, target, start, end, stride):
    fields = ("Temp", "Volume", "Lx", "Ly", "Lz", "Xy", "Xz", "Yz")
    header = None
    finished = False
    rows = []
    atoms = None
    for line in raw.decode("utf-8-sig").splitlines():
        words = line.split()
        if not words:
            continue
        if words[0].startswith("ERROR"):
            raise ValueError("LAMMPS error in CTE log")
        if words[0] == "fix" and "npt" in words and "temp" in words:
            i = words.index("temp")
            pair = words[i + 1:i + 3]
            if not any("$" in x for x in pair) and list(map(float, pair)) != [target, target]:
                raise ValueError("CTE thermostat differs from target temperature")
        if words[0] == "Step":
            if header is not None:
                raise ValueError("multiple thermo tables in CTE log")
            header = ["Volume" if x == "Vol" else x for x in words]
            if len(set(header)) != len(header) or not set(fields) <= set(header):
                raise ValueError("invalid CTE thermo columns")
            continue
        if header is None or finished:
            continue
        if words[:2] == ["Loop", "time"]:
            finished = True
            match = re.search(r"with (\d+) atoms", line)
            if match:
                atoms = int(match[1])
            continue
        if not words[0].lstrip("-").isdigit():
            continue
        step = int(words[0])
        if not start < step <= end:
            continue
        if step != start + (len(rows) + 1) * stride or len(words) != len(header):
            raise ValueError("unexpected CTE step or truncated row")
        row = dict(zip(header, map(float, words), strict=True))
        t, v, x, y, z, xy, xz, yz = (row[k] for k in fields)
        if min(t, v, x, y, z) <= 0 or not all(map(isfinite, row.values())):
            raise ValueError("invalid CTE thermo data")
        rows.append((v, x, hypot(y, xy), hypot(z, xz, yz), t))
    if len(rows) != (end - start) // stride:
        raise ValueError("missing CTE samples")
    v, a, b, c, t = (fsum(col) / len(rows) for col in zip(*rows))
    point = dict(T_K=target, mean_V_A3=v, mean_a_A=a, mean_b_A=b, mean_c_A=c)
    source = dict(T_K=target, mean_T_K=t, sample_count=len(rows), atoms=atoms,
                  loop_footer=finished, sha256=sha256(raw).hexdigest())
    return point, source


def analyze(files: dict[str, bytes], options: dict) -> dict:
    """Reduce (start_exclusive, end_inclusive] in LAMMPS metal units. Never grant acceptance."""
    keys = {"temperatures_K", "start_exclusive", "end_inclusive", "stride"}
    if not isinstance(options, dict) or set(options) != keys or not isinstance(files, dict):
        raise ValueError("invalid CTE collection options")
    temps = options["temperatures_K"]
    start, end, stride = (options[k] for k in ("start_exclusive", "end_inclusive", "stride"))
    if (not isinstance(temps, list) or len(temps) < 2
            or any(type(t) is not int or t <= 0 for t in temps)
            or temps != sorted(set(temps))
            or any(type(v) is not int for v in (start, end, stride))
            or not 0 <= start < end or stride <= 0 or (end-start) % stride):
        raise ValueError("invalid CTE temperature series or window")
    points, sources = [], []
    for target in temps:
        name = f"cte_{target}.log"
        if not isinstance(files.get(name), bytes):
            raise ValueError(f"missing CTE log {name}")
        point, source = _read(files[name], target, start, end, stride)
        points.append(point)
        sources.append(dict(source, file=name))
    if len({s["atoms"] for s in sources if s["atoms"] is not None}) > 1:
        raise ValueError("atom count changed across CTE logs")
    return dict(points=points, sources=sources, analysis=run({"points": points}))
