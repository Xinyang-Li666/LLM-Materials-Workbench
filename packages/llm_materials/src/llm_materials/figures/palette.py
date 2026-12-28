"""Persistent series keys with optional automatic extension and screening."""
import numpy as np
from matplotlib.colors import to_hex, to_rgb

GROUPS = {
    "A": "51426F 80649B CE8FAA 397988 C27B47 698C71",
    "B": "285C85 B65E32 398579 91639C C49A48 697785",
    "C": "34465C 507E99 6BA99E B37969 8B536C 847052",
    "D": "493E61 91566C 407A76 BD7940 5772A3 87854F",
}
# Machado et al. (2009), full severity, linear RGB. Screening, not a diagnosis.
VISION = {
    "protan": [[.152286,1.052583,-.204868],[.114503,.786281,.099216],[-.003882,-.048116,1.051998]],
    "deutan": [[.367322,.860646,-.227968],[.280085,.672501,.047413],[-.01182,.04294,.968881]],
    "tritan": [[1.255528,-.076749,-.178779],[-.078411,.930809,.147602],[.004733,.691367,.3039]],
}


def linear(c):
    x = np.array(to_rgb(c))
    return np.where(x <= .04045, x/12.92, ((x+.055)/1.055)**2.4)


def contrast(c):
    return float(1.05/(linear(c) @ [.2126,.7152,.0722]+.05))


def views(c):
    rgb = linear(c)
    return {"gray": np.array([(rgb @ [.2126,.7152,.0722])**(1/3)]),
            **{k: np.cbrt(np.clip(m @ rgb,0,1)) for k,m in VISION.items()}}


def oklab(color):
    lms = np.array([[.41222147,.53633254,.05144599],
                    [.21190350,.68069955,.10739696],
                    [.08830246,.28171884,.62997870]]) @ linear(color)
    return np.array([[.21045426,.79361779,-.00407205],
                     [1.9779985,-2.4285922,.4505937],
                     [.02590404,.78277177,-.80867577]]) @ np.cbrt(lms)


def candidates(pool):
    yield from pool
    # Rotate reference hues in OKLab, keeping lightness and chroma.
    refs = [oklab(c) for c in pool]
    for index in range(240):
        light, a, b = refs[index % len(refs)]
        hue = np.arctan2(b,a) + (index+1)*2.39996323
        a, b = np.hypot(a,b)*np.array([np.cos(hue),np.sin(hue)])
        lms = np.array([light+.39633778*a+.21580376*b,
                        light-.10556135*a-.06385417*b,
                        light-.08948418*a-1.29148555*b])**3
        rgb = np.array([[4.07674166,-3.30771159,.23096993],
                        [-1.268438,2.6097574,-.3413194],
                        [-.0041961,-.7034186,1.7076147]]) @ lms
        if np.all((rgb>=0)&(rgb<=1)):
            yield to_hex(np.where(rgb<=.0031308,12.92*rgb,1.055*rgb**(1/2.4)-.055))


def resolve_colors(series_ids, mapping=None, role="line", group="B"):
    """Returns complete paper-level mapping. Persist it when extending a paper."""
    ids = list(series_ids)
    if len(ids) != len(set(ids)) or not all(isinstance(k,str) and k for k in ids):
        raise ValueError("unique nonempty string IDs required")
    if role not in ("line","fill"):
        raise ValueError("role must be line or fill")
    colors = dict(mapping or {})
    used = {to_hex(c) for c in colors.values()}
    pool = ["#"+v for v in GROUPS[group].split()]
    for key in sorted(set(ids)-colors.keys()):
        for c in candidates(pool):
            rgb = np.array(to_rgb(c))
            if role == "line":
                while contrast(to_hex(rgb)) < 3:
                    rgb *= .95
            token = to_hex(rgb)
            if token not in used and all(np.linalg.norm(oklab(token)-oklab(x)) > .075 for x in used):
                colors[key] = token
                used.add(token)
                break
        else:
            raise ValueError("palette exhausted; split into panels")
    return colors


def palette_report(mapping):
    issues = []
    seen = {}
    for key, c in mapping.items():
        if contrast(c) < 3:
            issues.append(f"white-background line contrast below 3: {key}")
        now = views(c)
        for other, old in seen.items():
            near = [k for k in now if np.linalg.norm(now[k]-old[k]) < .08]
            if near:
                issues.append(f"{other}/{key}: add redundant encoding ({','.join(near)})")
        seen[key] = now
    return issues
