"""Display source-reported alloy mass fractions without deriving stoichiometry."""

import math
import re

ELEMENT = r"(?:Al|Cu|Mg|Ag|Zn|Mn|Zr|V|Si|Fe|Sc|Sn|Sb|Li|Ti|Cd|Ni|Cr|Er|Y|B)"
AMOUNT = r"(?:<?\s*\d+(?:\.\d+)?|Bal(?:ance)?\.?|[–−-]{1,2})"
PAIR = rf"{ELEMENT}\s*{AMOUNT}"


def _formula_in_excerpt(text, copper, label):
    # PDF text sometimes wraps inside an element fraction or after a hyphen.
    text = re.sub(r"(?<=[.-])\s*\|\s*(?=\d)", "", text.replace("–", "-"))
    text = re.sub(r"-\s*\n\s*(?=\d)", "-", text)
    text = re.sub(r"\s*(?:wt\.?\s*%)\s*", "", text, flags=re.I)
    number = r"\d+(?:\.\d+)?"
    term = rf"({number})\s*%?\s*({ELEMENT})"
    pattern = rf"\bAl(?:\s*-\s*{number}\s*%?\s*{ELEMENT})+(?![\w-])"
    candidates = []
    named = re.search(r"(?:^|\s)(#\d+)(?:\s|$)", label)
    for match in re.finditer(pattern, text):
        formula = match[0]
        terms = re.findall(term, formula)
        if not any(el == "Cu" and float(val) == copper for val, el in terms):
            continue
        if named and not re.search(re.escape(named[1]) + r":\s*$", text[:match.start()]):
            continue
        candidates.append("Al-" + "-".join(val + el for val, el in terms))
    # Different compositions can have the same Cu fraction. Use an explicit
    # specimen marker or a unique formula and an unambiguous single-alloy excerpt.
    if len(candidates) == 1 and (named or len(list(re.finditer(pattern, text))) == 1):
        return candidates[0]
    return None


def _composition(text, copper, label):
    text = text.strip()
    if re.fullmatch(rf"{PAIR}(?:,\s*{PAIR})+", text, re.I):
        return text
    if re.fullmatch(rf"\d+(?:\.\d+)?% {ELEMENT}(?:, \d+(?:\.\d+)?% {ELEMENT})+ in weight", text):
        return text.removesuffix(" in weight")
    compact = re.fullmatch(rf"((?:{ELEMENT}{AMOUNT}\s*)+)\s*\(wt\.%\)", text, re.I)
    if compact:
        return compact[1].strip()
    lines = [part.strip() for part in re.split(r"[|\n]", text) if part.strip()]
    for index, (header, row) in enumerate(zip(lines, lines[1:])):
        headings = re.search(rf"\b({ELEMENT}(?:\s+{ELEMENT})+)\s*$", header)
        if not headings:
            continue
        elements = headings[1].split()
        if "Cu" not in elements or len(set(elements)) != len(elements):
            continue
        values = re.search(rf"(?:^|\s)({AMOUNT}(?:\s+{AMOUNT}){{{len(elements)-1}}})\s*$", row, re.I)
        if values:
            if any(re.search(r"\d.*\s+\d", later) for later in lines[index + 2:]):
                continue
            amounts = re.findall(AMOUNT, values[1], re.I)
            cu = amounts[elements.index("Cu")].strip()
            if re.fullmatch(r"\d+(?:\.\d+)?", cu) and float(cu) == copper:
                return ", ".join(el + " " + val.strip() for el, val in zip(elements, amounts))
    return _formula_in_excerpt(text, copper, label)


def alloy_composition(identity):
    copper = identity.get("composition_Cu_wt_pct")
    if type(copper) not in (float, int) or not math.isfinite(copper) or not 0 <= copper <= 100:
        return None
    for key, basis in (("composition_measured_wt_pct", "实测"), ("composition_nominal_wt_pct", "名义")):
        raw = identity.get(key)
        if isinstance(raw, str) and raw.strip():
            text = _composition(raw, copper, str(identity.get("label", "")))
            if text:
                return f"{basis}（wt.%） {text}"
            return f"{basis}（wt.%） Cu {copper:g}（仅列已核实的铜含量）"
    return f"Cu {copper:g} wt.%（仅列已核实的铜含量）"

