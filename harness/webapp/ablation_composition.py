"""Project a reported ablation formulation without inferring bulk stoichiometry."""

from .contracts import check_public


def ablation_composition(rec):
    identity = rec.get("material_identity", {})
    components = identity.get("components")
    parts = []
    if components:
        for component in components:
            formula = component.get("formula")
            if not isinstance(formula, str) or not formula.strip():
                return None
            fraction = component.get("fraction") or {}
            value = fraction.get("value")
            if value is not None:
                basis = {"volume": "vol.", "mass": "wt."}.get(fraction.get("basis"), "")
                formula += f" {value} {basis}{fraction.get('unit') or ''}"
            parts.append(formula.strip())
    elif material := identity.get("source_material"):
        if material.get("system"):
            parts.append(material.get("label") or material["system"])
            if material["system"] != parts[0] and material["system"] not in parts[0]:
                parts.append("体系 " + material["system"])
    elif reported := rec.get("reported"):
        if "烧蚀方法" not in reported:
            return None
        if reported.get("复合材料标记"):
            parts.append(reported["复合材料标记"])
        ratios = [f"{element} {reported[element]}" for element in
                  ("Hf", "Zr", "Ti", "Ta", "Nb", "C", "N", "B")
                  if reported.get(element) not in (None, "", "0", "0.0")]
        if ratios:
            parts.append("原表元素配比 " + "、".join(ratios))
        for field in ("其他金属", "其他增强相", "Cf_vol%"):
            if reported.get(field) not in (None, "", "0", "0.0"):
                parts.append(f"{field} {reported[field]}")
    if not parts:
        return None
    result = "；".join(parts)
    check_public(result)
    return result
