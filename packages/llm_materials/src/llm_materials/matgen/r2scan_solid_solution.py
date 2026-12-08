"""Case-specific request mapping to LLM-MatGen; no local structure generator."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from hashlib import sha256
from typing import Any

METALS = ("Ti", "Zr", "Hf", "V", "Nb", "Ta", "Cr", "Mo", "W")
LIGHT_ELEMENTS = ("B", "C", "N", "O")
CAPPED_METALS = ("Ti", "V", "Nb", "Ta", "Cr", "Mo", "W")


@dataclass(frozen=True)
class SolidSolutionRequest:
    request_id: str
    template_name: str
    template_index: int
    metal_recipe_index: int
    light_pattern_index: int
    layout_index: int
    seed: int
    metal_counts: dict[str, int]
    light_counts: dict[str, int]


def _seed(namespace: str, identity: str) -> int:
    digest = sha256(f"{namespace}|{identity}".encode()).hexdigest()
    return int(digest[:8], 16)


def _expand_metal_recipes(spec: Mapping[str, Any]) -> list[dict[str, int]]:
    recipes: list[dict[str, int]] = []
    for group in spec["metal_recipe_expansion"]:
        kind = group["kind"]
        if kind == "hf_zr_series":
            for zr_count in group["zr_counts"]:
                recipes.append({"Hf": 24 - int(zr_count), "Zr": int(zr_count)})
        elif kind == "single_dopant_series":
            for dopant in group["dopants"]:
                for dopant_count in group["dopant_counts"]:
                    count = int(dopant_count)
                    recipes.append({"Hf": 24 - count, str(dopant): count})
        elif kind == "hf_zr_dopant_series":
            zr_count = int(group["zr"])
            for dopant in group["dopants"]:
                for dopant_count in group["dopant_counts"]:
                    count = int(dopant_count)
                    recipes.append(
                        {"Hf": 24 - zr_count - count, "Zr": zr_count, str(dopant): count}
                    )
        elif kind == "explicit_multimetal":
            recipes.extend(
                {str(element): int(count) for element, count in recipe.items()}
                for recipe in group["counts"]
            )
        else:
            raise ValueError(f"unsupported metal recipe kind: {kind}")
    return recipes


def _validate_counts(metal_counts: Mapping[str, int], light_counts: Mapping[str, int]) -> None:
    if set(metal_counts) - set(METALS):
        raise ValueError("metal counts contain an illegal element")
    if set(light_counts) - set(LIGHT_ELEMENTS):
        raise ValueError("light counts contain an illegal element")
    if any(int(value) < 0 for value in (*metal_counts.values(), *light_counts.values())):
        raise ValueError("site counts cannot be negative")
    if sum(int(value) for value in metal_counts.values()) != 24:
        raise ValueError("metal counts must sum to 24")
    if sum(int(value) for value in light_counts.values()) != 24:
        raise ValueError("light counts must sum to 24")
    if int(metal_counts.get("Hf", 0)) > 24:
        raise ValueError("Hf exceeds 24")
    if int(metal_counts.get("Zr", 0)) > 24:
        raise ValueError("Zr exceeds 24")
    for element in CAPPED_METALS:
        if int(metal_counts.get(element, 0)) > 6:
            raise ValueError(f"{element} exceeds 6")
    if int(light_counts.get("N", 0)) > 24:
        raise ValueError("N exceeds 24")
    if int(light_counts.get("O", 0)) > 6:
        raise ValueError("O exceeds 6")
    if int(light_counts.get("B", 0)) > 3:
        raise ValueError("B exceeds 3")


def expand_solid_solution_requests(matrix: Mapping[str, Any]) -> tuple[SolidSolutionRequest, ...]:
    spec = matrix["solid_solution_48atom"]
    namespace = str(matrix["seed_policy"]["namespace"])
    templates = [str(item) for item in spec["templates"]]
    recipes = _expand_metal_recipes(spec)
    light_patterns = [
        {str(element): int(count) for element, count in pattern.items()}
        for pattern in spec["light_patterns"]
    ]
    alternate = {int(index) for index in spec["alternate_layout_metal_recipe_indices"]}
    requests: list[SolidSolutionRequest] = []
    for recipe_index, metal_counts in enumerate(recipes):
        for template_index, template_name in enumerate(templates):
            if metal_counts == {"Hf": 6, "Zr": 12, "W": 6}:
                light_index = next(
                    index
                    for index, pattern in enumerate(light_patterns)
                    if pattern == {"C": 12, "N": 12}
                )
            else:
                light_index = (recipe_index + template_index) % len(light_patterns)
            light_counts = light_patterns[light_index]
            _validate_counts(metal_counts, light_counts)
            layout_count = 2 if recipe_index in alternate else 1
            for layout_index in range(layout_count):
                request_id = (
                    f"ss-{template_name}-m{recipe_index:02d}-"
                    f"a{light_index:02d}-l{layout_index}"
                )
                requests.append(
                    SolidSolutionRequest(
                        request_id=request_id,
                        template_name=template_name,
                        template_index=template_index,
                        metal_recipe_index=recipe_index,
                        light_pattern_index=light_index,
                        layout_index=layout_index,
                        seed=_seed(namespace, request_id),
                        metal_counts=dict(metal_counts),
                        light_counts=dict(light_counts),
                    )
                )
    if len({request.request_id for request in requests}) != len(requests):
        raise ValueError("duplicate solid-solution request id")
    return tuple(requests)


def _replace_in_batches(
    structure: Any,
    *,
    target: str,
    dopant: str,
    count: int,
    seed_namespace: str,
) -> Any:
    from llm_matgen.generators.doping import DopingGenerator, DopingParams

    current = structure
    remaining = count
    step = 0
    while remaining:
        batch = min(3, remaining)
        params = DopingParams(
            dopant_elements=[dopant],
            target_elements=[target],
            dopant_counts=[batch],
            variants_per_combination=1,
            allow_repeated_dopant=True,
            seed=_seed(seed_namespace, f"{dopant}|{step}"),
            max_structures=1,
            max_atoms_per_structure=48,
        )
        result = DopingGenerator().generate(current, params)
        if result.generated_count != 1:
            raise RuntimeError("LLM-MatGen doping step did not produce exactly one structure")
        current = result.generated[0].structure
        remaining -= batch
        step += 1
    return current


def decorate_template(template: Any, request: SolidSolutionRequest) -> Any:
    _validate_counts(request.metal_counts, request.light_counts)
    if len(template) != 48 or not template.is_ordered:
        raise ValueError("template must contain 48 ordered sites")
    symbols = [site.specie.symbol for site in template]
    metal_symbols = {symbol for symbol in symbols if symbol in METALS}
    if len(metal_symbols) != 1:
        raise ValueError("template must contain exactly one metal base species")
    metal_base = next(iter(metal_symbols))
    if symbols.count(metal_base) != 24 or symbols.count("C") != 24:
        raise ValueError("template must contain 24 metal and 24 C sites")

    structure = template.copy()
    for element in METALS:
        if element == metal_base:
            continue
        count = request.metal_counts.get(element, 0)
        if count:
            structure = _replace_in_batches(
                structure,
                target=metal_base,
                dopant=element,
                count=count,
                seed_namespace=f"{request.seed}|metal|{element}",
            )
    for element in ("B", "N", "O"):
        count = request.light_counts.get(element, 0)
        if count:
            structure = _replace_in_batches(
                structure,
                target="C",
                dopant=element,
                count=count,
                seed_namespace=f"{request.seed}|light|{element}",
            )

    actual = {
        element: int(round(amount))
        for element, amount in structure.composition.as_dict().items()
    }
    expected = {
        element: count
        for element, count in {**request.metal_counts, **request.light_counts}.items()
        if count > 0
    }
    if actual != expected:
        raise RuntimeError(f"generated composition differs from request: {actual} != {expected}")
    return structure
