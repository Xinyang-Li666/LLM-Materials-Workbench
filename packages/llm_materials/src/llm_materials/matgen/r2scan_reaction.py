"""LLM-MatGen boundary helper for the approved R2SCAN reaction reference."""

from __future__ import annotations

from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from hashlib import sha256
from math import isfinite
from typing import Any

METAL_ORDER = ("Ti", "Zr", "Hf", "V", "Nb", "Ta", "Cr", "Mo", "W")
METALS = frozenset(METAL_ORDER)
NON_O_LIGHT_ELEMENTS = frozenset({"B", "C", "N"})
CAPPED_METALS = frozenset({"Ti", "V", "Nb", "Ta", "Cr", "Mo", "W"})
LIGHT_ELEMENTS = frozenset({"B", "C", "N", "O"})


@dataclass(frozen=True)
class ReactionSitePartition:
    metal_indices: tuple[int, ...]
    light_indices: tuple[int, ...]
    lattice_oxygen_indices: tuple[int, ...]
    gas_oxygen_indices: tuple[int, ...]

    @property
    def substrate_indices(self) -> tuple[int, ...]:
        return tuple(sorted((*self.metal_indices, *self.light_indices)))


@dataclass(frozen=True)
class ReactionRequest:
    request_id: str
    recipe_index: int
    light_pattern_index: int
    seed: int
    metal_counts: dict[str, int]
    light_counts: dict[str, int]
    o2_bond_length: float


@dataclass(frozen=True)
class DecoratedReaction:
    atoms: Any
    partition: ReactionSitePartition
    o2_pairs: tuple[tuple[int, int], ...]


def partition_reference_frame(
    symbols: Sequence[str],
    distance_matrix: Sequence[Sequence[float]],
    *,
    gas_o_nearest_max: float = 1.40,
    lattice_o_nearest_min: float = 2.00,
) -> ReactionSitePartition:
    """Split the fixed reference into 16 metal, 16 light, and 32 gas-O sites.

    The operation only identifies approved site groups.  It does not move atoms,
    generate O2 molecules, or alter the reference geometry.
    """
    if len(symbols) != 64:
        raise ValueError("reaction reference must contain exactly 64 atoms")
    if len(distance_matrix) != 64 or any(len(row) != 64 for row in distance_matrix):
        raise ValueError("distance matrix must be finite with shape (64, 64)")
    if any(not isfinite(float(value)) for row in distance_matrix for value in row):
        raise ValueError("distance matrix must be finite with shape (64, 64)")

    metal = tuple(index for index, symbol in enumerate(symbols) if symbol in METALS)
    if len(metal) != 16:
        raise ValueError("reaction reference must contain exactly 16 metal sites")

    oxygen = tuple(index for index, symbol in enumerate(symbols) if symbol == "O")
    if len(oxygen) != 33:
        raise ValueError("approved reference must contain 32 gas oxygen atoms and one lattice O")
    nearest_o = {
        index: min(float(distance_matrix[index][other]) for other in oxygen if other != index)
        for index in oxygen
    }
    lattice_o = tuple(
        index for index in oxygen if nearest_o[index] >= lattice_o_nearest_min
    )
    gas_o = tuple(index for index in oxygen if nearest_o[index] <= gas_o_nearest_max)
    if len(lattice_o) != 1 or len(gas_o) != 32 or set(lattice_o) & set(gas_o):
        raise ValueError("gas oxygen and lattice oxygen cannot be partitioned unambiguously")

    non_o_light = tuple(
        index for index, symbol in enumerate(symbols) if symbol in NON_O_LIGHT_ELEMENTS
    )
    light = tuple(sorted((*non_o_light, *lattice_o)))
    if len(light) != 16:
        raise ValueError("reaction reference must contain exactly 16 light sites")
    if set(metal) & set(light) or set((*metal, *light, *gas_o)) != set(range(64)):
        raise ValueError("reaction reference site groups do not cover 64 unique atoms")

    return ReactionSitePartition(
        metal_indices=metal,
        light_indices=light,
        lattice_oxygen_indices=lattice_o,
        gas_oxygen_indices=gas_o,
    )


def _seed(namespace: str, identity: str) -> int:
    digest = sha256(f"{namespace}|{identity}".encode()).hexdigest()
    return int(digest[:8], 16)


def _validate_counts(metal_counts: Mapping[str, int], light_counts: Mapping[str, int]) -> None:
    if set(metal_counts) - METALS:
        raise ValueError("metal counts contain an illegal element")
    if set(light_counts) - LIGHT_ELEMENTS:
        raise ValueError("light counts contain an illegal element")
    if any(int(value) < 0 for value in (*metal_counts.values(), *light_counts.values())):
        raise ValueError("site counts cannot be negative")
    if sum(int(value) for value in metal_counts.values()) != 16:
        raise ValueError("metal counts must sum to 16")
    if sum(int(value) for value in light_counts.values()) != 16:
        raise ValueError("light counts must sum to 16")
    if int(metal_counts.get("Hf", 0)) > 16:
        raise ValueError("Hf exceeds 16")
    if int(metal_counts.get("Zr", 0)) > 16:
        raise ValueError("Zr exceeds 16")
    for element in CAPPED_METALS:
        if int(metal_counts.get(element, 0)) > 4:
            raise ValueError(f"{element} exceeds 4")
    if int(light_counts.get("N", 0)) > 16:
        raise ValueError("N exceeds 16")
    if int(light_counts.get("O", 0)) > 4:
        raise ValueError("lattice O exceeds 4")
    if int(light_counts.get("B", 0)) > 2:
        raise ValueError("B exceeds 2")


def _expand_metal_recipes(matrix: Mapping[str, Any]) -> list[dict[str, int]]:
    recipes: list[dict[str, int]] = []
    for group in matrix["metal_recipe_expansion"]:
        kind = group["kind"]
        if kind == "hf_zr_series":
            for zr_count in group["zr_counts"]:
                recipes.append({"Hf": 16 - int(zr_count), "Zr": int(zr_count)})
        elif kind == "single_dopant_series":
            for dopant in group["dopants"]:
                for dopant_count in group["dopant_counts"]:
                    count = int(dopant_count)
                    recipes.append({"Hf": 16 - count, str(dopant): count})
        elif kind == "hf_zr_dopant_series":
            for dopant in group["dopants"]:
                recipes.append(
                    {
                        "Hf": int(group["hf"]),
                        "Zr": int(group["zr"]),
                        str(dopant): int(group["dopant"]),
                    }
                )
        else:
            raise ValueError(f"unsupported metal recipe kind: {kind}")
    return recipes


def expand_reaction_requests(matrix: Mapping[str, Any]) -> tuple[ReactionRequest, ...]:
    namespace = str(matrix["seed_policy"]["namespace"])
    recipes = _expand_metal_recipes(matrix)
    light_patterns = [
        {str(element): int(count) for element, count in pattern.items()}
        for pattern in matrix["light_patterns"]
    ]
    bond_length = float(matrix["o2_policy"]["bond_length_angstrom"])
    requests: list[ReactionRequest] = []
    for recipe_index, metal_counts in enumerate(recipes):
        light_index = recipe_index % len(light_patterns)
        light_counts = light_patterns[light_index]
        _validate_counts(metal_counts, light_counts)
        request_id = f"reaction-m{recipe_index:02d}-a{light_index:02d}"
        requests.append(
            ReactionRequest(
                request_id=request_id,
                recipe_index=recipe_index,
                light_pattern_index=light_index,
                seed=_seed(namespace, request_id),
                metal_counts=dict(metal_counts),
                light_counts=dict(light_counts),
                o2_bond_length=bond_length,
            )
        )
    if len({request.request_id for request in requests}) != len(requests):
        raise ValueError("duplicate reaction request id")
    if len({request.seed for request in requests}) != len(requests):
        raise ValueError("reaction seed collision")
    return tuple(requests)


def pair_gas_oxygen(
    distance_matrix: Sequence[Sequence[float]],
    gas_oxygen_indices: Sequence[int],
) -> tuple[tuple[int, int], ...]:
    import networkx as nx

    indices = tuple(int(index) for index in gas_oxygen_indices)
    if len(indices) != 32 or len(set(indices)) != 32:
        raise ValueError("gas oxygen indices must contain 32 unique atoms")
    graph = nx.Graph()
    graph.add_nodes_from(indices)
    width = len(distance_matrix)
    for offset, left in enumerate(indices):
        for right in indices[offset + 1 :]:
            distance = float(distance_matrix[left][right])
            if not isfinite(distance) or distance <= 0:
                raise ValueError("gas oxygen distance matrix is invalid")
            tie_break = 1e-12 * (left * width + right)
            graph.add_edge(left, right, weight=distance + tie_break)
    matching = nx.algorithms.matching.min_weight_matching(graph, weight="weight")
    pairs = tuple(sorted((min(left, right), max(left, right)) for left, right in matching))
    if len(pairs) != 16 or len({index for pair in pairs for index in pair}) != 32:
        raise ValueError("gas oxygen perfect matching did not produce 16 unique pairs")
    return pairs


def normalize_o2_bonds(atoms: Any, pairs: Sequence[tuple[int, int]], *, bond_length: float) -> Any:
    import numpy as np

    if not 1.20 <= bond_length <= 1.25:
        raise ValueError("O2 bond length must be within 1.20-1.25 angstrom")
    normalized = atoms.copy()
    for left, right in pairs:
        vector = normalized.get_distance(left, right, mic=True, vector=True)
        norm = float(np.linalg.norm(vector))
        if not isfinite(norm) or norm <= 0:
            raise ValueError("O2 pair has an invalid direction vector")
        direction = vector / norm
        center = normalized.positions[left] + 0.5 * vector
        normalized.positions[left] = center - 0.5 * bond_length * direction
        normalized.positions[right] = center + 0.5 * bond_length * direction
    normalized.wrap()
    return normalized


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
        result = DopingGenerator().generate(
            current,
            DopingParams(
                dopant_elements=[dopant],
                target_elements=[target],
                dopant_counts=[batch],
                variants_per_combination=1,
                allow_repeated_dopant=True,
                seed=_seed(seed_namespace, f"{dopant}|{step}"),
                max_structures=1,
                max_atoms_per_structure=64,
            ),
        )
        if result.generated_count != 1:
            raise RuntimeError("LLM-MatGen doping step did not produce exactly one structure")
        current = result.generated[0].structure
        remaining -= batch
        step += 1
    return current


def decorate_reaction_frame(atoms: Any, request: ReactionRequest) -> DecoratedReaction:
    from pymatgen.io.ase import AseAtomsAdaptor

    _validate_counts(request.metal_counts, request.light_counts)
    symbols = atoms.get_chemical_symbols()
    distances = atoms.get_all_distances(mic=True)
    partition = partition_reference_frame(symbols, distances)
    pairs = pair_gas_oxygen(distances, partition.gas_oxygen_indices)
    substrate_atoms = atoms[list(partition.substrate_indices)]
    substrate = AseAtomsAdaptor.get_structure(substrate_atoms)

    for element in (item for item in METAL_ORDER if item != "Hf"):
        count = sum(1 for site in substrate if site.specie.symbol == element)
        if count:
            substrate = _replace_in_batches(
                substrate,
                target=element,
                dopant="Hf",
                count=count,
                seed_namespace=f"{request.seed}|reset-metal|{element}",
            )
    for element in ("B", "N", "O"):
        count = sum(1 for site in substrate if site.specie.symbol == element)
        if count:
            substrate = _replace_in_batches(
                substrate,
                target=element,
                dopant="C",
                count=count,
                seed_namespace=f"{request.seed}|reset-light|{element}",
            )
    for element in (item for item in METAL_ORDER if item != "Hf"):
        count = int(request.metal_counts.get(element, 0))
        if count:
            substrate = _replace_in_batches(
                substrate,
                target="Hf",
                dopant=element,
                count=count,
                seed_namespace=f"{request.seed}|metal|{element}",
            )
    for element in ("B", "N", "O"):
        count = int(request.light_counts.get(element, 0))
        if count:
            substrate = _replace_in_batches(
                substrate,
                target="C",
                dopant=element,
                count=count,
                seed_namespace=f"{request.seed}|light|{element}",
            )

    decorated = atoms.copy()
    decorated_symbols = decorated.get_chemical_symbols()
    for source_index, site in zip(partition.substrate_indices, substrate, strict=True):
        decorated_symbols[source_index] = site.specie.symbol
    decorated.set_chemical_symbols(decorated_symbols)
    decorated = normalize_o2_bonds(decorated, pairs, bond_length=request.o2_bond_length)

    actual = Counter(decorated.get_chemical_symbols())
    expected = Counter(request.metal_counts)
    expected.update(request.light_counts)
    expected["O"] += 32
    expected += Counter()
    if actual != expected:
        raise RuntimeError(f"generated composition differs from request: {actual} != {expected}")
    return DecoratedReaction(atoms=decorated, partition=partition, o2_pairs=pairs)
