"""Phase- and mechanism-bound Arrhenius fitting for qualified diffusion estimates."""

from __future__ import annotations

import math
from typing import Annotated

from pydantic import Field, model_validator

from ..contracts.common import NonEmptyStr, StrictContract
from .diffusion_models import DiffusionEstimate

_BOLTZMANN_EV_PER_K = 8.617333262145e-5


class ArrheniusPoint(StrictContract):
    temperature_K: Annotated[float, Field(gt=0, allow_inf_nan=False)]
    phase_id: NonEmptyStr
    mechanism_id: NonEmptyStr
    mechanism_evidence_ref: NonEmptyStr
    estimate: DiffusionEstimate

    @model_validator(mode="after")
    def require_qualified_diffusion(self) -> ArrheniusPoint:
        if self.estimate.physical_status != "qualified":
            raise ValueError("Arrhenius points require physically qualified production")
        if self.estimate.fit_status != "normal_diffusion":
            raise ValueError("Arrhenius points require normal diffusion")
        if self.estimate.diffusion_A2_per_ps is None or self.estimate.diffusion_A2_per_ps <= 0:
            raise ValueError("Arrhenius points require positive diffusion coefficients")
        return self


class ArrheniusResult(StrictContract):
    species: NonEmptyStr
    direction: str
    phase_id: NonEmptyStr
    mechanism_id: NonEmptyStr
    prefactor_A2_per_ps: Annotated[float, Field(gt=0, allow_inf_nan=False)]
    activation_energy_eV: Annotated[float, Field(gt=0, allow_inf_nan=False)]
    r_squared: Annotated[float, Field(ge=0, le=1, allow_inf_nan=False)]
    temperatures_K: Annotated[tuple[float, ...], Field(min_length=3)]
    diffusion_A2_per_ps: Annotated[tuple[float, ...], Field(min_length=3)]
    point_evidence_refs: Annotated[tuple[NonEmptyStr, ...], Field(min_length=3)]
    confidence_interval_activation_energy_eV: tuple[float, float] | None
    uncertainty_status: NonEmptyStr


def fit_arrhenius(points: tuple[ArrheniusPoint, ...]) -> ArrheniusResult:
    """Fit ln(D)=ln(D0)-Ea/(kBT), refusing phase/mechanism or quality mixing."""
    try:
        from scipy.stats import linregress
    except ImportError as error:
        from .diffusion_io import DiffusionCapabilityUnavailable

        raise DiffusionCapabilityUnavailable(
            "CAPABILITY_UNAVAILABLE: install llm-materials[diffusion]"
        ) from error
    if len(points) < 3 or len({point.temperature_K for point in points}) < 3:
        raise ValueError("Arrhenius fitting requires at least three distinct temperatures")
    phases = {point.phase_id for point in points}
    species = {point.estimate.species for point in points}
    directions = {point.estimate.direction for point in points}
    mechanisms = {point.mechanism_id for point in points}
    if len(phases) != 1:
        raise ValueError("Arrhenius points span multiple phases")
    if len(species) != 1 or len(directions) != 1:
        raise ValueError("Arrhenius points must use the same species and direction")
    if len(mechanisms) != 1:
        raise ValueError("Arrhenius points span multiple diffusion mechanisms")
    temperatures = tuple(point.temperature_K for point in points)
    diffusivities = tuple(float(point.estimate.diffusion_A2_per_ps) for point in points)
    x = [1.0 / temperature for temperature in temperatures]
    y = [math.log(diffusion) for diffusion in diffusivities]
    fit = linregress(x, y)
    activation = -fit.slope * _BOLTZMANN_EV_PER_K
    prefactor = math.exp(fit.intercept)
    if activation <= 0 or not math.isfinite(prefactor):
        raise ValueError("Arrhenius fit did not yield a positive finite activation energy")
    return ArrheniusResult(
        species=next(iter(species)),
        direction=next(iter(directions)),
        phase_id=next(iter(phases)),
        mechanism_id=next(iter(mechanisms)),
        prefactor_A2_per_ps=prefactor,
        activation_energy_eV=activation,
        r_squared=float(fit.rvalue**2),
        temperatures_K=temperatures,
        diffusion_A2_per_ps=diffusivities,
        point_evidence_refs=tuple(point.mechanism_evidence_ref for point in points),
        confidence_interval_activation_energy_eV=None,
        uncertainty_status="insufficient_point_level_resampling_data",
    )
