import json
from pathlib import Path

import pytest

from llm_materials.recipes import coexistence_reuse as module


def sample(name="two-phase"):
    return json.loads((Path(module.__file__).parent/"examples"/(name+".json")).read_bytes())


def test_volume_indicator():
    data = sample()
    data["solid"].reverse()
    first, next_point = module.run(data)["samples"]
    assert first["r"] == pytest.approx(0.5)
    assert next_point["r_raw"] == pytest.approx(1.25)
    assert next_point["r"] == 1 and next_point["solid_extrapolated"]
    data["solid"][1][1] = 13
    assert module.run(data)["samples"][0]["solid_A3_per_atom"] == pytest.approx(12.1)


@pytest.mark.parametrize("bad", [True, 0, -1, float("nan"), "300"])
def test_bad_sample(bad):
    with pytest.raises(ValueError):
        module.run(dict(sample(), samples=[[300,bad]]))


def test_degenerate():
    with pytest.raises(ValueError):
        module.run(dict(sample(), liquid=sample()["solid"]))


def test_three_phase_plan():
    data = sample("three-phase")
    assert module.run(data)["mode"] == "plan_check_only"
    with pytest.raises(ValueError):
        module.run(dict(data, solid_b=data["solid_a"]))
