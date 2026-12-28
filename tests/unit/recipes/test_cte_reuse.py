from math import log

import pytest

from llm_materials.recipes.cte_reuse import run
from llm_materials.recipes.offline import example


def test_secants_and_uneven_temperatures():
    data = example("cte")
    r = run(data)
    assert r["alpha_linear_secant_per_MK"] == pytest.approx(10)
    assert r["alpha_linear_logmean_per_MK"] == pytest.approx(log(1.003) * 1e6 / 300)
    assert r["alpha_intervals_per_MK"] == pytest.approx([10, 10 / 1.001])
    assert r["beta_volume_secant_per_MK"] == pytest.approx(30.09009)
    assert data == example("cte")


def test_directional_secants():
    r = run({"points": [dict(T_K=t, mean_V_A3=a*b, mean_a_A=a, mean_b_A=b, mean_c_A=1)
                        for t, a, b in [(300, 2, 3), (400, 3, 2)]]})
    assert r["alpha_a_secant_per_MK"] == 5000
    assert r["alpha_b_secant_per_MK"] == pytest.approx(-1e4/3)
    assert r["alpha_linear_secant_per_MK"] == 0


@pytest.mark.parametrize("bad", [{"T_K": 300}, {"T_K": 200}, {"T_K": True},
                                 {"mean_V_A3": -1}, {"mean_V_A3": float("nan")},
                                 {"mean_a_A": 1}, {"mean_T_K": 400}])
def test_invalid_series(bad):
    data = example("cte")
    data["points"][1].update(bad)
    with pytest.raises(ValueError):
        run(data)
