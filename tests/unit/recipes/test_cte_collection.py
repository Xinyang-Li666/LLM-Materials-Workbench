from math import sqrt

import pytest

from llm_materials.recipes.cte_collection import analyze


def sample(t, v):
    return (f"fix equi all npt temp {t} {t} 0.1\nStep Temp Volume Lx Ly Lz Xy Xz Yz\n"
            f"0 {t} 1 1 1 1 0 0 0\n1 {t} {v} 10 10 10 1 2 3\n"
            f"2 {t} {v} 10 10 10 1 2 3\nLoop time of 3 on 1 procs for 2 steps with 5 atoms\n").encode()


FILES = {"cte_300.log": sample(300, 1000), "cte_400.log": sample(400, 1003.003001)}
OPTIONS = dict(temperatures_K=[300, 400], start_exclusive=0, end_inclusive=2, stride=1)


def test_cte_window():
    result = analyze(FILES, OPTIONS)
    assert result["analysis"]["alpha_linear_secant_per_MK"] == pytest.approx(10)
    assert result["points"][0]["mean_b_A"] == pytest.approx(sqrt(101))
    assert result["points"][1]["mean_c_A"] == pytest.approx(sqrt(113))
    assert result["sources"][0]["sample_count"] == 2


@pytest.mark.parametrize("a,b", [(b"temp 300", b"temp 500"), (b"2 300", b"1 300"),
                                (b"1000", b"nan"), (b"with 5", b"with 4"), (b"Volume", b"x")])
def test_inconsistent_log(a, b):
    with pytest.raises(ValueError):
        analyze(dict(FILES, **{"cte_300.log": FILES["cte_300.log"].replace(a,b)}), OPTIONS)


def test_missing_data():
    with pytest.raises(ValueError):
        analyze({}, OPTIONS)
    with pytest.raises(ValueError):
        analyze(FILES, dict(OPTIONS, end_inclusive=3))
