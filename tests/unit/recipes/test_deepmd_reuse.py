from copy import deepcopy

import pytest
from llm_materials.recipes.deepmd_reuse import run
from llm_materials.recipes.offline import example


def test_seed_split():
    data = example("deepmd")
    original = deepcopy(data)
    result = run(data)
    first, second = result["members"]
    assert data == original
    assert result["training_systems"] == result["validation_systems"] == 1
    for member in (first, second):
        cfg = member["input"]
        assert cfg["training"]["seed"] == cfg["model"]["descriptor"]["seed"] == member["seed"]
        assert cfg["model"]["fitting_net"]["seed"] == member["seed"]
    first["input"]["training"]["numb_steps"] = 5
    assert second["input"]["training"]["numb_steps"] == 100


@pytest.mark.parametrize("seeds", [[], [True], [1,1], [-1], [2**32]])
def test_bad_seeds(seeds):
    with pytest.raises(ValueError):
        run(dict(example("deepmd"), seeds=seeds))


def test_groups():
    data = example("deepmd")
    data["groups"]["valid/b"] = "sample-A"
    with pytest.raises(ValueError, match="同源"):
        run(data)


def test_multi_channel():
    data = example("deepmd")
    train = data["template"]["training"]
    train["training_data"] = [dict(train["training_data"], prob=0.4),
                              dict(systems=["train/c"], prob=0.6, batch_size=1)]
    data["groups"]["train/c"] = "sample-C"
    assert run(data)["training_systems"] == 2
    train["training_data"][0]["prob"] = 0.3
    with pytest.raises(ValueError, match="权重"):
        run(data)
