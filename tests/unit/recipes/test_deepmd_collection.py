import pytest

from llm_materials.recipes.deepmd_collection import analyze

CURVE = b"# step rmse_trn lr\n1 0.5 0.01\n100 0.1 1e-3\n"
LOG = (b"DEEPMD INFO Batch 100: trn: rmse = 0.1\n"
       b"DEEPMD INFO Saved model to models/model.ckpt-100.pt\n"
       b"DEEPMD INFO Trained model has been saved to: model.ckpt\n")
FILES = {"lcurve.out": CURVE, "train.stderr.log": LOG}


def test_scientific_acceptance_separate():
    out = analyze(dict(FILES, **{"val.log": b"# step MAE\n95 0.14\n"}),
                  dict(expected_steps=100, model_sha256="a"*64))
    assert out["training_completed"] and not out["scientific_acceptance"]
    assert out["last_validation"]["step"] == 95 and out["final_step"] == 100
    assert out["model_sha256"] == "a"*64 and out["final_metrics"]["rmse_trn"] == 0.1
    assert analyze(FILES, dict(expected_steps=100))["last_validation"] is None


@pytest.mark.parametrize("key,value", [
    ("lcurve.out", b""), ("lcurve.out", CURVE.replace(b"0.5", b"nan")),
    ("lcurve.out", CURVE+CURVE), ("lcurve.out", CURVE.replace(b"100",b"101")),
    ("lcurve.out", CURVE.replace(b"1e-3", b"")),
    ("train.stderr.log", LOG.split(b"Saved model")[0]),
    ("train.stderr.log", LOG.replace(b"-100", b"-90")),
    ("train.stderr.log", LOG.replace(b"Batch 100", b"Batch 90")),
    ("train.stderr.log", LOG+LOG), ("train.stderr.log", LOG+b"RuntimeError: failed"),
    ("val.log", b"# step MAE\n101 0.2\n"),
])
def test_reject_inconsistent(key, value):
    with pytest.raises(ValueError):
        analyze({**FILES, key: value}, {"expected_steps": 100})


@pytest.mark.parametrize("options", [{}, {"expected_steps": True},
                                      {"expected_steps": 100, "model_sha256": "invalid"}])
def test_invalid_options(options):
    with pytest.raises(ValueError):
        analyze(FILES, options)
