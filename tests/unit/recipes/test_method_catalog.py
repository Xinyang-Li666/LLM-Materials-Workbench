import importlib
import json
from collections import Counter
from pathlib import Path

from llm_materials import cli
from llm_materials.recipes import catalog


def test_public_snapshot_matches_workbench_without_private_case_fields():
    root = Path(__file__).resolve().parents[3]
    original = json.loads((root / "harness/webapp/ui/src/calculation-methods.json").read_bytes())
    rows = catalog.search()
    assert len({m["id"] for m in rows}) == len(rows) == len(original)
    assert Counter(m["kind"] for m in rows) == {"recipe": 4, "analysis": 1, "guide": 6, "offline": 3}
    for m, source in zip(rows, original, strict=True):
        for key in ("name", "software", "purpose", "status"):
            assert m[key] == source[key]
        details = catalog.detail(m["id"])
        assert details["checks"] and details["inputs"]
        assert not {"reuse", "evidence", "approval_hash", "candidate_id"} & details.keys()
        if m["kind"] == "guide":
            assert details["entry"] is None
        else:
            module, name = details["entry"].rsplit(".", 1)
            assert callable(getattr(importlib.import_module(module), name))


def test_search_and_recipe_identity():
    assert catalog.search("Green-Kubo") == catalog.search("gk") and len(catalog.search("GK")) == 2
    thermal, = catalog.search("LAMMPS 热导率")
    assert catalog.detail(thermal["id"])["property_kind"] == "thermal_conductivity"
    assert catalog.detail("green-kubo-shear_viscosity")["property_kind"] == "shear_viscosity"
    assert catalog.detail("elastic-finite-strain-dp")["recipe_version"] == 2
    assert catalog.search("Al-Cu")[0]["name"] == "Al–Cu 时效硬度建模"
    assert not catalog.search("!") and not catalog.search("unknown-no-method")
    assert catalog.search("熔点曲线")[0]["status"] == "历史方法待审"


def test_cli_stays_read_only(monkeypatch, tmp_path, capsys):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(cli, "build_runtime", lambda *a, **k: (_ for _ in ()).throw(AssertionError()))
    assert cli.main(["methods", "--query", "MSD"]) == 0
    out = json.loads(capsys.readouterr().out)
    assert out["read_only"] and len(out["methods"]) == 1
    assert cli.main(["methods", "--show", out["methods"][0]["id"]]) == 0
    assert json.loads(capsys.readouterr().out)["method"]["recipe_version"] == 1
    assert cli.main(["methods", "--show", "../unknown"]) == 2
    assert json.loads(capsys.readouterr().out)["error"] == "METHOD_NOT_FOUND"
    assert list(tmp_path.iterdir()) == []
