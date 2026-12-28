import json
from types import SimpleNamespace

import pytest

from llm_materials import cli
from llm_materials.routing.co_research_policy import CoResearchPolicy, V2_MODELS
from llm_materials.routing.recommendations import explicit_extensions, recommend


def model(slug, efforts=("medium", "low"), **extra):
    return dict(slug=slug, efforts=list(efforts), **extra)


def test_current_catalog_keeps_external_and_rsi_optional():
    rows = [model("gpt-6.2-astra"), model("gpt-6.2-sol"),
            dict(slug="gpt-6.3-astra", supported_reasoning_efforts=[dict(effort="medium")])]
    draft = recommend({"models": rows})
    seats = draft["recommendations"]
    assert draft["advisory_only"] and not draft["host_verified"]
    assert draft["on_demand"] == ["rsi"]
    assert seats["peer-2"] is seats["review"] is None
    assert seats["evidence"]["effort"] == "low"
    assert seats["engineer"]["model"] == "gpt-6.2-sol"
    assert seats["peer-1"] == seats["acceptance"] == dict(
        channel="codex", model="gpt-6.3-astra", effort="medium")
    pure = recommend(rows[::-1], codex_only=True)["recommendations"]
    assert pure["peer-2"]["model"] != pure["peer-1"]["model"]
    assert pure["review"]["model"] != pure["engineer"]["model"]


def test_skip_incompatible_no_effort_escalation():
    rows = [model("gpt-6.3-astra", ["high"]), model("gpt-6.10-astra"), model("gpt-6.4-astra"),
            model("gpt-6.2-astra", available=False), model("gpt-6.1-sol", preview=True),
            model("gpt-6.2-sol", deprecated=True), model("gpt-7-sol-beta")]
    draft = recommend(rows)
    assert not any(draft["recommendations"].values())
    assert draft["unsupported"] == ["gpt-6.10-astra", "gpt-6.4-astra"]


def test_policy_does_not_expand_old_hash():
    route = lambda e: SimpleNamespace(model="gpt-6.3-astra", effort=e)
    old = explicit_extensions([route("high")])
    assert old == {"gpt-6.3-astra": ("high",)}
    assert "gpt-6.3-astra" not in V2_MODELS
    new = explicit_extensions([route("medium")])
    assert new == {"gpt-6.3-astra": ("medium",)}
    CoResearchPolicy(policy_version=2, role_models={**V2_MODELS, **new})
    with pytest.raises(ValueError):
        explicit_extensions([route("low")])


def test_offline_cli(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(cli, "build_runtime", lambda *a: pytest.fail("runtime accessed"))
    p = tmp_path / "input.json"
    for items, code in [([model("gpt-6.3-astra")], 0), (["bad"], 2),
                        ([model("same"),model("same")], 2)]:
        p.write_text(json.dumps(items), encoding="utf-8-sig")
        assert cli.main(["recommend-models", "--catalog", str(p)]) == code
        assert json.loads(capsys.readouterr().out).get("advisory_only", False) == (code == 0)
    assert list(tmp_path.iterdir()) == [p]
