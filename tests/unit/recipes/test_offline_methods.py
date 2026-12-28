import hashlib
import json
import pytest

from llm_materials import cli
from llm_materials.recipes.offline import STEPS


@pytest.mark.parametrize("method,name", [(m,n) for m,(_,names) in STEPS.items() for n in names])
def test_example_replay(method, name, tmp_path, capsys, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(cli, "build_runtime", lambda *a: pytest.fail("online runtime"))
    assert cli.main(["methods","--example",name]) == 0
    raw = capsys.readouterr().out.encode()
    file = tmp_path / "input.json"
    file.write_bytes(raw)
    runs = []
    for _ in range(2):
        assert cli.main(["methods","--run",method,"--input",str(file)]) == 0
        data = json.loads(capsys.readouterr().out)
        assert data["method_id"] == method
        assert data["input_sha256"] == hashlib.sha256(raw).hexdigest()
        assert data["local_only"] and not data["submitted"] and data["result"]
        runs.append(data)
    assert runs[0] == runs[1]
    assert list(tmp_path.iterdir()) == [file] and file.read_bytes() == raw


@pytest.mark.parametrize("raw", ['{"x":1,"x":2}', '[]', '{"a":1e999}', '{"a":NaN}', '{}'])
def test_invalid_input(raw, tmp_path, capsys):
    path = tmp_path / "bad.json"
    path.write_text(raw)
    for method in STEPS:
        assert cli.main(["methods","--run",method,"--input",str(path)]) == 2
        assert json.loads(capsys.readouterr().out)["error"] == "INVALID_METHOD_INPUT"


@pytest.mark.parametrize("args", [["--input","x"],["--run","x"],["--example","../bad"],
                                  ["--run","arbitrary.module","--input","x"]])
def test_unregistered_steps(args, capsys):
    assert cli.main(["methods",*args]) == 2
    assert "error" in json.loads(capsys.readouterr().out)
