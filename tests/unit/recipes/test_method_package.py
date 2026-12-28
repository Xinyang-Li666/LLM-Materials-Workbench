import json
from types import SimpleNamespace
from llm_materials.workflow.prepared_package import prepare_execution_package
from pathlib import Path

import pytest
from llm_materials.execution.collection import ResultCollector, collection_request_for_task
from llm_materials.execution.ledger import ExecutionLedger
from llm_materials.execution.models import ExecutionAttempt, ExecutionTask, ResourceUsage, NormalizedExecutionState
from llm_materials.execution.window import SlidingWindowController
from llm_materials.execution.worker import BackendObservation, ExecutionWorker
from llm_materials.recipes.method_package import stage, collected, DP, CTE
from llm_materials.recipes.offline import example
from llm_materials.workflow.approval import content_hash


class Simulated:
    calls = 0

    def submit(self, attempt):
        self.calls += 1
        return BackendObservation("901", "waiting")

    def reconcile(self, attempt):
        return BackendObservation("901", "finished")

    def reconcile_intent(self, attempt, intent):
        return None


def fixture(root, method):
    if method == CTE:
        options = dict(temperatures_K=[300,400],start_exclusive=0,end_inclusive=2,stride=1)
        out = {f"cte_{t}.log": ("Step Temp Volume Lx Ly Lz Xy Xz Yz\n"+
            "".join(f"{i} {t} {v} 10 10 10 0 0 0\n" for i in [1,2])).encode()
               for t,v in [(300,1000),(400,1003.003001)]}
    else:
        options = dict(training=dict(example("deepmd"),seeds=[11]),model_file="model.ckpt-100.pt")
        out = {"lcurve.out":b"# step rmse_trn lr\n100 0.1 1e-3\n",
               "model.ckpt-100.pt":b"SYNTHETIC-ONLY",
               "train.stderr.log":b"DEEPMD INFO Batch 100: trn: rmse = 0.1\nDEEPMD INFO Saved model to models/model.ckpt-100.pt\nDEEPMD INFO Trained model has been saved to: model.ckpt\n"}
    raw = dict(execution_profile_id="mock",execution_profile_hash="b"*64,task_id="sample",run_id="lab",command="bash run.sh",work_path="sample",
               forward_files=["run.sh"],backward_files=list(out),expected_outputs=list(out),
               input_hash="0"*64,approval_hash="a"*64,dependencies=[])
    resources = dict(nodes=1,cpu_per_node=1,gpu_per_node=0,memory_gb=1,walltime_minutes=5,
                     queue="debug",group_size=1,parallel_degree=1,environment_modules=[],
                     source_files=[],environment_values={})
    args = method,[raw],resources,dict(max_unfinished=1),root/"work",{"sample":{"run.sh":b"exit 1\n"}},options
    pkg = stage(*args)
    assert stage(*args) == pkg
    return pkg, out


def artifact(root,kind,data):
    folder = root/"artifacts"/kind
    folder.mkdir(parents=True,exist_ok=True)
    row = dict(project_id="lab",artifact_type=kind,version=1,content=data,content_hash=content_hash(data))
    (folder/"v0001.json").write_text(json.dumps(row),encoding="utf8")
    return row["content_hash"]


@pytest.mark.parametrize("method",[CTE,DP])
def test_mock_cycle(tmp_path,method):
    pkg, out = fixture(tmp_path,method)
    task = ExecutionTask.model_validate(pkg["tasks"][0])
    ledger = ExecutionLedger(tmp_path/"mock.db")
    attempt = ExecutionAttempt(attempt_id="a1",task_id="sample",submission_hash="a"*40,
        job_hash="b"*40,scheduler_job_id=None,cluster_id="mock",raw_state="unsubmitted",
        normalized_state=NormalizedExecutionState.UNSUBMITTED,retry_index=0,
        reserved_budget=ResourceUsage(cpu_hours=1),used_budget=ResourceUsage())
    adapter = SimpleNamespace(workspace_root=tmp_path/"work",profile=SimpleNamespace(config_hash="b"*64),
                              authorize=lambda **kw:None,prepare=lambda t,r:attempt)
    ctx = SimpleNamespace(ledger=ledger,adapter=adapter)
    with pytest.raises(ValueError,match="outside the approved plan"):
        prepare_execution_package(pkg["tasks"],pkg["resources"],ctx,approval_hash="b"*64)
    manifest = prepare_execution_package(pkg["tasks"],pkg["resources"],ctx,approval_hash="a"*64)
    backend = Simulated()
    def cycle():
        ctl = SlidingWindowController(ExecutionWorker("test",ledger,backend),max_unfinished=1,
                                      lock_path=tmp_path/"mock.lock")
        return ctl.run_cycle(["a1"])
    assert cycle().active_count == 1
    cycle()
    cycle()
    assert backend.calls == 1 and ledger.get_attempt("a1").normalized_state.value == "FINISHED"
    digest = artifact(tmp_path,"submission",manifest)
    scratch = tmp_path/"scratch"
    work = scratch/task.work_path
    work.mkdir(parents=True)
    for k,v in out.items():
        (work/k).write_bytes(v)
    request = collection_request_for_task(task,attempt_id="a1",scratch_base=scratch,persistent_root=tmp_path/"outputs")
    archive = ResultCollector().archive_server(request)
    data = dict(submission_hash=digest,archive=archive.model_dump(mode="json"),scheduler_state="FINISHED",
                diagnostics_only=False,missing_files=[])
    def read():
        return collected(tmp_path,tmp_path/"work",project="lab",task_id="sample",
                         submission_version=1,submission_hash=digest,collection_version=1)
    for change in [dict(diagnostics_only=True),dict(scheduler_state="RUNNING"),dict(submission_hash="d"*64),
                   dict(missing_files=["x"]),dict(archive=dict(data["archive"],attempt_id="old"))]:
        artifact(tmp_path,"execution_collection",dict(data,**change))
        with pytest.raises(ValueError):
            read()
    artifact(tmp_path,"execution_collection",data)
    result = read()
    assert not result["scientific_acceptance"] and result == read()
    if method == CTE:
        assert result["result"]["analysis"]["alpha_linear_secant_per_MK"] == pytest.approx(10)
    else:
        assert result["result"]["training_completed"] and result["method"]["seed"]==11
    (Path(archive.server_root)/list(out)[-1]).write_bytes(b"changed")
    with pytest.raises(ValueError,match="changed output"):
        read()
    (tmp_path/"work"/task.work_path/"run.sh").write_bytes(b"changed")
    with pytest.raises(ValueError,match="frozen inputs"):
        read()


@pytest.mark.parametrize("method",[CTE,DP])
def test_package_discovery(method):
    from llm_materials.recipes.catalog import detail
    entry = detail(method)["package"]
    assert entry["stage"] == stage.__module__ + ".stage"
    assert entry["collected"] == collected.__module__ + ".collected"
