"""Standalone frozen worker entry point; execution authority belongs to host."""

import argparse
import hashlib
import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from protocol import file_ref, read_ref, resolve, write_json


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--request", required=True)
    parser.add_argument("--response", required=True)
    args = parser.parse_args()
    root = Path.cwd().resolve()
    response_path = resolve(args.response, root)
    req = {}
    try:
        req = json.loads(resolve(args.request, root).read_text(encoding="utf8"))
        import jsonschema

        schema = json.loads((root / "inputs/worker-request.schema.json").read_text(encoding="utf8"))
        jsonschema.validate(req, schema)
        limits = req["limits"]
        os.environ.update(
            CUDA_VISIBLE_DEVICES="",
            OMP_NUM_THREADS=str(limits["max_threads"]),
            MKL_NUM_THREADS=str(limits["max_threads"]),
            OPENBLAS_NUM_THREADS=str(limits["max_threads"]),
        )
        for key in ("environment_ref", "task_ref", "dataset_ref"):
            read_ref(req[key], root)
        environment = read_ref(req["environment_ref"], root)
        if environment.get("device") != "cpu" or environment.get("status") != "available":
            raise ValueError("learning environment not ready")
        import importlib.metadata

        if Path(environment["python"]).resolve() != Path(sys.executable).resolve():
            raise ValueError("actual interpreter differs from bound environment")
        for name, version in environment.get("packages", {}).items():
            if importlib.metadata.version(name) != version:
                raise ValueError("actual installed package differs: " + name)
        unsigned = {k: v for k, v in req.items() if k != "input_sha256"}
        digest = hashlib.sha256(
            json.dumps(
                unsigned, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False
            ).encode()
        ).hexdigest()
        if req["input_sha256"] != digest:
            raise ValueError("request identity mismatch")
        output = resolve(req["output_prefix"], root)
        if output.exists():
            raise ValueError("immutable worker output exists")
        output.mkdir(parents=True)
        if req["operation"] == "fit_suite":
            from learning import fit_suite

            result = fit_suite(req, input_root=root, output_root=output)
        elif req["operation"] == "propose":
            from generation import propose

            result = propose(req, input_root=root, output_root=output)
        else:
            from learning import predict_request

            result = predict_request(req, input_root=root, output_root=output)
        files = [file_ref(p, root) for p in output.rglob("*") if p.is_file()]
        if sum(x["size_bytes"] for x in files) > limits["max_output_bytes"]:
            raise ValueError("output budget exceeded")
        response = dict(
            schema_version="material-design-worker-response/1.0",
            action_id=req["action_id"],
            input_sha256=req["input_sha256"],
            environment_sha256=req["environment_ref"]["sha256"],
            status="ok",
            files=files,
            metrics_ref=file_ref(result, root),
            error_code=None,
        )
    except Exception as exc:
        response = dict(
            schema_version="material-design-worker-response/1.0",
            action_id=req.get("action_id", "invalid"),
            input_sha256=req.get("input_sha256", "0" * 64),
            environment_sha256=req.get("environment_ref", {}).get("sha256", "0" * 64),
            status="failed",
            files=[],
            metrics_ref=None,
            error_code=type(exc).__name__,
        )
        write_json(response_path, response)
        print(str(exc), file=sys.stderr)
        return 1
    write_json(response_path, response)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
