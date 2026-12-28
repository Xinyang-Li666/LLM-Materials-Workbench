"""Assemble the Windows release ZIP from explicit source families."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import stat
import tempfile
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

ROOT = Path(__file__).resolve().parents[2]
DISTRIBUTION = ROOT / "tools/distribution"
SKIP = {"__pycache__", "build", "dist", "node_modules", "testdata", "tests"}
FORBIDDEN = re.compile(
    rb"-----BEGIN (?:RSA |EC |OPENSSH |ENCRYPTED )?PRIVATE KEY-----\r?\n[0-9A-Za-z+/=]{24,}|"
    rb"gh[pousr]_[A-Za-z0-9]{30,}|sk-[A-Za-z0-9_-]{28,}|"
    rb"(?:[A-Za-z]:[/\\](?:Users|\xe7\xa7\x91\xe7\xa0\x94)[/\\])"
)


def digest(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def checked(path: Path) -> Path:
    """Reject links in every path component within the project."""
    for component in (path, *path.parents):
        if component == ROOT:
            return path
        info = component.lstat()
        if stat.S_ISLNK(info.st_mode) or (
            getattr(info, "st_file_attributes", 0) & stat.FILE_ATTRIBUTE_REPARSE_POINT
        ):
            raise ValueError(f"Linked release member: {component.relative_to(ROOT)}")
    raise ValueError("Release member is outside the source root")


def collect(root: str, suffixes: set[str]) -> list[Path]:
    directory = checked(ROOT / root)
    result = []
    for current, subdirs, files in os.walk(directory):
        subdirs[:] = [
            name for name in sorted(subdirs)
            if not name.startswith(".") and not name.endswith(".egg-info") and name not in SKIP
        ]
        for name in subdirs:
            checked(Path(current) / name)
        for name in sorted(files):
            path = Path(current) / name
            if path.suffix.lower() in suffixes and not name.startswith("."):
                result.append(checked(path))
    return result


def build(destination: Path, version: str) -> None:
    if re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9.-]{0,45}", version) is None:
        raise ValueError("Invalid release version")
    fixed = {
        "AGENTS.md": DISTRIBUTION / "AGENTS.md",
        "LICENSE": ROOT / "LICENSE",
        "THIRD_PARTY_NOTICES.md": ROOT / "THIRD_PARTY_NOTICES.md",
        "docs/scicrucible.md": ROOT / "docs/scicrucible.md",
        "README.md": DISTRIBUTION / "README.md",
        "Deploy.ps1": DISTRIBUTION / "Deploy.ps1",
        "requirements-win311.lock": DISTRIBUTION / "requirements-win311.lock",
    }
    relative_files = [
        *collect("packages/llm_materials/src", {".py", ".toml"}),
        *collect("packages/scientific_reasoning/src", {".py", ".toml"}),
        *collect("packages/llm_matgen/llm_matgen", {".py", ".json", ".js", ".html", ".txt"}),
        *collect("packages/llm_matgen/dft_structure_building", {".py"}),
        *collect("packages/llm_matgen/share", {".md", ".json", ".xyz"}),
        *collect("harness/services", {".py", ".sql"}),
        *collect("harness/webapp/ui/src", {".ts", ".css", ".svg"}),
        *collect("harness/webapp/ui/dist", {".html", ".js", ".css", ".svg", ".png", ".woff2"}),
        *sorted((ROOT / "harness/webapp").glob("*.py")),
        *(ROOT / name for name in (
            "packages/llm_materials/pyproject.toml",
            "packages/scientific_reasoning/pyproject.toml",
            "packages/llm_matgen/pyproject.toml",
            "packages/llm_matgen/LICENSE",
            "packages/llm_matgen/UPSTREAM.toml",
            "packages/llm_matgen/UPSTREAM.sha256",
            "harness/webapp/ui/index.html",
            "harness/webapp/ui/package.json",
            "harness/webapp/ui/package-lock.json",
            "harness/webapp/ui/tsconfig.json",
            "harness/webapp/ui/vite.config.ts",
            "scripts/dev/run-xrd.ps1",
            "scripts/dev/material_dataset_intake.py",
            "tools/distribution/demo.py",
            "harness/webapp/ui/src/calculation-methods.json",
            "packages/llm_materials/src/llm_materials/recipes/examples/cte.json",
            "packages/llm_materials/src/llm_materials/recipes/examples/deepmd.json",
            "packages/llm_materials/src/llm_materials/recipes/examples/three-phase.json",
            "packages/llm_materials/src/llm_materials/recipes/examples/two-phase.json",
            "docs/operations/computation-methods.md",
            "docs/operations/model-recommendations.md",
            "docs/operations/private-release.md",
            "tests/integration/matgen/wheel_smoke.py",
        )),
    ]
    files = fixed | {str(path.relative_to(ROOT).as_posix()): path for path in relative_files}
    if "harness/webapp/ui/dist/index.html" not in files or not any(
        name.startswith("harness/webapp/ui/dist/assets/") and name.endswith(".js") for name in files
    ):
        raise ValueError("Prebuilt workbench UI is missing")
    payload = {name: checked(path).read_bytes() for name, path in sorted(files.items())}
    knowledge_config = "packages/llm_materials/src/llm_materials/config/models.py"
    portable_default = b'Path("knowledge/scicrucible/wiki")'
    if payload[knowledge_config].count(portable_default) != 1:
        raise ValueError("SciCrucible must default to a portable local path")
    if len({name.casefold() for name in payload}) != len(payload):
        raise ValueError("Case-insensitive release member collision")
    for name, data in payload.items():
        if FORBIDDEN.search(data):
            raise ValueError(f"Release content audit rejected {name}")
    entries = [
        {"path": name, "size": len(data), "sha256": digest(data)}
        for name, data in payload.items()
    ]
    manifest = {
        "schema_version": 1,
        "release_version": version,
        "platform": "win_amd64",
        "python_abi": "cp311",
        "source_sha256": digest(json.dumps(entries, ensure_ascii=False).encode("utf-8")),
        "lock_sha256": digest(payload["requirements-win311.lock"]),
        "files": entries,
        "relocation": {},
    }
    payload["release-manifest.json"] = (
        json.dumps(manifest, ensure_ascii=False, indent=2).encode("utf-8") + b"\n"
    )
    if destination.exists():
        raise FileExistsError(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=destination.parent, suffix=".tmp", delete=False) as temp:
        pending = Path(temp.name)
    try:
        with ZipFile(pending, "w", ZIP_DEFLATED, compresslevel=9) as archive:
            for name, data in payload.items():
                archive.writestr(name, data)
        with ZipFile(pending) as archive:
            if archive.testzip() or set(archive.namelist()) != set(payload):
                raise ValueError("Final ZIP member verification failed")
            for name, data in payload.items():
                if digest(archive.read(name)) != digest(data):
                    raise ValueError(f"Final ZIP digest mismatch: {name}")
        sha256 = digest(pending.read_bytes())
        pending.rename(destination)
        destination.with_suffix(".zip.sha256").write_text(
            f"{sha256}  {destination.name}\n", encoding="ascii"
        )
        print(json.dumps({"archive": str(destination), "sha256": sha256, "members": len(payload)}))
    finally:
        pending.unlink(missing_ok=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--version", required=True)
    args = parser.parse_args()
    build(args.output.resolve(), args.version)
