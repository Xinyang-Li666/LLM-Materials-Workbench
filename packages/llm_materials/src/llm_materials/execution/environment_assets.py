"""Read-only container drift checks; no scheduler calls or MD execution."""

import json
import shlex
from pathlib import Path
from uuid import uuid4

from filelock import FileLock

ASSET_PROBE = r"""
import hashlib, json, os, sys
from pathlib import Path

def fingerprint(path):
    resolved = path.resolve()
    value = resolved.stat()
    if not resolved.is_file():
        raise OSError("not a file")
    return [str(resolved), value.st_dev, value.st_ino, value.st_size,
            value.st_mtime_ns, value.st_ctime_ns]

try:
    payload = json.loads(sys.argv[1])
    path = Path(os.environ[payload["image_variable"]])
    before = fingerprint(path)
    cached = payload["cached"]
    reuse = cached.get("fingerprint") == before and cached.get("digest") == payload["expected"]
    digest = cached.get("digest") if reuse else None
    if not reuse:
        hasher = hashlib.sha256()
        with path.open("rb") as stream:
            for chunk in iter(lambda: stream.read(1024 * 1024), b""):
                hasher.update(chunk)
        digest = hasher.hexdigest()
    if fingerprint(path) != before:
        raise OSError("asset changed during observation")
    result = {"status": "unchanged" if digest == payload["expected"] else "changed",
              "hashed": not reuse, "cache": {"fingerprint": before, "digest": digest}}
except (OSError, KeyError, ValueError, TypeError):
    result = {"status": "unavailable"}
print(json.dumps(result))
"""


def check_container_assets(*, launcher, observed, cache_path: Path, run_command) -> dict:
    """Compare actual files with the existing receipt; never establish a new trusted digest."""
    if not observed.container_image_digest or not observed.launcher_environment_hash:
        return {"status": "unavailable", "reason": "asset_identity_missing"}
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    with FileLock(str(cache_path.with_suffix(".lock")), timeout=10):
        try:
            cached = json.loads(cache_path.read_text(encoding="utf-8"))
            if not isinstance(cached, dict):
                cached = {}
        except (OSError, ValueError):
            cached = {}
        payload = json.dumps(
            {
                "image_variable": launcher.image_env_var,
                "expected": observed.container_image_digest,
                "cached": cached,
            }
        )
        script_path = shlex.quote(launcher.environment_script)
        # Hash before sourcing: a changed script must never execute as part of a drift check.
        script = (
            "set -e -o pipefail; "
            f"actual=$(sha256sum {script_path} | cut -d ' ' -f1); "
            f'if [ "$actual" != {shlex.quote(observed.launcher_environment_hash)} ]; then '
            'printf \'%s\\n\' \'{"status":"changed","reason":"launcher_changed"}\'; '
            "exit 0; fi; "
            f"source {script_path} >/dev/null 2>&1; "
            f"test \"$(sha256sum {script_path} | cut -d ' ' -f1)\" = "
            f"{shlex.quote(observed.launcher_environment_hash)}; "
            f"export {launcher.image_env_var}; "
            f"python3 -c {shlex.quote(ASSET_PROBE)} {shlex.quote(payload)}"
        )
        try:
            code, output = run_command("bash -c " + shlex.quote(script))
            result = json.loads(output) if code == 0 else {"status": "unavailable"}
            if not isinstance(result, dict) or result.get("status") not in {
                "unchanged",
                "changed",
                "unavailable",
            }:
                return {"status": "unavailable", "reason": "invalid_asset_observation"}
        except Exception:
            # Do not echo remote stderr or exception strings: site scripts may contain secrets.
            return {"status": "unavailable", "reason": "asset_observation_failed"}
        if result["status"] == "unchanged":
            new_cache = result.get("cache")
            if (
                not isinstance(new_cache, dict)
                or new_cache.get("digest") != observed.container_image_digest
            ):
                return {"status": "unavailable", "reason": "invalid_asset_observation"}
            temporary = cache_path.with_name(f".{cache_path.name}.{uuid4().hex}.tmp")
            try:
                temporary.write_text(json.dumps(new_cache), encoding="utf-8")
                temporary.replace(cache_path)
            finally:
                temporary.unlink(missing_ok=True)
        return {key: value for key, value in result.items() if key != "cache"}
