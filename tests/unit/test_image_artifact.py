# Copyright 2026 CiviqHub SAS
# SPDX-License-Identifier: Apache-2.0

"""The check that the publication runs before it pushes an image.

These tests cover ``.github/scripts/check-image-artifact.py`` on small artifacts written
here: the publication pushes only the tested image of the commit it was triggered for.
"""

import hashlib
import importlib.util
import io
import json
import sys
import tarfile
from collections.abc import Callable
from pathlib import Path
from types import ModuleType
from typing import Any

import pytest

ROOT = Path(__file__).resolve().parents[2]
SCRIPT = ROOT / ".github" / "scripts" / "check-image-artifact.py"

# The source distribution ships the tests without the scripts of the CI.
pytestmark = pytest.mark.skipif(not SCRIPT.is_file(), reason="this checkout has no CI scripts")

COMMIT = "0123456789abcdef0123456789abcdef01234567"
DIGEST = "sha256:" + "a" * 64


def _load() -> ModuleType:
    spec = importlib.util.spec_from_file_location("check_image_artifact", SCRIPT)
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    try:
        spec.loader.exec_module(module)
    finally:
        del sys.modules[spec.name]
    return module


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _write(
    directory: Path,
    *,
    index_digests: list[str] | None = None,
    edit: Callable[[dict[str, Any]], None] | None = None,
) -> None:
    archive = directory / "selene-image.oci.tar"
    index = {
        "schemaVersion": 2,
        "manifests": [
            {"digest": d} for d in ([DIGEST] if index_digests is None else index_digests)
        ],
    }
    payload = json.dumps(index).encode()
    with tarfile.open(archive, "w") as oci:
        info = tarfile.TarInfo("index.json")
        info.size = len(payload)
        oci.addfile(info, io.BytesIO(payload))
    (directory / "selene-image.cdx.json").write_text("{}", encoding="utf-8")
    metadata: dict[str, Any] = {
        "tag": "selene-api:candidate",
        "image_digest": DIGEST,
        "archive": {"path": "dist/selene-image.oci.tar", "sha256": _sha256(archive)},
        "commit": COMMIT,
        "engine": {"version": "0.4.0.dev0", "wheel_sha256": "b" * 64},
        "service": {"version": "0.3.0", "wheel_sha256": "c" * 64},
        "contract": {"version": "1.2.0"},
        "python_image": None,
    }
    if edit is not None:
        edit(metadata)
    (directory / "image-metadata.json").write_text(json.dumps(metadata), encoding="utf-8")


def test_the_tested_image_of_the_commit_passes(tmp_path: Path) -> None:
    _write(tmp_path)
    assert _load().check(tmp_path, COMMIT) == {
        "digest": DIGEST,
        "contract": "1.2.0",
        "service": "0.3.0",
        "engine": "0.4.0.dev0",
        "engine-wheel-sha256": "b" * 64,
    }


def test_the_outputs_are_written_for_the_next_steps(tmp_path: Path) -> None:
    _write(tmp_path)
    output = tmp_path / "output"
    assert _load().main([str(tmp_path), "--commit", COMMIT, "--github-output", str(output)]) == 0
    assert f"digest={DIGEST}\n" in output.read_text(encoding="utf-8")


def test_an_image_of_another_commit_is_refused(tmp_path: Path) -> None:
    _write(tmp_path)
    module = _load()
    with pytest.raises(module.ArtifactError, match="another commit"):
        module.check(tmp_path, "f" * 40)


def test_an_archive_that_changed_is_refused(tmp_path: Path) -> None:
    _write(tmp_path)
    with (tmp_path / "selene-image.oci.tar").open("ab") as archive:
        archive.write(b"\0" * 512)
    module = _load()
    with pytest.raises(module.ArtifactError, match="not the one the metadata describes"):
        module.check(tmp_path, COMMIT)


@pytest.mark.parametrize("digests", [["sha256:" + "d" * 64], [DIGEST, "sha256:" + "d" * 64], []])
def test_an_archive_with_another_index_is_refused(tmp_path: Path, digests: list[str]) -> None:
    _write(tmp_path, index_digests=digests)
    module = _load()
    with pytest.raises(module.ArtifactError, match="exactly the tested image"):
        module.check(tmp_path, COMMIT)


def test_a_missing_sbom_is_refused(tmp_path: Path) -> None:
    _write(tmp_path)
    (tmp_path / "selene-image.cdx.json").unlink()
    module = _load()
    with pytest.raises(module.ArtifactError, match="SBOM"):
        module.check(tmp_path, COMMIT)


@pytest.mark.parametrize(
    ("path", "value"),
    [
        (("contract", "version"), "1.2.0\nINJECTED=1"),
        (("service", "version"), "$(id)"),
        (("engine", "wheel_sha256"), "B" * 64),
        (("image_digest",), "sha256:short"),
    ],
)
def test_a_value_of_another_shape_is_refused(
    tmp_path: Path, path: tuple[str, ...], value: str
) -> None:
    def edit(metadata: dict[str, Any]) -> None:
        target = metadata
        for key in path[:-1]:
            target = target[key]
        target[path[-1]] = value

    _write(tmp_path, edit=edit)
    module = _load()
    with pytest.raises(module.ArtifactError, match="malformed"):
        module.check(tmp_path, COMMIT)


def test_a_malformed_commit_argument_is_refused(tmp_path: Path) -> None:
    _write(tmp_path)
    module = _load()
    with pytest.raises(module.ArtifactError, match="40 lowercase"):
        module.check(tmp_path, COMMIT.upper())
