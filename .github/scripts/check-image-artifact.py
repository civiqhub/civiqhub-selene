# Copyright 2026 CiviqHub SAS
# SPDX-License-Identifier: Apache-2.0

"""Check that the image artifact of a ci run is the tested image of one commit.

Usage::

    python .github/scripts/check-image-artifact.py dist --commit <sha> [--github-output FILE]

The directory holds what the ``image`` job of the CI uploads: ``image-metadata.json``,
written by ``services/api/image/build.sh``, the OCI archive and its SBOM. The check fails
unless the metadata names this commit, the archive has the hash the metadata records, and
the index of the archive is exactly the image digest. Every value it passes on has a closed
form, so that the publication and the event it sends never carry text of another shape.
"""

import argparse
import hashlib
import json
import pathlib
import re
import sys
import tarfile

__all__ = ["ArtifactError", "check"]

_SHA256 = re.compile(r"sha256:[0-9a-f]{64}")
_HEX64 = re.compile(r"[0-9a-f]{64}")
_COMMIT = re.compile(r"[0-9a-f]{40}")
_VERSION = re.compile(r"[0-9A-Za-z][0-9A-Za-z.+-]{0,63}")


class ArtifactError(ValueError):
    """The artifact is not the tested image of the commit."""


def _field(metadata: dict[str, object], *path: str) -> object:
    value: object = metadata
    for key in path:
        if not isinstance(value, dict) or key not in value:
            raise ArtifactError(f"image-metadata.json has no {'.'.join(path)}")
        value = value[key]
    return value


def _text(metadata: dict[str, object], pattern: re.Pattern[str], *path: str) -> str:
    value = _field(metadata, *path)
    if not isinstance(value, str) or pattern.fullmatch(value) is None:
        raise ArtifactError(f"image-metadata.json has a malformed {'.'.join(path)}")
    return value


def check(directory: pathlib.Path, commit: str) -> dict[str, str]:
    """Return the digest and the versions of the image, or raise ``ArtifactError``."""
    if _COMMIT.fullmatch(commit) is None:
        raise ArtifactError("the commit is 40 lowercase hexadecimal characters")
    try:
        metadata = json.loads((directory / "image-metadata.json").read_text(encoding="utf-8"))
    except (OSError, ValueError) as error:
        raise ArtifactError(f"image-metadata.json is unreadable: {error}") from None
    if not isinstance(metadata, dict):
        raise ArtifactError("image-metadata.json is not an object")

    if _text(metadata, _COMMIT, "commit") != commit:
        raise ArtifactError("the artifact was built from another commit")
    digest = _text(metadata, _SHA256, "image_digest")
    archive_sha = _text(metadata, _HEX64, "archive", "sha256")

    archive = directory / "selene-image.oci.tar"
    sbom = directory / "selene-image.cdx.json"
    if not archive.is_file():
        raise ArtifactError("the OCI archive is missing")
    if not sbom.is_file():
        raise ArtifactError("the SBOM is missing")
    with archive.open("rb") as data:
        if hashlib.file_digest(data, "sha256").hexdigest() != archive_sha:
            raise ArtifactError("the OCI archive is not the one the metadata describes")
    try:
        with tarfile.open(archive) as oci:
            member = oci.extractfile("index.json")
            if member is None:
                raise ArtifactError("the OCI archive has no index.json")
            index = json.load(member)
    except (tarfile.TarError, KeyError, ValueError) as error:
        raise ArtifactError(f"the OCI archive is unreadable: {error}") from None
    manifests = index.get("manifests") if isinstance(index, dict) else None
    digests = [entry.get("digest") for entry in manifests or [] if isinstance(entry, dict)]
    if digests != [digest]:
        raise ArtifactError("the OCI archive does not hold exactly the tested image")

    return {
        "digest": digest,
        "contract": _text(metadata, _VERSION, "contract", "version"),
        "service": _text(metadata, _VERSION, "service", "version"),
        "engine": _text(metadata, _VERSION, "engine", "version"),
        "engine-wheel-sha256": _text(metadata, _HEX64, "engine", "wheel_sha256"),
    }


def main(argv: list[str]) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("directory", type=pathlib.Path)
    parser.add_argument("--commit", required=True)
    parser.add_argument("--github-output", type=pathlib.Path)
    arguments = parser.parse_args(argv)
    try:
        values = check(arguments.directory, arguments.commit)
    except ArtifactError as error:
        print(f"::error::{error}")
        return 1
    if arguments.github_output is not None:
        with arguments.github_output.open("a", encoding="utf-8") as output:
            for key, value in values.items():
                output.write(f"{key}={value}\n")
    print(f"The artifact is the tested image {values['digest']} of {arguments.commit}.")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
