#!/usr/bin/env bash
# Copyright 2026 CiviqHub SAS
# SPDX-License-Identifier: Apache-2.0
#
# Build the selene-bench image of this commit and save it as an OCI archive, from the root of
# the repository:
#
#   bench/image/build.sh [tag]
#
# Writes dist/bench/selene-bench.oci.tar and dist/bench/image-metadata.json, and checks that
# the index of the archive is exactly the built image: the digest the CI tests is the digest
# the publication pushes, nothing is rebuilt.
set -euo pipefail

tag="${1:-selene-bench:candidate}"
cd "$(git rev-parse --show-toplevel)"
mkdir -p dist/bench
commit="$(git rev-parse HEAD)"

docker build --file bench/Dockerfile --tag "$tag" --build-arg "COMMIT=${commit}" bench

image_id="$(docker image inspect --format '{{.Id}}' "$tag")"
docker save --output dist/bench/selene-bench.oci.tar "$tag"
python3 - "$tag" "$image_id" "$commit" > dist/bench/image-metadata.json <<'PYTHON'
import hashlib
import json
import sys
import tarfile

tag, image_id, commit = sys.argv[1:]
archive = "dist/bench/selene-bench.oci.tar"
with tarfile.open(archive) as oci:
    index = json.load(oci.extractfile("index.json"))
digests = [entry["digest"] for entry in index["manifests"]]
if digests != [image_id]:
    sys.exit(f"the OCI archive holds {digests}, not the built image {image_id}")
with open(archive, "rb") as data:
    archive_sha = hashlib.file_digest(data, "sha256").hexdigest()
print(json.dumps({
    "tag": tag,
    "image_digest": image_id,
    "archive": {"path": archive, "sha256": archive_sha},
    "commit": commit,
}, indent=2))
PYTHON
cat dist/bench/image-metadata.json
