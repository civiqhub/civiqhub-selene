#!/usr/bin/env bash
# Copyright 2026 CiviqHub SAS
# SPDX-License-Identifier: Apache-2.0
#
# Build the selene-mcp image of this commit and describe it, from the root of the
# repository:
#
#   services/mcp/image/build.sh [TAG]          (default tag: selene-mcp:candidate)
#
# 1. Build the engine wheel and the selene-mcp wheel of this commit into dist/mcp/.
# 2. Download the locked runtime wheels into dist/mcp/wheelhouse/, checked by their hashes.
# 3. Build the image offline from these files (services/mcp/Dockerfile).
# 4. Save the image as an OCI archive, dist/mcp/selene-mcp.oci.tar, and check that its
#    index is the image that was built: the publication pushes this archive, so the digest
#    it publishes is the digest the tests ran.
# 5. Write dist/mcp/image-metadata.json: commit, versions, wheel hashes, digests.
#
# It needs the containerd image store of Docker (the default since Docker 29), where the
# identifier of a built image is the digest of its index.
set -euo pipefail

tag="${1:-selene-mcp:candidate}"
root="$(git rev-parse --show-toplevel)"
cd "$root"

if [ -d dist/mcp ]; then
  find dist/mcp -mindepth 1 -delete
fi
mkdir -p dist/mcp/wheelhouse

python -m build --wheel --outdir dist/mcp . >/dev/null
python -m build --wheel --outdir dist/mcp services/mcp >/dev/null
python -m pip download --quiet --no-deps --require-hashes --only-binary=:all: \
  --implementation cp --python-version 3.13 --abi cp313 --abi abi3 --abi none \
  --platform manylinux_2_28_x86_64 --platform manylinux_2_17_x86_64 \
  --platform manylinux2014_x86_64 --platform linux_x86_64 --platform any \
  --dest dist/mcp/wheelhouse -r services/mcp/requirements.lock

engine_wheel="$(ls dist/mcp/civiqhub_selene-*.whl)"
server_wheel="$(ls dist/mcp/selene_mcp-*.whl)"
engine_version="$(basename "$engine_wheel" | cut -d- -f2)"
server_version="$(basename "$server_wheel" | cut -d- -f2)"
engine_sha256="$(sha256sum "$engine_wheel" | cut -d' ' -f1)"
server_sha256="$(sha256sum "$server_wheel" | cut -d' ' -f1)"
commit="$(git rev-parse HEAD)"

docker build \
  --file services/mcp/Dockerfile \
  --tag "$tag" \
  --build-arg "ENGINE_VERSION=${engine_version}" \
  --build-arg "ENGINE_WHEEL_SHA256=${engine_sha256}" \
  --build-arg "SERVER_VERSION=${server_version}" \
  --build-arg "SERVER_WHEEL_SHA256=${server_sha256}" \
  --build-arg "COMMIT=${commit}" \
  .

image_id="$(docker image inspect --format '{{.Id}}' "$tag")"
docker save --output dist/mcp/selene-mcp.oci.tar "$tag"
python - "$tag" "$image_id" "$commit" "$engine_version" "$engine_sha256" "$server_version" \
  "$server_sha256" > dist/mcp/image-metadata.json <<'PYTHON'
import hashlib
import json
import sys
import tarfile

tag, image_id, commit, engine, engine_sha, server, server_sha = sys.argv[1:]
archive = "dist/mcp/selene-mcp.oci.tar"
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
    "engine": {"version": engine, "wheel_sha256": engine_sha},
    "server": {"version": server, "wheel_sha256": server_sha},
}, indent=2))
PYTHON
cat dist/mcp/image-metadata.json
