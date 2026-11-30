#!/usr/bin/env bash
# Copyright 2026 CiviqHub SAS
# SPDX-License-Identifier: Apache-2.0
#
# Smoke test of a built selene-bench image, as tools-mks runs it: non-root, read-only root,
# no capability, no secret. Prometheus is unreachable on purpose: the bench must still
# start, serve its UI with its security headers, and say "unreachable" rather than "pass".
#
#   bench/image/smoke.sh selene-bench:candidate
set -euo pipefail

image="${1:-selene-bench:candidate}"
name="selene-bench-smoke-$$"
docker run --detach --name "$name" --read-only --user 10001:10001 --cap-drop ALL \
  --security-opt no-new-privileges --network bridge --publish 127.0.0.1:18080:8080 \
  --env SELENE_BENCH_PROMETHEUS_URL=https://prometheus-query.invalid \
  --env SELENE_BENCH_ENVIRONMENTS=nonprod-mks/selene-dev=dev \
  --env SELENE_BENCH_TIMEOUT_SECONDS=2 \
  "$image" > /dev/null
trap 'docker logs "$name" || true; docker rm --force "$name" > /dev/null' EXIT

for _ in $(seq 1 120); do
  if curl --silent --fail http://127.0.0.1:18080/readyz > /dev/null; then break; fi
  sleep 1
done
curl --silent --fail http://127.0.0.1:18080/healthz
snapshot="$(curl --silent --fail http://127.0.0.1:18080/api/snapshot)"
python3 - "$snapshot" <<'PYTHON'
import json, sys
snapshot = json.loads(sys.argv[1])
assert snapshot["prometheus"] == "unreachable", snapshot["prometheus"]
assert snapshot["status"] == "unknown", snapshot["status"]
PYTHON
headers="$(curl --silent --fail --dump-header - --output /dev/null http://127.0.0.1:18080/)"
grep -qi "^content-security-policy: default-src 'none'" <<< "$headers"
[ "$(docker exec "$name" id -u)" = "10001" ]
echo "smoke test passed"
