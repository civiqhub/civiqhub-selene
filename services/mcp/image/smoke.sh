#!/usr/bin/env bash
# Copyright 2026 CiviqHub SAS
# SPDX-License-Identifier: Apache-2.0
#
# Smoke test of a built selene-mcp image, run as a deployment behind a proxy runs it:
# non-root, read-only root file system, every capability dropped, a bearer token, a public
# host name and a read-only directory of synthetic data. TEST ONLY data and token.
#
#   services/mcp/image/smoke.sh selene-mcp:candidate
#
# Without a container runtime, SELENE_MCP_SMOKE_URL=http://127.0.0.1:PORT runs the HTTP
# checks against a server started by hand with the same token, host and data.
set -euo pipefail

image="${1:-selene-mcp:candidate}"
token="smoke-token-0123456789abcdef"
host="selene-mcp.example.test"
port=18765
data="$(mktemp -d)"
chmod 755 "$data"
printf 'id,label,against,neutral,for\nq1,Smoke item,1,2,9\n' > "$data/smoke.csv"
chmod 644 "$data/smoke.csv"

name=""
if [ -z "${SELENE_MCP_SMOKE_URL:-}" ]; then
  name="selene-mcp-smoke-$$"
  docker run --detach --name "$name" --read-only --tmpfs /tmp:rw,noexec,nosuid,size=16m \
    --cap-drop ALL --security-opt no-new-privileges --pids-limit 64 --memory 512m \
    --publish "127.0.0.1:${port}:8765" \
    --env "SELENE_MCP_TOKEN=${token}" --env "SELENE_MCP_ALLOWED_HOSTS=${host}" \
    --env SELENE_MCP_DATA_DIR=/data --volume "${data}:/data:ro" \
    "$image" > /dev/null
  trap 'docker logs "$name" || true; docker rm --force "$name" > /dev/null; rm -rf "$data"' EXIT
  url="http://127.0.0.1:${port}"
else
  trap 'rm -rf "$data"' EXIT
  url="$SELENE_MCP_SMOKE_URL"
fi

for _ in $(seq 1 60); do
  if curl --silent --fail "$url/healthz" > /dev/null; then break; fi
  sleep 1
done
curl --silent --fail "$url/healthz"
echo

rpc() {
  # rpc HOST [SESSION] BODY: POST one JSON-RPC message to /mcp with the token.
  local rpc_host="$1" session="$2" body="$3"
  shift 3
  local headers=(--header "Host: ${rpc_host}" --header "Authorization: Bearer ${token}"
    --header 'Content-Type: application/json'
    --header 'Accept: application/json, text/event-stream')
  if [ -n "$session" ]; then headers+=(--header "mcp-session-id: ${session}"); fi
  curl --silent "${headers[@]}" --data "$body" "$@" "$url/mcp"
}

status="$(curl --silent --output /dev/null --write-out '%{http_code}' --header "Host: ${host}" \
  --header 'Content-Type: application/json' --data '{}' "$url/mcp")"
[ "$status" = "401" ] || { echo "without the token: $status, expected 401" >&2; exit 1; }

initialize='{"jsonrpc":"2.0","id":1,"method":"initialize","params":{"protocolVersion":"2025-06-18","capabilities":{},"clientInfo":{"name":"smoke","version":"0"}}}'
status="$(rpc evil.example.test "" "$initialize" --output /dev/null --write-out '%{http_code}')"
[ "$status" = "421" ] || { echo "with a foreign host: $status, expected 421" >&2; exit 1; }

answer="$(mktemp)"
rpc "$host" "" "$initialize" --dump-header "$answer.headers" --output "$answer" --fail
grep -q '"serverInfo"' "$answer"
session="$(grep -i '^mcp-session-id:' "$answer.headers" | cut -d' ' -f2 | tr -d '\r')"
[ -n "$session" ] || { echo "no session after initialize" >&2; exit 1; }
rpc "$host" "$session" '{"jsonrpc":"2.0","method":"notifications/initialized"}' --fail --output /dev/null
rpc "$host" "$session" '{"jsonrpc":"2.0","id":2,"method":"tools/list"}' --fail > "$answer"
for tool in describe_pipeline list_datasets get_verdicts get_item place_histograms; do
  grep -q "\"name\":\"${tool}\"" "$answer" || { echo "tool ${tool} is missing" >&2; exit 1; }
done
rpc "$host" "$session" '{"jsonrpc":"2.0","id":3,"method":"tools/call","params":{"name":"get_verdicts","arguments":{"dataset":"smoke"}}}' --fail > "$answer"
grep -q 'q1' "$answer" || { echo "the mounted dataset is not served" >&2; cat "$answer" >&2; exit 1; }
rm -f "$answer" "$answer.headers"

if [ -n "$name" ]; then
  [ "$(docker exec "$name" id -u)" = "10001" ]
  if docker exec "$name" sh -c 'touch /opt/selene/x' 2> /dev/null; then
    echo "the root file system is writable" >&2; exit 1
  fi
  if docker logs "$name" 2>&1 | grep -q "$token"; then
    echo "the token is in the logs" >&2; exit 1
  fi
  # A token too short stops the server at start, with exit code 2.
  set +e
  docker run --rm --read-only --cap-drop ALL --env SELENE_MCP_TOKEN=short "$image" > /dev/null 2>&1
  code=$?
  set -e
  [ "$code" = "2" ] || { echo "a short token exited with $code, expected 2" >&2; exit 1; }
fi
echo "smoke test passed"
