# selene-bench

The live audit of the deployed SELENE services (SBN-3). It reads **only** the central
Prometheus, with a read-only credential, and shows, environment by environment, whether the
service answers, honours contract v1 and still computes the reference results, and how its
pipeline behaves. It holds no job, no input, no result and no identity.

It runs on `tools-mks`, behind Pomerium (group `selene-bench-access`), at
`https://selene-bench.civiqhub.com`, reachable only through NetBird. Its deployment lives in
`civiqhub-infra` (`k8s/clusters/tools/apps/selene-bench`).

## How it works

```
Prometheus (Paris) <-- one poller, every 30 s --> snapshot --> /api/stream (SSE) --> browsers
                       GET /api/v1/query only                --> /api/snapshot (JSON)
```

- `checks.py`: the queries (`QUERIES`) and the checks drawn from them, pure.
- `prometheus.py`: an instant-query client, standard library only, TLS always verified, the
  password read from its file at each request.
- `snapshot.py`: one refresh; `app.py`: Starlette, the poller, the stream, security headers.
- `static/`: the page, built with `textContent` only, no external resource.

| Check | What it says |
| --- | --- |
| SB-V1 to SB-V4 | Service scraped, ready, token usable, certificate reloads |
| SB-C1 to SB-C3 | Contract v1 and reference results from the active probe, probe freshness |
| SB-H1 to SB-H4 | Failed computations (1 h), memory, restarts (24 h), acceptance Job |
| SB-P1, SB-P2 | Versions served, service and probe on the same digest |
| SB-R1 | Digests across environments (promotion pending or not) |

## Configuration

Only `SELENE_BENCH_*` variables; any other one with this prefix is refused.

| Variable | Default | Meaning |
| --- | --- | --- |
| `PROMETHEUS_URL` | required | `https://…` (a `http://127.0.0.1` URL for tests only) |
| `PROMETHEUS_USER`, `PROMETHEUS_PASSWORD_FILE` | none | Basic auth, both or neither |
| `PROMETHEUS_CA_FILE` | system | CA bundle of the internal PKI |
| `ENVIRONMENTS` | required | `cluster/selene-ns=name,…` |
| `REFRESH_SECONDS` | 30 | 5 to 3600 |
| `TIMEOUT_SECONDS` | 10 | 1 to 60 |
| `HOST`, `PORT` | `0.0.0.0`, 8080 | |

## Develop

```bash
python -m pip install --require-hashes --no-deps -r bench/requirements.lock
python -m pip install --group bench/pyproject.toml:test
cd bench && pytest
bench/image/build.sh && bench/image/smoke.sh   # needs Docker
```

The image is private: `publish-image.yml` stops before pushing it while the package
`civiqhub-selene-bench` is not private.
