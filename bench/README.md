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
                       GET /api/v1/query                     --> /api/snapshot (JSON)
                       GET /api/v1/query_range (graphs)
```

- `checks.py`: the queries (`QUERIES`) and the checks drawn from them, pure.
- `anatomy.py`: the audit of the algorithm, pure: the instant queries (`ANATOMY_QUERIES`) and
  the range queries of the graphs (`RANGES`) over the `selene_compute_*` metrics the service
  draws from the progress of the engine (`services/api/README.md`, *Anatomy of the
  computations*).
- `prometheus.py`: an instant and range query client, standard library only, TLS always
  verified, the password read from its file at each request.
- `snapshot.py`: one refresh; `app.py`: Starlette, the poller, the stream, security headers.
- `static/`: the page, built with `textContent` only, no external resource.

| Check | What it says |
| --- | --- |
| SB-V1 to SB-V4 | Service scraped, ready, token usable, certificate reloads |
| SB-C1 to SB-C3 | Contract v1 and reference results from the active probe, probe freshness |
| SB-H1 to SB-H4 | Failed computations (1 h), memory, restarts (24 h), acceptance Job |
| SB-P1, SB-P2 | Versions served, service and probe on the same digest |
| SB-R1 | Digests across environments (promotion pending or not) |

## The views

One environment at a time: the switcher (dev, staging, and prod once it is configured) changes
the whole page, and the address keeps the choice (`#env=cluster/namespace&view=...`).

| View | What it shows |
| --- | --- |
| Overview | The checks above, the pipeline, the running images, the checks across environments |
| Flow | Computations running and slots; accepted, waiting (refused busy: there is no queue), delivered and failed by reason, over 5 min, 1 h, 24 h; typical duration; graphs over 6 h |
| Anatomy | The stage the running computation is in, its shape (Q, L), sizes, start and iteration; the median and p95 of each stage (initialization, spectral embedding and its cache, spectral k-means, EM iteration, finish, whole run), with the Python function and its expected cost; iterations per second |
| Configurations | Iteration time by model, class of shape and class of size; starts, convergence and iterations per start; inner loops; limits of the worker and resources of its pod; the letters of the costs |

A service whose image predates the progress pipe shows a note instead of an empty anatomy.
When the range queries are not served (route `query_range` of Paris), the graphs say so and
every other figure still shows.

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
