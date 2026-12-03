# SELENE service: contract v1

The SELENE service runs computations of the engine `civiqhub-selene` for a trusted
backend, inside a private network. It keeps no durable state: a job and its result live
in memory for a bounded time and are lost when the service restarts. The backend owns
durable tracking, retries and publication (TechADR-061).

The normative contract is [`openapi.yaml`](openapi.yaml). This page explains it, fixes
the compatibility policy, and gives the interfaces that the CI, the image and the
deployments rely on. Everything here uses synthetic data only.

## Versions

Four versions move separately:

| Version | Where it lives | Changes when |
| --- | --- | --- |
| Contract | `info.version` of `openapi.yaml`, `1.4.0`; the path prefix `/v1` is its major | the HTTP contract changes |
| Service | `version` of [`pyproject.toml`](pyproject.toml) (`selene-api`) | the server changes, for example a compatible fix |
| Engine | `civiqhub_selene.__version__`, and the SHA-256 of the wheel the image installs | the scientific package changes |
| Image | the digest of `ghcr.io/civiqhub/civiqhub-selene` | any of the above, or a dependency, changes |

A compatible fix of the server changes the service version and the image digest, not the
engine: it does not need a release of `civiqhub-selene` on PyPI. Each job reports the
service, contract and engine versions that handled it; `GET /v1/service` adds the wheel
hash, the commit and the deployment label. An image cannot know its own digest: the
deployment proof reads it from the running pod and compares it with the published one.

## Compatibility policy of /v1

- **Additive only.** Under `/v1`, a change may add an optional request field, a
  response field, an operation, a job kind or a payload schema version, an error code,
  or relax a request limit. It never removes or renames a field, never changes the
  meaning of a value, a status code or a job state, and never makes an optional request
  field required.
- **Strict requests, tolerant clients.** The server refuses a request field it does not
  know (`422 invalid_request`). A client ignores a response field it does not know, and
  decides on the status code and the `retryable` flag rather than on an error code it
  does not know.
- **Closed states.** A job is `running`, `succeeded` or `failed`; no state is added
  under `/v1`.
- **Payload schemas.** The envelope (submit, follow, read, errors, versions) does not
  depend on the computation. Each computation is a `kind` with integer
  `schema_version`s; a new incompatible payload is a new `schema_version` served next to
  the old one, not a change of the old one.
- **Breaking changes** open `/v2`, served next to `/v1` during a coexistence window
  announced in the changelog. `/v1` is not changed silently.
- **Proof.** The CI runs the contract client and the fixtures of the approved base
  branch against the new server: a new server that breaks a previous consumer fails,
  whatever its own tests say.

## The job envelope

```
POST   /v1/jobs            submit       202 running job | 200 replay | 409 | 422 | 503 busy
GET    /v1/jobs/{job_id}   follow/read  200 job | 404 job_not_found
DELETE /v1/jobs/{job_id}   forget/stop  204 | 404 job_not_found
GET    /v1/service         versions, kinds, limits, capacity
GET    /healthz            liveness, no token
GET    /readyz             readiness, no token
```

- **Fast acceptance.** `POST /v1/jobs` validates the envelope, the payload schema, the
  sizes and the budget, then starts the computation in a separate process and answers
  at once with a `running` job and a `Location` header.
- **One computation at a time.** There is no queue: a new submission while the slot is
  taken gets `503 busy` with `Retry-After`. `GET` keeps answering during a computation.
- **Submission key.** The caller chooses a `submission_key`; the service binds it to the
  content of the first submission that used it, while that job is retained. The same
  key with the same content returns the same job (`200`), even while busy; the same key
  with other content is `409 submission_conflict`. Checks run in this order:
  authentication, media type, size, JSON, kind and schema version, schema, semantics,
  key, capacity.
- **Content fingerprint.** `content_fingerprint` is `sha256:` and the SHA-256 of the
  canonical JSON (sorted keys, no spaces, UTF-8) of the kind, the schema version and the
  payload with every parameter at its effective value, the votes sorted by cell, the
  listed cells sorted, the scales of schema 2 in the order of their first item, and the
  tolerance written as a number with a fraction (`0` and `0.0` are the same content). The key and `caller_reference` are not content. The service
  computes it; the caller stores it.
- **Volatile memory.** A finished job is kept until `expires_at` (at most
  `result_ttl_seconds`), or less when `max_retained_jobs` is reached (the oldest finished
  job goes first), or until a restart. After that, `GET` answers `404 job_not_found`
  whatever the cause, and the key is free again. The service does not promise
  exactly-once execution nor a durable result: the backend decides to resubmit, with the
  same key when it still holds the same input.
- **Caller reference.** `caller_reference` is an opaque text echoed in the job, for
  example the backend job and generation. The service never interprets it: generation
  control stays in the backend.
- **Outcome.** `succeeded` carries `result`, which is either a value or an explained
  absence (`available: false` with `no_votes`, `not_enough_data` or
  `unsupported_input`): an absence is a nominal answer, not an error. `failed` carries
  `error` with `timeout`, `worker_crashed`, `interrupted`, `result_too_large`,
  `engine_error` or `memory_exceeded` (added in 1.1.0), and `retryable`.
- **Errors.** Every error body is `{"error": {"code", "message", "retryable",
  "fields"?}}`. Messages and `fields` never echo a value of the request.

## Kind `coclustering.single`, schema 1

A pseudonymised snapshot of the votes on the current revisions of the items of one
project, and the settings of a latent block model (`LatentBlockModel` of the engine).

- **Identifiers.** `voters` are pseudonyms and `items` are `{id, revision}`, both opaque
  and limited to `[A-Za-z0-9._:-]`: no name, no e-mail address, no database key. Their
  order is the order of the rows and columns, and of every array of the result.
- **Scores.** `votes` holds `[row, column, score]` with a product score from -2 to +2.
  The service maps it explicitly to the engine rank; a client never sends a rank.
- **Three cell states.** A cell is *voted* (in `votes`; a score of 0 is a neutral
  vote), *shown without a vote*, or *not shown* (no information). `exposure` says how
  shown cells are known:
  - `complete`: every item was shown to every voter, so a cell without a vote was shown
    without a vote;
  - `listed`: the voted cells and the cells of `shown_without_vote` were shown, every
    other cell was not;
  - `unknown`: the caller does not know. Schema 1 refuses it (`422
    unsupported_exposure`) rather than invent an exposure. The service never reads the
    absence of a vote as an exposure.
- **Settings and seed.** `parameters` are bounded and default to the engine defaults
  (the contract tests keep them equal); `seed` is required. The same snapshot,
  settings, seed and engine wheel give the same result.
- **Result.** `selene.coclustering.single.result/1`: the provenance of the engine
  (method and version, engine version, effective settings, input fingerprint, seed,
  computation fingerprint) and the value (groups, blocks, memberships, co-cluster
  table, objective, integrated likelihood, history). It holds individual memberships:
  it is for the backend only and is never a view to publish as it is. No uncertainty is
  defined for this method, and none is invented.

## Kind `coclustering.single`, schema 2

The same computation on items that are not all asked on one scale (added in 1.2.0, SEL-8):
a question of yes or no, a question of four answers and a question of five in one
co-clustering. Schema 1 is unchanged and still served; a client that sends schema 1 gets
the same job and the same result as before.

- **Declared scales.** `scales` lists each scale once, `{id, scores}`: an opaque
  identifier and from 2 to 11 integer scores, strictly increasing in the order of
  agreement. Each item names its scale, `{id, revision, scale}`, and each vote
  `[row, column, score]` gives a score of the scale of its item. The service refuses a
  scale that no item uses, two scales with the same identifier or the same scores, an
  item on a scale not declared and a score that is not one of its item's scale (`422
  invalid_request`, with the path of the faulty field). The service lists the scales in
  the order in which the items first use them: two submissions that differ only by the
  order of declaration of their scales have the same `content_fingerprint` and the same
  computation. The identifiers of the scales are content: another identifier gives
  another `content_fingerprint`, and comes back in the result, but it does not change the
  computation, whose input fingerprint and computation fingerprint stay the same.
- **Settings.** The settings of schema 1, and `thresholds`: where the ordinal probit
  cuts the opinion of a co-cluster into the answers of each scale. `axis` is `auto` (the
  axis of levels with one scale, so that one scale is computed exactly as schema 1; the
  unit axis with several, where each scale covers the axis from 0 to 1 in equal shares),
  `levels` or `unit`; `mode` is `fixed` (the regular grid of each scale) or `estimated`
  (the inner thresholds of each scale of four answers or more estimated with the
  co-clusters). Both default to the engine defaults.
- **Budget.** The budget of the computation counts the states of the longest scale.
- **Result.** `selene.coclustering.single.result/2`, always written by scale, even for one
  scale: `scales` (`{id, scores}` in the order of their first item) and `scale_index` (the
  position in `scales` of the scale of each item) take the place of `scores`, and the
  co-cluster table writes `vote_shares_by_scale` (for each group and block, one list of
  shares per scale, as long as that scale), `thresholds` (the grid of each scale) and
  `has_fixed_spread` (co-clusters whose votes are all on scales of two answers: their
  spread is held, not estimated). Each co-cluster keeps one vote rate, one latent mean
  and one latent spread for all its items. A client written for result/1 fails on a
  missing key rather than reads the shares of one scale as another's.

Schema 2 on one scale is the computation of schema 1: the same input fingerprint, the
same computation fingerprint and the same numbers; only the form of the result changes.
The guide [Échelles par proposition](../../docs/scales.md) explains the model and its
readings on the engine side. The page [Service de calcul](../../docs/service.md) writes,
with the symbols and the equations of the mathematical model, how a submission of
`coclustering.single` becomes a computation of the engine, and its result the result of
the contract.

## Kind `regime.histogram`, schema 1

Where the votes on each item stand, from its histogram of votes alone (added in 1.3.0):
the triangle of verdicts of the engine (`VerdictTriangle`, registered as
`ordinal.verdict_triangle`). The kind `coclustering.single` is unchanged.

- **Counts only.** `items` lists each item at one revision, `{id, revision, counts}`,
  where `counts` is the number of votes at the scores -2, -1, 0, +1 and +2, in this
  order. There is no voter and no individual vote: the snapshot is a set of histograms.
  Identifiers are opaque and unique. The service refuses two items with the same
  identifier, an item whose counts add up to more than 2^53 - 1 votes and `kept_samples`
  above `draws` (`422 invalid_request`, with the path of the faulty field), and more
  items than `max_items` (`422 limit_exceeded`). A snapshot without items is an
  explained absence (`no_votes`), not an error.
- **Settings and seed.** `parameters` are bounded and default to the engine defaults
  (the contract tests keep them equal): `debate_threshold` (0.40) and `neutral_band`
  (0.15), the rule that reads a verdict from a place; `certainty` (0.80), from which a
  verdict is called rather than `uncertain`; `min_votes` (0), below which an item is
  `waiting`; `draws` (400, at most 2000), the posterior positions behind the certainty;
  `kept_samples` (48, at most 200), how many of them each item returns. `seed` is
  required. `max_work` does not apply to this kind: `max_items`, `draws` and the timeout
  bound it. The engine names each item `<id>/<revision>` and seeds its draws with the
  seed and that name: the draws of an item do not depend on the other items or on their
  order, and a new revision gets draws of its own.
- **Result.** `selene.regime.histogram.result/1`: the provenance of the engine, as for
  `coclustering.single`, and the value. `items` keeps the order of the submission; each
  gives `id`, `revision`, `votes`, `weights` (`{reject, debate, adopt}`, the exact
  weights of the engine as numbers, summing to one; null without a vote), `verdict`
  (`debate`, `adopt`, `reject` or `indifferent`; null without a vote), `certainty` (the
  share of the draws that agree with the verdict), `probabilities` (the share of the
  draws per verdict), `call` (the verdict when its certainty reaches `certainty`,
  `uncertain` otherwise, `waiting` below `min_votes` or without a vote) and `samples`
  (the first `kept_samples` draws, `[reject, debate, adopt]` rounded to three decimals).
  `summary` counts the items of each call. The same histograms, settings, seed and
  engine wheel give the same result. The posterior draws are floats of the generator of
  the Python standard library: another processor may round them differently, so a
  reference is reproduced within the tolerances of the fixtures.

## Kind `regime.histogram`, schema 2

The same triangle, for items on scales of any number of ordered levels (added in 1.4.0).
Schema 1 is unchanged.

- **Scales.** `scales` declares each scale, `{id, scores}`, with 2 to 11 strictly
  increasing scores; only their order is read, the first being the strongest
  disagreement. `items` lists `{id, revision, scale, counts}`, with one count per score
  of its scale, in the same order. The service also refuses (`422 invalid_request`) two
  scales with the same identifier or the same scores, an item on an undeclared scale,
  counts that are not one per score of the scale, and a declared scale that no item
  uses. The normalised payload lists the scales in the order in which the items first
  use them, so their declared order is not content.
- **Settings, seed and result.** As in schema 1: the same bounded settings, the same
  result `selene.regime.histogram.result/1`. A scale of five levels gives the result of
  schema 1; a scale of two levels stays on the sides of the triangle.

## Fixtures and contract client

[`contract/fixtures/v1`](contract/fixtures/v1) holds TEST ONLY vectors:

- `coclustering-single-1/reference`: twelve invented voters and six items, two planted
  groups and blocks, neutral votes, cells shown without a vote and cells not shown. Its
  `.expected.json` is the result computed locally with the engine. A computation with the
  same engine wheel reproduces it on any machine: the same partition, up to the names of
  groups and blocks (another processor may name them the other way round), and numbers
  within 1e-6 relative or 1e-9 absolute (another processor rounds the last bits
  differently, and iterative fits carry it to about 1e-9). The history of the
  iterations is not promised: another processor may reach the same optimum by another
  path.
- `coclustering-single-1/no-votes`: an explained absence.
- `coclustering-single-1/invalid/*`: each refusal the contract requires, with its status
  and code, and whether the JSON schema alone refuses it.
- `coclustering-single-2/reference`: twelve invented voters and nine items on three
  scales (yes or no, four answers, five scores), two planted groups and blocks, and its
  expected result, reproduced under the same tolerances.
- `coclustering-single-2/invalid/*`: each refusal of a scale, as for schema 1.
- `regime-histogram-1/reference`: seven invented histograms, one per call of the triangle
  of verdicts (with `min_votes` 5, an item of three votes and an item without a vote
  wait), and its expected result, reproduced under the same tolerances;
  `regime-histogram-1/no-items` is its explained absence and
  `regime-histogram-1/invalid/*` each of its refusals.
- `regime-histogram-2/reference`: nine invented histograms on scales of 2, 3, 4, 5, 7 and
  10 levels, every call of the triangle, and its expected result;
  `regime-histogram-2/invalid/*` each refusal of a scale.
- `examples/*`: a job in each state, a job of schema 2 (`job-succeeded-scales`), a job of
  `regime.histogram` (`job-succeeded-regime`) and error bodies.

[`contract/make_fixtures.py`](contract/make_fixtures.py) writes them from the engine and
`openapi.yaml`, without the service; `--check` fails when they are stale. A change of the
engine numbers that moves a reference is a scientific change.

[`contract/selene_contract.py`](contract/selene_contract.py) is the consumer side of the
contract, standard library only. It needs a CA bundle for HTTPS and a token file:

```bash
python services/api/contract/selene_contract.py run --url https://HOST:8443 --ca-file ca.pem --token-file token
python services/api/contract/selene_contract.py check --url https://HOST:8443 --ca-file ca.pem --token-file token
```

`run` submits the reference, follows it, compares it with the local reference and prints
a summary without votes, pseudonyms or memberships; `check` runs the consumer suite of
v1 and exits 0 only if every check passes. When the service advertises schema 2, `check`
also submits the survey of three scales, compares it with its reference and checks each
refusal of a scale; when it advertises `regime.histogram`, `check` also computes its
reference histograms and its explained absence and checks each of its refusals, and
when it advertises its schema 2, the histograms on K levels and their refusals. Both are meant for the synthetic acceptance
test of a deployment as well.

## Run the service locally

From the root of the repository, with Python 3.13, the locked runtime dependencies, the
engine and the service of the same checkout:

```bash
pip install --require-hashes --no-deps -r services/api/requirements.lock
pip install --no-deps -e . -e services/api
pip check
```

Without TLS the service only listens on the loopback interface:

```bash
python -c "import secrets; print(secrets.token_urlsafe(32))" > /tmp/selene-token
SELENE_TOKEN_FILE=/tmp/selene-token SELENE_HOST=127.0.0.1 python -m selene_api
```

Behind a TLS-terminating proxy, HTTP off the loopback interface is allowed only when
`SELENE_TLS_TERMINATED_BY_PROXY=true` and no certificate is set. Never set this variable
on CiviqHub infrastructure. When it is true, the application port is `SELENE_PORT` if
set, otherwise `PORT` if set and valid, otherwise 80. The token may come from
`SELENE_TOKEN` instead of a file:

```bash
SELENE_TLS_TERMINATED_BY_PROXY=true SELENE_TOKEN=test-token-abcdefghijklmnopqrstuvwxyzabcdef SELENE_HOST=0.0.0.0 python -m selene_api
```

In another terminal, one synthetic computation compared with the local reference, then
the consumer suite of v1:

```bash
python services/api/contract/selene_contract.py run --url http://127.0.0.1:8443 --allow-insecure-http --token-file /tmp/selene-token
python services/api/contract/selene_contract.py check --url http://127.0.0.1:8443 --allow-insecure-http --token-file /tmp/selene-token
```

Tests of the contract and of the service, synthetic data only:

```bash
pip install --group services/api/pyproject.toml:test
python services/api/contract/make_fixtures.py --check
pytest services/api/tests
```

The runtime dependencies are locked with their hashes in
[`requirements.lock`](requirements.lock), from [`requirements.in`](requirements.in); the
engine is never resolved from an index for the service.

## Interfaces for the image, the CI and the deployments

The values below are the interface the deployments consume (SWK-11 to SWK-17). Limits are
technical values, measured on the engine and to be confirmed on the real image (SWK-10);
they are not privacy thresholds nor a scientific calibration.

**Process.** One server process (Starlette on Uvicorn, no reload, no HTTP worker
multiplication) started by `python -m selene_api`, configured by `SELENE_*` environment
variables, and by `PORT` only as a fallback for the application port when
`SELENE_TLS_TERMINATED_BY_PROXY=true`. A start-up check runs a computation process once
and compares its engine version before `/readyz` answers 200; if it fails, the process
exits. The server refuses to start (exit status 78) without a valid token
(`SELENE_TOKEN_FILE` or `SELENE_TOKEN`), with an unknown `SELENE_*` variable, and without
TLS unless it is bound to the loopback interface or `SELENE_TLS_TERMINATED_BY_PROXY=true`.
On SIGTERM it stops the running computation and its process group, forgets every job and
exits.

**Inside the server.** Three replaceable layers, each behind a narrow interface:

- HTTP routes and transfer objects (`selene_api.app`, `selene_api.schemas`):
  authentication, limits, validation and errors; no engine class.
- The job manager (`selene_api.jobs`): admission of one computation, states,
  idempotency and bounded retention, over a `Runner` (`selene_api.runner`) that runs one
  computation in a child process, `python -m selene_api.worker`, with one numerical
  thread and its own process group, and ends that group on a timeout, a deletion or a
  shutdown. The child limits its address space, makes no core dump, cannot be traced by
  other processes of the user, and dies with the server (`PR_SET_PDEATHSIG`); the
  start-up check refuses a computation process that runs more than one thread.
- The engine adapters (`selene_api.adapters`), one per `(kind, schema_version)`: they
  validate and normalise a payload in the server process without importing the engine,
  run it in the child process by calling the engine, and map the engine result to the
  contract result. No formula is copied out of the engine.

**Ports.**

| Port | Protocol | Content | Reached by |
| --- | --- | --- | --- |
| 8443 | HTTPS | `/v1/*`, `/healthz`, `/readyz` | the backend of the same environment, its acceptance job, the kubelet probes |
| 9464 | HTTP | `/metrics`, Prometheus text | the metrics collector only |

**Probes.** Liveness `GET /healthz` and readiness `GET /readyz`, HTTPS on 8443, no
token. Neither fails because a computation runs: busy is a metric and a field of
`GET /v1/service`, never a reason to restart.

**Configuration.**

| Variable | Default | Meaning |
| --- | --- | --- |
| `SELENE_TOKEN_FILE` | required unless `SELENE_TOKEN` is set | file of the machine token; one token per line, so that a rotation can list the old and the new; re-read when it changes |
| `SELENE_TOKEN` | unset | a single machine token of the same form as a line of the token file; not re-read; when both are set, this value must be a token of the file, and the file remains the live source |
| `SELENE_TLS_CERT_FILE`, `SELENE_TLS_KEY_FILE` | required off loopback unless `SELENE_TLS_TERMINATED_BY_PROXY=true` | server certificate chain and key (PEM); TLS 1.2 at least; re-read within 5 s when they change, the previous certificate staying if the new files do not load |
| `SELENE_TLS_TERMINATED_BY_PROXY` | unset | exact value `true` lets the service listen on HTTP off the loopback interface when no certificate is set, behind a TLS-terminating proxy. Any other non-empty value is a configuration error. Never set this on CiviqHub infrastructure. When true, the application port is `SELENE_PORT` if set, otherwise `PORT` if set and valid, otherwise 80 |
| `SELENE_HOST` / `SELENE_PORT` / `SELENE_METRICS_PORT` | `0.0.0.0` / `8443` / `9464` | listening addresses of the application (HTTPS, or HTTP when `SELENE_TLS_TERMINATED_BY_PROXY=true`) and of the metrics (HTTP). `PORT` is ignored unless that proxy mode is on |
| `SELENE_ENVIRONMENT` | unset | label reported by `GET /v1/service`, for example `dev` or `staging` |
| `SELENE_JOB_TIMEOUT_SECONDS` | `120` | a computation still running is stopped and fails with `timeout` |
| `SELENE_RESULT_TTL_SECONDS` | `900` | retention of a finished job |
| `SELENE_MAX_RETAINED_JOBS` | `16` | finished jobs kept at most |
| `SELENE_MAX_BODY_BYTES` | `8388608` | largest request body |
| `SELENE_MAX_VOTERS` / `SELENE_MAX_ITEMS` / `SELENE_MAX_CELLS` | `2000` / `500` / `250000` | input size limits |
| `SELENE_MAX_WORK` | `20000000000` | computation budget, see `Limits.max_work`; 250,000 cells at the default settings use 7.2e9 and ran in about 7 s on one thread |
| `SELENE_MAX_RESULT_BYTES` | `16777216` | largest result |
| `SELENE_WORKER_MEMORY_BYTES` | `1073741824` | address-space limit of the computation process; beyond it a job fails with `memory_exceeded` and the pod is spared. Measured: 240,000 cells, 3 x 3, 200 iterations used 207 MiB of address space and 191 MiB resident in 48 s |
| `SELENE_LOG_LEVEL` | `info` | `debug`, `info`, `warning` or `error`; logs are JSON lines on the standard output |
| `SELENE_BUILD_INFO_FILE` | `/app/build-info.json` | commit and engine wheel hash written by the image build |
| `SELENE_SHUTDOWN_GRACE_SECONDS` | `10` | on SIGTERM: `/readyz` answers 503 and new jobs are refused at once, open connections close within this time, then the computation is stopped (SIGTERM, SIGKILL 2 s later) and the process exits |

A computation process also gets a CPU-time limit of `SELENE_JOB_TIMEOUT_SECONDS` + 30 s,
a backstop behind the timeout. The server serves 64 connections at a time; beyond, it
answers 503 at once.

**Certificates.** The server certificate names the service host the backend calls (the
`Service` DNS name) and is signed by the CA the backend and the acceptance job trust.
Python 3.13 clients check RFC 5280 strictly: the certificate carries its authority key
identifier (cert-manager certificates do). The client never turns verification off.

**Metrics.** Prometheus text on `SELENE_METRICS_PORT`, `/metrics`; nothing on the
application port. Labels only take closed values (kind, state, reason, outcome, route
template, method, status): no job, project, voter, key or token. Signals for alerts:

| Signal | Metric | Suggested alert |
| --- | --- | --- |
| Ready | `selene_ready` | 0 for 5 minutes |
| Busy (healthy) | `selene_compute_busy` | 1 for longer than the job timeout means a stuck slot |
| Refused because busy | `selene_submissions_total{outcome="busy"}` | rising while the backend has work: capacity |
| Failures | `selene_jobs_finished_total{state="failed",reason=...}` | any `worker_crashed` or `memory_exceeded`; repeated `timeout` |
| Stopped processes | `selene_worker_stops_total{reason=...}` | informational |
| Memory | `selene_worker_peak_rss_bytes` / `selene_worker_memory_limit_bytes` | above 0.8 |
| Token file | `selene_token_usable` | 0 |
| Certificate | `selene_tls_reload_failures_total` | any increase |
| Versions | `selene_build_info{service_version,contract_version,engine_version,environment}` | dashboards |

**Anatomy of the computations.** The computation process reports the progress of the
engine (`civiqhub_selene.observe`) on a pipe of its own, never on its standard output;
the server turns it into metrics whose labels also take closed values only: the model,
the stage, the inner loop, a class of shape (`Q x L`, 16 values) and a class of size
(cells, 5 values). The exact sizes of the running computation are gauge values, and
return to 0 when it ends. selene-bench reads them.

| Question | Metric |
| --- | --- |
| How long each stage takes | `selene_compute_stage_seconds{model,stage}`: `run`, `start`, `initialization`, `spectral_embedding`, `spectral_embedding_cached`, `spectral_clustering`, `finish` |
| How long one iteration takes, by shape and size | `selene_compute_iteration_seconds{model,shape,size}` |
| How many iterations a start needs, and whether it converges | `selene_compute_iterations_per_start{model,converged}`, `selene_compute_starts_total{model,converged}` |
| Iterations per second | `rate(selene_compute_iterations_total{model}[5m])` |
| Runs, by shape and size | `selene_compute_runs_total{model,shape,size}` |
| Inner loops | `selene_compute_inner_loop_iterations{loop}`, `selene_compute_inner_loop_seconds{loop}`: `latent_normal_em`, `kmeans_lloyd` |
| Where the running computation stands | `selene_compute_current_stage{stage}` (1 for the stage running), `selene_compute_current{quantity}`: `n_groups`, `n_blocks`, `n_voters`, `n_items`, `n_cells`, `n_votes`, `n_states`, `n_scales`, `n_starts`, `max_iterations`, `start`, `iteration`, `iterations_done`, `started_at_seconds` |
| The Python function behind a stage, and its cost | `selene_compute_stage_info{model,stage,function,complexity}` |
| Settings of the computation process | `selene_worker_timeout_seconds`, `selene_worker_cpu_limit_seconds`, `selene_worker_threads` |

**Resources.** One server process at about 45 MiB resident (measured: 43 MiB) plus one computation process
bounded by `SELENE_WORKER_MEMORY_BYTES`. Suggested start for nonprod: memory request
512 MiB and limit 1536 MiB, CPU request 1 without limit (one numerical thread), to
confirm on the image (SWK-10).

**Container.** Non-root user `10001`, read-only root file system, every capability
dropped, no privilege escalation, no Kubernetes token, no persistent volume; a small
`emptyDir` on `/tmp` (64 MiB is enough). `Recreate` strategy, one replica;
`terminationGracePeriodSeconds` above `SELENE_SHUTDOWN_GRACE_SECONDS` (20 s for the
default 10 s). The token and the certificate are mounted files that user `10001` can
read (for example `defaultMode: 0440` with `fsGroup: 10001`). Measured on the image
under these restrictions: 214 MiB and one CPU while computing 240,000 cells, three
processes, a stop in under a second.

## The image

[`Dockerfile`](Dockerfile) and [`image/build.sh`](image/build.sh) build the image once,
from the wheels of the commit, without any index:

```bash
services/api/image/build.sh selene-api:candidate
SELENE_IMAGE=selene-api:candidate pytest services/api/image_tests
```

`build.sh` builds the engine wheel and the service wheel of the checkout, downloads the
locked runtime wheels (checked by their hashes), and builds the image offline: the
Dockerfile installs exactly these wheels, checks the engine wheel against its SHA-256 and
version, and fails on a missing, extra or different wheel. Then it saves the image as an
OCI archive, `dist/selene-image.oci.tar`, checks that the archive holds the image that
was built, and writes `dist/image-metadata.json`:

```json
{
  "tag": "selene-api:candidate",
  "image_digest": "sha256:<index digest of the image>",
  "archive": {"path": "dist/selene-image.oci.tar", "sha256": "<hash of the archive>"},
  "commit": "<40 hexadecimal characters>",
  "engine": {"version": "<engine version>", "wheel_sha256": "<hash of the engine wheel>"},
  "service": {"version": "<service version>", "wheel_sha256": "<hash of the service wheel>"},
  "contract": {"version": "<info.version>"},
  "python_image": null
}
```

It needs the containerd image store of Docker (the default of Docker 29; the CI turns it
on), where a built image is the digest of its index, so that the digest the tests ran is
the digest the archive and the registry hold.

**Image tests** (`services/api/image_tests`) run hardened containers of that image
(read-only, no capability, no privilege escalation, 1.5 GiB, 128 processes, 64 MiB of
`/tmp`) with synthetic certificates and tokens: the artifact is the archived one; labels,
build information and the exact engine wheel; non-root, no `pip`, no secret and no data;
a wrong or missing wheel fails the build; the same image serves a `dev` and a `staging`
configuration, each refusing the token and the CA of the other; the computation matches
the local reference; the contract client inside the image runs the acceptance; logs
without secret or data; busy, effective timeout without orphan, crash, memory limit
without OOM kill of the container, restart that forgets the jobs, and a bounded stop.
Measurements go to `dist/image-report/`.

**Scan.** Trivy scans the archive; a HIGH or CRITICAL vulnerability with a fix fails the
job, unless [`image/trivyignore.yaml`](image/trivyignore.yaml) holds a reviewed,
justified and expiring exception for it. The job also writes a CycloneDX inventory.

**Publication (SWK-11).** The `image` job of the CI uploads the artifact `selene-image`:
`selene-image.oci.tar`, `image-metadata.json`, `selene-image.cdx.json` and the reports.
[`publish-image.yml`](../../.github/workflows/publish-image.yml) publishes it after a
push on `main` whose `ci` run succeeded, so every check of that commit (`service`,
`contract compatibility`, `image` and the others) has passed; a pull request, a fork or
another branch publishes nothing. It runs the definition of the default branch, never
code of the published commit, and in order:

1. checks that the commit is on `main`, then that the artifact is the tested image of
   that commit ([`check-image-artifact.py`](../../.github/scripts/check-image-artifact.py):
   the commit of the metadata, the hash of the archive, an index that is exactly
   `image_digest`, an SBOM, and values of a closed form);
2. pushes the archive with `skopeo copy --all --preserve-digests` to
   `ghcr.io/civiqhub/civiqhub-selene:sha-<commit>`, never a rebuild, and fails unless the
   registry digest equals `image_digest` (the same copy, checked on a real image, keeps
   the digest);
3. signs the digest with cosign (keyless, the identity of this workflow), attests its
   build provenance and its CycloneDX SBOM in the registry, and verifies the signature
   as a consumer would;
4. only then, announces the candidate to the nonprod receiver.

One candidate per commit: runs for the same commit are serialised. The readable tag
`sha-<commit>` is never a pin; a deployment pins `ghcr.io/civiqhub/civiqhub-selene@<digest>`.
A consumer verifies the signature with:

```bash
cosign verify ghcr.io/civiqhub/civiqhub-selene@<digest> \
  --certificate-identity https://github.com/civiqhub/civiqhub-selene/.github/workflows/publish-image.yml@refs/heads/develop \
  --certificate-oidc-issuer https://token.actions.githubusercontent.com
gh attestation verify oci://ghcr.io/civiqhub/civiqhub-selene@<digest> --repo civiqhub/civiqhub-selene
```

(`refs/heads/develop`: a `workflow_run` workflow runs, and signs, from the default
branch.) The official paths stay as they are: the tags `v*`, the release approvals and
Trusted Publishing on PyPI; a fix of the server needs no engine release.

**Candidate event.** The receiver is one fixed `workflow_dispatch` workflow of a nonprod
deployment repository, named by the repository variables `SELENE_DEPLOY_REPOSITORY`,
`SELENE_DEPLOY_WORKFLOW` and `SELENE_DEPLOY_REF` (default `main`). The token
`SELENE_DEPLOY_DISPATCH_TOKEN`, a secret of the environment `nonprod-dispatch`, may only
run workflows there (Actions: write, nothing else). Without them, the candidate is
published and the job says that nothing was announced. The inputs, all strings of a
closed form, are data for the receiver and never a script:

| Input | Value |
| --- | --- |
| `image` | `ghcr.io/civiqhub/civiqhub-selene` |
| `digest` | `sha256:<64 hex>`, the index digest of the tested image |
| `commit` | the 40 hexadecimal characters of the commit on `main` |
| `source_repository` | `civiqhub/civiqhub-selene` |
| `ci_run` | `<run id>/<attempt>` of the `ci` run that built and tested the image |
| `publish_run` | `<run id>/<attempt>` of the publication |
| `contract_version`, `service_version`, `engine_version`, `engine_wheel_sha256` | from `image-metadata.json` |

The receiver verifies the signature and the provenance itself before it deploys, pins
the digest and never deploys to production on this event.

**Image metadata.** OCI labels `org.opencontainers.image.source`, `.revision` (commit),
`.version` (service version), `.licenses`, `.base.name`, and
`io.civiqhub.selene.contract-version`, `.engine-version`, `.engine-wheel-sha256`; the
same values, with the service wheel hash, in `/app/build-info.json`, which
`GET /v1/service` reports.

**Acceptance job.** The same image holds the contract client:
`python /app/contract/selene_contract.py check --url ... --ca-file ... --token-file ...`
exits 0 only when contract v1 holds against the deployed service, and prints a JSON
report without individual data.

**Active probe (SBN-2).** The same image holds the probe that replays the contract next
to the service, for the selene-bench:
`python /app/contract/selene_probe.py --url ... --ca-file ... --token-file ... --metrics-port 9465`
runs the consumer suite of v1 every `--interval` seconds (900 by default), with its
synthetic reference computations, and serves the outcome as Prometheus metrics on its
own port. It runs as its own Deployment in the namespace of the service, with a token of
the token file of the service, and needs no Kubernetes token. It never takes the slot
from the backend: a run starts only when `GET /v1/service` says the service accepts a
computation, and a run refused as busy counts as `busy`, retried after `--busy-retry`
seconds (60). Its log holds one JSON line per run: the outcome, the duration and the
failed checks with their reason, never a job, a key, a vote, a pseudonym or a
membership. `--once` runs the suite once, prints the report and exits 0 only if it
passed.

| Metric | Labels | Meaning |
| --- | --- | --- |
| `selene_probe_contract_ok` | | 1 when the last completed run passed every check, 0 otherwise |
| `selene_probe_check_passed` | `check`: the names of the suite | each check of the last completed run |
| `selene_probe_reference_match` | `reference`: `coclustering-single-1`, `coclustering-single-2`, `regime-histogram-1`, `regime-histogram-2` | the last computation of the reference gave its expected result, within the tolerances of the fixtures |
| `selene_probe_reference_info` | one per reference | `sha256:` of the bytes of its `reference.expected.json` |
| `selene_probe_runs_total` | `outcome`: `passed`, `failed`, `busy`, `unreachable` | runs |
| `selene_probe_duration_seconds` | | duration of the last completed run |
| `selene_probe_last_run_timestamp_seconds` | | start of the last run, whatever its outcome |
| `selene_probe_last_completed_timestamp_seconds` | | start of the last run that passed or failed |
| `selene_probe_last_success_timestamp_seconds` | | start of the last run that passed |
| `selene_probe_interval_seconds` | | the interval between runs |

**Pinned references.** [`contract/fixtures/v1/references.sha256`](contract/fixtures/v1/references.sha256)
holds the SHA-256 of each `reference.expected.json`, in the format of `sha256sum`. A test
fails when a reference result changes without this file: a new reference is a
scientific change, written in the changelog, and the fingerprints the probe reports
say which reference each environment compares with.
