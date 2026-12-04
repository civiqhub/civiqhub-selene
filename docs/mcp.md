# Serveur MCP

`selene-mcp`, under `services/mcp` in the repository, is an [MCP](https://modelcontextprotocol.io) server of the engine. It gives an agent the triangle of verdicts of a set of items (reject, debate, adopt), each verdict with its certainty, and the settings behind it, computed in process by `civiqhub_selene` of the same commit. This page says how to run it, configure it and connect an agent to it.

This page is versioned with the server: every change of the server, a tool, a setting, a variable or a default, updates it in the same pull request, and a test of `services/mcp/tests` fails when a tool, a setting or a `SELENE_MCP_*` variable of the code is missing here.

Status: development, `0.1.0.dev0`. The container image is built and tested by every pull request, and published only from `main`; no digest is published yet. Until then, the server runs from a checkout.

## What it guarantees

- **Read only.** No tool writes anything; every tool is annotated read only, idempotent and closed world.
- **Aggregates only.** The server reads, for each item, its votes counted per level of an ordered scale of 2 to 11 levels. A dataset that carries any other field, a voter, a ballot or a membership, is refused when the server starts.
- **Citable.** Every answer repeats the settings it used, the engine version and method, and the fingerprint of the data, so that an answer can be computed again.
- **No ranking of its own.** The server returns what the engine computes. It adds no score or priority that the engine does not define.

## Run it

From the root of a checkout, with Python 3.11 or later:

```bash
pip install -e . -e services/mcp
selene-mcp                                   # stdio, for a desktop MCP client
selene-mcp --transport http --port 8765      # streamable HTTP on http://127.0.0.1:8765/mcp
curl -s http://127.0.0.1:8765/healthz        # {"status": "ok", "server": "selene-mcp …", "datasets": 1}
```

The two transports serve the same tools:

| Transport | For | Address |
| --- | --- | --- |
| `stdio` (default) | a client that starts the server itself: Claude Code, Claude Desktop, an IDE | standard input and output |
| `http` | a server shared by several agents, in a container or behind a proxy | `POST /mcp` (streamable HTTP), `GET /healthz` |

## Configuration

Every setting is an environment variable; the options of the command line override them.

| Variable | Option | Default | Effect |
| --- | --- | --- | --- |
| `SELENE_MCP_TRANSPORT` | `--transport` | `stdio` | `stdio` or `http` |
| `SELENE_MCP_HOST` | `--host` | `127.0.0.1` | address the HTTP transport listens on |
| `SELENE_MCP_PORT` | `--port` | `8765` | port of the HTTP transport |
| `SELENE_MCP_DATA_DIR` | `--data-dir` | none: the bundled example | directory of datasets, read only |
| `SELENE_MCP_ALLOWED_HOSTS` | | none | public host names accepted besides loopback, comma separated (HTTP only) |
| `SELENE_MCP_TOKEN` | | none | bearer token every HTTP request must carry, except `/healthz` (HTTP only) |

A wrong value stops the server at start with exit code 2 and the reason: an unknown transport, a port that is not a TCP port, a data directory that does not exist or holds a refused dataset, or a token shorter than 16 characters.

## Exposing it safely

On loopback, the default, the server accepts local requests only, and the protection of the MCP SDK against DNS rebinding is on: a request whose `Host` is not a loopback name gets 421.

To serve it beyond the machine, put it behind a reverse proxy that terminates TLS, and set both:

- `SELENE_MCP_ALLOWED_HOSTS` to the public names of the proxy, for example `selene.example.org`. The protection against DNS rebinding stays on and accepts loopback plus these names; any other `Host` gets 421, and an `Origin` must be `https://` one of these names.
- `SELENE_MCP_TOKEN` to a random value of at least 16 characters, for example `openssl rand -hex 32`. Every request except `GET /healthz` must then carry `Authorization: Bearer <token>`, or gets 401. The comparison takes constant time, and the token is never logged or shown in the configuration.

On a non-loopback address, the protection stays on even without `SELENE_MCP_ALLOWED_HOSTS`, for loopback names only. It is not an authentication: a client that sends `Host: localhost` passes it. Without a token, the server answers anyone who reaches it, so never publish port 8765 of a container without one. A token is shared by every agent that holds it; give it only to agents you trust, and replace it to revoke them all.

```bash
SELENE_MCP_TRANSPORT=http SELENE_MCP_HOST=0.0.0.0 \
SELENE_MCP_ALLOWED_HOSTS=selene.example.org \
SELENE_MCP_TOKEN="$(cat /run/secrets/selene-mcp-token)" \
selene-mcp
```

## Data

Without `SELENE_MCP_DATA_DIR`, the server serves one bundled synthetic dataset, `synthetic-city-budget`: 14 invented proposals voted on a scale of 5 levels. With it, the server reads every `*.json` and `*.csv` file of the directory once, at start; restart it to read a change.

A JSON file follows the schema `selene-mcp.dataset/1`. The counts go from the most opposed level to the most favourable one, and `scale`, optional, names the levels in the same order:

```json
{
  "schema": "selene-mcp.dataset/1",
  "id": "city-budget",
  "title": "City budget",
  "scale": ["Strongly disagree", "Disagree", "Neutral", "Agree", "Strongly agree"],
  "items": [{"id": "p1", "label": "Extend library hours", "counts": [3, 5, 8, 20, 14]}]
}
```

A CSV file holds one item per row: `id`, `label`, then one column of counts per level, in the same order. The name of the file, without `.csv`, is the identifier of the dataset, and the headers of the count columns name the levels:

```text
id,label,strongly_disagree,disagree,neutral,agree,strongly_agree
p1,Extend library hours,3,5,8,20,14
```

Limits: 2 to 11 levels per item, 5000 items per dataset, 5 MB per file, and two files may not give the same dataset identifier. Any other field, in the document or in an item, is refused with its name.

## Tools

| Tool | Gives |
| --- | --- |
| `describe_pipeline` | the method and its reference, each verdict and each call, each setting with its default and range |
| `list_datasets` | the datasets of the server: number of items and votes, scale, fingerprint |
| `get_verdicts` | the call, verdict, position, certainty and probabilities of every item, the count of each call; filters by call, minimum certainty and number of items |
| `get_item` | one item: its counts, posterior samples of its position, and the value of each setting at which its call changes |
| `place_histograms` | the same as `get_verdicts`, for at most 500 items whose counts the agent gives |
| `sweep_setting` | for each value of one setting (`debate_threshold`, `neutral_band`, `certainty_threshold` or `min_votes`), the others fixed, how many items are to adopt, reject, debate, indifferent, uncertain and waiting, each row also as a sentence; without values, a standard grid of the setting, at most 21 values |
| `compare_settings` | 1 to 12 full configurations side by side (`{}` is the engine defaults): for each, the count and the items of every call, a sentence, and the items whose call changes against the first configuration |

The server also offers the resource `selene://pipeline`, the answer of `describe_pipeline`, and two prompts: `what_to_prioritize`, which asks an agent to sort the items of a dataset into what can be decided now, what needs debate and what needs more votes, and `propose_settings`, which asks for two or three configurations that fit a goal, each with its counts and the items it moves, found with `sweep_setting` and `compare_settings` rather than guessed.

A sweep or a comparison runs the engine once per value or configuration; together they may ask for at most 500000 draws, items times `posterior_draws` summed over the runs, about half a minute. Beyond it the call is refused with what to lower.

Every tool that computes takes these settings, all optional; their defaults are the defaults of the engine. Their names say what they do, so that any model reads them; the notation of the method is given for reference. The short names of 0.1.0.dev0 (`tau`, `delta`, `certainty`, `draws`, `seed`) are not read: a configuration of `compare_settings` that carries one is refused, and every answer repeats the settings it used.

| Setting | Notation | Engine | Default | Meaning | To get… |
| --- | --- | --- | --- | --- | --- |
| `debate_threshold` | τ | `VerdictRule.debate_threshold` | 0.40 | an item is *to debate* when its debate weight reaches it | fewer items to debate: raise it |
| `neutral_band` | δ | `VerdictRule.neutral_band` | 0.15 | below `debate_threshold`, *indifferent* when the polarity, adopt minus reject, is within it | more items adopted or rejected: lower it |
| `min_votes` | n_min | `VerdictTriangle.min_votes` | 0 | with fewer votes, the call is *waiting* | items with few votes held back: raise it |
| `certainty_threshold` | p_min | `VerdictTriangle.certainty` | 0.80 | share of the posterior draws that must give the verdict; below it, the call is *uncertain* | more caution: raise it |
| `posterior_draws` | draws | `VerdictTriangle.draws` | 400 | number of posterior draws, 1 to 5000 | more precise certainties: raise it, slower |
| `random_seed` | seed | `seed` of `estimate` | 0 | seed of the draws; the same seed gives the same answer | a check that chance does not matter: change it |

## Connect an agent

**Claude Code, the server started by the client (stdio):**

```bash
claude mcp add selene -- selene-mcp
claude mcp add selene -e SELENE_MCP_DATA_DIR=/path/to/datasets -- selene-mcp
```

**Claude Code, a shared server over HTTP:**

```bash
claude mcp add --transport http selene https://selene.example.org/mcp \
  --header "Authorization: Bearer $SELENE_MCP_TOKEN"
```

**A project file `.mcp.json`**, read by Claude Code and by other clients that use the same format. The token stays in the environment of the client, never in the file:

```json
{
  "mcpServers": {
    "selene": {
      "type": "http",
      "url": "https://selene.example.org/mcp",
      "headers": {"Authorization": "Bearer ${SELENE_MCP_TOKEN}"}
    }
  }
}
```

For a client that starts the server itself, the entry is `{"command": "selene-mcp", "env": {"SELENE_MCP_DATA_DIR": "/path/to/datasets"}}` instead.

Once connected, an agent can start with `describe_pipeline`, then `list_datasets`, then `get_verdicts`.

## Container

The image `ghcr.io/civiqhub/selene-mcp` is built from the wheels of one commit and the runtime locked with its hashes in `services/mcp/requirements.lock`, on the same pinned Python base as the service. It runs as the non-root user 10001 on a read-only file system, holds no secret and no data but the bundled synthetic example, and starts the HTTP transport on port 8765 (`SELENE_MCP_TRANSPORT=http`, `SELENE_MCP_HOST=0.0.0.0`). Every pull request builds it, runs it as a deployment behind a proxy would (token, public host, mounted data, every capability dropped) and scans it. A push on `main` publishes the tested archive by digest, signed with cosign and attested (provenance and SBOM); the image is never rebuilt for the publication.

Each publication also moves the tag `latest` to the new digest, once that digest is signed and verified. Pin a digest, never a tag, and verify it before running it:

```bash
cosign verify ghcr.io/civiqhub/selene-mcp@sha256:<digest> \
  --certificate-identity-regexp '^https://github.com/civiqhub/civiqhub-selene/' \
  --certificate-oidc-issuer https://token.actions.githubusercontent.com
docker run --rm -p 127.0.0.1:8765:8765 --read-only --cap-drop ALL \
  -e SELENE_MCP_TOKEN -e SELENE_MCP_DATA_DIR=/data -v "$PWD/datasets:/data:ro" \
  ghcr.io/civiqhub/selene-mcp@sha256:<digest>
```

A deployment that follows `main` reads `latest` only to learn the newest digest: it resolves the tag, verifies the signature of that digest as above, then runs the digest. The demonstration VPS does so on a timer (`deploy/ovh-vps/update-mcp.sh` in selene-web).

To build and test the image of a checkout, with Docker and its containerd image store:

```bash
pip install build
services/mcp/image/build.sh selene-mcp:candidate     # dist/mcp/selene-mcp.oci.tar
services/mcp/image/smoke.sh selene-mcp:candidate
```

To update the locked runtime, edit `services/mcp/requirements.in` with `services/mcp/pyproject.toml`, then:

```bash
uv pip compile services/mcp/requirements.in --generate-hashes --python-version 3.13 \
  --python-platform x86_64-manylinux_2_28 --output-file services/mcp/requirements.lock
```

## Tests

```bash
pip install -e . -e services/mcp --group services/mcp/pyproject.toml:test
pytest services/mcp/tests
```
