# selene-mcp

An [MCP](https://modelcontextprotocol.io) server of the SELENE engine. It gives any agent
the triangle of verdicts (reject, debate, adopt) of a set of items, and the settings
behind each verdict, computed in process by `civiqhub_selene` of the same commit.

- **Read only.** No tool writes anything.
- **Aggregates only.** The server reads, for each item, its votes counted per level of an
  ordered scale (2 to 11 levels). A dataset that carries anything else (a voter, a ballot,
  a membership) is refused.
- **Citable.** Every answer repeats the settings, the engine version and the fingerprint of
  the data.

The configuration, the exposure behind a proxy, the data format and how to connect an
agent are documented in [the MCP page of the documentation](../../docs/mcp.md), versioned
with the server: a change of the server updates that page in the same pull request.

Status: development (`0.1.0.dev0`). No digest of the image is published yet.

## Tools

| Tool | Gives |
|---|---|
| `describe_pipeline` | the method and its reference, each verdict, each setting and its default |
| `list_datasets` | the datasets of the server: items, votes, scale, fingerprint |
| `get_verdicts` | call, verdict, position, certainty and probabilities of every item; the count of each call; filters by call, certainty and number |
| `get_item` | one item: counts, posterior samples, and the value of each setting at which its call changes |
| `place_histograms` | the same as `get_verdicts`, for counts the agent provides |
| `sweep_setting` | how many items to adopt, reject, debate… for each value of one setting |
| `compare_settings` | 1 to 12 configurations side by side: counts, items, and items that change |

Prompts: `what_to_prioritize`, `propose_settings` (configurations for a goal, with their counts).

Settings, optional on every call (the defaults are the engine's); explicit names, the notation of the method in brackets:

| Setting | Engine | Default | Meaning |
|---|---|---|---|
| `debate_threshold` (τ) | `VerdictRule.debate_threshold` | 0.40 | an item is `debate` when its debate weight reaches it; raise it for fewer debates |
| `neutral_band` (δ) | `VerdictRule.neutral_band` | 0.15 | below `debate_threshold`, `indifferent` when \|adopt - reject\| is within it |
| `min_votes` | `VerdictTriangle.min_votes` | 0 | fewer votes: `waiting` |
| `certainty_threshold` | `VerdictTriangle.certainty` | 0.80 | share of posterior draws that must agree; below: `uncertain` |
| `posterior_draws` | `VerdictTriangle.draws` | 400 | posterior draws (at most 5000) |
| `random_seed` | `Estimator.estimate(seed=)` | 0 | seed of the draws |

## Data

Without configuration the server serves a bundled synthetic example,
`synthetic-city-budget` (invented proposals and counts). Point `SELENE_MCP_DATA_DIR` at a
directory to serve your own files:

```json
{"schema": "selene-mcp.dataset/1", "id": "city-budget", "title": "City budget",
 "scale": ["Strongly disagree", "Disagree", "Neutral", "Agree", "Strongly agree"],
 "items": [{"id": "p1", "label": "Extend library hours", "counts": [3, 5, 8, 20, 14]}]}
```

or a CSV, one item per row, counts from the most opposed to the most favourable level:

```csv
id,label,strongly_disagree,disagree,neutral,agree,strongly_agree
p1,Extend library hours,3,5,8,20,14
```

## Run it locally

```bash
pip install -e . -e services/mcp            # from the root of the repository
selene-mcp                                  # stdio, for a desktop MCP client
selene-mcp --transport http --port 8765     # streamable HTTP on http://127.0.0.1:8765/mcp
```

Environment: `SELENE_MCP_TRANSPORT` (`stdio` or `http`), `SELENE_MCP_HOST` (default
`127.0.0.1`), `SELENE_MCP_PORT` (default `8765`), `SELENE_MCP_DATA_DIR`. The HTTP transport
also answers `GET /healthz`.

Behind a reverse proxy (the server listens on `0.0.0.0` in a container):

- `SELENE_MCP_ALLOWED_HOSTS`: the public host names, comma separated. DNS rebinding
  protection stays on and accepts loopback plus these names; any other `Host` gets 421.
- `SELENE_MCP_TOKEN`: at least 16 characters. Every request except `GET /healthz` must then
  carry `Authorization: Bearer <token>`, or gets 401. The token is never logged.

The container image (`services/mcp/Dockerfile`, `image/build.sh`, `image/smoke.sh`) is built and tested by CI and published from `main` to `ghcr.io/civiqhub/selene-mcp`, by digest, signed; the tag `latest` then moves to that digest. Pin a digest and verify its signature (`docs/mcp.md`, Container).

## Tests

```bash
pip install -e . -e services/mcp --group services/mcp/pyproject.toml:test
pytest services/mcp/tests
```
