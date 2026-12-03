# Copyright 2026 CiviqHub SAS
# SPDX-License-Identifier: Apache-2.0

"""The MCP server: tools, resources and prompts over :mod:`selene_mcp.tools`."""

import json
from collections.abc import Callable
from typing import Annotated, Any, Literal

from mcp.server import MCPServer
from mcp.server.mcpserver.exceptions import ToolError
from mcp.types import ToolAnnotations
from pydantic import Field
from starlette.requests import Request
from starlette.responses import JSONResponse

from selene_mcp import __version__, tools
from selene_mcp.datasets import Dataset

__all__ = ["build_server"]

INSTRUCTIONS = """\
SELENE places each item of a vote (a proposal, a measure) in a triangle of verdicts:
reject, debate, adopt, from its votes counted per level of an ordered scale. Every number
comes from the open-source engine civiqhub-selene; cite the engine version, the settings and
the dataset fingerprint that each answer carries. Start with describe_pipeline, then
list_datasets. Settings (tau, delta, min_votes, certainty, draws, seed) are optional on
every call: leave them out to use the engine defaults, change them to see what moves.
Never present an 'uncertain' or 'waiting' item as decided. The server holds aggregates
only and writes nothing."""

Call = Literal["debate", "adopt", "reject", "indifferent", "uncertain", "waiting"]
Tau = Annotated[float | None, Field(ge=0, le=1, description="Debate threshold; default 0.40.")]
Delta = Annotated[
    float | None, Field(ge=0, le=1, description="Half-width of the neutral band; default 0.15.")
]
MinVotes = Annotated[int | None, Field(ge=0, description="Fewer votes means 'waiting'; default 0.")]
Certainty = Annotated[
    float | None,
    Field(ge=0, le=1, description="Certainty required to call a verdict; default 0.80."),
]
Draws = Annotated[int | None, Field(ge=1, le=5000, description="Posterior draws; default 400.")]
Seed = Annotated[int | None, Field(ge=0, description="Seed of the draws; default 0.")]


def _answer(call: Callable[[], dict[str, Any]]) -> dict[str, Any]:
    """Run a tool; a refused call reaches the agent with its reason, a crash without its text."""
    try:
        return call()
    except tools.ToolError as error:
        raise ToolError(str(error)) from None


_READ_ONLY = ToolAnnotations(
    read_only_hint=True, destructive_hint=False, idempotent_hint=True, open_world_hint=False
)


def build_server(datasets: dict[str, Dataset]) -> MCPServer:
    """Build the server over loaded datasets."""
    server = MCPServer(
        name="selene-mcp",
        title="SELENE verdicts",
        version=__version__,
        instructions=INSTRUCTIONS,
        website_url="https://github.com/civiqhub/civiqhub-selene",
    )

    @server.tool(annotations=_READ_ONLY)
    def describe_pipeline() -> dict[str, Any]:
        """Explain what SELENE computes: the triangle, the verdicts, each setting and default."""
        return tools.describe_pipeline()

    @server.tool(annotations=_READ_ONLY)
    def list_datasets() -> dict[str, Any]:
        """List the datasets of this server: items, votes, scale and fingerprint."""
        return tools.list_datasets(datasets)

    @server.tool(annotations=_READ_ONLY)
    def get_verdicts(
        dataset: Annotated[str, Field(description="Identifier from list_datasets.")],
        calls: Annotated[
            list[Call] | None, Field(description="Keep only items shown with these calls.")
        ] = None,
        min_certainty: Annotated[
            float | None, Field(ge=0, le=1, description="Keep only items at least this certain.")
        ] = None,
        limit: Annotated[
            int | None, Field(ge=1, description="Return at most this many items.")
        ] = None,
        tau: Tau = None,
        delta: Delta = None,
        min_votes: MinVotes = None,
        certainty: Certainty = None,
        draws: Draws = None,
        seed: Seed = None,
    ) -> dict[str, Any]:
        """Verdict, position, certainty and votes of the items of a dataset.

        The position is the weights of reject, debate and adopt; the answer also counts
        the items of each call.
        """
        return _answer(
            lambda: tools.get_verdicts(
                datasets,
                dataset,
                calls,
                min_certainty,
                limit,
                tau=tau,
                delta=delta,
                min_votes=min_votes,
                certainty=certainty,
                draws=draws,
                seed=seed,
            )
        )

    @server.tool(annotations=_READ_ONLY)
    def get_item(
        dataset: Annotated[str, Field(description="Identifier from list_datasets.")],
        item: Annotated[str, Field(description="Item identifier from get_verdicts.")],
        samples: Annotated[
            int, Field(ge=0, le=100, description="Posterior positions to return.")
        ] = 12,
        tau: Tau = None,
        delta: Delta = None,
        min_votes: MinVotes = None,
        certainty: Certainty = None,
        draws: Draws = None,
        seed: Seed = None,
    ) -> dict[str, Any]:
        """One item: counts per level, position, certainty and posterior samples.

        It also gives, for each setting, the value at which the call of the item changes.
        """
        return _answer(
            lambda: tools.get_item(
                datasets,
                dataset,
                item,
                samples,
                tau=tau,
                delta=delta,
                min_votes=min_votes,
                certainty=certainty,
                draws=draws,
                seed=seed,
            )
        )

    @server.tool(annotations=_READ_ONLY)
    def place_histograms(
        items: Annotated[
            list[dict[str, Any]],
            Field(
                description="[{id, label?, counts}]: counts from the most opposed to the most "
                "favourable level, 2 to 11 levels."
            ),
        ],
        calls: Annotated[
            list[Call] | None, Field(description="Keep only items shown with these calls.")
        ] = None,
        tau: Tau = None,
        delta: Delta = None,
        min_votes: MinVotes = None,
        certainty: Certainty = None,
        draws: Draws = None,
        seed: Seed = None,
    ) -> dict[str, Any]:
        """Place counts you provide in the triangle and return their verdicts.

        Counts only: never send a voter.
        """
        return _answer(
            lambda: tools.place_histograms(
                items,
                calls,
                tau=tau,
                delta=delta,
                min_votes=min_votes,
                certainty=certainty,
                draws=draws,
                seed=seed,
            )
        )

    @server.resource("selene://pipeline", mime_type="application/json")
    def pipeline() -> str:
        """What SELENE computes and the settings, as describe_pipeline returns them."""
        return json.dumps(tools.describe_pipeline())

    @server.prompt()
    def what_to_prioritize(dataset: str) -> str:
        """Ask what to do first with the items of a dataset."""
        return (
            f"Using the SELENE tools on dataset {dataset!r}, tell me what to prioritise: which "
            "items can be adopted or dropped now (high certainty), which need debate, and "
            "which need more votes. Cite each item's position, certainty and votes, and the "
            "settings and engine version used."
        )

    health_route = server.custom_route("/healthz", methods=["GET"], include_in_schema=False)

    @health_route  # type: ignore[untyped-decorator]  # the SDK leaves it untyped
    async def healthz(request: Request) -> JSONResponse:
        return JSONResponse(
            {"status": "ok", "server": f"selene-mcp {__version__}", "datasets": len(datasets)}
        )

    return server
