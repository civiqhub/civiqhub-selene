# Copyright 2026 CiviqHub SAS
# SPDX-License-Identifier: Apache-2.0

"""The MCP server: tools, resources and prompts over :mod:`selene_mcp.tools`."""

import json
from collections.abc import Callable
from typing import Annotated, Any, Literal

from mcp.server import MCPServer
from mcp.server.mcpserver.exceptions import ToolError
from mcp.types import ToolAnnotations
from pydantic import BaseModel, ConfigDict, Field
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
list_datasets. Settings (debate_threshold, neutral_band, min_votes, certainty_threshold,
posterior_draws, random_seed) are optional on every call: leave them out to use the engine
defaults. To propose settings, never guess: call sweep_setting to see how the number of items
to adopt, reject and debate moves with one setting, then compare_settings to put full
configurations side by side, and give the user the counts of each one and the items that
change. Never present an 'uncertain' or 'waiting' item as decided. The server holds
aggregates only and writes nothing."""

Call = Literal["debate", "adopt", "reject", "indifferent", "uncertain", "waiting"]
DebateThreshold = Annotated[
    float | None,
    Field(
        ge=0,
        le=1,
        description="How split the group must be for an item to need debate (0 to 1, default "
        "0.40). Raise it for FEWER items to debate, lower it for more.",
    ),
]
NeutralBand = Annotated[
    float | None,
    Field(
        ge=0,
        le=1,
        description="How clear the side must be, else the item is indifferent (0 to 1, "
        "default 0.15). Raise it for more indifferent items, fewer adopted or rejected.",
    ),
]
MinVotes = Annotated[
    int | None,
    Field(ge=0, description="Votes an item needs before any verdict, else 'waiting' (default 0)."),
]
CertaintyThreshold = Annotated[
    float | None,
    Field(
        ge=0,
        le=1,
        description="How sure a verdict must be to be shown, else 'uncertain' (0 to 1, default "
        "0.80). Raise it to be more cautious.",
    ),
]
PosteriorDraws = Annotated[
    int | None,
    Field(
        ge=1,
        le=5000,
        description="Simulated positions behind each certainty (default 400); more is more "
        "precise and slower.",
    ),
]
RandomSeed = Annotated[
    int | None,
    Field(ge=0, description="Seed of the simulated positions (default 0): same seed, same result."),
]


class Configuration(BaseModel):
    """One configuration to compare; a setting left out keeps the engine default."""

    model_config = ConfigDict(extra="forbid")

    label: Annotated[
        str | None, Field(description="A name for this configuration, e.g. 'cautious'.")
    ] = None
    debate_threshold: DebateThreshold = None
    neutral_band: NeutralBand = None
    min_votes: MinVotes = None
    certainty_threshold: CertaintyThreshold = None
    posterior_draws: PosteriorDraws = None
    random_seed: RandomSeed = None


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
        debate_threshold: DebateThreshold = None,
        neutral_band: NeutralBand = None,
        min_votes: MinVotes = None,
        certainty_threshold: CertaintyThreshold = None,
        posterior_draws: PosteriorDraws = None,
        random_seed: RandomSeed = None,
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
                debate_threshold=debate_threshold,
                neutral_band=neutral_band,
                min_votes=min_votes,
                certainty_threshold=certainty_threshold,
                posterior_draws=posterior_draws,
                random_seed=random_seed,
            )
        )

    @server.tool(annotations=_READ_ONLY)
    def get_item(
        dataset: Annotated[str, Field(description="Identifier from list_datasets.")],
        item: Annotated[str, Field(description="Item identifier from get_verdicts.")],
        samples: Annotated[
            int, Field(ge=0, le=100, description="Posterior positions to return.")
        ] = 12,
        debate_threshold: DebateThreshold = None,
        neutral_band: NeutralBand = None,
        min_votes: MinVotes = None,
        certainty_threshold: CertaintyThreshold = None,
        posterior_draws: PosteriorDraws = None,
        random_seed: RandomSeed = None,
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
                debate_threshold=debate_threshold,
                neutral_band=neutral_band,
                min_votes=min_votes,
                certainty_threshold=certainty_threshold,
                posterior_draws=posterior_draws,
                random_seed=random_seed,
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
        debate_threshold: DebateThreshold = None,
        neutral_band: NeutralBand = None,
        min_votes: MinVotes = None,
        certainty_threshold: CertaintyThreshold = None,
        posterior_draws: PosteriorDraws = None,
        random_seed: RandomSeed = None,
    ) -> dict[str, Any]:
        """Place counts you provide in the triangle and return their verdicts.

        Counts only: never send a voter.
        """
        return _answer(
            lambda: tools.place_histograms(
                items,
                calls,
                debate_threshold=debate_threshold,
                neutral_band=neutral_band,
                min_votes=min_votes,
                certainty_threshold=certainty_threshold,
                posterior_draws=posterior_draws,
                random_seed=random_seed,
            )
        )

    @server.tool(annotations=_READ_ONLY)
    def sweep_setting(
        dataset: Annotated[str, Field(description="Identifier from list_datasets.")],
        setting: Annotated[
            Literal["debate_threshold", "neutral_band", "certainty_threshold", "min_votes"],
            Field(description="The setting to vary; the other settings stay fixed."),
        ],
        values: Annotated[
            list[float] | None,
            Field(description="Values to try, 1 to 21; left out, a standard grid of the setting."),
        ] = None,
        debate_threshold: DebateThreshold = None,
        neutral_band: NeutralBand = None,
        min_votes: MinVotes = None,
        certainty_threshold: CertaintyThreshold = None,
        posterior_draws: PosteriorDraws = None,
        random_seed: RandomSeed = None,
    ) -> dict[str, Any]:
        """How many items to adopt, reject, debate (and indifferent, uncertain, waiting) for
        each value of one setting, the others fixed.

        Use it first to see which values give the balance the user wants; each row reads as
        a sentence such as 'debate_threshold = 0.5: 4 adopt, 2 reject, 3 debate, ...'.
        """
        integer = setting == "min_votes"
        tried = None if values is None else [int(v) if integer else v for v in values]
        return _answer(
            lambda: tools.sweep_setting(
                datasets,
                dataset,
                setting,
                tried,
                debate_threshold=debate_threshold,
                neutral_band=neutral_band,
                min_votes=min_votes,
                certainty_threshold=certainty_threshold,
                posterior_draws=posterior_draws,
                random_seed=random_seed,
            )
        )

    @server.tool(annotations=_READ_ONLY)
    def compare_settings(
        dataset: Annotated[str, Field(description="Identifier from list_datasets.")],
        configurations: Annotated[
            list[Configuration],
            Field(
                min_length=1,
                max_length=tools.MAX_CONFIGURATIONS,
                description="1 to 12 configurations; {} is the engine defaults. Put the "
                "current configuration first: changes are listed against it.",
            ),
        ],
    ) -> dict[str, Any]:
        """Put full configurations side by side: for each, how many items to adopt, reject,
        debate (and indifferent, uncertain, waiting), which items, and which items change
        against the first configuration.

        Use it to propose a configuration to the user with its consequences.
        """
        given = [config.model_dump(exclude_none=True) for config in configurations]
        return _answer(lambda: tools.compare_settings(datasets, dataset, given))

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

    @server.prompt()
    def propose_settings(dataset: str, goal: str = "") -> str:
        """Ask for settings that fit a goal, with the counts each configuration gives."""
        wish = f" The goal: {goal}." if goal else ""
        return (
            f"Using the SELENE tools on dataset {dataset!r}, propose two or three "
            f"configurations of the settings.{wish} Start from the engine defaults, use "
            "sweep_setting to see how each setting moves the number of items to adopt, reject "
            "and debate, then compare_settings to check your proposals side by side. For each "
            "configuration, give in plain words what it changes, how many items it gives to "
            "adopt, reject, debate, and which items move compared with the defaults."
        )

    health_route = server.custom_route("/healthz", methods=["GET"], include_in_schema=False)

    @health_route  # type: ignore[untyped-decorator]  # the SDK leaves it untyped
    async def healthz(request: Request) -> JSONResponse:
        return JSONResponse(
            {"status": "ok", "server": f"selene-mcp {__version__}", "datasets": len(datasets)}
        )

    return server
