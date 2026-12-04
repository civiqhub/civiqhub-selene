# Copyright 2026 CiviqHub SAS
# SPDX-License-Identifier: Apache-2.0

"""The settings of the verdict an agent may read and change, and the server configuration.

The names an agent sees say what they do (``debate_threshold``, ``neutral_band``…), so that
any model reads them without the notation of the method (tau, delta), which each setting
still gives under ``notation``. Each maps to one parameter of
:class:`civiqhub_selene.ordinal.verdicts.VerdictTriangle`. The defaults are the engine's:
nothing here decides a threshold.
"""

import os
from dataclasses import asdict, dataclass, field, fields
from pathlib import Path
from typing import Any

from civiqhub_selene.ordinal.verdicts import VerdictRule, VerdictTriangle

__all__ = ["MAX_DRAWS", "RENAMED", "SETTING_DOCS", "ServerConfig", "VerdictSettings"]

MAX_DRAWS = 5000
"""The most posterior draws one call may ask for, to bound the time of a call."""

_ENGINE_RULE = VerdictRule()
_ENGINE = VerdictTriangle()

SETTING_DOCS: dict[str, dict[str, Any]] = {
    "debate_threshold": {
        "engine": "VerdictRule.debate_threshold",
        "notation": "tau",
        "default": _ENGINE_RULE.debate_threshold,
        "range": [0.0, 1.0],
        "meaning": "How split the group must be for an item to need debate. An item is "
        "'debate' when its debate weight reaches this threshold.",
        "effect": "Raise it to get FEWER items to debate (they move to adopt, reject or "
        "indifferent); lower it to send MORE items to debate.",
    },
    "neutral_band": {
        "engine": "VerdictRule.neutral_band",
        "notation": "delta",
        "default": _ENGINE_RULE.neutral_band,
        "range": [0.0, 1.0],
        "meaning": "How clear the side must be for an item that is not debated. Below the "
        "debate threshold, an item is 'indifferent' when |adopt - reject| is smaller than "
        "this band, else 'adopt' or 'reject' by the sign of adopt - reject.",
        "effect": "Raise it to get MORE items 'indifferent' and fewer adopted or rejected; "
        "lower it to call a side for more items.",
    },
    "min_votes": {
        "engine": "VerdictTriangle.min_votes",
        "notation": "n_min",
        "default": _ENGINE.min_votes,
        "range": [0, None],
        "meaning": "Minimum number of votes before an item gets a verdict. An item with fewer "
        "votes is shown as 'waiting', whatever its position.",
        "effect": "Raise it to hold back items with few votes ('waiting'); 0 calls every item "
        "that has at least one vote.",
    },
    "certainty_threshold": {
        "engine": "VerdictTriangle.certainty",
        "notation": "p_min",
        "default": _ENGINE.certainty,
        "range": [0.0, 1.0],
        "meaning": "How sure the verdict must be to be shown: the share of the posterior draws "
        "that must give the verdict of the position. Below it, the item is 'uncertain'.",
        "effect": "Raise it to be more cautious (more items 'uncertain'); lower it to call more "
        "items, with more risk that a few more votes would change their verdict.",
    },
    "posterior_draws": {
        "engine": "VerdictTriangle.draws",
        "notation": "draws",
        "default": _ENGINE.draws,
        "range": [1, MAX_DRAWS],
        "meaning": "Number of simulated positions behind each certainty.",
        "effect": "More draws make the certainties more precise and the call slower; it does "
        "not move the verdicts on purpose.",
    },
    "random_seed": {
        "engine": "Estimator.estimate(seed=...)",
        "notation": "seed",
        "default": 0,
        "range": [0, None],
        "meaning": "Seed of the simulated positions; the same seed gives the same certainties.",
        "effect": "Change it only to check that a result does not depend on chance.",
    },
}


RENAMED = {
    "tau": "debate_threshold",
    "delta": "neutral_band",
    "certainty": "certainty_threshold",
    "draws": "posterior_draws",
    "seed": "random_seed",
}
"""The short names of selene-mcp 0.1.0.dev0, kept only to tell an agent the explicit name."""


@dataclass(frozen=True)
class VerdictSettings:
    """The settings of one call. ``None`` in a call means the default of the engine."""

    debate_threshold: float = _ENGINE_RULE.debate_threshold
    neutral_band: float = _ENGINE_RULE.neutral_band
    min_votes: int = _ENGINE.min_votes
    certainty_threshold: float = _ENGINE.certainty
    posterior_draws: int = _ENGINE.draws
    random_seed: int = 0

    @classmethod
    def from_call(cls, **given: Any) -> "VerdictSettings":
        """Build the settings of a call, keeping the default for every ``None``."""
        known = {field.name for field in fields(cls)}
        unknown = sorted(set(given) - known)
        if unknown:
            hints = [
                f"{name} (use {RENAMED[name]})" if name in RENAMED else name for name in unknown
            ]
            raise ValueError(f"unknown settings {hints}; settings are {sorted(known)}")
        values = {name: value for name, value in given.items() if value is not None}
        settings = cls(**values)
        for name in ("debate_threshold", "neutral_band", "certainty_threshold"):
            value = getattr(settings, name)
            if (
                isinstance(value, bool)
                or not isinstance(value, (int, float))
                or not 0 <= value <= 1
            ):
                raise ValueError(f"{name} is a number between 0 and 1, got {value!r}")
        for name in ("min_votes", "random_seed"):
            value = getattr(settings, name)
            if isinstance(value, bool) or not isinstance(value, int) or value < 0:
                raise ValueError(f"{name} is a non-negative integer, got {value!r}")
        draws = settings.posterior_draws
        if isinstance(draws, bool) or not isinstance(draws, int):
            raise ValueError(f"posterior_draws is an integer, got {draws!r}")
        if not 1 <= draws <= MAX_DRAWS:
            raise ValueError(f"posterior_draws is between 1 and {MAX_DRAWS}, got {draws}")
        return settings

    def estimator(self, kept_samples: int = 0) -> VerdictTriangle:
        """The engine estimator of these settings."""
        return VerdictTriangle(
            rule=VerdictRule(
                debate_threshold=float(self.debate_threshold),
                neutral_band=float(self.neutral_band),
            ),
            certainty=float(self.certainty_threshold),
            min_votes=self.min_votes,
            draws=self.posterior_draws,
            kept_samples=min(kept_samples, self.posterior_draws),
        )

    def as_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class ServerConfig:
    """Configuration of the server, read from the ``SELENE_MCP_*`` environment variables.

    Attributes:
        data_dir: Directory of datasets, read only; ``None`` serves the bundled example.
        transport: ``stdio`` or ``http``.
        host: Address the HTTP transport listens on; loopback by default.
        port: Port of the HTTP transport.
        allowed_hosts: Public ``Host`` values accepted besides loopback, for a server
            behind a reverse proxy (``SELENE_MCP_ALLOWED_HOSTS``, comma separated).
        token: Bearer token every HTTP request must carry, except ``/healthz``
            (``SELENE_MCP_TOKEN``); ``None`` leaves the server open.
    """

    data_dir: Path | None = None
    transport: str = "stdio"
    host: str = "127.0.0.1"
    port: int = 8765
    allowed_hosts: tuple[str, ...] = ()
    token: str | None = field(default=None, repr=False)

    @classmethod
    def from_env(cls, environ: dict[str, str] | None = None) -> "ServerConfig":
        env = os.environ if environ is None else environ
        data_dir = env.get("SELENE_MCP_DATA_DIR") or None
        transport = env.get("SELENE_MCP_TRANSPORT", "stdio")
        if transport not in ("stdio", "http"):
            raise ValueError(f"SELENE_MCP_TRANSPORT is 'stdio' or 'http', got {transport!r}")
        port = env.get("SELENE_MCP_PORT", "8765")
        if not port.isdigit() or not 0 < int(port) < 65536:
            raise ValueError(f"SELENE_MCP_PORT is a TCP port, got {port!r}")
        return cls(
            data_dir=Path(data_dir) if data_dir else None,
            transport=transport,
            host=env.get("SELENE_MCP_HOST", "127.0.0.1"),
            port=int(port),
            allowed_hosts=tuple(
                host.strip()
                for host in env.get("SELENE_MCP_ALLOWED_HOSTS", "").split(",")
                if host.strip()
            ),
            token=env.get("SELENE_MCP_TOKEN") or None,
        )
