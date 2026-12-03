# Copyright 2026 CiviqHub SAS
# SPDX-License-Identifier: Apache-2.0

"""The settings of the verdict an agent may read and change, and the server configuration.

The names an agent sees are short and stable (``tau``, ``delta``…); each maps to one
parameter of :class:`civiqhub_selene.ordinal.verdicts.VerdictTriangle`. The defaults are the
engine's: nothing here decides a threshold.
"""

import os
from dataclasses import asdict, dataclass, field, fields
from pathlib import Path
from typing import Any

from civiqhub_selene.ordinal.verdicts import VerdictRule, VerdictTriangle

__all__ = ["MAX_DRAWS", "SETTING_DOCS", "ServerConfig", "VerdictSettings"]

MAX_DRAWS = 5000
"""The most posterior draws one call may ask for, to bound the time of a call."""

_ENGINE_RULE = VerdictRule()
_ENGINE = VerdictTriangle()

SETTING_DOCS: dict[str, dict[str, Any]] = {
    "tau": {
        "engine": "VerdictRule.debate_threshold",
        "default": _ENGINE_RULE.debate_threshold,
        "range": [0.0, 1.0],
        "meaning": "An item is 'debate' when its debate weight reaches tau.",
    },
    "delta": {
        "engine": "VerdictRule.neutral_band",
        "default": _ENGINE_RULE.neutral_band,
        "range": [0.0, 1.0],
        "meaning": "Below tau, an item is 'indifferent' when |adopt - reject| < delta, "
        "else 'adopt' or 'reject' by the sign of adopt - reject.",
    },
    "min_votes": {
        "engine": "VerdictTriangle.min_votes",
        "default": _ENGINE.min_votes,
        "range": [0, None],
        "meaning": "An item with fewer votes is shown as 'waiting', whatever its position.",
    },
    "certainty": {
        "engine": "VerdictTriangle.certainty",
        "default": _ENGINE.certainty,
        "range": [0.0, 1.0],
        "meaning": "Share of the posterior draws that must give the verdict of the position "
        "for it to be shown; below, the item is shown as 'uncertain'.",
    },
    "draws": {
        "engine": "VerdictTriangle.draws",
        "default": _ENGINE.draws,
        "range": [1, MAX_DRAWS],
        "meaning": "Number of posterior positions behind the certainty.",
    },
    "seed": {
        "engine": "Estimator.estimate(seed=...)",
        "default": 0,
        "range": [0, None],
        "meaning": "Seed of the posterior draws; the same seed gives the same certainties.",
    },
}


@dataclass(frozen=True)
class VerdictSettings:
    """The settings of one call. ``None`` in a call means the default of the engine."""

    tau: float = _ENGINE_RULE.debate_threshold
    delta: float = _ENGINE_RULE.neutral_band
    min_votes: int = _ENGINE.min_votes
    certainty: float = _ENGINE.certainty
    draws: int = _ENGINE.draws
    seed: int = 0

    @classmethod
    def from_call(cls, **given: Any) -> "VerdictSettings":
        """Build the settings of a call, keeping the default for every ``None``."""
        known = {field.name for field in fields(cls)}
        values = {
            name: value for name, value in given.items() if name in known and value is not None
        }
        settings = cls(**values)
        for name in ("tau", "delta", "certainty"):
            value = getattr(settings, name)
            if (
                isinstance(value, bool)
                or not isinstance(value, (int, float))
                or not 0 <= value <= 1
            ):
                raise ValueError(f"{name} is a number between 0 and 1, got {value!r}")
        for name in ("min_votes", "seed"):
            value = getattr(settings, name)
            if isinstance(value, bool) or not isinstance(value, int) or value < 0:
                raise ValueError(f"{name} is a non-negative integer, got {value!r}")
        if isinstance(settings.draws, bool) or not isinstance(settings.draws, int):
            raise ValueError(f"draws is an integer, got {settings.draws!r}")
        if not 1 <= settings.draws <= MAX_DRAWS:
            raise ValueError(f"draws is between 1 and {MAX_DRAWS}, got {settings.draws}")
        return settings

    def estimator(self, kept_samples: int = 0) -> VerdictTriangle:
        """The engine estimator of these settings."""
        return VerdictTriangle(
            rule=VerdictRule(debate_threshold=float(self.tau), neutral_band=float(self.delta)),
            certainty=float(self.certainty),
            min_votes=self.min_votes,
            draws=self.draws,
            kept_samples=min(kept_samples, self.draws),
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
