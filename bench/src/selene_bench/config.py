# Copyright 2026 CiviqHub SAS
# SPDX-License-Identifier: Apache-2.0

"""Configuration of the bench, from ``SELENE_BENCH_*`` variables only.

The bench holds one secret, the password of its read-only Prometheus credential, which it
reads from a mounted file and never logs. Every other setting is public.
"""

import os
import pathlib
from collections.abc import Mapping
from dataclasses import dataclass

__all__ = ["ConfigError", "Environment", "Settings"]

_PREFIX = "SELENE_BENCH_"


class ConfigError(ValueError):
    """A ``SELENE_BENCH_*`` variable is missing or invalid."""


@dataclass(frozen=True)
class Environment:
    """One deployed SELENE service: its cluster, its namespace and the name shown."""

    cluster: str
    namespace: str
    name: str

    @property
    def key(self) -> str:
        """``cluster/namespace``, the identity of the environment in every series."""
        return f"{self.cluster}/{self.namespace}"


def _environments(text: str) -> tuple[Environment, ...]:
    """Parse ``cluster/namespace=name,cluster/namespace=name``."""
    found: list[Environment] = []
    for part in (piece.strip() for piece in text.split(",")):
        if not part:
            continue
        place, _, name = part.partition("=")
        cluster, _, namespace = place.partition("/")
        if not (cluster and namespace and name) or not namespace.startswith("selene-"):
            raise ConfigError(f"{_PREFIX}ENVIRONMENTS: {part!r} is not cluster/selene-<ns>=name")
        found.append(Environment(cluster.strip(), namespace.strip(), name.strip()))
    if not found:
        raise ConfigError(f"{_PREFIX}ENVIRONMENTS names no environment")
    if len({env.key for env in found}) != len(found):
        raise ConfigError(f"{_PREFIX}ENVIRONMENTS names an environment twice")
    return tuple(found)


@dataclass(frozen=True)
class Settings:
    """Settings of one bench instance."""

    prometheus_url: str
    environments: tuple[Environment, ...]
    prometheus_user: str | None = None
    prometheus_password_file: pathlib.Path | None = None
    prometheus_ca_file: pathlib.Path | None = None
    refresh_seconds: float = 30.0
    timeout_seconds: float = 10.0
    host: str = "0.0.0.0"
    port: int = 8080

    @classmethod
    def from_environment(cls, environ: Mapping[str, str] | None = None) -> "Settings":
        """Read the settings from ``environ`` (the process environment by default)."""
        values = dict(os.environ if environ is None else environ)
        known = {
            "PROMETHEUS_URL",
            "PROMETHEUS_USER",
            "PROMETHEUS_PASSWORD_FILE",
            "PROMETHEUS_CA_FILE",
            "ENVIRONMENTS",
            "REFRESH_SECONDS",
            "TIMEOUT_SECONDS",
            "HOST",
            "PORT",
        }
        unknown = sorted(
            name
            for name in values
            if name.startswith(_PREFIX) and name[len(_PREFIX) :] not in known
        )
        if unknown:
            raise ConfigError(f"unknown variables: {', '.join(unknown)}")

        def get(name: str) -> str | None:
            value = values.get(_PREFIX + name)
            return value if value else None

        url = get("PROMETHEUS_URL")
        if url is None:
            raise ConfigError(f"{_PREFIX}PROMETHEUS_URL is required")
        if not url.startswith("https://") and not url.startswith("http://127.0.0.1"):
            raise ConfigError(f"{_PREFIX}PROMETHEUS_URL must be https:// (or a loopback test)")
        user, password = get("PROMETHEUS_USER"), get("PROMETHEUS_PASSWORD_FILE")
        if (user is None) != (password is None):
            raise ConfigError(
                f"{_PREFIX}PROMETHEUS_USER and {_PREFIX}PROMETHEUS_PASSWORD_FILE go together"
            )
        password_file = pathlib.Path(password) if password else None
        if password_file is not None and not password_file.is_file():
            raise ConfigError(f"{_PREFIX}PROMETHEUS_PASSWORD_FILE does not name a readable file")
        ca = get("PROMETHEUS_CA_FILE")
        ca_file = pathlib.Path(ca) if ca else None
        if ca_file is not None and not ca_file.is_file():
            raise ConfigError(f"{_PREFIX}PROMETHEUS_CA_FILE does not name a readable file")
        environments = _environments(get("ENVIRONMENTS") or "")
        try:
            refresh = float(get("REFRESH_SECONDS") or 30)
            timeout = float(get("TIMEOUT_SECONDS") or 10)
            port = int(get("PORT") or 8080)
        except ValueError as error:
            raise ConfigError(f"a numeric {_PREFIX}* variable is not a number: {error}") from None
        if not 5 <= refresh <= 3600 or not 1 <= timeout <= 60 or not 1 <= port <= 65535:
            raise ConfigError("REFRESH_SECONDS 5..3600, TIMEOUT_SECONDS 1..60, PORT 1..65535")
        return cls(
            prometheus_url=url.rstrip("/"),
            environments=environments,
            prometheus_user=user,
            prometheus_password_file=password_file,
            prometheus_ca_file=ca_file,
            refresh_seconds=refresh,
            timeout_seconds=timeout,
            host=get("HOST") or "0.0.0.0",
            port=port,
        )
