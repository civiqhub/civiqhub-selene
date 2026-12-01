# Copyright 2026 CiviqHub SAS
# SPDX-License-Identifier: Apache-2.0

"""A read-only client of the Prometheus HTTP API, standard library only.

It sends instant queries (``GET /api/v1/query``) and range queries
(``GET /api/v1/query_range``, for the graphs), and nothing else. TLS is always verified,
with the CA bundle of the internal PKI when one is given. The password is read from its file
at each request, so that a rotated Secret is used without a restart, and never logged.
"""

import base64
import json
import pathlib
import ssl
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass
from typing import Any

__all__ = ["PrometheusClient", "PrometheusError", "Sample", "Series"]


class PrometheusError(RuntimeError):
    """Prometheus could not be read; the message names no secret."""


@dataclass(frozen=True)
class Sample:
    """One sample of an instant vector."""

    labels: dict[str, str]
    value: float


@dataclass(frozen=True)
class Series:
    """One series of a range vector: its labels and its points ``(time, value)``."""

    labels: dict[str, str]
    points: tuple[tuple[float, float], ...]


class PrometheusClient:
    """Instant queries against one Prometheus."""

    def __init__(
        self,
        base_url: str,
        *,
        user: str | None = None,
        password_file: pathlib.Path | None = None,
        ca_file: pathlib.Path | None = None,
        timeout: float = 10.0,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.user = user
        self.password_file = password_file
        self.timeout = timeout
        self._context: ssl.SSLContext | None = None
        if self.base_url.startswith("https://"):
            context = ssl.create_default_context(cafile=str(ca_file) if ca_file else None)
            context.minimum_version = ssl.TLSVersion.TLSv1_2
            # Python 3.13 turns on VERIFY_X509_STRICT, which refuses a root without the
            # keyUsage extension, like the internal PKI root of Paris. The chain, the
            # expiry and the host name are still verified.
            context.verify_flags &= ~ssl.VERIFY_X509_STRICT
            self._context = context

    def _authorization(self) -> str | None:
        if self.user is None or self.password_file is None:
            return None
        password = self.password_file.read_text("utf-8").strip()
        token = base64.b64encode(f"{self.user}:{password}".encode()).decode("ascii")
        return f"Basic {token}"

    def query(self, expression: str, *, at: float | None = None) -> list[Sample]:
        """Return the instant vector of ``expression`` (a scalar becomes one sample)."""
        parameters = {"query": expression}
        if at is not None:
            parameters["time"] = f"{at:.3f}"
        data = self._get("query", parameters)
        kind, result = data.get("resultType"), data.get("result")
        if kind == "scalar" and isinstance(result, list):
            return [Sample({}, float(result[1]))]
        if kind != "vector" or not isinstance(result, list):
            raise PrometheusError(f"unexpected result type {kind!r}")
        return [
            Sample(
                {str(k): str(v) for k, v in (item.get("metric") or {}).items()},
                float(item["value"][1]),
            )
            for item in result
        ]

    def query_range(
        self, expression: str, *, start: float, end: float, step: float
    ) -> list[Series]:
        """Return the range vector of ``expression`` from ``start`` to ``end``, every ``step``."""
        data = self._get(
            "query_range",
            {
                "query": expression,
                "start": f"{start:.3f}",
                "end": f"{end:.3f}",
                "step": f"{step:g}",
            },
        )
        kind, result = data.get("resultType"), data.get("result")
        if kind != "matrix" or not isinstance(result, list):
            raise PrometheusError(f"unexpected result type {kind!r}")
        return [
            Series(
                {str(k): str(v) for k, v in (item.get("metric") or {}).items()},
                tuple((float(t), float(v)) for t, v in item.get("values") or ()),
            )
            for item in result
        ]

    def _get(self, endpoint: str, parameters: dict[str, str]) -> dict[str, Any]:
        url = f"{self.base_url}/api/v1/{endpoint}?{urllib.parse.urlencode(parameters)}"
        headers = {"Accept": "application/json"}
        authorization = self._authorization()
        if authorization:
            headers["Authorization"] = authorization
        request = urllib.request.Request(url, headers=headers, method="GET")
        try:
            with urllib.request.urlopen(
                request, timeout=self.timeout, context=self._context
            ) as answer:
                body: Any = json.loads(answer.read())
        except urllib.error.HTTPError as error:
            with error:
                raise PrometheusError(f"Prometheus answered {error.code}") from None
        except (OSError, ValueError) as error:
            raise PrometheusError(f"Prometheus unreachable: {_cause(error)}") from None
        if not isinstance(body, dict) or body.get("status") != "success":
            raise PrometheusError("Prometheus refused the query")
        data = body.get("data") or {}
        if not isinstance(data, dict):
            raise PrometheusError("Prometheus answered without data")
        return data


def _cause(error: BaseException) -> str:
    """Name the failure without its message: a URLError alone hides network from TLS."""
    names = [type(error).__name__]
    reason = getattr(error, "reason", None)
    if isinstance(reason, BaseException):
        names.append(type(reason).__name__)
        error = reason
    if isinstance(error, ssl.SSLError) and isinstance(error.reason, str):
        names.append(error.reason)
    return "/".join(names)
