# Copyright 2026 CiviqHub SAS
# SPDX-License-Identifier: Apache-2.0

"""Adapter of ``regime.histogram``, payload schema 1, to ``VerdictTriangle``.

The submission holds, for each item at one revision, its votes counted per score from
-2 to +2: no voter and no individual vote. The server side checks and normalises it
without the engine. The computation side maps each item to ``VoteCounts`` named
``<id>/<revision>`` (``/`` is not a character of an opaque identifier, so the names are
unique when the identifiers are), calls ``VerdictTriangle.estimate`` and maps its value
to ``selene.regime.histogram.result/1``:

- the items keep the order of the submission;
- the weights of a place are the exact fractions of the engine, written as floats;
- the certainty, the probabilities and the samples are those of the engine.

No formula of the engine is copied here.
"""

from collections.abc import Mapping
from typing import Any

from selene_api.adapters.base import (
    InstanceLimits,
    PreparedTask,
    content_fingerprint,
    validated,
)
from selene_api.errors import ApiError, FieldIssue
from selene_api.schemas import MAX_JS_INTEGER, RegimeHistogramV1Submission

__all__ = ["CALLS", "RESULT_SCHEMA", "VERDICTS", "RegimeHistogramV1", "engine_name"]

RESULT_SCHEMA = "selene.regime.histogram.result/1"
VERDICTS = ("debate", "adopt", "reject", "indifferent")
"""The verdicts, in the order of the engine (``civiqhub_selene.ordinal.verdicts.VERDICTS``)."""
CALLS = (*VERDICTS, "uncertain", "waiting")
"""What an item may be called: a verdict, ``uncertain`` or ``waiting``."""

_MAX_ISSUES = 20
_PROVENANCE_FIELDS = (
    "method",
    "engine_version",
    "parameters",
    "input_fingerprint",
    "randomness",
    "dependencies",
    "fingerprint",
)
_PROBABILITIES = ("debate_threshold", "neutral_band", "certainty")


def engine_name(item: Mapping[str, Any]) -> str:
    """Return the name of an item for the engine: ``<id>/<revision>``."""
    return f"{item['id']}/{item['revision']}"


class RegimeHistogramV1:
    """``regime.histogram``, schema 1: the triangle of verdicts of each item."""

    kind = "regime.histogram"
    schema_version = 1

    # Server side: no engine import -------------------------------------------------------

    def prepare(self, raw: bytes, limits: InstanceLimits) -> PreparedTask:
        """Validate, check the limits and normalise a submission body."""
        submission = validated(RegimeHistogramV1Submission, raw)
        payload = submission.payload
        if len(payload.items) > limits.max_items:
            raise ApiError.limit_exceeded(
                [FieldIssue("payload.items", "more items than max_items")]
            )

        issues: list[FieldIssue] = []
        seen: set[str] = set()
        for position, item in enumerate(payload.items):
            if item.id in seen:
                issues.append(FieldIssue(f"payload.items[{position}].id", "repeats an item"))
            seen.add(item.id)
            if sum(item.counts) > MAX_JS_INTEGER:
                issues.append(
                    FieldIssue(f"payload.items[{position}].counts", "more votes than allowed")
                )
            if len(issues) > _MAX_ISSUES:
                break
        parameters = payload.parameters.model_dump()
        if parameters["kept_samples"] > parameters["draws"]:
            issues.append(FieldIssue("payload.parameters.kept_samples", "above draws"))
        if issues:
            raise ApiError.invalid(issues)

        for name in _PROBABILITIES:
            parameters[name] = float(parameters[name])
        normalised = {
            "scope": {"project": payload.scope.project},
            "items": [
                {"id": item.id, "revision": item.revision, "counts": list(item.counts)}
                for item in payload.items
            ],
            "parameters": parameters,
            "seed": payload.seed,
        }
        return PreparedTask(
            kind=self.kind,
            schema_version=self.schema_version,
            submission_key=submission.submission_key,
            caller_reference=submission.caller_reference,
            payload=normalised,
            content_fingerprint=content_fingerprint(self.kind, self.schema_version, normalised),
        )

    # Computation side: imports the engine ------------------------------------------------

    def _estimator(self, parameters: Mapping[str, Any]) -> Any:
        from civiqhub_selene.ordinal.verdicts import VerdictRule, VerdictTriangle

        return VerdictTriangle(
            rule=VerdictRule(
                debate_threshold=parameters["debate_threshold"],
                neutral_band=parameters["neutral_band"],
            ),
            certainty=parameters["certainty"],
            min_votes=parameters["min_votes"],
            draws=parameters["draws"],
            kept_samples=parameters["kept_samples"],
        )

    def histograms_of(self, payload: Mapping[str, Any]) -> Any:
        """Return the engine ``Histograms`` of a normalised payload, in its order."""
        from civiqhub_selene.ordinal import VoteCounts
        from civiqhub_selene.ordinal.verdicts import Histograms

        return Histograms(
            VoteCounts(tuple(item["counts"]), name=engine_name(item)) for item in payload["items"]
        )

    def compute(self, payload: Mapping[str, Any]) -> dict[str, Any]:
        """Run ``VerdictTriangle`` and return ``selene.regime.histogram.result/1``."""
        estimator = self._estimator(payload["parameters"])
        result = estimator.estimate(self.histograms_of(payload), seed=payload["seed"])
        return self.result_document(result, payload)

    def result_document(self, result: Any, payload: Mapping[str, Any]) -> dict[str, Any]:
        """Map the engine ``Result`` of ``TriangleVerdicts`` to the contract result."""
        engine = result.to_dict()
        if engine.get("schema") != "civiqhub_selene.result/0":
            raise ValueError(f"unknown engine result schema {engine.get('schema')!r}")
        provenance = engine["provenance"]
        document: dict[str, Any] = {
            "schema": RESULT_SCHEMA,
            "available": engine["available"],
            "provenance": {name: provenance[name] for name in _PROVENANCE_FIELDS},
        }
        if not engine["available"]:
            document["unavailable"] = {
                "reason": engine["unavailable"]["reason"],
                "detail": engine["unavailable"]["detail"],
            }
            return document
        verdicts = result.value
        items = []
        for item, verdict in zip(payload["items"], verdicts.items, strict=True):
            if verdict.name != engine_name(item):
                raise ValueError("the engine changed the order of the items")
            weights = verdict.weights
            probabilities = dict(verdict.probabilities)
            items.append(
                {
                    "id": item["id"],
                    "revision": item["revision"],
                    "votes": verdict.votes,
                    "weights": None
                    if weights is None
                    else {
                        "reject": float(weights.reject),
                        "debate": float(weights.debate),
                        "adopt": float(weights.adopt),
                    },
                    "verdict": verdict.verdict,
                    "certainty": float(verdict.certainty),
                    "probabilities": {name: float(probabilities[name]) for name in VERDICTS},
                    "call": verdict.call,
                    "samples": [
                        [float(x) for x in sample.as_tuple()] for sample in verdict.samples
                    ],
                }
            )
        counts = verdicts.counts()
        document["value"] = {
            "items": items,
            "summary": {call: counts[call] for call in CALLS},
        }
        return document

    def describe(self) -> dict[str, Any]:
        """Return the engine method behind this adapter."""
        from civiqhub_selene.ordinal.verdicts import VerdictTriangle

        method = VerdictTriangle.method()
        return {"name": method.name, "version": method.version}
