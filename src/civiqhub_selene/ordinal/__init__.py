# Copyright 2026 CiviqHub SAS
# SPDX-License-Identifier: Apache-2.0

"""Ordinal reading of collective responses. Standard library only.

This subpackage computes descriptive statistics on ordinal responses to proposals,
with their uncertainty. It works on explicit counts only, without network access, and
does not depend on the semantic reading. Its only randomness is the posterior of the
triangle of verdicts, drawn from a generator seeded by the caller.

It holds :class:`VoteCounts`, the five counts of votes of one item, and the triangle of
verdicts (:mod:`civiqhub_selene.ordinal.verdicts`): :func:`place` puts an item between
reject, debate and adopt, :class:`VerdictRule` reads its verdict and
:class:`VerdictTriangle` does both for a dataset, with the certainty of each verdict.
"""

from civiqhub_selene.ordinal.counts import SCORES, VoteCounts
from civiqhub_selene.ordinal.verdicts import Histograms, VerdictRule, VerdictTriangle, place

__all__ = ["SCORES", "Histograms", "VerdictRule", "VerdictTriangle", "VoteCounts", "place"]
