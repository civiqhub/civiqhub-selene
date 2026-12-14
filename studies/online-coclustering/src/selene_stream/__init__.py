# Copyright 2026 CiviqHub SAS
# SPDX-License-Identifier: Apache-2.0

"""Synthetic study of online mixed-membership co-clustering on streams of votes.

Not part of the engine. A simulated world draws a stream of events (members and propositions
that arrive, propositions shown, votes that fall); estimators read the stream batch by batch
and keep a state; a recorder measures convergence, tracking and cost. Every stream is drawn
here, from a known truth. See ``README.md``.
"""

__version__ = "0.1.0"
