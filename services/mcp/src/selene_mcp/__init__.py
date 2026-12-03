# Copyright 2026 CiviqHub SAS
# SPDX-License-Identifier: Apache-2.0

"""MCP server of the SELENE engine.

It gives any agent the verdicts of the triangle (to reject, to debate, to adopt) of a set
of items, and the settings behind them, computed by ``civiqhub_selene`` in process. It
reads aggregates only, the number of votes per level of each item, and writes nothing.
"""

__version__ = "0.1.0.dev0"
