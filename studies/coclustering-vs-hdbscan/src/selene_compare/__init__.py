# Copyright 2026 CiviqHub SAS
# SPDX-License-Identifier: Apache-2.0

"""Synthetic study comparing the co-clustering of SELENE with HDBSCAN.

Not part of the engine: it depends on scikit-learn, which ``civiqhub_selene`` never imports.
Every collective it reads is drawn here, from a known truth. The bench on the voters follows
``PROTOCOL.md``; the modules behind the notebooks (items, mixed memberships, bridging) are
exploratory and say so.
"""

__version__ = "0.1.0"
