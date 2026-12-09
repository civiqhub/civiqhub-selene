# Copyright 2026 CiviqHub SAS
# SPDX-License-Identifier: Apache-2.0

"""Synthetic bench comparing the co-clustering of SELENE with HDBSCAN on the voters.

Not part of the engine: it depends on scikit-learn, which ``civiqhub_selene`` never imports.
Every collective it reads is drawn here, from a known truth. See ``PROTOCOL.md``.
"""

__version__ = "0.1.0"
