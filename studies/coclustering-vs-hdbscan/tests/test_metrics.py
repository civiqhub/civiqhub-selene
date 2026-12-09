# Copyright 2026 CiviqHub SAS
# SPDX-License-Identifier: Apache-2.0

import math

import numpy as np
import pytest

from selene_compare.metrics import agreement, n_clusters, noise_share, relabel_noise

TRUTH = np.array([0, 0, 0, 1, 1, 1])


def test_counts_exclude_noise() -> None:
    labels = np.array([0, 0, -1, 1, 1, -1])
    assert n_clusters(labels) == 2
    assert noise_share(labels) == pytest.approx(1 / 3)


def test_noise_as_cluster_gives_one_new_label() -> None:
    assert relabel_noise(np.array([0, -1, 1, -1]), "noise_as_cluster").tolist() == [0, 2, 1, 2]


def test_noise_as_singletons_gives_one_label_per_point() -> None:
    assert relabel_noise(np.array([0, -1, 1, -1]), "noise_as_singletons").tolist() == [0, 2, 1, 3]


def test_a_perfect_partition_scores_one_under_every_convention() -> None:
    for convention in ("noise_as_cluster", "noise_as_singletons", "clustered_only"):
        ari, ami, coverage = agreement(TRUTH, np.array([1, 1, 1, 0, 0, 0]), convention)
        assert ari == pytest.approx(1.0)
        assert ami == pytest.approx(1.0)
        assert coverage == 1.0


def test_the_conventions_differ_on_noise() -> None:
    labels = np.array([0, 0, -1, 1, 1, -1])
    cluster, _, _ = agreement(TRUTH, labels, "noise_as_cluster")
    single, _, _ = agreement(TRUTH, labels, "noise_as_singletons")
    kept, _, coverage = agreement(TRUTH, labels, "clustered_only")
    assert kept == pytest.approx(1.0)
    assert coverage == pytest.approx(2 / 3)
    assert cluster < 1.0
    assert single < 1.0


def test_clustered_only_is_undefined_when_all_is_noise() -> None:
    ari, ami, coverage = agreement(TRUTH, -np.ones(6, dtype=np.int64), "clustered_only")
    assert math.isnan(ari)
    assert math.isnan(ami)
    assert coverage == 0.0
