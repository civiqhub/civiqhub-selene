| Voters | Generator | Method | ARI (noise = 1 cluster) | ARI (noise = singletons) | ARI clustered only (coverage) | Clusters, median [range] | False structure | Stability | Log-lik gain |
| ---: | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 300 | planted | Block model (ICL) | 1.00 | 1.00 | 1.00 (1.00) | 3 [3-3] | n/a | 1.00 | 0.473 |
| 300 | planted | HDBSCAN primary `pca3/15/single` | 0.99 | 0.99 | 1.00 (1.00) | 3 [3-3] | n/a | 0.99 | 0.392 |
| 300 | planted | HDBSCAN oracle `spectral3/30/multi` | 1.00 | 1.00 | 1.00 (1.00) | 3 [3-3] | n/a | n/a | 0.443 |
| 300 | planted_sparse | Block model (ICL) | 0.91 | 0.91 | 0.91 (1.00) | 3 [3-3] | n/a | 0.98 | 0.111 |
| 300 | planted_sparse | HDBSCAN primary `pca3/15/single` | 0.01 | 0.01 | 0.40 (0.05) | 1 [1-1] | n/a | 0.61 | 0.000 |
| 300 | planted_sparse | HDBSCAN oracle `spectral3/15/multi` | 0.38 | 0.40 | 0.75 (0.68) | 3 [3-4] | n/a | n/a | 0.014 |
| 300 | planted_weak | Block model (ICL) | 1.00 | 1.00 | 1.00 (1.00) | 3 [3-3] | n/a | 1.00 | 0.290 |
| 300 | planted_weak | HDBSCAN primary `pca3/15/single` | 0.00 | 0.00 | 0.00 (0.71) | 1 [1-1] | n/a | 0.28 | -0.003 |
| 300 | planted_weak | HDBSCAN oracle `spectral3/15/multi` | 0.97 | 0.97 | 1.00 (0.98) | 3 [3-3] | n/a | n/a | 0.252 |
| 300 | mixed | Block model (ICL) | 0.55 | 0.55 | 0.55 (1.00) | 5 [5-5] | n/a | 0.94 | 0.431 |
| 300 | mixed | HDBSCAN primary `pca3/15/single` | 0.54 | 0.54 | 0.65 (0.89) | 3 [3-3] | n/a | 0.83 | 0.142 |
| 300 | mixed | HDBSCAN oracle `pca3/5/multi` | 0.54 | 0.54 | 0.60 (0.94) | 5 [5-6] | n/a | n/a | 0.374 |
| 300 | null | Block model (ICL) | n/a | n/a | n/a (n/a) | 1 [1-1] | 0.00 | 1.00 | 0.011 |
| 300 | null | HDBSCAN primary `pca3/15/single` | n/a | n/a | n/a (n/a) | 1 [1-1] | 0.00 | 0.12 | -0.005 |
| 300 | null | HDBSCAN oracle `l1/5/single` | n/a | n/a | n/a (n/a) | 1 [1-1] | 0.00 | n/a | -0.002 |
| 300 | continuum | Block model (ICL) | n/a | n/a | n/a (n/a) | 5 [5-5] | 1.00 | 0.82 | 0.244 |
| 300 | continuum | HDBSCAN primary `pca3/15/single` | n/a | n/a | n/a (n/a) | 1 [1-1] | 0.00 | 0.18 | -0.001 |
| 300 | continuum | HDBSCAN oracle `l1/5/single` | n/a | n/a | n/a (n/a) | 1 [1-1] | 0.00 | n/a | -0.000 |
| 300 | blobs_2d | Block model (ICL) | 0.75 | 0.75 | 0.75 (1.00) | 5 [4-5] | n/a | 0.82 | 0.187 |
| 300 | blobs_2d | HDBSCAN primary `pca3/15/single` | -0.00 | -0.00 | 0.00 (0.88) | 1 [1-1] | n/a | 0.59 | -0.002 |
| 300 | blobs_2d | HDBSCAN oracle `spectral3/15/multi` | 0.91 | 0.91 | 0.97 (0.96) | 3 [3-3] | n/a | n/a | 0.265 |
| 300 | moons_2d | Block model (ICL) | 0.30 | 0.30 | 0.30 (1.00) | 5 [3-5] | n/a | 0.83 | 0.207 |
| 300 | moons_2d | HDBSCAN primary `pca3/15/single` | 0.01 | 0.01 | 0.00 (0.54) | 1 [1-1] | n/a | 0.35 | -0.002 |
| 300 | moons_2d | HDBSCAN oracle `l1/15/multi` | 0.34 | 0.34 | 0.74 (0.67) | 2 [2-2] | n/a | n/a | 0.168 |
