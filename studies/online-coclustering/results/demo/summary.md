# Demonstration on S0 (not a result of the study)

Scenario S0, Q = L = 3, 168 hours, start at 48 h, batches of 1 h, checkpoints every 24 h, world seed 1. Written by `scripts/demo.py`.

| Estimator | J cold - J warm per cell, last | Tables TV warm / cold, last | Roles warm / cold / truth, last | Regret per vote | Zeros of phi, last | Seconds |
| --- | --- | --- | --- | --- | --- | --- |
| Algorithm 3, stored | 0.0078 | 0.050 / 0.057 | 0.836 / 0.854 / 0.975 | 0.2181 | 27 | 0.8 |
| Algorithm 3, recomputed | 0.0695 | 0.093 / 0.057 | 0.810 / 0.854 / 0.975 | 0.2704 | 60 | 0.8 |
| Exact incremental EM | 0.0021 | 0.048 / 0.057 | 0.835 / 0.854 / 0.975 | 0.2080 | 36 | 1.4 |

Seconds: the online run, checkpoints included, cold refits excepted (they are shared).
Roles: share of (member, block) pairs whose most likely role is the true one, on the
members with at least one shown cell.
