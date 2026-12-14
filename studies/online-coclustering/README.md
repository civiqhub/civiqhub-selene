# Study: online mixed-membership co-clustering on streams of votes

A Project never stops: members join, propositions open and close, votes fall one by one.
Refitting the mixed-membership model (MM-OLBM) from scratch at each vote is out of reach,
so the internal note "Sampling the roles instead of enumerating them" (SAEM-Gibbs, November
2026) proposes an online estimator, its Algorithm 3: each batch of events revisits only the
members it touches, by a few Gibbs sweeps, and corrects the shared tables by the difference
between their new and their old contribution. This study builds the bench that measures
that estimator as a dynamical system: does it converge on a fixed table, how closely does it
track a table that grows and a world that drifts, where does it break, and what does it
cost as the Project grows.

It is synthetic only, it is not part of the engine, and it is never published to PyPI. The
engine's exact EM (`MixedMembershipBlockModel`) and its response model (`OrdinalProbit`) are
used as they are; nothing of the engine is changed. The estimator moves into the engine only
after the experiments, with a contract they will have justified.

## What it contains

| Module | Content |
| --- | --- |
| `world.py` | The true world: tables of the co-clusters (vote rate, latent mean and spread) and their schedule in time, laws of the memberships of members and propositions, rates of arrival, cohorts, drifts of roles, activity and feed |
| `simulate.py` | The simulator: arrivals, sessions, feeds, cells shown, votes, each drawn from the model in time order; returns the event log and the truth (roles, memberships, blocks of the cells) |
| `events.py` | The event log (join, open, show, vote, close), cut into batches `(t_{b-1}, t_b]`, and its snapshots at an instant, as `VoteMatrix` |
| `scenarios.py` | S0 to S6, below |
| `online.py` | The online state and the moves of Algorithm 3: sampled E step (Gibbs sweeps G1-G2, Rao-Blackwell statistics) with stored or recomputed contributions, or exact E step with stored contributions, which is the incremental EM of Neal and Hinton (1998); its free energy |
| `references.py` | The objective of the engine at any parameters (exact E step), the cold refit of the engine on a snapshot, the true parameters at an instant |
| `align.py` | Matching the groups and blocks of an estimate to the truth (exhaustive over `Q! L!`), and the errors after matching |
| `observe.py` | Measures at every batch (load, prequential score and regret, effective gain of the shared tables, edge of the domain, free energy) and at checkpoints (objective per shown cell of warm, cold and truth; errors against the truth) |
| `run.py` | One run: simulate, fit the first snapshot, settle, apply the batches, record; JSON in and out |
| `responses.py` | The engine's ordinal probit with an exact M step (its inner EM run to convergence, accelerated by SQUAREM) |
| `polish.py` | The local setpoint: exact EM from the warm state, the rate of EM fitted on its increments, Aitken's extrapolation |
| `fixed.py` | Experiment E2: a table drawn once from the model, visits imposed from outside |
| `experiments.py` | The jobs of the protocol (E2, E3a, E3b, E4, E7), run by `scripts/experiments.py`, read by `scripts/report.py` |
| `live.py` | A stream of timestamped events saved with its truth, and its replay through the online estimator, one frame per batch (deterministic) |
| `view.py` | The frames drawn in six panels: live in a notebook, or as an animation (GIF, HTML player) |

| Scenario | World | What it probes |
| --- | --- | --- |
| S0 | Stationary: only the size of the table changes | Convergence, the three errors |
| S1 | Half of the pure members of a group drift to another, at a set speed | Tracking, the floor of the step |
| S2 | The latent mean of one co-cluster jumps to its mirror | Response to a step |
| S3 | A burst of 500 members of one group in one hour | Load, and the balance of groups |
| S4 | Members arrive sorted by group | Bias of an adversarial order |
| S5 | A group splits in two (Q + 1 true groups) | Outside the model |
| S6 | A new theme: a new block of propositions (L + 1 true blocks) | Outside the model |

The measures read the estimator as a dynamical system: the free energy of Neal and Hinton
(1998) as a Lyapunov function, the tracking error read as input-to-state stability against
what each batch moves, the effective gain of the shared tables, the edge of the domain where
a membership hits zero, the three errors (warm against cold, cold against truth, warm
against truth) and the three sources of noise (sweeps, order of the events, cut into
batches).

## Running it

```bash
python -m pip install -e ".[viz]" -e studies/online-coclustering --group studies/online-coclustering/pyproject.toml:test
cd studies/online-coclustering
pytest
python scripts/demo.py --out results/demo
python scripts/experiments.py E2 --out /tmp/raw --workers 4   # likewise E3a, E3b, E4, E7
python scripts/report.py --raw /tmp/raw --out results/experiments
```

`pytest` takes a few seconds. The demonstration takes about a minute and a half, almost all
of it in the cold refits of the engine.

## Watch it live

[`notebooks/live.ipynb`](notebooks/live.ipynb) replays one week of a small Project hour by
hour through the online estimator and redraws, after each batch, the members in the simplex
of the groups, the propositions in the simplex of the blocks, the opinions of the
co-clusters against the truth, the stream of events, the distance to the truth and the
prequential regret. The stream is [`data/live_stream.npz`](data/live_stream.npz) (16 636
events, 233 members, 104 propositions), drawn once and committed: every run replays the
same events at the same timestamps, the estimator is seeded, and the animation is the same
every time.

```bash
python -m pip install -e ".[viz]" -e studies/online-coclustering --group studies/online-coclustering/pyproject.toml:notebooks
cd studies/online-coclustering
jupyter lab notebooks/live.ipynb        # or any notebook front end; about a minute per replay
python notebooks/run_notebooks.py       # runs it from the top and saves its outputs
python scripts/live.py --gif build/live/exact.gif   # the same animation without Jupyter
```

The notebook needs a front end (JupyterLab, VS Code, ...) which the `notebooks` group does
not install. Its stream has clear tables, where any two groups disagree on two blocks of
three; the notebook also replays the tables of S0 and lists other streams to try.

## A demonstration on S0, not a result

The protocol of the experiments is [PROTOCOL.md](PROTOCOL.md), with the frozen predictions
in [PREDICTIONS.md](PREDICTIONS.md), both written before the confirmatory runs. The
demonstration predates them and uses the engine's own M step. It only shows
what the bench records: one week of a Project with Q = L = 3, started from the engine's fit
of the first two days, then followed hour by hour by three online estimators on the same
events, with a cold refit of the engine every day as the oracle. Its table is
[`results/demo/summary.md`](results/demo/summary.md).

![The three errors on S0](results/demo/errors.png)

![The simplex of the members at the end of the week](results/demo/simplex.png)

![The load of the online path against a cold refit](results/demo/load.png)

On this one run: the exact incremental EM and Algorithm 3 with stored contributions stay
within 0.002 and 0.008 of the cold refit per shown cell, Algorithm 3 with recomputed
contributions drifts to 0.07, as the internal note found on its stream test; a batch costs
milliseconds where a cold refit costs seconds. In the simplex, the members of the second
and third groups spread along the edge between them: in S0 these two groups vote alike on
two blocks of three, and a role on such a block is not identified. These are observations
of one seed; the experiments will say what holds.
