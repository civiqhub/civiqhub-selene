# Protocol: the online estimator as a dynamical system

Status: written on 2026-12-14, before any confirmatory run. The predictions are in
[PREDICTIONS.md](PREDICTIONS.md), a byte-for-byte copy of the frozen predictions written by
the theory side of the study the same day (MD5 `0cb455b9b700889575917a3a48da3d58`). This file
says how the bench tests them: the experiments, the seeds, how each measure is computed, and
what a pilot on other seeds showed before the protocol was frozen. Any change after the first
confirmatory run is listed at the end, with its date and reason.

PREDICTIONS.md cites working notes of the theory that are not in this repository
(`mesures_banc.md`, the control scripts `controle_kappa.py` and `controle_suivi.py`, an
internal note). The two scripts are toy linear models that check the formulas of P2a and P3;
the bench does not depend on them.

## What is tested

Seven predictions on the online mixed-membership co-clustering of `selene_stream.online`:

| | Claim, in short | Experiment |
| --- | --- | --- |
| P1 | The free energy of the exact incremental EM never decreases over a visit or an M step | E2, E3a |
| P2a | On a fixed table, the error contracts at a rate between two bounds set by the rate of EM, the share of cells visited per batch and the pass period | E2 |
| P2b | On a growing table, the error is input-to-state stable with the same rate | E3b |
| P3 | Under drift, the error is U-shaped in a floor on the member step | E4 |
| P4 | Zeros of `phi` at `beta = 1`: mostly target zeros for EXACT, spurious ones more frequent and persistent with recomputed contributions | E3a |
| P5 | The warm state is as close to the truth as a cold refit | E3a |
| P6 | Fewer shown cells per member make EM and the online estimator slower | E2 |
| P7 | Arrivals sorted by group raise the error while they last | E7 |

## Estimators

Shape `Q = L = 3` (27 profiles), `alpha = 1.2` everywhere, `beta` as stated.

- **EXACT**: `Settings(estep="exact")`, the exact incremental EM (gain "replace").
- **A3-stored**, **A3-recomputed**: `Settings(estep="sampled", contributions=...)`,
  Algorithm 3, three sweeps per visit.
- **A3-floor(γ_min)**: A3-stored with `step_floor=γ_min`.
- Refresh of the shared parameters after every batch; a pass every R = 10 batches unless
  stated.
- **Response model: an exact M step.** Every estimator and every polish of the experiments
  uses `response="exact"` (`selene_stream.responses.ExactOrdinalProbit`): the engine's
  ordinal probit, with its inner EM on the latent opinion run to convergence (see the
  pilot below for why). The cold refits are the engine's `MixedMembershipBlockModel`,
  unchanged. An exploratory arm of E3b runs A3-stored with the engine's own M step.

## Experiments

All data are synthetic. The tables of the world are those of S0
(`scenarios.stationary`, `Tables.separated(3, 3, seed=1)`).

**E2, fixed table** (`experiments._e2`). 400 members, 60 propositions, `c` shown cells per
member (drawn uniformly), memberships 75 % pure, item memberships 80 % pure, states drawn
from the model. `alpha = beta = 1.2`. The cold refit of the table gives the start; the
online state starts from it mixed at 50 % with uniform memberships, then makes one pass.
Each batch visits 40 members (f = 0.1), uniformly or by a Zipf law of exponent 1 on a
random ranking of the members; a pass every R batches. The run stops once every increment
of the last R batches is under 1e-10 (cap 15 000 batches; A3: 2 000 batches).
- c = 10: R in {5, 20} × {uniform, Zipf} × {EXACT, A3-stored}; P1 on EXACT, Zipf, R = 5,
  three visit orders, 60 batches, the free energy read after every single visit, every
  refresh and every pass.
- c in {5, 10, 20, 40}: EXACT, R = 5, uniform (P6).

**E3a, the stream S0** (`experiments._e3a`). Horizon 216 h, start 48 h (cold refit of the
first snapshot, then 60 passes of settling), batches of 1 h, R = 10. EXACT, A3-stored,
A3-recomputed on the same event log, `beta` in {1, 1.2}. A checkpoint every 24 h with a
cold reference: the engine's refit of the snapshot, then exact EM from it until the
relative change of the objective falls under 1e-10 (at most 5 000 iterations); the raw
refit is recorded too (`coldraw`). EXACT splits the change of its free energy at every
batch.

**E3b, the stream S0 with polished setpoints** (`experiments._e3b`). As E3a with
`beta = 1.2`, R in {5, 20}, EXACT and A3-stored (and the exploratory A3-stored with the
engine's M step), no cold refit; a polished setpoint every 6 batches; the warm state matched
to the truth at every batch. The fixed-table reference of P2b is the table of the stream
frozen at 216 h, restarted from the final EXACT state (polished, then mixed at 50 % with
uniform memberships) and visited by the members the stream touched after 132 h, batch by
batch, in their order, cycled; same R; EXACT.

**E4, drift and floor** (`experiments._e4`). S0, and S1 with a fifth, half or all of the
pure members of group 0 moving to group 1 between 132 h and 216 h (the whole second half
of the run): shares 0.2, 0.5, 1 are δ1 < δ2 < δ3. `beta = 1.2`, A3-floor with
γ_min in {0 (none), 0.02, 0.05, 0.1, 0.2}, on the same event log per seed and drift. A
polished setpoint every 12 batches from 132 h (8 per run).

**E7, arrival order** (`experiments._e7`). 60 members at 0 h, then 4 arrivals per hour
until 120 h (`scenarios.arrival_phase`), sorted by main group or at random; horizon 216 h,
start 24 h, `beta = 1.2`, R = 10, EXACT and A3-stored. A polished setpoint every 6 batches;
the warm state matched to the truth at every batch; a cold reference (polished as in E3a)
at 150 h. With R = 10 the passes after the last arrival fall at 124 h, 134 h and 144 h:
150 h is after three passes.

## Seeds

Confirmatory: world and estimator seeds 0 to 9 (K = 10) for every experiment. The control of
the Aitken extrapolation (full polish to a relative change of 1e-10, at most 5 000
iterations) runs on seed 0 of each configuration at five batches: E3b 36, 72, 108, 144,
168; E4 96, 120, 144, 156, 168; E7 36, 72, 108, 126, 162. Pilot: seeds 100 to 102, never
reused.

## How each measure is computed

- **ŝ** = `S_n / |Omega|`: `state.s_counts / n_cells` for the warm state; the counts of the
  engine's E step for EM.
- **Polished setpoint** (`observe.setpoint_record`, `polish.polish`): exact EM (exact M step)
  from the warm parameters on the snapshot at the end of the batch, 300 iterations; ρ̂ is
  fitted on the increments `||ŝ_{t+1} − ŝ_t||_1` from iteration 100 until they first fall
  under 1e-11 (the floor of floating point is near 1e-13 and is reached before 300 on
  these tables); if fewer than 30 iterations remain, the window is the 30 iterations
  before the floor (`shifted`). `rho_late` is the fit on the last third of the window;
  stable if `1 − rho_late` is within 25 % of `1 − rho`. Aitken:
  `ŝ_pol = ŝ_T + (ŝ_T − ŝ_{T−1}) ρ̂ / (1 − ρ̂)`. e_b, δ_b, the flag of a batch whose Aitken
  correction exceeds half of e_b, and the control are as in PREDICTIONS.md.
- **ρ̂ of a table** (P2a, P6): the same fit on EM started at the cold refit of the table.
- **κ̂ on a fixed table** (P2a, P6): `exp` of the slope of `log ||ŝ_b − ŝ_{b−1}||_1`
  against b over every batch from the first pass to the stop; as a check, the rate of the
  sums of the increments over each period of R batches, to the power 1/R.
- **f_b** (`visited_share`): the cells of the members visited by the batch over all the
  shown cells after the batch, cell-weighted; f̄ its mean over batches without a pass.
  κ_low and κ_high use ρ̂ of the table and f̄ of the run.
- **ISS regression** (P2b): on the setpoints of a run, every Δ = 6 batches,
  `e_k = κ_Δ e_{k−1} + a δ_k + c`, ordinary least squares; κ̂ = κ_Δ^(1/6). Setpoints with
  a label change since the previous one, or flagged, are left out. The slope test is the
  OLS slope of e_b against b over the setpoints of the second half (b > 84).
- **Label change**: the matching of the warm state to the truth (`align.match` on the
  tables and the memberships of the opened propositions) differs from that of the
  previous batch.
- **Zeros** (`observe.zero_record`): on the propositions with a shown cell, warm
  `phi < 1e-12`; the cold reference's blocks are matched to the warm ones by
  `align.match`; target, spurious and between as in PREDICTIONS.md. Persistence: the share
  of the spurious entries of a checkpoint that are still warm zeros at the next one (no
  reset ever happens in these runs).
- **J per cell**: the engine's objective (log-likelihood plus log prior) over the number
  of shown cells (`references.evaluate`); J_pol is that of the polished setpoint.
- **P5**: the TV of the tables to the truth after matching, warm and cold reference, at the
  last checkpoint (216 h).
- **P7**: "during arrivals" = setpoints and batches up to 120 h; the J gap at 150 h is
  J_cold − J_pol per cell, J_cold of the cold reference.
- **SE**: standard deviation across seeds over √K; a difference "by 2 SE" uses the SE of
  the paired difference across seeds when the two arms share the seeds.

## How the verdicts are read (`scripts/report.py`)

- **P1**: confirmed if no decrease beyond 1e-9 |F| in E2 (every visit, refresh and pass)
  and in E3a (ΔF_algo of every batch of EXACT, both β); refuted otherwise.
- **P2a**: per configuration (R, activity), the mean of r and of r_low over the seeds whose
  ρ̂ is stable; the thresholds of PREDICTIONS.md apply to these means. Confirmed if every
  EXACT configuration is confirmed; refuted if one is refuted.
- **P2b**: per configuration (R, variant), one regression pooled over the seeds; the slope
  test is the mean over seeds of the per-seed OLS slope of e_b on b (second half), over
  its SE (t). The reference `1 − κ̂_P2a` is the mean over seeds of the replay of that R.
  If the Aitken control fails for a configuration, its verdict is at best inconclusive.
- **P3**: e per run = mean of e_b over its unflagged setpoints; per (drift, γ_min), mean
  and SE over seeds; differences paired by seed. "The best γ_min does not decrease from
  δ1 to δ3" is read as a non-decreasing sequence over δ1, δ2, δ3. "The error increases
  with γ_min" is read as a mean strictly increasing over the five values.
- **P4**: counts summed over the checkpoints after the start (24 h to 216 h), per seed;
  (a) pools EXACT's target and spurious zeros over seeds; (b) compares spurious zeros per
  checkpoint, paired by seed, and pools the persistence of A3-stored and A3-recomputed;
  (c) uses J_cold − J_warm per cell averaged over the checkpoints of a seed, paired.
- **P5**: the mean over seeds of the per-seed ratio.
- **P6**: a level whose ρ̂ is unstable in more than half of the seeds makes P6
  inconclusive; otherwise seeds with an unstable ρ̂ are left out at that level. Steps are
  differences paired by seed.
- **P7**: a verdict per variant (EXACT, A3-stored), differences paired by seed; the
  prediction is confirmed or refuted if both variants agree, mixed otherwise.

## Pilot (seeds 100 to 102), seen before freezing

1. **The engine's M step is generalised.** `OrdinalProbit.update` takes at most 10 steps of
   an inner EM on the latent opinion and stops once the parameters move by less than 1e-8.
   Near the fixed point it then takes one inner step per outer iteration, and the rate of
   the outer EM becomes that of the inner one. On an E2 table (seed 100, c = 20), EM with
   the engine's M step had a rate of 0.967 over iterations 100-200 and 0.983 over
   200-400, while the online estimator contracted at 0.9835 per batch, outside the two
   bounds computed from that rate. With an exact M step, EM's rate was 0.941 and flat
   from iteration 20 to 200, the bounds were κ_low = 0.9832 and κ_high = 0.9879, and the
   online estimator contracted at 0.9834 to 0.9838 per batch in its last three quarters:
   the lower bound, as predicted for uniform visits. The protocol therefore uses the exact
   M step (the premise of the predictions) and keeps the engine's as an exploratory arm.
   The engine itself is not changed.
2. **The exact M step does not always exist.** Where a spread sits on its floor (0.3) and
   the votes of a co-cluster are almost unanimous, the likelihood of its mean is nearly
   flat; the exact M step then stops after 300 inner steps and keeps its result only if it
   beats the engine's update. This was seen on a small test table (200 members, 8 cells),
   not on the E2 tables of the pilot.
3. **P6 levels.** The proposed levels {5, 10, 20, 40} move ρ̂: on the three pilot seeds,
   1 − ρ̂ (exact M) averaged 0.028, 0.038, 0.039 and 0.053, and 1 − κ̂ (R = 5, uniform)
   0.006, 0.012, 0.013 and 0.016, with a large spread across seeds (1 − ρ̂ from 0.020 to
   0.062 at 10 cells). The step from 10 to 20 cells is small: the prediction is kept as
   frozen, with these levels, knowing that this step may decide it.
4. **What else the pilot showed** (not used to change anything): ρ̂ was stable on all
   twelve pilot tables; on the base level, r was 1.48 to 1.56 for R = 5 with uniform
   visits (r_low 1.39), 1.37 to 1.41 with Zipf, 2.96 to 3.07 for R = 20 uniform (r_low
   2.84 to 2.88) and 2.18 to 2.24 with Zipf; the free energy never decreased in
   3 × 3 × 2 472 steps. On a short stream (24 batches, seed 0), e_b was 0.07 to 0.3 in L1
   and the polished setpoints had ρ̂ from 0.94 to 0.997: EM from the warm state still
   moves along slow directions (in S0, groups 2 and 3 vote alike on two blocks of
   three).

## Not in this protocol

Scaling (E5, E6) and the contract for the engine come with the next pull request. S2, S3,
S5 and S6 are simulated by the bench but not tested here.

## Deviations

**1. The instrument of P1 on the stream (14/12/2026, after E3a was read).** The first
reading of E3a counted 11 decreases of ΔF_algo beyond 1e-9 |F| in 3 360 batches, all at
batches with a pass. They come from the instrument, not from the estimator. A member who
joins and is shown nothing has no event that touches it, so the free energy did not count
it until the first pass visited it; its first term then entered F as a move of the
algorithm. For such a member q_i is the prior of the profiles, its expected
log-likelihood and its entropy cancel, and what is left is its prior term
(α − 1) Σ_q log θ_iq = 0.2 × 3 × log(1/3) = −0.659, for each of them. The instrument now
counts every present member at its arrival, as part of the data
(`OnlineMixedMembership._extend`; test
`test_a_member_who_joins_without_a_cell_does_not_lower_the_algorithmic_part`, which fails
without the change). `scripts/remeasure_p1.py` measured the 20 streams of E3a again with
that instrument: 0 decreases in 3 360 batches, the smallest algorithmic change +1.8e-4 |F|.
The estimator is the same: its final memberships and laws differ from the records of E3a
by at most 1.2e-10 (on the latent means alone, seed 4 differs by 0.017 on a co-cluster
whose vote rate sits at its floor of 1e-6, where no vote constrains the mean). The report
gives both readings: P1 refuted by the first instrument, confirmed by the corrected one.

## Added after the freeze, read by no verdict

On 14/12/2026, while the confirmatory runs were going and before any of them was read, the
report gained three measures that no verdict reads, asked for by the authors of the
predictions:

* next to e, the J gain of polishing per shown cell (`objective_per_cell_pol` minus
  `objective_per_cell_start`, already recorded at every setpoint): a large e with a small
  gain means a slow but harmless stretch of J, which reads as a problem of identifiability
  rather than of stability;
* in E3b, the rate ρ̂ of each stable setpoint of the second half (median and 10th and 90th
  percentiles), since κ depends on the moment and the reference of P2b only has the rate
  at the end of the run;
* in E3b, the bound κ_low given by the median of these rates and the share of cells
  visited, and the ratio of 1 − κ̂ to 1 − κ_low.

The records, the thresholds and the verdicts are unchanged.

Later the same day, once E3a had been read (its partial reading gave P5 inconclusive), the
report gained two more measures that no verdict reads, asked for by the same authors:

* the ratios of P5 with the TV weighted by the mass of the co-clusters, under the truth
  (the same weights for warm and cold) and under the fit itself (no weight for a
  co-cluster the fit leaves empty). `scripts/p5_weighted.py` computes again the cold
  refit of the last checkpoint for that. A co-cluster without votes leaves its latent mean
  free, and the plain mean weighs it like the others. The report prints the rule of P5
  applied to these ratios next to the verdict, which stays the one of the plain TV;
* the count of the final states on an edge of the domain of the response model: a vote
  rate at the floor or the ceiling of the engine (1e-6), a spread at its floor (0.3).

Reproducibility, checked the same day on seed 4, β = 1.2, EXACT. With the same code and
the same number of BLAS threads, a run ends in the same state bit for bit: twice with one
thread, twice with four, and the code of the job (before deviation 1) gives the record of
the job again. The warm trajectory does not depend on the number of threads. The cold
refit does, by up to 5e-7 in TV between one thread and four, since OpenBLAS splits the
large products by thread. Between the code before and after deviation 1, the memberships
differ by 1e-12 and the laws of the cells by 1e-13, but the latent mean of the co-cluster
of seed 4 that holds no votes moves by 0.017: no vote constrains it, so rounding sets it.

Once E7 had been read, the report also lists, for P7, the paired difference of e with its
SE, the share of seeds left in a worse local maximum, and each control of the polish that
failed with its two values of e (Aitken and full polish). The verdict is unchanged.

Once E3b had been read (P2b refuted on the ratio of 1 − κ̂ to the fixed-table rate), the
authors of the predictions asked for three controls of P2b, read by no verdict:

* the regression of the verdict with e two setpoints back as an instrument for e one
  setpoint back, which removes the attenuation of the slope by errors on e that are
  independent from one setpoint to the next;
* a coupled transient (`scripts/p2b_controls.py`): two copies of EXACT restarted at 132 h
  from the warm state, one with its memberships mixed with uniform ones (weight 0.1),
  see the same batches; the rate at which their gap in shares decays needs no polished
  setpoint and no plateau;
* the plateau of e over the second half against the bound mean(δ) / (1 − κ_ref^6) of
  statement 3b.

The report sets next to them the rate the linearisation gives on the stream: 1 − κ_low of
the setpoints plus the growth per batch of the shown cells, which dilutes a gap measured
in shares and which the fixed-table reference leaves out.

The instrument does not remove the gap for EXACT (OLS 10.0, IV 9.94 at R = 20), so the
gap is not attenuation. The authors of the predictions then traced it to the regression
itself: the slope of a norm e_b on its lag measures how long the norm persists, not the
contraction κ of the state. For x_b = K x_{b-1} + d_b with independent Gaussian inputs,
the slope of the L1 norm on its lag is about 0.70 when every mode contracts at 0.86 (the
correlation of |X| and |Y| for a Gaussian pair with correlation 0.86), and 0.41 to 0.46
when the modes spread over 0.3 to 0.86. A lower slope means a larger 1 − κ̂, hence a
larger ratio. The frozen regression was therefore mis-specified for this question; what
statement 3b predicts on the stream is the bound on the plateau and the contraction of
the state, which the coupled transient measures. The verdict of P2b stays as the frozen
rule gives it.

Once E4 had been read (P3 refuted: without drift, γ_min = 0.2 lowers e by 0.0042 ± 0.0017
against none, paired by seed), the report also lists, for P3, the best γ_min per drift,
the paired differences the rule reads, each failed control of the polish (all five at
share 1.0, seed 0, 204 h, on a batch already flagged and left out of e), and the two
measures of the error to the truth that PREDICTIONS.md names as exploratory: the TV of
the memberships to the truth at 216 h and the prequential regret per batch from 132 h.
The verdict is unchanged. Reading, by no rule: e moves by less than 5 % across γ_min at
every drift, and so do both errors to the truth. The scalar model behind P3 integrates
observations with the gain γ; A3 integrates E steps, and each visit of a member re-reads
every cell of that member, its oldest votes included. The floor therefore forgets old E
steps, made under older parameters (which is why it helps a little without drift), but
not old votes, where the drift lives. Following a drift needs a weight on the cells that
decays with their age, which no estimator of this protocol has.
