# Frozen predictions for PROTOCOL.md (online co-clustering study)

Written by the "dynamical system" thread on 14/12/2026, before any confirmatory run, to be copied as is into `studies/online-coclustering/PROTOCOL.md`. Theory: the note "Le co-clustering en ligne de Selene comme système dynamique" (Claude doc, 14/12). Measures: `mesures_banc.md` in this folder.

Origin tags: **Calculation** (derived, and checked on a toy model where stated), **Reading** (our interpretation of the theory), **Fact** (read in a source). A prediction is confirmed, refuted or inconclusive by the thresholds below, fixed now. Anything marked *exploratory* is reported but neither confirms nor refutes.

## Shared definitions

- **Variants.** EXACT: exact incremental EM. A3-stored, A3-recomputed: algorithm 3 with stored or recomputed contributions. A3-floor(γ_min): A3-stored with a floor γ_min on the member step. Cold: the engine refit from scratch at a checkpoint.
- **Seeds.** K ≥ 10 world seeds for every confirmatory claim. SE = standard deviation across seeds / √K. "Larger by 2 SE" means the difference of the means exceeds twice the SE of that difference.
- **Polished state** Ψ_pol^[b]: exact EM on the data up to batch b, started from the warm state, for 300 iterations, then extrapolated by Aitken: ŝ_pol ≈ ŝ_t + Δŝ_t ρ̂/(1 − ρ̂). It keeps the warm labels, so no alignment is needed. Control: on at least 5 batches per configuration, a polish run until the relative change of J falls below 1e-10; if the Aitken e_b differs from the full-polish e_b by more than 20 %, the polished measures of that configuration are inconclusive. A batch whose Aitken correction exceeds half of e_b is flagged and left out of regressions.
- **ρ̂**: the linear rate of exact EM near its fixed point (the spectral radius of DM, DLR 1977). Estimated from a log-linear fit of ‖ΔS^n_t‖₁ against t over iterations 100 to 300 of an exact EM started at the cold refit. It is **stable** if the fit over iterations 200 to 300 gives a 1 − ρ̂ within 25 % of the first. Otherwise the convergence is not linear, as expected near a maximiser on the boundary (β = 1), and P2 and P6 are inconclusive for that configuration.
- **Scale of κ.** Near 1, κ is compared on the scale 1 − κ: r = (1 − κ̂)/(1 − κ_high) and r_low = (1 − κ_low)/(1 − κ_high) ≈ 1 + (R − 1) f̄.
- **ŝ** = S^n / |Ω^[b]|: the expected counts of each co-cluster in each state, divided by the number of shown cells. Fixed size, no alignment.
- **e_b** = ‖ŝ_warm^[b] − ŝ_pol^[b]‖₁: algorithmic error to the local setpoint.
- **δ_b** = ‖ŝ_pol^[b] − ŝ_pol^[b−1]‖₁: motion of the setpoint. Batches with a label change are left out.
- **f_b** = Σ_{i visited in b} |Ω_i| / |Ω^[b]|, on batches without a pass; f̄ is its mean. R is the pass period.
- **Zero of φ**: φ_jl < 1e-12, on items with at least one shown cell. A **target zero** is also a zero of the cold refit, after Hungarian alignment of blocks. A **spurious zero** is a warm zero where the aligned cold φ_jl > 1e-3. A warm zero where the cold φ_jl lies between 1e-12 and 1e-3 is counted apart, as **between**, and enters neither share.
- If e_b cannot be polished at every batch, polish every Δ batches and compare κ̂_Δ^(1/Δ) to the per-batch predictions.

## P1. The free energy is a Lyapunov function (statement 2)

- **Claim (Reading, from the lemma of the positioning note).** For EXACT, the Neal-Hinton free energy F(q, Ψ), with each q_i stored at the last visit of member i, never decreases over a visit. On a growing table, its algorithmic part ΔF_algo (visits and M-step, data held fixed) never decreases either. This needs a response model that updates by maximum likelihood: OrdinalProbit or Categorical(smoothing=0) (**Fact**, docstring of `MixedMembershipBlockModel`).
- **Scenario.** E2 (fixed table, imposed visits, Zipf activity), several visit orders; E3 for ΔF_algo.
- **Confirmed if** no decrease beyond 1e-9 × |F| over all visits, orders and seeds.
- **Refuted if** any decrease beyond 1e-9 × |F|.
- *Exploratory*: for A3, the share of visits where F decreases and the size of the decreases, against the Monte-Carlo standard deviation of F.

## P2. Tracking speed and input-to-state stability (statement 3)

**P2a. Contraction on a fixed table.**
- **Claim (Calculation, linearisation near the fixed point, checked on a linear toy model in `controle_kappa.py`).** After a perturbation, e_b decays geometrically at a rate κ with
  κ_low = (ρ̂ (1 − f̄ (1 − ρ̂))^(R−1))^(1/R) ≤ κ ≤ κ_high = ρ̂^(1/R).
  κ_low holds when visits spread like the cells; κ_high when only the passes contract. Zipf activity puts κ in between, nearer κ_high when activity is concentrated. Toy check: uniform visits match κ_low to 0.001; Zipf visits fall between the two bounds in all 16 cases.
- **Scenario.** E2 with α = β = 1.2, so that the maximiser is inside the domain and the convergence is linear; R ∈ {5, 20}; two activity laws (uniform, Zipf). EXACT; A3-stored is exploratory.
- **Measure.** On a fixed table the increments decay like the error, so no polishing is needed: κ̂ = exp(slope of log ‖ŝ_b − ŝ_{b−1}‖₁ against b), from the first pass to the point where the increments reach 1e-10. In 1 − κ terms, the claim is 1 ≤ r ≤ r_low.
- **Confirmed if** 0.5 ≤ r ≤ 2 r_low in every configuration with a stable ρ̂ (the factor 2 covers the error on 1 − ρ̂).
- **Refuted if** r < 1/3 (slower than the passes alone) or r > 3 r_low in any configuration with a stable ρ̂.
- The lower end assumes the shared tables are refreshed once per batch. If EXACT runs an M-step after each visit, a value of r above r_low is reported, not counted against the claim, unless r > 3 r_low.

**P2b. Input-to-state stability on a growing table.**
- **Claim (Calculation, statement 3b).** e_b stays bounded and follows e_b = κ e_{b−1} + a δ_b + c + ε_b, with the same κ as on a fixed table.
- **Scenario.** E3 (S0), α = β = 1.2, A3-stored and EXACT, same R and activity law as P2a.
- **Confirmed if** the OLS slope of e_b against b over the second half is not significantly positive (t < 2), κ̂ < 1, a > 0, and (1 − κ̂) is within a factor 2 of (1 − κ̂_P2a).
- **Refuted if** that slope has t ≥ 2, or κ̂ ≥ 1, or (1 − κ̂) is off (1 − κ̂_P2a) by more than a factor 3.

## P3. The gain floor: a U-shaped curve under drift (statement 3b)

- **Claim (Calculation, scalar model in `controle_suivi.py`; Reading for its transfer to A3).** Without drift, a floor only adds noise. Under drift, a floor trades noise against lag, so the error is U-shaped in γ_min and its minimum moves up with the drift, as γ* ≈ (4δ²/(λσ²))^(1/3) with λ = 1 − κ.
- **Scenario.** E4: S0 (δ = 0) and S1 at three drift speeds δ1 < δ2 < δ3. A3-floor with γ_min ∈ {none, 0.02, 0.05, 0.1, 0.2}.
- **Measure.** Mean e_b over the second half, per γ_min, mean over seeds.
- **Confirmed if** at δ = 0 "none" is within 2 SE of the best γ_min; at δ2 and δ3 the minimum is at an interior γ_min (not "none", not 0.2) and beats both ends by 2 SE; and the best γ_min does not decrease from δ1 to δ3.
- **Refuted if** at all three speeds the error increases with γ_min and "none" is best, or if at δ = 0 some γ_min beats "none" by more than 2 SE.
- *Exploratory*: the best γ_min against γ* computed from the measured per-member contraction, drift and noise; report the ratio. The error to the truth, which also carries the lag of the data themselves.

## P4. The boundary is where stability is at stake

- **Calculation (sanity check, not a prediction).** The engine M-step sets φ_jl ∝ max(H_jl + β − 1, 0) (**Fact**, `blocks/mixed.py`). With β > 1, φ_jl ≥ (β − 1)/(n_j + L(β − 1)) > 0, where n_j is the number of shown cells of item j; likewise θ with α > 1. A zero with β = 1.2 is a bug.
- **Claim (Reading).** With β = 1, the engine default for items:
  - (a) zeros appear in every variant, the cold refit included, because the maximiser itself can sit on the boundary;
  - (b) the danger specific to the online algorithm is the spurious zero, which is absorbing: once φ_jl = 0, the expected count H_jl stays 0. Spurious zeros rank A3-recomputed > A3-stored ≥ EXACT, and persist until a cold reset;
  - (c) with β = 1.2, the warm-cold gap of A3-recomputed falls to that of A3-stored. **Fact**, internal note § 7.5: 3.2 % with β = 1, 0.4 % with β = 1.2.
- **Scenario.** E3 (S0), β ∈ {1, 1.2}, at every checkpoint.
- **Confirmed if**:
  - (a) at least 80 % of the target and spurious zeros of EXACT are target zeros;
  - (b) mean spurious zeros are larger for A3-recomputed than for A3-stored by 2 SE, and at least 90 % of the spurious zeros of a checkpoint are still zeros at the next one when no reset happens between;
  - (c) with β = 1.2, J_cold − J_warm per cell of A3-recomputed is within 2 SE of A3-stored.
- **Refuted if**:
  - (a) under 50 % of the target and spurious zeros of EXACT are target zeros;
  - (b) spurious zeros are not more frequent with recomputed contributions, or under 50 % of them persist;
  - (c) with β = 1.2, the gap of A3-recomputed stays above twice that of A3-stored.

## P5. Warm estimation costs no accuracy

- **Claim (Reading).** The algorithmic error stays below the statistical error. So the warm estimate is as close to the truth as the cold refit.
- **Scenario.** E3 (S0), A3-stored, A3-recomputed and EXACT, β ∈ {1, 1.2}.
- **Measure.** ratio = TV(warm, truth) / TV(cold, truth) on the tables, after alignment, at the last checkpoint, mean over seeds.
- **Confirmed if** ratio ≤ 1.1 for A3-stored and EXACT at both β, and for A3-recomputed at β = 1.2.
- **Refuted if** ratio > 1.5 for A3-stored or EXACT.
- *Exploratory*: A3-recomputed at β = 1 (expected above 1.3); the log-log slope of TV(cold, truth) against the number of shown cells (hypothesis: −1/2 ± 0.15).

## P6. Little information per member slows tracking (persistent excitation)

- **Claim (Reading; Fact for the rate, DLR 1977: the EM rate is the largest fraction of missing information).** Fewer shown cells per member means more missing information, so a larger ρ̂ and a slower κ.
- **Scenario.** E2, α = β = 1.2, same M, four levels of mean shown cells per member. Proposed {5, 10, 20, 40}; the bench checks on E2 that the levels move ρ̂ before freezing them.
- **Measure.** 1 − ρ̂ and 1 − κ̂ (as in P2a), per exposure level.
- **Confirmed if** 1 − ρ̂ increases at each step from the lowest to the highest level, and 1 − κ̂ does not decrease by more than 2 SE at any step.
- **Refuted if** 1 − ρ̂ decreases at some step by more than 2 SE, or if the four values of 1 − ρ̂ lie within 10 % of each other.

## P7. An adversarial arrival order biases the warm state

- **Claim (Reading).** The mean-field picture assumes the noise averages out. Arrivals sorted by group break that while they last. Once all members are in, statement 2 says any visit order converges, so a lasting effect can only come from a worse local maximum.
- **Scenario.** S4 (members arrive sorted by group) against random order, same final table; A3-stored and EXACT.
- **Measure.** During arrivals: mean e_b and the number of label changes. After the last arrival plus three passes: J_cold − J_pol per cell, and the share of seeds where it exceeds 0.01.
- **Confirmed if** e_b during arrivals is larger under S4 by 2 SE.
- **Refuted if** the difference is within 1 SE.
- *Exploratory*: the share of seeds left in a worse local maximum (J_cold − J_pol > 0.01 per cell), S4 against random order.
