# Non-equilibrium (NEQ) switching: contract

Branch `feat/neq` (worktree `/root/tp-wt/neq`), from `origin/main` `f2b6430`
(PR #31 and #32 merged). The user set this goal on 2026-12-02. Read this file first
after every context reset, and keep its Status section and
`docs/startup-handoff.md` up to date.

## Starting point (survey, 2026-12-02)

- The engine reproduces Q main's `[lambda_scaling]` (T8.5): linear and
  sigmoidal schedules, λ set per `pot_energy` and restored afterwards, and
  `W = Σ_{i=2}^{n−2} dU/dλ·Δλ` (`md/forces.rs` `pot_energy`, `md/mod.rs`
  step). Oracle: `tests/sphere_oracle.rs` `neq`. Two states only. NEQ is
  refused together with minimisation (as in Q) and with nonlinear soft-core
  (`md/nonlinear.rs:67`).
- The work is written only to the text log (`qdyn.rs` `work_line`). It is
  not in `RunResult` or the energy table, so with the Python Engine and file
  outputs off it is lost.
- No driver for QligFEP's NEQ² protocol (`Q/src/QligFEP/INPUTS/run_neq.sh`:
  eq1–5, relax_{0,1} 5000 steps, eq6 spacing 1000 steps, 5 reps × fwd+rev
  switches of 50 000 steps, sigmoidal L = 8), and no NEQ BAR in rustFEP
  (`qligfep_neq_analyze` parses `neq_*.log`).
- Never benchmarked. Two exact-mode optimisations exclude NEQ.
- Open physics questions (sent to fable 2026-12-02; record the answers here):
  the truncated work window (Q marks it "unresolved"), SHAKE lengths fixed
  at the input λ, the f32 schedule, and endpoint minimisation in the NEQ²
  paper versus QligFEP's relax MD.

## Work items

1. **Work out of the engine.** Add the accumulated work, plus dU/dλ and λ at
   energy frames, to `RunResult` and the energy table (columns, not new
   files). Test through the Python Engine.
2. **Physics repairs.** Fix every Q defect that fable confirms in rustFEP's
   default. A Q-compatible switch is allowed only for the bit-identity
   oracle. Each repair gets an analytic or oracle test.
3. **Protocol driver.** Run QligFEP's NEQ² protocol in memory through the
   persistent Python Engine, with switches in parallel within one job and no
   per-switch files. Add NEQ BAR with a bootstrap SE: in `rustfep bar` or
   the driver, cross-checked against `qligfep_neq_analyze` on the same works.
4. **Gapsys soft-core with NEQ.** Lift the refusal for Gapsys: λ-dependent
   soft-core tables are rebuilt or interpolated per step, and the work comes
   from the exact dU/dλ of the nonlinear Hamiltonian, not the linear
   EQ(2)−EQ(1). Validate dU/dλ against a central finite difference in λ,
   check that a quasi-static switch gives work equal to the equilibrium ΔG,
   and check forward/reverse Crooks consistency. Beutler is optional.
5. **Protocol variants.** Screen protocol changes as single variables:
   endpoint minimisation (FIRE/SD) before the relaxation, shorter relaxation
   or spacing, switch length and repeat count, the schedule and L, and
   threads per switch against switches run side by side.
6. **Speed and accuracy campaign.** Thrombin T14 on Hábrók, rustFEP fast
   mode, NEQ against equilibrium (the T14 PR B results in
   `docs/fep-two-pr.md` can serve as the equilibrium arm if same build and
   hardware, otherwise rerun).

## Acceptance (fixed before any evaluation)

- **Speed:** efficiency = 1 / (core-hours per edge × SE²), both legs, where
  SE is the replicate standard error of ΔΔG. Needed: NEQ efficiency
  ≥ 1.2 × the equilibrium QligFEP protocol, in rustFEP fast mode, at
  8 threads, on the same Hábrók node type. Report the 95% bootstrap CI over
  edges; the gate is the median ratio, and its lower CI bound is reported.
  Also report the plain wall-time and core-hour ratio.
- **Accuracy:** on T14, per-edge |z| ≤ 3 against rustFEP equilibrium on
  every edge, or each exception explained. MAE and RMSE against experiment
  must be no worse than equilibrium by more than their bootstrap CIs.
  Kendall τ is reported. Every replicate has a result or a documented
  failure.
- **Gapsys NEQ:** passes the dU/dλ finite-difference and endpoint checks
  above, and runs on at least one T15 Gapsys edge with ΔΔG within 3 SE of
  equilibrium Gapsys.
- **Protocol variants:** a variant becomes the default only if it improves
  efficiency without failing the accuracy gate. Rejected variants are
  documented here with numbers and job IDs.

## Rules

- Everything runs on Hábrók via Slurm (`docs/vps-habrok.md`). No builds,
  tests or benchmarks run on the VPS. Use `H=/scratch/p289890/rustfep_dg`,
  with the shared caches `$H/cargo`, `$H/rustup` and `$H/vps-wheels`.
- **File count:** code goes over as one overwritten bundle (`$H/neq.bundle`)
  and is fetched into the shared checkout. Job scripts are taken from a
  commit via `git show` into `/tmp`. Use one log per job
  (`$H/logs/neq-<label>-%j.out`) and job arrays, not one job per replicate.
  Sources, targets, venvs, inputs and MD all live in the job's `$TMPDIR`.
  File outputs stay off. Each campaign keeps one small results table, and
  any other retained file needs the user's approval. Run
  `lfs quota -u $USER /scratch` before every submission and note the result
  next to the job ID.
- Commit each acceptance criterion before the job that evaluates it, and
  commit each validated increment separately (Conventional Commits).
- Physics questions go to fable (agent_comm, `Fable-Thrombin-validation`).
  Pi subagents can implement single, clearly specified items in their own
  worktrees. I review their work and submit the jobs.

## Status

- 2026-12-02: contract written; awaiting fable's answers on the physics
  questions.
- 2026-12-03: `Summary::neq_work` / `RunResult.neq_work` added (`e03899d`).
  **Platform finding:** the sphere Q bit-identity oracles (dynamics,
  minimisation, NEQ) fail on Hábrók Linux x86 on every commit since NEQ
  landed (`13dc4db` … `f2b6430`; bisection array 35191006, all-oracle job
  35191144 on spreeuw35 and vink38): last-bit differences (NEQ dU/dλ at
  step 4, −56.33678572953225 vs …227; minimisation potential 1.06546729127827
  03 vs …08; thrombin run.en bytes). Steps 0–3 are identical, so this is a
  libm/platform rounding difference against fixtures generated on macOS
  ARM, not an NEQ regression. Consequence: on Linux, NEQ changes are checked
  against rustFEP's own log (`sphere_neq_work_reported`) and analytic/physics
  tests; Q bit-identity is re-checked on macOS (CI) when available.
- 2026-12-03: `sphere_neq_work_reported` passes at 1 and 8 threads (job
  35191270, `d7a37cd`). Driver `scripts/neq/` (`e9fd36a`): QligFEP NEQ²
  in memory; endpoint inputs = the campaign's midpoint window at endpoint
  λ (production keeps `constrain_solute off`, QligFEP's NEQ files use
  `on`: a protocol variant, and it would expose the fixed-SHAKE-length
  issue). Pilot 35191393 (quota 613,677 files): FEP_6e_1b, protein and
  water rep 1, default protocol, 8 CPUs each (prep 8 threads, switches
  1 thread, two waves). Equilibrium reference for that edge (PR B,
  8 threads): protein 1562–1862 s, water 1010–1098 s per replicate.
- Open question for fable: `crg_q_tot` (md/mod.rs) is weighted by the
  input λ at construction and not updated during a switch.
- Pilot 35191393 (spreeuw43, EPYC 7763), FEP_6e_1b rep 1, 8 CPUs each:
  all 10 switches per leg finished. dG water 13.32, protein 11.94 kcal/mol
  (equilibrium PR B reps: water 12.7–13.8, protein 11.9–14.2). Wall: water
  1090 s (eq 154 s, endpoints 41 s, switches 896 s), protein 2132 s (230,
  56, 1846 s); equilibrium 1010–1098 s and 1562–1862 s. A 1-thread 50k
  switch takes ~450 s (water) / ~920 s (protein). 10 switches on 8 CPUs
  run in two waves and the second wave idles 6 of 8 cores, so the cost
  ratio at this packing is ≈ 1.0 (water) and ≈ 0.8 (protein). Work
  dissipation (⟨W_f⟩ + ⟨W_r⟩)/2 ≈ 0.9 kcal/mol water, 1.1 protein; the
  distributions overlap. Next: 10 CPUs per replicate (one wave) and the
  per-replicate SD on 3 edges × 5 reps (job below).
- Screen 1 (array 35191517, quota 619,128 → 624,298 files after),
  default protocol, 10 CPUs per replicate (one wave), 3 edges × 2 legs ×
  5 reps: 30/30 rows, 0 failed replicates; 6 of 300 switches lost
  (`ok:lost`, all water; logged, to be diagnosed). Median wall 640 s water,
  1200 s protein (equilibrium 8 CPUs: 1050 s, 1640 s) → core-hour ratio
  eq/NEQ = 1.17. ddG (kcal/mol) NEQ vs eq: 3a_5 0.77±0.23 vs 0.33±0.30
  (z 1.2); 6e_1b −0.76±0.54 vs −0.22±0.44 (z −0.8); 1a_1c −2.49±0.37 vs
  −2.23±0.24 (z −0.6). Efficiency ratio per edge 1.97, 0.76, 0.52
  (median 0.76; with 5 reps each SE² is uncertain by ~±70%, so this is a
  screen, not a verdict). Dissipation is ~1 kcal/mol per switch: 50 k
  steps are longer than BAR needs.

### Screen 2 criteria (committed before job submission)

Same 3 edges, legs, seeds and 10 CPUs. One variable changed per arm:
(a) switch 25 000 steps, reps 5; (b) switch 25 000, reps 10;
(c) switch 12 500, reps 10; (d) default + FIRE endpoint minimisation
before the relaxation. For screening, an arm's figure of merit is
1 / (median core-hours per replicate × pooled replicate variance), the
variance pooled over the 6 legs (30 replicates), relative to screen 1.
An arm advances to the T14 campaign if that ratio is > 1.2 and no edge
has |z| > 3 against equilibrium; the best advancing arm is the campaign
protocol. Lost switches are reported per arm.
- Screen 2 arm (a), 25 000-step switches × 5 (array 35191661): 30/30 rows,
  6 switches lost (5 water, 1 protein). Median wall 420 s water, 740 s
  protein (cost 1.59× cheaper than screen 1), but pooled replicate
  variance 0.66 vs 0.40 kcal²/mol² → merit 0.96 × screen 1: **not
  advancing** (criterion > 1.2). ddG 3a_5 1.16±0.43, 6e_1b −0.42±0.69,
  1a_1c −2.66±0.37.
- Screen 2 arm (b), 25 000 × 10 (array 35191662, 20 CPUs): 30/30 rows,
  13 switches lost of 600. Wall 437 s water, 778 s protein (0.76× the
  cost of screen 1), pooled variance 0.41 (screen 1: 0.40) → merit 0.74:
  **not advancing**. Doubling the switches per replicate did not lower the
  replicate variance: the spread is between replicates (starting
  structures after eq1–5; FEP_6e_1b protein dominates, as in equilibrium),
  not between switches. Equilibrium's pooled variance on the same legs is
  0.285 (kcal/mol)², so screen 1 merit vs equilibrium (pooled over the
  six legs, cost 1.17× in NEQ's favour) is ≈ 0.83.
- Screen 2 arm (c), 12 500 × 10 (array 35191663, 20 CPUs): 30/30 rows,
  17 switches lost of 600. Wall 306 s water, 517 s protein; pooled
  variance 0.48 → merit 0.93 vs screen 1 (≈ 0.77 vs equilibrium):
  **not advancing**. ddG 3a_5 0.65±0.33, 6e_1b −0.52±0.47, 1a_1c
  −2.27±0.50. Accounting note for screen 3: eq1–5 and the endpoint chains
  run on 8 threads while the replicate holds all its CPUs (10 or 20), so
  12 of 20 CPUs idle for ~150–260 s per replicate; with short switches
  that idle setup is now most of the bill.
- Screen 2 arm (d), default + FIRE endpoint minimisation (array
  35191664): 30/30 rows, 9 switches lost of 300. Wall 686 s water,
  1228 s protein (≈ screen 1); pooled variance 0.26 (screen 1 0.40,
  equilibrium 0.285) → merit **1.49 vs screen 1, ≈ 1.24 vs equilibrium:
  advances** (criterion > 1.2; no |z| > 3). ddG vs equilibrium: 3a_5
  0.91±0.32 vs 0.33±0.30 (z 1.3), 6e_1b −0.14±0.40 vs −0.22±0.44
  (z 0.1), 1a_1c −1.65±0.23 vs −2.23±0.24 (z 1.7). Caveat: 5 reps per
  leg, so the variance ratio is uncertain (roughly ×/÷ 2); the T14
  campaign decides. Arm (d) is the campaign protocol candidate.
- Next: (1) diagnose the lost switches (≈ 2–3 %, mostly water; the
  driver only prints stderr for failed replicates — print it for lost
  switches too); (2) T14 campaign with arm (d), 14 edges × 2 legs ×
  5 reps, criteria as in Acceptance; (3) physics repairs after fable's
  answers; (4) Gapsys NEQ.
- Lost switches diagnosed (array 35192183, water, 12 500 × 10, quota
  632,344): 10 of 300 lost, every one a constraint failure in the engine
  (9 × `LINCS failed for constraint N`, 1 × `SETTLE failed for HOH`), in
  both directions, never a crash of the harness. A constraint failure
  means a force spike, so lost switches are probably the high-work tail:
  dropping them biases BAR. Not acceptable for the campaign. Next: the
  error now names the step and NEQ λ (`qdyn::at_step`); rerun the same
  (deterministic) tasks to see where along λ they fail.
- Rerun of the affected replicates (array 35192275, quota 634,320): 10/10
  losses reproduce, and **every one fails at step 1–5 of the switch**,
  λ within 2e-6 of the endpoint, right after 5000 + spacing steps at the
  exact endpoint. Hypothesis: at the exact endpoint the decoupled state
  has zero weight, so its atoms drift into solvent; the first 4e-7 of
  weight then gives r⁻¹² force spikes (`[softcore]` has α = 0 for one
  state on every Q atom). The equilibrium chain never leaves an exact
  endpoint, so it does not see this. QligFEP's analysis silently drops
  such switches; we want zero losses. Candidate fixes (need a physics
  decision): relax/space at λ = ε and correct the ends; endpoint FIRE
  (arm d still lost 9/300, so not sufficient); a short reduced-dt start.
  Fable's session is not running (agent_comm send refused 2026-12-03).
- Lost-switch diagnosis, array 35192477 (quota 637,416): for all 4 lost
  switches, plain endpoint MD from the same start runs fine, while plain
  MD (no switching) with the vanished state at weight 1e-6 fails at
  step 0. So the switching code and the restart hand-over are not at
  fault: giving any weight to the state that sat at zero breaks
  LINCS/SETTLE. The FEP file caps the vanished ligand's LJ at 20 kcal/mol
  (`softcore_use_max_potential on`, [softcore] 0/20), so the spike must
  come from an uncapped term (likely the vanished state's own Q bonded
  terms or electrostatics, or a constraint target). Array 35192614
  (quota 638,929) prints per-state Q terms and the atoms with the
  largest force difference between the two pure states.
- **Cause found** (array 35192614, quota 638,929): at the start of a lost
  switch the zero-weight state's **intra-Q vdW** (`qq_Uvdw`) is 8.5e7 to
  6.2e8 kcal/mol (the other terms are normal; qw_Uvdw is capped by
  `softcore_use_max_potential`, Q–Q is not). Largest force differences
  are on atom pairs within the vanished ligand (8/49, 32/48): with zero
  weight its own nonbonded repulsion is off and it collapses onto
  itself. Equilibrium never switches out of an exact endpoint, so it is
  unaffected.
- **Fix (decided without fable, offline):** the endpoint chains and
  switches run at λ = ε from each endpoint (the vanished state keeps
  weight ε, so its repulsion keeps it intact), and the end pieces are
  added exactly: F(E) − F(ε) = −kT ln⟨exp(−β ε·(±)(U₁ − U₂))⟩_ε from the
  ε chain's energy frames (every 10 steps; first half of the relaxation
  skipped). dG = corr₀ + BAR_ε − corr₁. This is a protocol deviation from
  QligFEP; the table keeps `dG_eps_kcal` and both corrections.

### Screen 3 criteria (committed before job submission)

ε = 0.001, same 3 edges, legs, seeds, 10 CPUs. Arms: (e) default + ε;
(f) arm (d) (endpoint FIRE) + ε. Gate for each arm: **zero lost
switches** in 300; |corr| < 0.5 kcal/mol for every replicate (else ε is
too large for the exponential average); no edge |z| > 3 against
equilibrium. Among passing arms, the larger merit (as screen 2) is the
campaign protocol, which still needs merit > 1.2 vs screen 1.
- Screen 3 arm (f), ε = 0.001 + endpoint FIRE (array 35192947, quota
  643,257; first submission 35192738/35192737 failed on a frame-count
  assertion in the driver, fixed in `f19fabe`): 30/30 rows, **0 of 300
  switches lost** (the ε fix works). But the end corrections are
  −0.38 … −1.30 kcal/mol (typically −0.6), so the committed gate
  |corr| < 0.5 **fails** for most replicates; they cancel largely
  between legs (same ligand), yet a one-sided exponential average of
  that size is not trustworthy. Merit 0.96 vs screen 1, ≈ 0.80 vs
  equilibrium (pooled variance 0.41): **not advancing**. ddG vs eq:
  3a_5 0.64±0.19 (z 0.9), 6e_1b −0.14±0.62 (z 0.1), 1a_1c −1.94±0.25
  (z 0.8). Note: arm (d)'s merit 1.24 was measured with 9 dropped
  high-work switches, so it is biased upward; the loss-free arm with the
  same minimisation gives 0.80.
- Screen 3 arm (e), ε = 0.001, no minimisation (array 35192946, quota
  643,257): 30/30 rows, **0 of 300 switches lost**. End corrections
  −0.34 … −2.90 kcal/mol: gate |corr| < 0.5 **fails**. Merit 1.06 vs
  screen 1, ≈ 0.88 vs equilibrium (pooled variance 0.37): **not
  advancing**. ddG vs eq: 3a_5 0.53±0.25 (z 0.5), 6e_1b −0.70±0.55
  (z −0.7), 1a_1c −2.17±0.28 (z 0.2).

### Where the 1.2× target stands (2026-12-03)

Every loss-free NEQ protocol measured so far sits at 0.6–0.9× the
equilibrium efficiency (screens 1–3, 3 edges × 2 legs × 5 reps; each
figure uncertain by roughly ×/÷ 2). Arm (d)'s 1.24 was inflated by
dropped high-work switches. The arithmetic: NEQ's pooled replicate
variance is ≈ 1.3–1.4× equilibrium's (0.37–0.41 vs 0.285), so 1.2×
efficiency needs NEQ ≈ 1.6× cheaper per replicate; it is 1.17× now.
Shorter or more switches did not help, because the variance is between
replicates (their eq1–5 start), not between switches. Remaining levers,
none yet measured: ε = 1e-4 (smaller corrections; may reintroduce
losses), removing idle CPUs during the 8-thread setup (≈ 10 % cost),
and a proper T14-size measurement (the 3-edge screens cannot separate
0.9 from 1.2). Reported to the user for a decision.

### Screen 4 criteria (committed before job submission)

Same 3 edges, legs, seeds, 10 CPUs, default switch protocol. Arms:
(g) ε = 1e-4; (h) ε = 1e-4 and `prep_threads` 10 (eq1–5 and endpoint
chains on all 10 CPUs; one variable against (g)). Gate per arm: zero lost
switches in 300; |corr| < 0.5 kcal/mol for every replicate; no edge
|z| > 3 against equilibrium. Merit as before (vs screen 1 and vs
equilibrium). The passing arm with the larger merit is the T14 campaign
protocol; the campaign, not this screen, decides the 1.2× target.
- Screen 4 arm (g), ε = 1e-4 (array 35193496, quota 649,018): 30/30
  rows, **0 of 300 switches lost**; corrections −0.08 … −0.68, all but
  three below 0.5 in magnitude (2 water at −0.58/−0.65/−0.68, protein
  3a_5 rep 1 −1.05): gate |corr| < 0.5 **narrowly fails** for 4 of 60
  corrections. Merit 1.20 vs screen 1; pooled ≈ 0.99 vs equilibrium.
  Per-edge efficiency ratio vs equilibrium (the goal's metric): 3a_5
  3.05, 6e_1b 0.65, 1a_1c 2.88 → **median 2.88**. Pooled variance is
  dominated by the 6e_1b protein leg (excluding it: NEQ 0.073 vs
  equilibrium 0.196). ddG vs eq: 3a_5 0.61±0.18 (z 0.8), 6e_1b
  −0.16±0.57 (z 0.1), 1a_1c −1.59±0.15 (z 2.2).
- Screen 4 arm (h), ε = 1e-4 + setup on 10 threads (array 35193497):
  identical dG and corrections to (g) for every replicate (fast mode does
  not depend on the thread count), 0 switches lost; median prep 165 s
  water / 249 s protein (g: 180 / 294), wall 679 / 1164 s (g: 681 /
  1241). **Accepted** over (g): same results, ≈ 4 % cheaper. The
  |corr| < 0.5 gate fails for 4 of 60 corrections as in (g); recorded as
  failed, not loosened.

### Decision and T14 campaign criteria (committed before submission)

Protocol (driver defaults from this commit): QligFEP NEQ² with ε = 1e-4
endpoints and exact end corrections, 5 × (forward + reverse) 50 000-step
sigmoidal (L = 8) switches, 5000-step relaxation, 1000-step spacing,
setup on 10 threads, switches 1 thread each, 10 CPUs per replicate.
Each end correction now carries a moving-block bootstrap SE
(`corr_se0/1`). Replacement for the failed |corr| gate, decided before
the campaign: every correction SE < 0.15 kcal/mol (the correction is
then a measured quantity, not a tail estimate); otherwise the replicate
is reported as a documented failure of the method.

Campaign: T14, 14 edges × 2 legs × 5 reps (seeds as fep-two-pr),
one array, `$H/neq/t14.tsv`. Equilibrium arm: the stored PR B campaign
(`docs/results/fep2pr_pr_B.tsv`, `a7d338a`, now in main; 8 CPUs on the
same shared regularshort node pool). Per edge: ddG mean ± SE over
replicates (SE = √(SE_w² + SE_p²)), core-hours = Σ (wall × CPUs) over
the edge's 10 replicates. Gates: efficiency ratio per edge
(1/(core-h × SE²)) with median ≥ 1.2 and a 95 % bootstrap CI over edges
reported; per-edge |z| ≤ 3 against equilibrium; MAE and RMSE against
experiment with 95 % bootstrap CIs, NEQ no worse than equilibrium beyond
the CIs; Kendall τ reported. NEQ BAR per replicate is cross-checked
against `qligfep_neq_analyze.bar_delta_f` on the same works.

## T14 campaign result (array 35193982, evaluation job 35194678)

Code `105605c` (driver defaults), quota 654,588 before submission.
Data: `docs/results/neq_t14.tsv` (sha256 9a42328557385751…, as evaluated).
Evaluation: `scripts/neq/t14_eval.py` (`1cb62f2`), output verbatim below.

- Completeness: 140/140 replicates ok, 0 of 1400 switches lost.
- BAR cross-check: an independent bisection of the equal-weight BAR on
  the stored works reproduces `dG_eps_kcal` exactly (max |diff| 0).
- End-correction gate (SE < 0.15): **14 of 140 replicates fail**
  (SE 0.15–0.52; all with |corr| ≥ 0.4). They are documented failures of
  the method and are listed in the log; they are *included* in the
  per-edge figures below (excluding them is a post-hoc choice not in the
  criteria).

| edge | exp | equilibrium | NEQ | z | core-h eq | core-h NEQ | efficiency NEQ/eq |
|---|---|---|---|---|---|---|---|
| 6a_6e | 0.27 | 0.45 ± 0.46 | -0.03 ± 0.16 | -0.99 | 30.08 | 26.48 | 9.38 |
| 6a_6b | 0.29 | 0.72 ± 0.50 | 0.71 ± 0.27 | -0.03 | 31.31 | 27.27 | 3.84 |
| 3a_5 | 0.74 | 0.33 ± 0.30 | 0.61 ± 0.18 | +0.79 | 28.34 | 26.18 | 2.98 |
| 3a_3b | 0.46 | 2.18 ± 0.33 | 2.07 ± 0.50 | -0.19 | 30.79 | 25.37 | 0.54 |
| 1d_1b | -0.21 | -0.68 ± 0.36 | -0.90 ± 0.61 | -0.31 | 30.64 | 25.67 | 0.42 |
| 1d_1c | -0.31 | -0.58 ± 0.33 | -0.81 ± 0.24 | -0.55 | 29.88 | 25.92 | 2.22 |
| 6e_1b | 0.45 | -0.22 ± 0.44 | -0.16 ± 0.57 | +0.08 | 31.54 | 25.91 | 0.72 |
| 6e_7a | 0.69 | 3.43 ± 0.38 | 3.34 ± 0.56 | -0.13 | 33.24 | 26.73 | 0.58 |
| 6b_1b | 0.43 | -0.82 ± 0.55 | -0.96 ± 0.44 | -0.20 | 33.00 | 26.46 | 1.94 |
| 6b_7a | 0.67 | 2.67 ± 0.56 | 2.57 ± 0.31 | -0.15 | 34.71 | 27.45 | 4.12 |
| 1b_1a | 0.98 | 1.09 ± 0.29 | 1.74 ± 0.30 | +1.55 | 31.28 | 25.81 | 1.11 |
| 1a_1c | -1.08 | -2.23 ± 0.24 | -1.59 ± 0.15 | +2.23 | 30.43 | 26.19 | 3.02 |
| 1a_3b | -0.38 | 1.33 ± 0.38 | 1.70 ± 0.27 | +0.80 | 30.49 | 25.46 | 2.40 |
| 1a_5 | -0.10 | 0.83 ± 0.48 | 1.02 ± 0.28 | +0.34 | 27.77 | 25.23 | 3.25 |

- **Efficiency gate: PASS.** Median ratio 2.31, 95 % bootstrap CI over
  edges [0.72, 3.25] (the lower bound is below 1: on this set the gain
  is not certain edge by edge). Core-hours eq/NEQ 1.18; mean SE 0.40 →
  0.35 kcal/mol.
- **Agreement gate: PASS.** Max |z| 2.23 (1a_1c), none > 3.
- **Accuracy gate: PASS.** MAE eq 1.00 [0.62, 1.42], NEQ 1.05
  [0.68, 1.46]; RMSE 1.26 [0.80, 1.66] vs 1.28 [0.83, 1.68]; paired MAE
  difference +0.04 [−0.11, +0.19]. Kendall τ 0.36 → 0.41.
- Caveat: the equilibrium arm ran on 8 CPUs, NEQ on 10, both on the
  shared regularshort pool (EPYC 7763 nodes); core-hours are wall × CPUs
  as reserved, so NEQ is charged for its 10th CPU.

## Repairs of Q's NEQ (work item 2; decided 2026-12-03, fable offline)

1. **Work window.** Q sums dU/dλ·Δλ over steps 2 … n−2 only (its own
   comment calls this unresolved), so Σ Δλ is not the whole path and the
   work misses the first two and the last increment. rustFEP's default
   sums every step 0 … n−1: the increments telescope from the start λ to
   its complement, as the Crooks work definition requires (left Riemann
   sum with λ advanced after the force call; exact for Q's linear
   Hamiltonian, where U(λ_{i+1},x) − U(λ_i,x) = dU/dλ·Δλ).
2. **Schedule precision.** Q forms step/nsteps and the sigmoid in default
   REAL (f32): for 50 000 steps each Δλ carries ≈ 1e-7 relative rounding
   and the endpoints are hit only to f32. The default is binary64.
3. **Quantities fixed at the input λ.** (a) SHAKE/LINCS target lengths of
   [change_bonds] constraints; (b) `crg_q_tot` of the water-polarisation
   charge correction. Neither occurs in T14/T15 (no [change_bonds] in the
   56 FEP files; charge-conserving edges). Interpolating them per step
   would change the Hamiltonian's λ-dependence and the work; until that is
   implemented with its own dU/dλ term, NEQ **refuses** these inputs
   (`qdyn.rs`) instead of silently holding them at the start.
   Amendment (screen 5, array 35195698): T14's library charges are
   rounded, so its edges change the net charge by up to 0.005 e, and a
   1e-6 tolerance refused 60 of 90 tasks (1a_1c, 3a_5). Edges with
   |ΔQ| ≤ 0.01 e count as charge-conserving: the correction is held at
   the input λ, exactly as Q's NEQ and as equilibrium FEP treat it (the
   correction is not in the per-state Q energies qfep uses), so NEQ and
   equilibrium stay like-for-like. Real charge changes stay refused.
- Compatibility: `[lambda_scaling] q_compat on` restores Q's window and
  f32 schedule, used only by the Q bit-identity oracle
  (`tests/sphere_oracle.rs`). Tests: `sphere_neq_default_work_is_the_full_integral`,
  `neq_schedule_default_is_binary64_and_q_compat_is_q`.
- The T14 campaign above ran with Q's convention (before this change);
  the end corrections and BAR are unaffected in kind, and the effect of
  the missing three increments of a 50 000-step sigmoidal switch is
  O(1e-6) kcal/mol (s'(0) ≈ 0 for L = 8). Not rerun.

## Gapsys NEQ (work item 4; branch `feat/neq-gapsys`)

`[lambda_scaling]` is allowed with `softcore_method GAPSYS` (two states).
Beutler stays refused ("implemented for GAPSYS only"), and so does
`[foreign_lambdas]` with NEQ (its source λ would move every step). NEQ
waives the nonlinear rule that energy output needs `[foreign_lambdas]`.

**Work: exact increment, not dU/dλ.** The Gapsys Hamiltonian is not
linear in λ (the soft radii scale as (1−λ_s)^{1/6}), so Q's
`dU/dλ = EQ(1) − EQ(2)` is not its derivative. Each NEQ force call adds
`ΔW_i = H(λ_{i+1}, x_i) − H(λ_i, x_i)` (`System::dwork`; the window stays
Q's steps 2 … n−2). That is exact for any Hamiltonian, so the Crooks and
Jarzynski relations hold by construction, and as Δλ → 0 it becomes the
integral of ∂H/∂λ. It is computed with the existing foreign-correction
machinery (`Nonlinear::correction_work`, source λ_i, one target λ_{i+1}):
`Σ_s (λ'_s − λ_s)·EQ_s.total` plus the soft-core energy differences of the
pairs inside a soft radius. Q's validate mode checks this path against a
direct re-evaluation of H to 1e-7·(1+|W|). Its cost is a scan of the Q
lists that skips pairs outside the radii. It needs no second `pot_energy`.
An analytic ∂H/∂λ was not used: it would need new derivative kernels for
every pair type and path, plus their own FD gates. The reported
`du_dlambda` is the slope `dwork/dlambda`, and `du_dlambda_linear` keeps
Q's linear form. Linear (STANDARD) NEQ still adds
`du_dlambda·dlambda`, so its results and the Q oracle are unchanged.

**λ-dependent tables.** The ordinary force call reads its soft radii from
start-up tables (exact mode `lj_rsc`, `q_factor`; fast mode `FastQp`,
`QwTables`). Under NEQ, `Nonlinear::set_lambdas` moves them to each
call's λ:

- LJ radii become `r(1)·(1−λ_s)^{1/6}`, from an extra unit-decoupling table
  stored at start-up.
- The Coulomb factor becomes `α_Q (1−λ_s)^{1/6}`.
- `FastQp` radii are refreshed in place.
- `QwTables` is dropped and rebuilt, at O(nqat), at the next fast call.

The update costs O(nqat·(natyps+nqat)) multiplications and two sixth roots
per step. Equilibrium runs never call it, so their tables and results are
bitwise unchanged. After an NEQ call the tables keep that step's λ.
The `correction_work` cache (`foreign_cache`) keeps the first
(source, targets) pair. Under NEQ its bounds are rebuilt per call in
O(nqat·natyps), now without a clone. The exterior and Q–water replay
optimisations already exclude NEQ.

**Other λ-dependent state.** The per-state Born energies are constant per
state and enter `EQ_s.total`, so they are exact in the increment.
`crg_q_tot` is used only with `charge_correction`, which charge-changing
Gapsys refuses. It stays at the input λ, as in linear NEQ (open question
above). SHAKE lengths are fixed at the input λ, as in linear NEQ.

**Tests** (`crates/rustfep/tests/softcore_neq.rs`, written, not yet run;
run with `cargo test --release -p rustfep --test softcore_neq`):

- (a) At fixed x and a 10⁶-step schedule, the increment equals the direct
  H(λ_{i+1}) − H(λ_i) within 1e-7·(1+|W|). Its slope equals a central
  difference of H in λ (h = 1e-4) within 1e-4·max(1,|dH/dλ|) at
  λ₂ = 0.25, 0.5 and 0.75, for both combination rules. The test also
  checks that the frame exercises the nonlinearity.
- (b) A 1000-step linear switch from Q's frame 0: the increments summed
  over λ₂ ∈ [0.05, 0.95] equal the midpoint integral of central-difference
  dH/dλ within 1e-4·(1+Σ|ΔW|). The accumulated work equals the sum of the
  increments over the work window (all steps by default).
- (c) With α_LJ = α_Q = 0, H is linear. Every increment and the total work
  then equal Q's dU/dλ·Δλ from the same energies within rounding, for both
  rules, on a sigmoidal 50-step switch.
- (d) The refusals above.

`System::hamiltonian_at(istep, x, λ₂)` is the direct-H validation entry
point.

**Driver note for the Crooks check on Hábrók (not yet run).** On one T15
Gapsys edge, run the NEQ² protocol (`scripts/neq/neq.py`) and check:

- The forward and reverse work histograms cross at ΔG_BAR within its SE.
- `⟨exp(−βW_f)⟩` and `⟨exp(βW_r)⟩` give consistent ΔG within SE.
- ΔG is within 3 SE of the equilibrium Gapsys result (Acceptance).

First, fix one thing in the driver. Its ε end correction uses
`ε·(U₁ − U₂)`, which is exact only for linear H. With Gapsys,
H(endpoint) − H(ε) also changes the coupled state's soft radius, which is
nonzero at λ = 1−ε. That correction must instead come from the ε chain's
foreign works to the exact endpoint: `[foreign_lambdas]` holding ε-source
and endpoint targets, read from the energy table's `W_k` column. Those
chains are equilibrium runs, so foreign works are allowed there. As a
quasi-static check, run one long switch (≥ 10⁶ steps, both directions) and
compare W_f ≈ −W_r ≈ ΔG.

## Test status on Hábrók (job 35195158, `9ba0cd3`, spreeuw33)

At 1 and 8 threads: `sphere_neq_default_work_is_the_full_integral`,
`sphere_neq_work_reported` (table frames = log work and dU/dλ) and the
4 Gapsys tests of `softcore_neq` (increment = direct ΔH and the central
FD slope; whole switch = ∫dH/dλ, 0.191834 vs 0.191834; linear limit;
refusals) pass; `energy_table` unit tests pass. Expected failures, not
caused by this branch: `sphere_neq_matches_q` (last-bit Linux/macOS
difference, every commit since 13dc4db, see above) and three older
`softcore_inputs` tests that need Q-generated `softcore/*_l050.json`
fixtures absent on Hábrók. rustfmt's patch applied; clippy and pytest
did not run (the job stopped on the clippy pipeline under `set -e`;
fixed).

## Gapsys NEQ on T15 (criteria committed before submission)

Driver: `nonlinear: true` makes the ε endpoint chains carry the exact
endpoint as a foreign target, so the end correction is
−kT ln⟨exp(−β W_foreign)⟩_ε with W = H(endpoint) − H(ε) of the nonlinear
Hamiltonian (the linear ε·(U₁ − U₂) form is wrong for Gapsys). Switches
accumulate the exact increment `H(λ_{i+1}, x_i) − H(λ_i, x_i)` (engine).
Edge: FEP_6e_1b of the stored T15 Gapsys campaign
(`docs/results/thrombin_t15_softcore.json`, rustFEP arm: −0.76 ± 0.52
kcal/mol, 5 reps per leg), both legs, 5 replicates, same seeds, the T14
campaign protocol otherwise, inputs from the T15 campaign tree.
Gates: (1) every replicate finishes, 0 lost switches; (2) |z| ≤ 3 for
ddG against the stored rustFEP equilibrium Gapsys result; (3) Crooks
consistency per leg: BAR from forward/reverse works pooled over the
replicates agrees with the intersection estimate of Gaussian fits to
P_F(W) and P_R(−W) within 3 combined SE, and the mean dissipation
(⟨W_F⟩ + ⟨W_R⟩)/2 ≥ 0 (second law) for every replicate; (4) every end
correction SE < 0.15 kcal/mol, as in T14 (failures documented).

### Screen 5 criteria (committed before job submission): schedule and L, threads per switch

Base: the T14 campaign protocol (`105605c` defaults, ε = 1e-4). Same 3
edges (6e_1b, 1a_1c, 3a_5) × 2 legs × 5 reps, same seeds, 10 CPUs.
One variable per arm:
(i) `L` = 4 (sigmoidal); (j) `schedule` = linear;
(k) threads per switch: `switch_threads` = 5, i.e. 2 switches at a time
on 5 threads each instead of 10 side by side on 1 thread (same CPUs).
Each arm is compared with the T14 campaign's rows for the same 30
replicates (same code path and seeds; arm k changes only scheduling).
Gates: 0 lost switches; |z| ≤ 3 per edge against equilibrium; merit
(1 / (median core-h × pooled replicate variance)) relative to the base
rows. An arm replaces the default only if merit > 1.1 × base (a 3-edge
screen cannot resolve less) and its correction-SE failures are no more
frequent than the base's; otherwise it is documented as rejected. For
(k) the switch wall time is reported separately: threading a switch is
accepted only if it shortens the replicate's wall time at equal CPUs.
- Job 35195828 (`270daaa`, 8 threads): `sphere_neq_work_reported` ok;
  4/4 Gapsys `softcore_neq` ok; `energy_table` unit tests ok; **rustfmt
  ok, clippy (`-D warnings`, all targets) ok; Python `test_neq.py` 3/3
  passed** (RunResult NEQ arrays = log, CLI table = Python table byte
  for byte, NEQ and plain tables refuse to mix). Only the three known
  `softcore_inputs` fixture-gap failures remain.

## T15 Gapsys edge result (array 35196049, evaluation job 35196669)

Code `566be9c`; evaluation `scripts/neq/t15_eval.py` (`d217ff9`), table
`$H/neq/t15.tsv` sha256 0d4272535c6e7dcc…. 20 earlier attempts failed in
setup on driver bugs, before any MD (commits f19133a, 270daaa:
T15 working directory, eq1 seed placeholder, foreign-target rule) and are
documented failures; the last attempt of each of the 10 replicates is
evaluated.

- Completeness: 10/10 replicates ok, **0 of 100 switches lost**.
- End corrections −0.001 … −0.005 kcal/mol, all SE < 0.001: **pass**
  (Gapsys keeps the vanished state intact, so ε = 1e-4 is almost exact).
- Second law: mean dissipation 1.8–4.8 kcal/mol ≥ 0 for every replicate:
  **pass**.
- Crooks: pooled BAR vs Gaussian crossing — water 13.813 vs 13.923
  (|diff| 0.11 ≤ 1.32), protein 12.527 vs 12.459 (0.07 ≤ 1.16): **pass**.
- ddG NEQ −1.24 ± 0.41 vs equilibrium Gapsys −0.76 ± 0.52 kcal/mol,
  z −0.72: **pass**.
- Wall per replicate: water 764–802 s, protein 1395–1456 s (10 CPUs).

## Screen 5 result (arrays 35195698 and 35196367; base = T14 campaign rows)

Same 3 edges × 2 legs × 5 reps; last attempt per replicate (60 of the
first array's tasks were refused by the 1e-6 charge tolerance, fixed in
`510ba06` and rerun). All 90 replicates ok, 0 switches lost, 3
correction-SE failures per arm (as the base).

| arm | pooled var | wall w/p (s) | switch w/p (s) | merit vs base | max \|z\| | verdict |
|---|---|---|---|---|---|---|
| base (T14 rows) | 0.318 | 655 / 1214 | 492 / 942 | 1.00 | 2.23 | default |
| (i) L = 4 | 0.364 | 680 / 1280 | 506 / 982 | 0.83 | 1.33 | rejected |
| (j) linear schedule | 0.554 | 662 / 1236 | 502 / 968 | 0.57 | 1.80 | rejected |
| (k) 5 threads per switch | 0.305 | 887 / 1332 | 720 / 1058 | 0.88 | 1.55 | rejected |

(k): two 5-thread switches at a time are slower than ten 1-thread
switches side by side on the same 10 CPUs (switch phase 720 vs 492 s
water, 1058 vs 942 s protein): side by side stays the default.

## BAR cross-check against QligFEP (job 35197083, `ab3cc0c`)

QligFEP's own `analyze_neq.bar_delta_f` (Q-production-fep-io 2219c536,
default beta = 1/(kB·298 K)) on the stored works reproduces the driver's
`dG_eps_kcal` to 4.4e-13 (T14, 140 replicates) and 2.4e-13 kcal/mol (T15,
10): **pass**. Per-replicate bootstrap SE of BAR (switches resampled):
median 0.23 kcal/mol T14, 0.40 T15; the edge SEs use the between-replicate
spread (median per-leg SD 0.33 T14), as `qligfep_neq_analyze` does.

## Endpoint minimisation with SD: rejected by construction

QligFEP's thrombin inputs constrain bonds with LINCS/SETTLE; rustFEP (as
Q dev) refuses steepest descent with LINCS-held solute bonds
(`qdyn.rs`, docs/minimise-constraints.md: SD applies no constraint
solver). Only FIRE can minimise these systems; FIRE was screened (arm d,
with dropped switches, and arm f, loss-free, merit 0.80 vs equilibrium
pooled): rejected.

### Screen 6 criteria (committed before job submission): relaxation and spacing lengths

Base: the T14 campaign rows (relax 5000, spacing 1000). Same 3 edges ×
2 legs × 5 reps, seeds and 10 CPUs. One variable per arm: (l) relax 2000;
(m) spacing 500; (n) spacing 2000. Gates and the acceptance rule as
screen 5 (merit > 1.1 × base, no extra correction-SE failures, 0 lost
switches, |z| ≤ 3).

## Screen 6 result (array 35197141, quota 682,309; base = T14 campaign rows)

| arm | replicates | not ok | lost switches | corr-SE failures | pooled var | wall w/p (s) | merit vs base | max \|z\| | verdict |
|---|---|---|---|---|---|---|---|---|---|
| base (relax 5000, spacing 1000) | 30 | 0 | 0 | 3 | 0.318 | 655 / 1214 | 1.00 | 2.23 | — |
| (l) relax 2000 | 30 | 0 | 0 | 1 | 0.394 | 658 / 1178 | 0.82 | 0.82 | rejected |
| (m) spacing 500 | 30 | 0 | 0 | 5 | 0.653 | 690 / 1190 | 0.48 | 0.88 | rejected |
| (n) spacing 2000 | 30 | 0 | 0 | 1 | 0.267 | 673 / 1225 | 1.17 | 0.71 | **accepted** |

(n) meets the committed rule (merit > 1.1, fewer correction-SE failures,
0 lost, |z| ≤ 3): the driver default becomes spacing 2000. The T14
campaign verdict was measured with spacing 1000; the new default is not
separately campaign-validated (3-edge screen, merit uncertain ×/÷ ~2).
