# GPU / audit findings (started 2026-11-14, updated 2026-11-18)

> **Start with `notes/OVERVIEW.md`:** the plain-language summary of everything. This file has the numbers.


Box: `omen` (RTX 4090, shared lab machine, 62 GB RAM, /home 98% full).
Code is in `~/sarayu/stable-worldmodel`, outputs in `runs/`, tmux session
`sarayu-physwm`.
Raw outputs:
- `runs/solver_audit.json`
- `runs/r1` to `runs/r5`
- `runs/ssl/`
- `runs/debug/*.log`
- `runs/logs/`

Sections 1–6 are the audit and debugging; sections 7–11 are the experiments.
Significance (*) means the 95% paired-bootstrap CI excludes 0.

## TL;DR (current, 2026-11-15)

1. **What Path B is trained against decides everything** (sections 7, 8).
   - Path A target (v1): grounding *hurts*. Gain −0.0026*, −0.0077*,
     −0.0068* over 3 runs.
   - Real s_next target (on context steps, scored on held-out query):
     grounding *helps*. Exact cell positive on 4 of 4 runs (3 significant).
     Contact 1.5: +0.0050*.
2. **Why: the teacher is θ-blind** (section 9). Path A's prediction has
   correlation 0.03–0.06 with the θ-dependent part of s_next. Its error is
   4–5× the whole θ effect, which sits in the rare contact steps (top 10% of
   steps hold 96–99% of it). The grounded probe reaches corr about 0.75.
3. **Label-free prediction objectives don't put θ in the latent** (section 10).
   - Path A, episode-invariance SSL and context-conditioned prediction all
     give θ R² ≈ 0.
   - They encode position and speed instead. This is "representation
     laziness": θ is a tiny share of any prediction loss.
4. **There's an amortisation gap; test-time solver fitting closes it**
   (sections 10, 11).
   - A per-window free fit (label-free) beats every encoder trained through
     the solver.
   - Cause: a few contact windows dominate the shared gradient. Log-MSE
     partly fixes this.
   - **Semi-amortised inference** (probe θ as the init, then K solver steps
     on context) beats both the raw probe and nominal-init refinement in
     **all 4 PhysWM cells**. The gain is largest under mismatch: contact 1.5
     goes 0.0202 → 0.0137, beating the 400-step oracle (0.0203).
5. **After refinement, grounding's advantage mostly disappears.** It survives
   only under mismatch (section 11). The honest framing: grounding gives a
   better *init*, and test-time inference gives most of the accuracy.
6. **Touch is the "known force":** without it, the trunk carries no θ
   information and grounding doesn't help.
7. **Mismatch:** drag 2 is absorbed by an effective θ (no win). Contact 1.5
   gives a real win, but everything floors above true θ.
8. **JEPA backbone:** at this scale it doesn't learn velocity. The state
   objective needs ≥ about 2048 episodes. This is still the main risk to the
   ICWM pitch.

### Superseded first-day TL;DR (kept for history)
1. **The JEPA objective as implemented is broken:** Path A is about 3x worse
   than persistence in every cell. Grounding then drags θ toward that bad
   teacher. None of the round-1 JEPA grid results are usable yet; debugging
   is in progress (section 4).
2. **The identifiability story is confirmed:** motion alone cannot separate
   mass, stiffness and drag (flat profiles). Adding touch pins mass and
   stiffness. Drag stays weakly identified.
3. **Windowed identification is data-starved:** only 4.7% of transitions
   involve contact. Even a free θ fitted on 8 context steps loses to
   nominal θ at one step.
4. **The mismatch knobs are too weak:** refitting θ absorbs every drag and
   contact mismatch tried. The "inadequate solver" regime isn't reached.
5. **The equation does most of the work:** solver + nominal θ gives 0.11,
   persistence and generic baselines 0.53–0.55 (7-step horizon).
6. **CartPole is fixable:** v1 had no θ variation, `pole_density` is a
   no-op, and 0.26% of transitions (rail hits) cause about 97% of solver
   error. Without them, the mass signal is about 10x the solver error.

---

## 1. Solver audit, PokeWorld (`scripts/smoke/solver_audit.py`)

256 episodes, 768 windows (8 context + 7 query), 400-step fits.

### Adequacy, exact cell (scaled RMSE vs real s_next; H1 = one step, H7 = seven steps open loop)
- true θ: 0 / 0
- nominal θ: 0.027 / 0.114
- true θ shuffled across episodes: 0.039 / 0.130
- oracle θ fitted on context: **0.060 / 0.069**. Worse than nominal at H1.
  Median ≈ 0, so a few contact windows dominate.
- oracle fitted on query (in-sample ceiling): 0.0003 / 0.032
- persistence: 0.273 / 0.551
- constant velocity: 0.303 / 0.528
- ridge local-linear on context: 0.40 / 5.9 (useless: contact makes the
  dynamics piecewise)
- oracle-on-context vs true θ, median |log ratio|: mass 0.20, stiffness
  **0.51** (about 1.65x off), drag 0.19

### Mismatch cells (H7)
- drag exponent 1.5: true 0.052, nominal 0.103, oracle_query 0.0035
- drag exponent 2.0: **true 0.103 ≈ nominal 0.107**, oracle_query 0.051.
  Semantic θ loses its meaning; effective θ still fits.
- contact exponent 1.5: true 0.028, oracle_query 0.030
- both (2.0, 1.5): true 0.117, nominal 0.092, oracle_query 0.018
- Adequacy gap (oracle_query / persistence) stays ≤ 0.13 everywhere, so
  every cell is still "adequate".

### Gradient coverage (fraction of transitions with ∂s'/∂θ ≠ 0)
- mass 0.84, drag 0.84, **stiffness 0.05, both radii 0.05** (contact only)

### dt convergence of the data (sim dt 0.001 vs 0.00025)
- default k: negligible differences, except touch (0.02)
- k in 5000–6000: **vx differs by 0.17 scaled RMSE**, so the stiff-contact
  data isn't integration-converged. Harmless for solver = sim, but matters
  for any "physical" claim.

### Profile likelihood (48 whole episodes; loss above min ×1e-4; factor × true value)
- Motion + touch:
  - mass: 66 ... 0 ... 40 (pinned)
  - stiffness: 117 ... 0 ... 115 (pinned)
  - drag: 2.5 ... 0 ... 14 (se about 3.5, so **weak**, flat on the low side)
  - poker/object radius: identical curves, so only the sum matters
- Motion only:
  - mass, stiffness and drag all **flat within noise** (≤ 5 vs se 0.7–1.6)
  - this is exactly the (m, k, c) → α(m, k, c) scaling degeneracy

## 2. CartPole knob checks (dm_control, on the box)

- `reset(seed)` with no options: masses identical in every episode
  (cart 1.0, pole 0.1). **v1 CartPole had no θ variation.**
- With `variation: [agent.cart_mass, agent.pole_density]`: cart mass varies
  (0.5–1.5), but **the pole mass stays 0.1** because the XML fixes `mass=.1`,
  so density is ignored.
- Solver with true cart mass vs data (40 episodes, random actions):
  - overall error 0.035, but **0.0057 when excluding the 0.26% of
    transitions where the cart hits the ±1.8 m rail**
  - mass signal (true vs nominal prediction) 0.054, about 10x the error
  - finer solver dt (Euler vs the env's RK4) changes nothing
    (0.0057 → 0.0047)

## 3. Round 1 GPU grid (structure_map, JEPA), first 8 jobs: INVALID

Every cell, both data sizes:
- Path A query RMSE about 0.96–1.17 vs persistence 0.18–0.43 (normalised)
- physwm / posthoc probe substitution 0.28–0.40 vs nominal 0.01–0.025
- predictive (α=0) probe about 0.03 ≈ nominal, i.e. untouched init
- theta_oracle Path A 0.64–1.05, better but still worse than persistence
- Diagnosis: the readout fails, so Path B's teacher is about the mean, so
  θ is pulled toward garbage. Same mechanism as v1 CartPole.
- The remaining queue was stopped. The jobs were also oversubscribing CPU
  (load 98/32) until capped at `OMP_NUM_THREADS=4`.

## 4. JEPA readout debugging (resolved in section 6)

- Not mean pooling: the decoder already uses `flatten` for tiny_cnn.
- Suspect: `train()` clips the **global** gradient norm to 1.0. SIGReg and
  JEPA gradients may dominate, so the readout's step gets scaled to
  almost nothing.
- `scripts/smoke/jepa_debug.py` logs per-module gradient norms, Path A vs
  persistence, and a ridge R² of s_next from z_hat. It runs 4 variants:
  JEPA with global, split and no clipping, plus the state objective.

## What this implies (first-day draft, superseded by section 12)

- Fix the JEPA readout before any grid. Otherwise the whole P1 grid is noise.
- Make identification possible per window: a contact-rich poker policy,
  longer context (or episode-level θ), and report medians next to means.
- Stronger mismatch for the adequacy axis: drag exponent ≥ 3, Coulomb
  friction, or a missing term (e.g. rotation or a wall).
- Report touch as the "known force" (profile likelihood figure).
- CartPole: randomise cart mass (and pole mass via `body_mass` directly),
  plus a centring policy or rail handling.

## 5. Per-step effective θ as a mismatch detector (`scripts/smoke/per_step_theta.py`)

One θ coordinate fitted per transition, the others held at their true
values. 64 episodes per cell. Drag is fitted on moving, no-contact steps
(about 2250); stiffness on contact steps (about 155).

- **Exact (1, 1):** c_eff/c = 1.000 (IQR ±3e-6), within-episode CV 1e-5;
  k_eff/k = 1.000. No correlation with speed or overlap.
- **Drag exponent 2:** c_eff/c median 0.84, IQR [0.54, 1.26],
  **corr with speed 0.997**, within-episode CV 0.36. Stiffness unaffected
  (k_eff/k 0.99).
- **Contact exponent 1.5:** k_eff/k median 1.04, IQR [0.69, 1.41],
  **corr with overlap 0.94**. Drag unaffected (exactly 1.0).

Takeaways:
- Within-episode θ variation is a **label-free solver-mismatch detector**.
- It is also **localised**: it names which term of the equation is wrong
  and what that term depends on (speed for drag, overlap for contact).
- This answers the "action/state-conditioned θ" question. Keep episode-level
  θ for the model, and use per-step θ as the diagnostic. Next: run it with
  the learned probe (`probe.mode='step'` plus a deviation penalty) instead
  of the oracle fit.

## 6. Round-2 diagnostics (`runs/debug/*.log`, 20 epochs, PokeWorld exact)

Validation Path A vs persistence (normalised RMSE, query steps) and ridge
R² of s_next from z_hat (x, y, vx, vy, touch).

- **JEPA, pooled SIGReg (current):** Path A 1.09 vs 0.375. Position R² goes
  0.93 → **negative** after epoch 3 (position information collapses). The
  JEPA loss is tiny (0.03). Gradient clipping is irrelevant: global, split
  and none behave identically.
- **JEPA, token SIGReg** (new `--sigreg-mode tokens`): position kept
  (R² 0.92). **Velocity never encoded (R² ≈ 0)**. Path A 0.72, still about
  2x persistence. Weight 1.0 is no better.
- **State objective, 1024 episodes:** Path A 0.387 vs 0.375. Train MSE 0.03,
  so it overfits and doesn't beat persistence.
- **State objective, 4096 episodes:** **Path A 0.226 vs 0.350**, beats
  persistence and is still improving. Velocity R² 0.81 / 0.73.
- **State objective, 2048 episodes** (structure_map, posthoc condition):
  Path A 0.31 vs 0.37.

Takeaways:
- The data floor for a useful Path A is between 1024 and 4096 episodes.
- At ≤ 1024 episodes the teacher is worse than persistence, and grounding
  to it actively hurts θ (round-1 grid).
- JEPA as implemented doesn't learn dynamics (velocity) on PokeWorld at
  this scale. Pooled SIGReg additionally loses position. This is a real
  risk for the "JEPA backbone" pitch.

## 7. KEY: what Path B targets decides whether grounding helps (`runs/r2/`)

State objective, exact cell, 2048 episodes, seed 0, α=1. Substitution RMSE
is scored on query transitions against the real s_next, with paired
bootstrap 95% CIs (* = CI excludes 0).

- **Target = Path A's stopped prediction (v1 method):**
  - physwm probe 0.0267 vs shuffled 0.0303 (better*) vs nominal 0.0207
    (**worse***)
  - grounding gain (posthoc − physwm) **−0.0026*** (grounding hurts)
  - own-probe R² drag −2.2
- **Target = real s_next (on context steps only; scored on query steps):**
  - physwm probe 0.0150 vs shuffled 0.0213 (better*) vs nominal 0.0207
    (**better***)
  - grounding gain **+0.0023*** (grounding helps)
  - the trunk becomes more physics-decodable: ridge R² stiffness
    0.74 → 0.84, mass 0.31 → 0.41
  - own probe R²: mass 0.28, stiffness 0.73, k/m 0.56
  - Path A also slightly better: 0.302 vs 0.312
  - context-oracle ceiling 0.0094, so the probe closes about half the
    nominal → oracle gap

Interpretation: below the data floor, Path A is a worse predictor than
the equation. Distilling from it teaches θ the teacher's errors. Using the
real s_next on context steps isn't circular, because evaluation is on held-out
query steps against data.

Round 3 (running, `runs/r3/`): replicate on seeds 1 and 2, a path_a target
on seed 1, drag-2 and contact-1.5 cells, and a no-touch ablation, all with
the real-data target.

## 8. Round 3, complete (`runs/r3/`, real-data target, 2048 episodes)

Grounding gain = posthoc − physwm (positive = grounding helps). * = 95% CI excludes 0.

- **exact, seed 1:** physwm 0.0123 vs nominal 0.0166 (better*); gain **+0.0015***
- **exact, seed 2:** physwm 0.0181 vs nominal 0.0209 (CI touches 0); gain +0.0002 (n.s.)
- **contact exponent 1.5, seed 0:** physwm 0.0188 vs nominal 0.0250 (better*);
  gain **+0.0050*** (largest so far, under mismatch)
- With seed 0 from round 2 (+0.0023*), the exact cell is 2 of 3 seeds significant, and all point the same way.
- The physwm probe beats shuffled θ in every run (it's episode-specific).
- **Path A target, seed 1:** physwm 0.0250 vs nominal 0.0166 (worse*);
  gain **−0.0077***. This replicates the round-2 result that a Path A
  target makes grounding hurt (now 2 of 2 seeds, both significant).
- **Drag exponent 2:** gain +0.0109*, but only because posthoc is bad
  (0.0297, worse than nominal*). physwm 0.0188 only *ties* nominal 0.0171
  (n.s.). Own-probe drag R² is −14: drag θ becomes purely effective.
  Don't sell this as a win.
- **No touch:** gain **−0.0009*** (slightly hurts); physwm 0.0102 vs
  nominal 0.0091 (worse*).
  - Decodable R² for m, k, c and the ratios is ≈ 0–0.12, so **without
    touch the trunk carries no θ information**.
  - Yet oracle_context is 0.0037, so the data does identify something
    (the ratios), and the model misses it.
  - This motivates experiment B (episode-invariance SSL).

### Round-3 summary
- Real-data target, exact cell: gain positive on 3 of 3 seeds, significant on 2.
  The probe beats nominal on 3 of 3 (significant on 2).
- Path A target: hurts on 2 of 2 seeds.
- Mismatch: contact 1.5 gives a real win (+0.0050*, beats nominal*); drag 2
  only ties nominal.
- Without touch, nothing is learned. Touch is the "known force" that makes
  θ learnable at this scale.
- **Incident (00:48 IST, Nov 15):** 6 concurrent structure_map jobs at about 13 GB RSS
  each exceeded the box's 62 GB RAM. The OOM killer killed 2 of our jobs
  (drag2_s0, tgtpatha_exact_s1) and also several browser processes of
  the shared `sra` desktop session. Rule from now on: **at most 2–3
  structure_map jobs at a time** (check `free -g`). The killed jobs are rerunning
  one at a time via `runs/r3_rerun.sh` (tmux window `r3_rerun`).

## 9. Experiment A: is the teacher θ-blind? (`runs/r4/`, exact cell, seed 0)

New `teacher` battery in `structure_map.py`. Δ_true = solver(true θ) −
solver(nominal) is the θ-dependent part of s_next. Δ_P = P − solver(nominal)
for a predictor P. Slope = least-squares gain of Δ_P on Δ_true (1 = the full
θ effect, 0 = none); corr = correlation; R² = 1 − |Δ_P − Δ_true|²/|Δ_true|².
The top 10% most θ-sensitive steps hold about 96% of the θ "energy".

- **Path A carries essentially no θ signal:** corr 0.03–0.06, slope 0.1–0.3,
  R² −15 to −21 in every condition. Its general error (RMSE about 0.24–0.28)
  is about 4–5× the whole θ effect (0.059). **The teacher is θ-blind. Confirmed.**
- **Probe θ-signal (all steps, corr / R²):**
  - physwm with the real-data target: **0.75 / 0.54**
  - posthoc with the real-data target: 0.58 / 0.11
  - posthoc with the Path A target: 0.61 / 0.15
  - physwm with the Path A target: 0.48 / −0.07
  - So grounding against real data roughly doubles the explained θ effect.
    Grounding against Path A removes it.
- Side effect: with the real-data target, grounding also improves Path A itself
  (RMSE 0.237 vs 0.274).
- Grounding gain replicated: +0.0039* with the real-data target, −0.0068*
  with the Path A target.
  - Seed 0 gave +0.0023* in round 2. Runs aren't bit-deterministic, so
    report several seeds.

## 10. Experiment B: episode-invariance SSL (`scripts/smoke/episode_ssl.py`, `runs/ssl/`)

State-based. 2048 episodes; windows of 8 context and 7 query transitions;
16-dim embedding; one-step solver RMSE on query transitions.

**With touch (exact):**
- References: nominal 0.0149, oracle_context 0.0056, true 0.
- **SSL embedding R² ≈ 0 for every target** (window and episode level).
  The random encoder is about the same (0.02–0.13).
- **Supervised ceiling** (same encoder, θ labels):
  - window R²: m 0.36, k 0.07, c 0.28, k/m 0.23, c/m 0.58
  - substitution **0.0072**, close to oracle 0.0056
  - So the architecture *can* carry θ.
  - k is barely identifiable from 8 transitions, matching oracle_context's
    log-k R² of 0.13.
- **Substitution** (CI is nominal − probe):
  - random + solver head: 0.0140 (n.s.)
  - SSL (frozen) + solver head: 0.0119 (beats nominal*)
  - end-to-end solver-trained encoder: 0.0122* (label-free)
  - SSL then fine-tuned with the solver: 0.0127 (n.s.)
  - supervised: 0.0072*
- Without touch the picture is similar:
  - SSL R² ≈ 0
  - solver-trained 0.0083 vs nominal 0.0104 (n.s.)
  - supervised R² c/m 0.50

**Takeaways:**
1. **Naive episode-invariance SSL does not find θ.** It most likely latches onto
   *slow* nuisances shared by two windows of one episode (object and poker
   position drift slowly). Slow is not the same as constant. Next is a
   nuisance check (embedding R² for window position).
2. **The solver is a weak training signal for the encoder:** 0.0122 label-free
   vs 0.0072 with labels (oracle 0.0056). The architecture isn't the limit;
   the gradient is (stiffness gradients exist on only 5% of transitions; the
   loss spikes during training). This is the gap to close.
3. Fixes to try:
   - (a) **context-conditioned prediction** (`ctx_pred`): e from window 1,
     then predict window 2's transitions *given window 2's own states and
     actions*. Position is then useless to e, and only dynamics info helps.
   - (b) translation-invariant inputs.
   - (c) weight θ-sensitive (contact) transitions in the solver loss, lower
     the LR and train longer.

### B2 follow-ups (`runs/ssl/b2_*`, contact15_s0)

- **Nuisance check:** the SSL embedding encodes mean position (R² 0.35–0.46)
  and mean speed (0.57), not θ (≤ 0.04). ctx_pred encodes position *even more*
  (0.73), despite being given window 2's states.
- **The fixes don't help:** ctx_pred θ R² ≤ 0.09; relative-input SSL ≤ 0.07.
  Same laziness as Path A: in any label-free *prediction* loss, θ is a tiny
  share of the variance (concentrated in the rare contact steps), so the
  encoder ignores it.
- **Slower, longer solver training** (lr 3e-4, 12k steps, cosine): 0.0133
  vs 0.0122. **Not an optimisation-length problem.**
- **contact 1.5:** solver-trained 0.0149 vs nominal 0.0133 (worse); SSL ties
  nominal; supervised 0.0099; oracle_context 0.0080.

**The key reframing: an amortisation gap.** oracle_context is *also*
label-free: a free θ fitted with 400 Adam steps on the same 8 context
transitions, then scored on the held-out query. It gets **0.0056**. Every
amortised encoder trained through the same solver gets 0.012–0.013, while
the same architecture with labels gets 0.0072. So the equation *does*
carry the information. Amortised training fails to extract it, and
per-window test-time fitting succeeds.

Hypothesis: **gradient-scale heterogeneity**. Per-window Adam normalises each
window's step. A shared encoder's gradient is dominated by the few windows
with large solver gradients (contact), so most windows get nothing.
Tests:
- (i) per-window log-MSE loss (equalises window scale)
- (ii) semi-amortised: encoder θ as the init, then K test-time solver steps

### B3: amortisation gap, log-MSE and semi-amortised refinement (`runs/ssl/b3_*`, seed 0)

Refinement = K Adam steps of per-window solver fitting on the 8 context
transitions, from an init θ, scored on the 7 held-out query transitions.
All label-free unless marked "supervised".

**Correction:** at full scale, refinement from nominal improves steadily
with K and does **not** overfit (K 5/10/25/50/100/200 →
0.0125/0.0109/0.0078/0.0067/0.0059/0.0057; 400 steps 0.0056). The smoke
claim that 50 steps beats 400 came from small-sample noise.

**Exact cell with touch** (nominal 0.0149):
- Amortised only:
  - solver-trained encoder, MSE: 0.0125
  - **solver-trained encoder, log-MSE: 0.0109** (own c/m R² 0.43 vs 0.085)
  - supervised: 0.0071
- Semi-amortised, K = 50 / 200:
  - from nominal: 0.0067 / 0.0057
  - from the solver encoder: 0.0064 / 0.0060 (no gain over nominal at large K)
  - from supervised: 0.0043 / 0.0041
  - **from SSL (frozen embedding + solver head): 0.0040 / 0.0034**, which
    beats nominal-init* at every K and even supervised+refine. SSL has linear
    θ R² ≈ 0, yet it's the best init. Needs replication across seeds.
- **No touch** (nominal 0.0104): log-MSE solver encoder 0.0065 (beats
  nominal*); refine K=200 from nominal 0.0022, from the solver encoder
  **0.0015***, from supervised 0.0019.
- **Contact 1.5** (mismatch; nominal 0.0133, true 0.0046):
  - everything floors at about 0.0076–0.0080, the mismatch floor
  - the solver-encoder init is *worse* than nominal-init at K ≥ 100
    (0.0102 vs 0.0078*): the amortised init lands in a bad basin under
    mismatch

**Takeaways:**
1. **Per-window gradient-scale heterogeneity is real:** log-MSE alone closes
   about 15–40% of the amortised gap.
2. **Test-time physical inference** (a few solver steps per window) is the
   strongest label-free tool here. Amortised encoders are useful *inits*,
   and semi-amortised beats both.
   - The paper version: PhysWM probe θ as the init, plus K test-time steps
     on context.
   - Next: add this to `structure_map.py` and run it on PhysWM.
3. Under mismatch, refinement can't beat the effective-θ floor. That's
   honest evidence that the equation is the bottleneck there.

## 11. Semi-amortised refinement on the PhysWM probe (`runs/r5/`)

`structure_map.py --refine-steps 10,50,200`, real-data target, 2048
episodes. Refinement = K per-window Adam solver steps on the 8 context
transitions (all θ coordinates free), starting from the probe's θ or from
nominal, scored on the 7 query transitions.

**physwm probe: raw → refined K=10/50/200 (nominal-init K=200)**
- exact s0: 0.0147 → 0.0169 / 0.0100 / **0.0080** (0.0098); oracle_context 0.0094
- exact s1: 0.0121 → 0.0135 / 0.0070 / **0.0048** (0.0056); oracle_context 0.0048
- no touch: 0.0102 → 0.0055 / 0.0034 / **0.0030** (0.0037); oracle_context 0.0037
- contact 1.5: 0.0203 → 0.0206 / 0.0147 / **0.0137** (0.0202); oracle_context 0.0203

**posthoc probe, refined K=200 (vs physwm):**
- exact s0: 0.0075 (physwm 0.0080)
- exact s1: 0.0052 (0.0048)
- no touch: 0.0025 (0.0030)
- contact 1.5: 0.0159 (0.0137)

Readings:
- **Probe-init beats nominal-init at every K in all 4 cells.** The learned
  θ is a useful init even where it's a poor estimate (no touch).
- **Refinement roughly halves the raw probe error** (exact s0 0.0147 →
  0.0080).
  - It matches or beats the 400-step oracle_context, *except* under
    mismatch.
  - Under mismatch it beats the oracle by about a third (0.0137 vs 0.0203):
    local fitting from nominal gets stuck, and a learned init escapes.
- **Grounding vs posthoc after refinement:** mixed in the exact and no-touch
  cells (2 wins each way), and a clear physwm win under contact 1.5. So
  grounding mainly helps when the solver is wrong.
- Replicated from round 3:
  - grounding gain on the raw probe: exact s0 0.0189 → 0.0147, s1 0.0138 →
    0.0121, contact 0.0232 → 0.0203
  - Path A θ-signal corr 0.03–0.11 everywhere
- **Not yet bootstrap-tested:** the refine per-window values are saved in
  the JSONs but the aggregator doesn't read them yet. TODO.

## 12. What this means for the paper (draft)

- **Method story (revised):**
  - θ is a latent physical variable.
  - Train the grounding against *data*, never against the model's own
    prediction.
  - At test time, infer θ by a few solver steps from an amortised init.
  - This turns the "circularity" critique into an ablation (the Path A
    target), and the "amortised vs optimised" question into a result.
- **Analysis story:** what each objective puts in the latent. Prediction,
  SSL and context prediction are all θ-blind. The θ-signal metric makes this
  measurable without labels on the model side. It needs θ labels only for
  evaluation.
- **Honest limits:**
  - JEPA backbone at this scale
  - drag mismatch absorbed by an effective θ
  - grounding gain small after refinement except under mismatch
  - all state-based or PokeWorld so far
- **Next experiments, in priority order:**
  1. Bootstrap CIs for refinement, and 2 more seeds of r5.
  2. SSL-init refinement replication (B3 seed-0 result: 0.0034).
  3. Stronger or structurally different mismatch (Coulomb friction, a
     missing wall) to test "grounding helps when the solver is wrong".
  4. Contact-rich policy or longer context.
  5. CartPole with mass randomisation as a second benchmark.
  6. JEPA backbone at ≥ 4096 episodes.

> The TL;DR at the top of this file reflects things as of Nov 15. The
> current synthesis is in `notes/OVERVIEW.md`, sections 0, 12 and 13.

## 13. r6 (`runs/r6/`, 2026-11-18): gap reruns, attention, scaling, task audit, SSL replication

Setup for every job: state objective, real-data target unless noted,
posthoc + physwm, refinement at K = 10/50/200, teacher and attention
batteries. Format: physwm probe vs nominal; gain = posthoc − physwm on the
raw probe; "gain@K200" = the same after refinement.

**Gap reruns (PokeWorld):**
- **exact s2:**
  - probe 0.0146 vs nominal 0.0209 (better*); gain +0.0041*; gain@K200
    +0.0004 (n.s.)
  - refined: probe-init 0.0066 vs nominal-init 0.0101*
  - teacher: Path A corr 0.115, probe corr 0.772
- **drag 2 s0:**
  - probe 0.0206, *worse* than nominal 0.0171*; gain +0.0029*; gain@K200
    +0.0020 (n.s.)
  - posthoc probe-init refined is worse than nominal-init (0.0209 vs
    0.0181*)
- **Path A target exact s0:**
  - probe 0.0255, worse than nominal*; gain +0.0007 (n.s.)
  - **refinement rescues it:** 0.0080 vs nominal-init 0.0098*
- **no touch s1:**
  - probe 0.0078, worse than nominal (≈0.0063; nominal − probe −0.0015*); gain −0.0012*
  - refined 0.0006 vs 0.0009*
- **contact 1.5 s1:**
  - probe 0.0145 vs nominal 0.0228 (better*); gain +0.0032*; gain@K200
    +0.0009 (n.s.)
  - refined 0.0135 vs nominal-init 0.0220*

**Attention pooling** (`--probe-time-pool attn`). Attention mass on contact
frames vs base rate, and entropy (uniform = 2.20):
- exact s0: 0.32 vs 0.27 (entropy 2.02); probe 0.0146; gain +0.0025*
- exact s1: 0.32 vs 0.26; probe 0.0123; gain +0.0026*
- no touch s0: 0.38 vs 0.29; probe 0.0103 (≈ nominal)
- **contact 1.5 s0: 0.51 (physwm) / 0.54 (posthoc) vs 0.26, entropy 1.27–1.38**
- Performance is about the same as mean pooling. gain@K200 is n.s.
  everywhere.

**Scaling (exact s0):**
- 1024 episodes:
  - Path A 0.36 vs persistence 0.375; Path A corr 0.05–0.09
  - probe 0.0184; gain +0.0031*
  - refinement from the probe doesn't help (n.s.)
- 2048 episodes (r5/r6 seeds): Path A ~0.24–0.33; corr 0.04–0.13; gain
  +0.0015 to +0.0042
- **4096 episodes:**
  - Path A 0.23 vs 0.35; **Path A corr 0.10**
  - probe corr 0.78; probe 0.0142; **gain +0.0052***; gain@K200 −0.0014
    (n.s.)
- Conclusion: Path A gets better at prediction with data but stays θ-blind.
  The grounding gain on the raw probe grows.

**DINOv2 (r6):** OOM-killed (~63 GB). Rendering at 224 px is the cause;
fixed in r7.

**SSL replication** (`runs/ssl/b4_*`, state-based). Refined K=200 vs
nominal-init:
- seed 1: nominal-init 0.0019
  - log-MSE: SSL 0.0008*, supervised 0.0009*, solver 0.0020
  - MSE: SSL 0.0016, supervised 0.0010*, solver 0.0022
- seed 2: nominal-init 0.0048
  - log-MSE: SSL 0.0028*, supervised 0.0032*, solver 0.0049
  - MSE: SSL 0.0034*, supervised 0.0034*, solver 0.0054
- Raw (no refinement), seeds 1/2: SSL 0.0086–0.0111, supervised
  0.0034–0.0067, solver 0.0068–0.0123, nominal 0.0098/0.0127.

**dm_control task audit** (`scripts/smoke/task_audit.py`,
`runs/task_audit_s{0,1}.json`, 64 episodes × 200 steps, θ scales in
[0.5, 2]). Seed 0 shown; seed 1 agrees. Format: mean θ effect / state-change
std; coverage; top-10% share; action ratio; contact frac; CRLB std of
log θ at K=32.
- **pendulum-swingup:** 0.044; 0.81; 0.54; 24.6; 0
  - pole 0.035, damping 0.080; cond 10^1.4
- **cartpole-swingup:** 0.184; 0.97; 0.58; 6.2; 0
  - cart 0.007, pole 0.30, slider damping 1.16 (no-op), hinge damping 0.31
- **acrobot-swingup:** 0.058; 0.77; 0.87; 1.0; 0
  - links 0.04–0.05, damping 0.14–0.55
- **reacher-easy:** 0.717; 1.00; 0.48; 1.2; 0
  - arm 0.003, hand 0.026, finger 0.025, damping 0.002–0.004
- **finger-spin:** 0.318; 1.00; 0.69; 1.2; 0.05
  - masses ≤ 0.03, damping ≤ 0.03
- **ball_in_cup-catch:** 0.256; 1.00; 0.41; 1.1; 0.06
  - masses ≤ 0.003, damping 0.002–0.15
- **hopper-hop:** 0.103; 0.91; 0.92; 1.3; 0.90
  - all ≤ 0.02
- **point_mass-easy:** unreliable (coverage 0.03, unstable CRLB)
- PokeWorld reference: coverage ~0.05; top-10% share 0.96–0.99.

## 14. r7 (`runs/r7/`, 2026-11-18 night): Pendulum + DINOv2 (done 2026-11-19 05:00)

**DINOv2 vs tiny_cnn** (PokeWorld exact s0, 1024 episodes, 20 epochs,
matched budget):
- DINOv2:
  - Path A 0.318 (posthoc) / 0.349 (physwm) vs persistence 0.375
  - Path A corr 0.04–0.05
  - probe 0.0287 (posthoc) / 0.0230 (physwm), nominal 0.0208
  - gain **+0.0057***; refined K=200 0.0085 / 0.0079 vs nominal-init
    0.0095 (n.s.)
  - 43 minutes
- tiny_cnn:
  - Path A 0.407 / 0.405
  - Path A corr 0.04
  - probe 0.0235 / 0.0222
  - gain +0.0014 (n.s.); refined 0.0098 / 0.0094 (n.s.)
  - 5 minutes
- Reading: the frozen pretrained backbone predicts better but isn't more
  θ-aware. Grounding helps more on top of it.

**Pendulum** (2048 episodes, state [cos, sin, ω], θ = mass + damping,
data target unless stated; full text in `runs/r7/SUMMARY.txt` on omen).
All runs ~60 min each.

Solver baselines (query RMSE, exact cells): persistence ~0.127, nominal
~0.0063, oracle_context 0.0002, true 0.0000. θ is highly identifiable
from context here (oracle_context is 30x better than nominal), unlike
PokeWorld.

- **exact s0:**
  - probe: posthoc 0.0066 / physwm 0.0052; nominal 0.0063; shuffled 0.0069 / 0.0078
  - grounding gain **+0.0014***
  - R² decodable mass/damping: posthoc 0.22/0.36 → physwm 0.35/0.55
  - Path A 0.025 vs persistence 0.151; Path A θ-corr −0.02 / 0.04
  - refine K=10/50/200, probe-init: 0.0035 / 0.0013 / 0.0004 (physwm);
    nominal-init 0.0041 / 0.0015 / 0.0004
  - gain after refine: K=10 +0.0004*, K=200 ≈0
- **exact s1:** probe 0.0065 / 0.0061, nominal 0.0061; gain **+0.0004***;
  Path A corr −0.06 / −0.02; after refine K=200 n.s.
- **exact s2:** probe 0.0074 / 0.0076, gain −0.0002*. **The physwm
  model's Path A failed to train in this run** (0.130 vs persistence 0.142),
  and its probe equals shuffled. Treat this as a training failure, not
  evidence about grounding (the posthoc model, same seed, is fine: Path A
  0.017).
- **damping exponent 2 (mismatch):**
  - nominal 0.0137, oracle_context 0.0063, adequacy gap 0.016
  - probe 0.0127 / **0.0094**; gain **+0.0032*** (biggest of r7)
  - physwm probe beats nominal by 0.0043*
  - refine K=200: 0.0065 / 0.0062; gain still **+0.0003*** after full
    refinement (the only Pendulum cell where it survives K=200)
- **attention pooling (exact s0):** probe 0.0068 / 0.0055, gain
  +0.0013*. Same as mean pooling (0.0052): no gain.
- **Path A target (exact s0), the fair test of "train against the
  model's own output":**
  - probe **0.0482 / 0.0641** vs nominal 0.0063 → 8–10x *worse* than
    not inferring θ at all
  - physwm θ saturates (mass 14%, damping 27% at bounds); own-probe R²
    damping −22 to −48
  - grounding gain **−0.0159*** (grounding hurts)
  - refinement does not rescue it: K=200 probe-init 0.0040 / 0.0063 vs
    nominal-init 0.0004 (10x worse). In PokeWorld refinement rescued the
    Path A target; here it doesn't.
  - Why: Path A's own error (RMSE 0.016–0.018 against the real next
    state) is **2x the entire θ effect** (0.008). The probe can only
    reduce solver-vs-Path-A disagreement by pushing θ to extremes to
    imitate Path A's errors. The teacher is worse than the nominal solver
    (0.017 vs 0.008), so it has nothing correct to teach.

**Pendulum Path A θ-blindness (teacher battery, all 10 conditions with a
working Path A):** corr −0.06 to +0.16, slope −0.1 to +0.3, R² < −2
everywhere. Same as PokeWorld and DINOv2: a good next-step predictor
(5–9x better than persistence) still carries ~no θ signal.

**Pendulum takeaways**
1. Data-target grounding gain replicates on a second benchmark with torque
   actions: positive in 4 of 4 runs where training worked (+0.0004 to
   +0.0032), largest under model mismatch.
2. Grounding raises θ decodability from the latent (mass R² 0.17–0.22 →
   0.29–0.36; damping 0.27–0.36 → 0.47–0.57).
3. Path A target fails worse than on PokeWorld. Gate rule confirmed: only
   use a WM as θ-teacher if its error vs data is well below the θ effect.
4. Refinement closes almost everything in exact cells (K=200 ≈ 2x
   oracle). Probe-init helps at small K (10/50). Under mismatch, grounding
   still helps after refinement.
5. Amortisation gap is large: best raw probe 0.0052 vs oracle_context
   0.0002.
