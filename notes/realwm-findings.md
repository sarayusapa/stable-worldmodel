# Real world models on real dm_control tasks: findings (2026-11-21)

Plan and code: `notes/plan-real-wms.md`. Code: `scripts/realwm/`.
Results on omen:
- `runs/realwm/v2/*.json` (3 probe seeds each)
- `runs/realwm/SUMMARY_v2.txt`, `runs/realwm/SUMMARY_v2_allseeds.txt`

## 1. Setup (what was run)

**Tasks:** real MuJoCo through the repo's swm dm_control wrappers. θ is
scaled ×0.5–2 per episode. 1000 episodes × 50 world-model steps, 224 px.
- **Pendulum:** θ = pole mass, joint damping
- **CartPole:** θ = cart mass, pole mass
- **Reacher:** θ = upper-arm mass, forearm(+finger) mass, joint damping
- One world-model step = 5 actions × 2 physics steps (0.2 s; 0.1 s for
  CartPole).
- Actions are smooth random torques or forces. The 80/20 train/test split
  is by episode.

**World models**, frozen after training:
- **DINO-WM:** frozen DINOv2-small patch tokens, plus a causal predictor
  over 3 frames. Trained 10 epochs per task.
- **LeWM:** ViT-tiny encoder + predictor trained jointly with SIGReg.
  Trained from scratch, 30 epochs per task.
- **LeWM-pre:** the public checkpoint `quentinll/lewm-reacher`, trained by
  the LeWM authors on real dm_control Reacher with fixed physics. Used off
  the shelf.
- **LeWM-ft:** LeWM-pre fine-tuned for 10 epochs on our varied-mass
  Reacher data.

**The equation:** differentiable copies of the three MuJoCo models. They
replicate MuJoCo's integrators (Euler with implicit damping; RK4 for
CartPole).
- With the true θ they reproduce MuJoCo to within 1e-6 of the copy
  baseline.
- Reacher's wrist limit and CartPole's rails aren't modelled. Those steps
  are flagged and masked.

**Experiments**, per world model × task (all graded on held-out test steps):
- **E0:** the equation alone. Copy baseline, default θ, true θ, best fit
  of θ from the 8 context steps, best possible precision.
- **E1:** world-model quality. Decode states from latents and compare Path
  A (the world model's prediction) with the copy baseline.
- **E2:** is θ linearly readable from the latent?
- **E3:** does Path A's prediction move with θ? Measured in state space
  (needs the decoder).
- **E3b:** the same question decoder-free, in latent space, using
  MuJoCo-re-rendered default-θ frames.
- **E4:** the probe on the frozen latent → θ → equation, trained with no θ
  labels.
  - Target: the real next state, or Path A's prediction.
  - Controls:
    - a probe on raw states (no world model)
    - a probe on states decoded from the latent
- **E5:** refinement. K solver steps from the probe's θ vs from default θ.

## 2. Errors found and fixed

1. **The decoder was blind to velocity (v1).** It read one frame, and a
   single image has no velocity. Its error on the *real* next frame was as
   large as the world model's error. That invalidated v1's E1/E3 and the
   Path A target in E4.
   - Fix (v2): the decoder reads (current frame, next frame, action
     block).
   - Pendulum's decoder error on real frames dropped from 0.63 to 0.022
     (relative to a step's change).
2. **The DINO-WM evaluations ran out of GPU memory** twice:
   - overnight, because of a shared GPU
   - v2, because the decoder input was 5 GB
   - Fix: wide features kept in fp16, decoder batches built on the fly,
     chunked decoding.
3. **A logging bug in one helper lane:** it recorded `date`'s exit code.
   It was replaced with a file-existence-based lane.
4. **Added the decoded-state probe control (v2)** to tell "the latent lacks
   θ information" apart from "the probe can't extract it".
5. **All DINO-WM v2 evaluations crashed at E4.** The fp16 features met the
   fp32 probe at evaluation time.
   - Fix: cast to fp32 in chunks of 512.
   - Then 3 DINO jobs run in parallel ran each other out of GPU memory
     (each needs ~13 GB at peak). They were rerun one at a time.


## 3. Results

All errors are relative to a step's change (copy baseline ≈ 1; lower is
better). Probe seeds agree to within ±0.001 everywhere, so numbers below
are seed means. "Significant" = 95% bootstrap CI excludes 0, in all 3
seeds. Model names: `lewm` = LeWM from scratch, `lewmft` = fine-tuned,
`lewmpre` = off-the-shelf, `dinowm` = DINO-WM.

### E0: the equation alone
- **Ran:** the solver with default θ, true θ, and θ fitted to the 8
  context steps.
- **Results:**
  - Default θ errors: Pendulum 0.044, CartPole 0.146, Reacher 0.297
  - True θ: below 1e-6 on all three
  - θ fitted from 8 steps: 0.0003 / 0.0002 / 0.005
  - Fitted-θ R² (log θ) 0.93–1.00
- **Finding:** θ is fully determined by 8 steps of real MuJoCo, and the
  solver is exact. Any probe error above the fitted value is the probe's
  fault, not the physics.

### E1: are the world models any good?
- **Ran:** decode the world model's predicted latent into a state (Path A)
  and compare it with the copy baseline.
- **Results** (Path A error ÷ copy-baseline error):
  - lewm: Pendulum 0.07, CartPole 0.25, Reacher 0.23
  - lewmft: Reacher 0.26
  - dinowm: Pendulum 0.11, CartPole 0.48, Reacher 0.33
  - lewmpre: Reacher 1.14, i.e. worse than copy
  - The decoder's own error on real frames is 0.02–0.19, mostly in the
    velocities.
- **Finding:**
  - The trained world models are good predictors. LeWM predicts better
    than DINO-WM on all three tasks.
  - The off-the-shelf LeWM does not transfer to varied masses. This is
    probably also its action-normalisation mismatch.

### E2: can θ be read linearly from the latent?
- **Ran:** ridge regression from the latent (mean over context) to log θ.
- **Results:**
  - Masses: R² ≈ 0 everywhere, except CartPole cart mass from the
    prediction residual (lewm 0.36, dinowm 0.28).
  - Damping: Reacher lewm 0.38, lewmft 0.56, dinowm 0.64; Pendulum
    0.2–0.27.
- **Finding:** a simple linear readout can't find mass. Damping shows up
  weakly.

### E3 / E3b: does the world model's prediction change with θ?
- **Ran:** compare how far Path A moves when θ changes with how far the
  real next state moves.
  - E3 does this in state space, using the decoder.
  - E3b does it in latent space with no decoder, against MuJoCo
    re-renders under default θ.
- **Results** (correlation; 1 = follows θ fully):
  - Reacher: lewm 0.68 / 0.63 (E3 / E3b), dinowm 0.43 / 0.54, lewmft
    0.54 / 0.52, lewmpre 0.01 / 0.01
  - Pendulum: lewm −0.01 / 0.13, dinowm −0.18 / 0.31
  - CartPole: lewm 0.02 / −0.02, dinowm 0.02 / 0.21
- **Finding:**
  - Only on Reacher do the predictions follow θ (both trained models).
  - On Pendulum and CartPole the world models predict roughly the
    average physics. There θ's effect is small (5% and 18% of a step)
    next to the model's error.
  - The two checks agree, so it isn't a decoder artefact.

### E4: probe on the frozen latent → θ → equation, no θ labels (core test)
**What "no θ labels" means here:** the probe never sees a true θ. It is
trained by plugging its θ into the equation, together with the true
current state, and comparing the predicted next state with the true next
state (or, for the Path A target, with the world model's decoded
prediction). So it uses state supervision through the equation, but no θ
supervision.

- **Ran:** a probe reads the 8 context latents and outputs θ. The solver
  then predicts the next state, and the probe trains on that error.
  - Controls:
    - the same probe on true states (no world model)
    - on states decoded from the latent
- **Results** (error; default θ in brackets):
  - Pendulum (0.044):
    - latent probe: lewm 0.039, dinowm 0.041
    - decoded states: lewm 0.020, dinowm 0.021
    - true states: 0.018
  - CartPole (0.146):
    - latent probe: lewm 0.116, dinowm 0.127
    - decoded states: lewm 0.043, dinowm 0.060
    - true states: 0.024
  - Reacher (0.297):
    - latent probe: lewm 0.209, lewmft 0.196, lewmpre 0.186, dinowm
      0.187
    - decoded states: lewm 0.103, lewmft 0.103, lewmpre 0.112, dinowm
      0.146
    - true states: 0.065
  - Every latent and decoded probe beats default θ significantly.
  - Shuffling contexts across episodes removes the gain: the probe's error
    then rises above default θ's.
- **Findings:**
  1. **The principle works on real world models.** A probe with no θ labels on
     a frozen latent recovers θ well enough to beat default physics on
     every task and model. The gain is 7–37% of the error (smallest on Pendulum, largest on Reacher).
  2. **The latent holds much more θ information than the direct probe
     extracts.** Decoding states from the latent first roughly halves the
     probe's error, getting within 1.1–2.5× of the true-state probe.
     - So the bottleneck is how the probe reads the latent, not what the
       latent contains.
     - Caveat: the state decoder is trained with state labels (never θ).
  3. **Encoders trained on more or broader images give better direct
     latent probes on Reacher.**
     - off-the-shelf LeWM 0.186 ≈ DINO-WM (frozen DINOv2) 0.187, both
       better than LeWM trained on our data (0.209)
     - That holds even though the off-the-shelf model's predictions are
       bad.
  4. **LeWM vs DINO-WM is mixed.**
     - LeWM is better for prediction quality and the decoded-state probe,
       on all 3 tasks.
     - LeWM is better for the direct latent probe on Pendulum and
       CartPole.
     - DINO-WM is better for the direct latent probe on Reacher (0.187 vs
       0.209).
  5. Arm mass (Reacher) and pole mass (CartPole) are not learned by any
     probe, not even on true states (R² ≤ 0). Yet fitting θ per window
     (E0) recovers them. This is a limit of an amortised probe, not of
     the latent.

### E4: target = the world model's own prediction (Path A) instead of real data
- **Ran:** the same probe, trained to match the world model's prediction
  instead of the real next state.
- **Results** (Path A target vs real-data target):
  - Reacher lewm 0.212 vs 0.209: the same (not significant)
  - dinowm 0.212 vs 0.187
  - lewmft 0.231 vs 0.196
  - lewmpre 0.441 vs 0.186
  - Pendulum and CartPole: worse than default θ for both world models
- **Finding:** the world model can teach the probe only if its
  predictions follow θ. This tracks E3 exactly:
  - Reacher lewm (corr 0.68): as good as real data
  - dinowm and lewmft (corr 0.4–0.5): somewhat worse, but still well
    beyond default
  - Pendulum and CartPole (corr ≈ 0): useless
  - This is the condition for the "self-supervised from the world model"
    version of the claim.

### E5: refinement from the probe's θ
- **Ran:** K gradient steps of θ-fitting on the context, starting from the
  probe's θ vs default θ.
- **Results:**
  - Reacher K = 10: 0.059–0.070 from the probe (all 4 models) vs 0.098 from default,
    i.e. ~30–40% lower. Still significant at K = 50 and 200.
  - CartPole: K = 10 0.037 vs 0.042 (lewm); small.
  - Pendulum: no difference.
- **Finding:** the probe is a useful warm start where θ matters most
  (Reacher).

### E4 v3: the fair ("paired") latent probe (2026-11-21 evening; 3 seeds)
- **What was wrong:** the original latent probe saw only (latent now,
  predicted next latent) at each step.
  - It never saw the action, or the real next latent next to the current
    one, so it couldn't see "push → response", which is where mass shows.
  - The decoded-state probe did see (state now, action, state next), so
    the comparison was unfair.
- **Ran:** the same probe. The input per context step is now (latent now,
  action, real next latent, surprise = real next − predicted next). All
  without θ labels. Results in `runs/realwm/v3/`.
- **Results** (error; old probe → new probe; decoded-state probe and
  true-state probe in brackets):
  - Pendulum (default 0.044):
    - lewm 0.039 → **0.018** (decoded 0.021, true 0.018)
    - dinowm 0.040 → 0.031
  - CartPole (default 0.146):
    - lewm 0.116 → **0.060** (decoded 0.044, true 0.024)
    - dinowm 0.130 → 0.090
  - Reacher (default 0.297):
    - lewm 0.209 → **0.108** (decoded 0.103, true 0.065)
    - lewmft 0.195 → 0.099
    - lewmpre 0.186 → **0.097**
    - dinowm 0.189 → 0.129
  - Every improvement is significant.
  - Shuffling contexts across episodes still removes the gain, so the
    probe reads this episode's physics.
  - θ readout (R² of log θ): Pendulum pole mass 0.10 → 0.78, CartPole
    cart mass 0.29 → 0.83, Reacher damping 0.53 → 0.94.
  - Refinement (E5, 10 steps), from the new probe vs from default θ:
    - Reacher 0.033–0.044 vs 0.098
    - CartPole 0.021 vs 0.042
    - Pendulum 0.006 vs 0.014
    - It now helps on all three tasks.
  - Path A target (the world model's prediction as the training signal):
    - Reacher lewm 0.213 → 0.171
    - Pendulum and CartPole still no better than default
- **Findings:**
  1. **The gap was the probe's inputs, not the latent.** With a fair input,
     the latent probe (no θ labels) matches the decoded-state probe, which
     also needs state labels to train its decoder. That holds on Pendulum and Reacher; on CartPole
     the gap shrinks to 1.4×.
     - On Pendulum it matches a probe on the true states.
     - The "decoder needs labels" caveat is no longer needed for the
       headline.
  2. **This reverses the DINO-WM result.** With the fair probe, LeWM beats
     DINO-WM on every task (Reacher 0.108 vs 0.129). The earlier DINO-WM
     edge on Reacher was an artefact of the weak probe.
  3. **The off-the-shelf LeWM-Reacher has the best Reacher latent**
     (0.097), even though its predictions are bad on our data.
  4. The world model's own prediction is still a useful target only on
     Reacher, where its predictions follow θ.
  5. Arm mass (Reacher) and pole mass (CartPole) are still not learned (R²
     < 0), not even by the true-state probe. v4 shows this is the
     mean-pooling probe's limit: attention on true states learns pole mass
     (R² 0.67).

### E4 v4: attention probe over the context steps (fix 3; seed 0)
- **Ran:** the same paired inputs, but a 2-layer transformer over the 8
  steps (CLS readout) instead of per-step MLP + mean. The true-state probe
  was also run with attention, as the fair control. Results in
  `runs/realwm/v4/`.
- **Results** (error; paired → attention):
  - Latent probe:
    - Pendulum: lewm 0.018 → 0.017; dinowm 0.031 → 0.026 (better)
    - CartPole: lewm 0.060 → 0.061; dinowm 0.090 → 0.096
    - Reacher: slightly *worse* on all 4 (lewm 0.108 → 0.128, lewmft
      0.099 → 0.111, lewmpre 0.097 → 0.105, dinowm 0.129 → 0.146)
  - True-state probe: Pendulum 0.018 → 0.003, CartPole 0.024 → 0.009,
    Reacher 0.065 → 0.041
  - θ readout R² on true states:
    - CartPole pole mass −0.12 → 0.67
    - Pendulum damping 0.31 → 0.97
    - Reacher hand mass 0.56 → 0.83
    - Reacher arm mass still ≈ 0
- **Findings:**
  1. Comparing steps with each other is the right probe design. With exact
     states it gets close to per-window fitting. So "pole mass is an
     amortised-probe limit" (v2/v3) was the mean-pooling probe's limit,
     not a fundamental one.
  2. On the latent, attention adds nothing. The bottleneck is now the
     latent's precision: velocities are encoded only to about 0.17–0.20
     of a step's change on Reacher and CartPole (decoder floor), and mass
     shows up in smaller differences than that.
     - Not yet excluded: overfitting of the bigger probe on wide inputs.
       Test: compress each latent first + dropout.
  3. So θ extraction is limited by how precisely the world model encodes
     motion. A better latent (bigger/pretrained encoder, e.g. V-JEPA 2)
     should directly lower the error.

### E4 v5: overfitting check (train vs test error; 3 seeds, same picture)
- **Ran:** every probe's error on its own training episodes next to its
  error on held-out test episodes. Also a compressed attention probe (32
  numbers per step, dropout 0.1). Results in `runs/realwm/v5/`.
- **Results** (train / test; default θ ≈ the same on both):
  - True-state probe: Pendulum 0.017 / 0.018, CartPole 0.022 / 0.024,
    Reacher 0.053 / 0.065. No overfitting.
  - Latent probe (paired), lewm:
    - Pendulum 0.007 / 0.018
    - CartPole 0.018 / 0.060
    - Reacher 0.031 / 0.108
  - Latent probe (paired), dinowm:
    - Pendulum 0.004 / 0.031
    - CartPole 0.009 / 0.090
    - Reacher 0.011 / 0.129
    - i.e. a 7–12× gap
  - Attention on the latent: train ≈ 0.001–0.010 everywhere, test no
    better.
  - Compressed + dropout:
    - smaller gap, best test on Pendulum (0.016 lewm, 0.024 dinowm) and
      CartPole lewm (0.056)
    - worse on Reacher
- **Findings:**
  1. **Every latent probe memorises its training episodes. State probes
     don't.** A wide latent (192–6144 numbers per frame) lets the probe
     recognise *which episode* it's seeing and recall its θ, instead of
     inferring θ from the motion. DINO-WM's wider latent overfits more.
  2. So v4's "the latent's precision is the limit" was premature. A large
     part of the latent-vs-state gap is too few training episodes (800)
     for the input width.
  3. Light compression is not enough. Next: more training episodes (cheap:
     simulate and encode with the frozen world models), and/or much
     stronger compression.

### E6 (v6): state-free probe training, graded on the actual physics (seed 0)
- **Question:** does θ learned *only* from the world model's view of the
  world work on real physics? This also tests the world model's
  credibility.
- **Ran** (`scripts/realwm/statefree.py`, results in `runs/realwm/v6/`):
  - The probe and its inputs are the v3 paired latent probe.
  - In training, no ground-truth state, joint-limit flag or ground-truth
    scale is used. The equation's start state is the latent converted to
    a state by a decoder. Its target is one of:
    - **observed:** the real next frame's latent, converted (what the
      encoder perceives)
    - **imagined:** the world model's predicted next latent, converted
      (what the predictor imagines)
  - The decoder is the only place ground truth enters. It is trained on
    100% / 10% / 1% of training episodes (800 / 80 / 8).
  - Grading is on real MuJoCo: true current state + the probe's θ → the
    equation, against the true next state, on held-out episodes.
  - "Keeps" = the share of the usual (ground-truth-trained) probe's gain
    over default θ that is retained.
- **Results** (keeps; * = significantly better than default θ):
  - **Observed, 100% labels:** 78–99% on all 8 world-model × task
    combinations*. E.g. lewm Pendulum 0.020 vs usual 0.018; dinowm CartPole
    0.101 vs 0.099.
  - **Observed, 10% labels:**
    - LeWM: 58–76%* on all tasks
    - DINO-WM: Pendulum 48%*, Reacher 28%*, CartPole −3%
  - **Observed, 1% labels:**
    - only the Reacher LeWMs stay positive (9–40%*)
    - everything else is worse than default
    - the decoders fail (error 0.3–1.6)
  - **Imagined, 100% labels:**
    - Reacher: lewm 51%*, dinowm 45%*, lewmft 30%*
    - lewm CartPole 8%*
    - all others ≤ 5% or negative
    - lewmpre −66%
- **Findings:**
  1. **The encoders are physically faithful.** θ learned from what the
     world model *sees*, with no ground-truth states in probe training,
     works on real physics. It keeps 78–99% of the gain everywhere.
  2. **The predictors are faithful only on Reacher.** θ learned from what
     the world model *imagines* transfers to real physics only where its
     predictions follow θ (E3). The same pattern as before, now measured
     on real physics.
  3. **LeWM's latent is far more label-efficient than DINO-WM's.** With 80
     labelled episodes LeWM keeps 58–76%, DINO-WM 0–48%. That matches its
     easier-to-decode latent (decoder error at 10%: 0.16–0.24 vs
     0.38–0.54).
  4. **The weak link at low labels is the decoder**, not the world model.
     At 1% the decoder breaks and so does everything downstream.

### Benchmark: ground-truth target vs world-model target (v3, seed 0)
- **"Keeps":** the share of the ground-truth target's gain over default θ
  that the world-model (Path A) target retains.
  - lewm Reacher 67% (tracking corr 0.68)
  - dinowm Reacher 65% (0.43)
  - lewmft Reacher 45% (0.54)
  - lewmpre Reacher −87% (0.02)
  - Pendulum and CartPole, both world models: −15% to −123% (corr ≈ 0)
- **Finding:** over the 8 world-model × task combinations, θ-tracking (E3)
  predicts "keeps" with corr 0.91. Prediction accuracy does not:
  - lewm Pendulum is the most accurate world model (Path A error 0.07 of
    the copy baseline) but keeps −32%.
  - So a world model's predictions can teach physics only if they *vary
    with* the physics, not just if they're accurate.
- **Caveat:** all positive cases are Reacher, so task and world model are
  confounded. Next: a Pendulum or CartPole world model whose predictions
  follow θ (e.g. longer history).

### E7. Grounding (claim B): does the physics path change the world model?
- **Experiment:** fine-tune LeWM for 5 epochs with the submitted method's
  heads (`scripts/realwm/ground_wm.py`) in three versions:
  - **control:** heads trained, no gradient into the latent
  - **pathA:** the submitted method
  - **data:** physics path matched to the true next state

  Then rerun the full evaluation. 1 fine-tune seed per version.
- **Results:**
  - θ-tracking, frozen → control / pathA / data:
    - Pendulum: −0.01 → 0.12 / 0.12 / 0.12
    - CartPole: 0.03 → 0.05 / 0.05 / 0.04
    - Reacher: 0.68 → 0.76 / 0.76 / 0.76
  - Probe error, same order:
    - Pendulum: 0.018 → 0.019 / 0.019 / 0.018
    - CartPole: 0.060 → 0.059 / 0.059 / 0.056
    - Reacher: 0.108 → 0.103 / 0.096 / 0.093
  - Prediction quality: CartPole got worse in all fine-tunes
    (0.25 → 0.34–0.36 of copy); the other tasks are unchanged.
- **Finding:** grounding does not make predictions follow θ. Every change
  also shows up in the control, so it comes from extra training. The only
  hint: on Reacher, θ becomes slightly easier to read (0.103 → 0.093),
  which needs more fine-tune seeds. Claim B fails; the paper should rest
  on claim A.

### E8. "Is it real?" controls (2026-11-24, seed 0, `scripts/realwm/controls.py`)
All use the v3 paired probe trained against the true next state, graded on
held-out query steps. "Gain" = default error − probe error.
- **Untrained encoder (randomly initialised LeWM):** zero gain on all 3
  tasks (Pendulum 0.0444, CartPole 0.154, Reacher 0.297 vs default 0.044 /
  0.146 / 0.297). **Pass.**
- **Raw pixels (16×16 RGB, no world model):** some gain.
  - Errors: Pendulum 0.034, CartPole 0.110, Reacher 0.191.
  - Trained LeWM's gain is 2.6× / 2.4× / 1.8× the pixel gain.
  - DINO's gain is 1.3× / 1.6× / 1.6× the pixel gain.
  - So θ is in the raw motion, and trained world models make it 2–3×
    more extractable. The claim must be stated this way.
  - Caveat: the pixel baseline depends on resolution (32×32 not tried).
- **Scrambled time (frame order shuffled before the world model):**
  - Pendulum 0.050 and CartPole 0.158 are worse than default.
  - Reacher 0.265 vs 0.297: a small leftover gain, 17% of normal.
  - **Pass**, with a small Reacher leak.
- **Dummy parameter:**
  - Setup: the solver gets gravity (Pendulum, CartPole) or arm length
    (Reacher), which the data fixed at 1. The probe starts it at 2.
  - Every probe returns about 1: median 0.98–1.00; the middle half lies
    within ±0.01 (gravity) or ±0.04 (arm length).
  - Correlation with the real θ is at most 0.15.
  - It costs little accuracy (LeWM Pendulum 0.018 → 0.021).
  - Holds for both LeWM and DINO. **Pass.**
- **Passive vs pushed** (1500 new episodes per task, 16 steps, random
  initial velocity; passive = no actions afterwards):
  - Physics: without forces, scaling every mass and damping by the same
    factor leaves the motion unchanged, so the overall scale is invisible
    and only ratios can be recovered. The equation's best fit confirms
    this: scale R² is 0.00 passive vs 0.98–0.99 pushed.
  - The probe matches the physics exactly:
    - passive scale R²: −0.00 (Pendulum), −0.00 (CartPole)
    - passive ratio R²: 0.95 (Pendulum), 0.77 (CartPole)
    - passive error: 0.003 vs default 0.023 (Pendulum); 0.032 vs 0.150
      (CartPole)
  - **Pass:** the probe recovers exactly what the motion allows, and no
    more.
  - Weak spots:
    - Passive Reacher stops within one step (strong damping), so it is
      uninformative.
    - On the short pushed datasets the probe barely recovers the scale
      (CartPole 0.26, Pendulum −0.14, Reacher −0.30; best fit 0.66–0.99).
      On the full dataset LeWM Pendulum reaches 0.58.
- **Finding:**
  - The extracted θ comes from motion: it disappears with an untrained
    encoder or scrambled time, and it follows what the equations say is
    identifiable.
  - It never invents parameters that don't vary.
  - Raw pixels already carry some of it. The world model's contribution
    is making it 2–3× more extractable, not creating it.

### E9. Stress tests, batch 2 (2026-11-24, 3 seeds unless noted; `scripts/realwm/summarize_ctrl.py`)
Probe = v3 paired probe on frozen LeWM, trained against the true next
state. Error is on held-out query steps; seed spread is ≤ ±0.003
everywhere. The baseline trains on 800 episodes (not 480 as written
earlier).
- **Seeds 1–2 of E8:** all conclusions hold (untrained encoder, scrambled
  time, dummy parameter, passive).
  - 32×32 pixels do *worse* than 16×16 (Pendulum 0.036, CartPole 0.128,
    Reacher 0.207). Resolution is not the pixel baseline's limit.
- **Context length (#12):** error falls steadily as the probe sees more
  steps.
  - LeWM, 1 / 2 / 4 / 8 steps:
    - Pendulum: 0.038 / 0.031 / 0.024 / 0.018
    - CartPole: 0.126 / 0.107 / 0.075 / 0.060
    - Reacher: 0.219 / 0.178 / 0.141 / 0.109
  - Even 1 step beats default. Same shape for DINO.
- **θ outside the training range (#11):** trained on ×0.5–2, tested on
  ×0.25–0.5 or ×2–4.
  - Error still about halves vs default:
    - Pendulum: 0.081 vs 0.147
    - CartPole: 0.184 vs 0.495
    - Reacher: 0.401 vs 0.799
  - Well-identified parameters keep their R²: cart mass 0.83, Reacher
    damping 0.82, pole mass 0.68.
  - In-range the gain is larger, so extrapolation is partial.
- **Unmodelled physics (#8–10):** data with an effect the equation lacks.
  - Probe vs default:
    - Dry joint friction: Pendulum 0.024 vs 0.052; CartPole 0.099 vs
      0.179; Reacher 0.119 vs 0.266.
    - Motor strength varying per episode: Pendulum 0.023 vs 0.049;
      CartPole 0.057 vs 0.158; Reacher 0.100 vs 0.266.
    - One-step motor delay: Pendulum 0.052 vs 0.067; CartPole 0.194 vs
      0.239; Reacher 0.301 vs 0.405.
  - **Varying motor strength: the probe beats the *true* θ** on CartPole
    (0.057 vs 0.074) and Reacher (0.100 vs 0.131). It folds the
    unmodelled strength into an "effective mass", which predicts better
    than the real masses.
  - Same for the motor delay on Reacher (0.301 vs 0.310).
  - The probe beats default under every unmodelled effect; it degrades
    gracefully.
  - θ R² drops, as expected: the effective θ is no longer the true θ.
- **Corrupted video (#15):** the world model never saw corruption in
  training.
  - Clean → Gaussian noise (std 20/255) → 20% dropped frames:
    - Pendulum: 0.018 → 0.032 → 0.036
    - CartPole: 0.060 → 0.129 → 0.096
    - Reacher: 0.109 → 0.166 → 0.154
  - Still beats default everywhere, but noise costs most of the CartPole
    gain. **A real weakness.**
- **Multi-step rollouts (#27):** the equation rolled forward 1 / 3 / 7
  steps with probe θ vs default θ:
  - Pendulum: 0.016 / 0.045 / 0.078 vs 0.040 / 0.106 / 0.179
  - CartPole: 0.052 / 0.145 / 0.375 vs 0.128 / 0.344 / 0.875
  - Reacher: 0.086 / 0.181 / 0.247 vs 0.263 / 0.558 / 0.811
  - The 2.3–3.3× advantage holds over 7 steps.
- **More training episodes, frozen world model (#16; 3 seeds, ±0.001):**
  - Test error / train error at 480 / 1000 / 2000 / 4480 episodes:
    - Pendulum: 0.021 / 0.018 / 0.015 / 0.014, vs train 0.005 → 0.012
    - CartPole: 0.067 / 0.056 / 0.048 / 0.043, vs train 0.013 → 0.036
    - Reacher: 0.117 / 0.100 / 0.083 / 0.073, vs train 0.022 → 0.056
  - Test error keeps falling and the train/test gap closes. **The v5
    "memorisation" was mostly too few episodes.**
  - At 4480 episodes LeWM Pendulum (0.014) beats the true-state probe
    (0.018).
  - Caveat: the grading scale is computed from the training set, so the
    default error drifts by about 2% across sizes.
- **Finding:** the claim survives every regime tested. Physics is read
  from motion; the probe beats default with less context, outside the
  training range, under unmodelled physics and over multi-step rollouts.
  More data helps steadily. The weak spot is noisy video.

### E10. Planning and the direct-fit baseline (2026-11-24, 3 seeds)
**Planning** (`scripts/realwm/plan.py`, 200 episodes/seed, LeWM probe).
Reach a random target in 10 steps by gradient planning through the
solver; θ from default / probe / per-episode fit on 8 measured
transitions (privileged: true states) / true θ. Success, mean of 3 seeds:
- Open loop (plan once):
  - Pendulum: default 0.19, probe 0.30, fit 0.40, true 0.40
  - CartPole: default 0.32, probe 0.70, fit 1.00, true 1.00
  - Reacher: default 0.17, probe 0.63, fit 0.73, true 0.96
- Closed loop (re-plan every step):
  - Pendulum: 0.38 / 0.40 / 0.41 / 0.41 (gaps not significant)
  - CartPole: 0.79 / 0.99 / 1.00 / 1.00
  - Reacher: 0.76 / 0.95 / 0.94 / 0.99
- Probe beats default in all 3 seeds × 3 tasks open loop, and on
  CartPole/Reacher closed loop (+0.18 to +0.20). Re-planning hides most of
  the Pendulum gap.
- Caveat: Reacher's solver diverges from MuJoCo in 3–7% of episodes
  (joint-limit hits).
- **Finding:** probe θ makes planning clearly better than default θ. It
  closes roughly half (open) to most (closed) of the gap to true θ.

**Direct-fit baseline for the state-free setting** (`statefree.py`, v7).
Fit θ per window by gradient descent on the *decoded* context states, vs
the state-free probe (trained on decoded states), vs the gt-supervised
probe. Error, mean of 3 seeds, at 800 / 80 / 8 labelled episodes:
- LeWM Pendulum: fit 0.014 / 0.026 / 0.057, probe 0.020 / 0.027 / 0.053
- LeWM CartPole: fit 0.069 / 0.107 / 0.180, probe 0.069 / 0.096 / 0.177
- LeWM Reacher: fit 0.107 / 0.127 / 0.215, probe 0.144 / 0.160 / 0.233
- DINO-WM (all tasks) and LeWM-ft / LeWM-pre Reacher: fit beats probe at
  full budget by 0.01–0.04; tie or fit slightly better at 80 and 8.
- Direct fit on decoded states even matches the gt-supervised probe
  (Pendulum 0.014 vs 0.018, Reacher 0.107 vs 0.110).
- **Finding:** in the state-free setting, the probe adds nothing over
  fitting θ directly on decoded states; it is often worse. What carries
  θ is the latent→state decoding. The probe's remaining advantage is
  speed (one forward pass vs 400 optimisation steps per window). The
  paper must report direct fit as the stronger state-free method, or
  frame the probe as an amortised version of it.

### E11. Does extraction follow identifiability? (2026-12-11, v3 results; `scripts/realwm/identifiability.py`)
- **Ran:** for each parameter, compared the Cramér-Rao bound with the
  probe's R² of log θ.
  - The bound is the best possible std of log θ from 8 context steps,
    computed from the exact equation's Fisher information. Lower means
    easier to infer.
  - Spearman rank correlation, 20 model × task × parameter rows.
- **Results:**
  - Latent probe: Spearman −0.72 (all models); −0.75 (LeWM only, 7
    parameters).
  - Probe on true states: −0.91.
  - Easiest: Reacher damping (bound 0.002, R² 0.94), CartPole cart mass
    (0.005, 0.83).
  - Hardest: CartPole pole mass (0.069, R² < 0), Reacher arm mass
    (0.049, R² < 0).
  - Outlier: Pendulum damping, which is read better (0.55) than its bound
    predicts.
- **Finding:** the probe reads best exactly the parameters that motion
  reveals best. The ranking matches physics, which supports C2 (it is
  physics, not a shortcut). All bounds are well below the prior spread of
  log θ (0.40), so the unread parameters can be recovered in principle.
  The mean-pooling probe is the limit, not the information.

### E12. More world models: what puts θ in the latent? (2026-12-11, pod, 3 seeds; `runs/realwm/pod/`)
- **Ran:** the same probe (controls.py, dummy on) on four new latents. Same
  data (regenerated on the pod; identical θ and states).
  - **V-JEPA 2-L:** frozen pretrained video encoder plus our trained
    action-conditioned predictor. H and G are running.
  - **PLDM:** LeWM's network trained with VCReg + temporal alignment
    instead of SIGReg.
  - **Autoencoder:** LeWM's encoder trained only to reconstruct frames, with
    no dynamics.
- **Results:** probe error on Pendulum / CartPole / Reacher. Default is
  0.044 / 0.146 / 0.297.
  - LeWM: 0.018 / 0.060 / 0.108 (E4 v3)
  - PLDM: 0.025 / 0.075 / 0.155
  - V-JEPA 2-L: 0.035 / 0.093 / 0.161
  - V-JEPA 2-H: 0.035 / 0.095 / 0.174
  - V-JEPA 2-G: 0.035 / 0.099 / 0.163
  - (all 3 seeds; seed spread ≤ 0.001)
  - Autoencoder: 0.044 / 0.093 / 0.149
  - Raw 16×16 pixels: 0.034 / 0.111 / 0.189 (E8)
  - Scrambled frames (all V-JEPA sizes): the gain disappears.
    - Pendulum 0.046–0.048 (default 0.044)
    - CartPole 0.136–0.140 (default 0.146)
    - Reacher 0.259–0.265 (default 0.297)
  - State-free (V-JEPA 2-L / H / G, Reacher): the probe gets 0.173 / 0.178
    / 0.180; direct fit on decoded states gets 0.153 / 0.163 / 0.164. As
    with LeWM (E10), direct fit is slightly better.
  - Bigger V-JEPA 2 does not help: L ≈ H ≈ G on every task, all well behind
    the small task-trained LeWM.
- **Finding:**
  - The task-trained predictive world model (LeWM) carries the most θ.
  - Same network, other objective (PLDM): somewhat less.
  - No prediction (autoencoder): nothing on Pendulum, and less than LeWM
    elsewhere.
  - A large generic pretrained encoder (V-JEPA 2-L) is about at pixel
    level on Pendulum and CartPole.
  - Learning to predict this system's dynamics is what makes θ readable;
    scale and pretraining alone don't.
  - Caveats:
    - V-JEPA 2 uses 8×8-pooled tokens and a 6-layer predictor (not
      Meta's 300M one).
    - The autoencoder and pixels have no predictor, so they get no
      "surprise" term.

### B1. PhysVid (Zhan et al. 2025), their protocol (2026-12-11, 3 seeds; `scripts/bench/physvid.py`, `runs/bench/physvid/`)
- **Ran:**
  - Frozen encoders (V-JEPA 2 L/H/G, DINOv2-S); 16 frames, pooled tokens.
  - An attentive readout trained with labels on 3000 synthetic training
    videos.
  - Abs = Pearson correlation on test1 (in-distribution), test2 (OOD)
    and test3 (real).
  - Rel = pair AUC.
- **Results**, Pearson in-distribution / OOD:
  - Viscosity: V-JEPA 2-L 0.98 / 0.81, H 0.97 / 0.85, DINOv2 0.96 / 0.71.
    Real rel AUC 0.94 / 0.93 / 0.80.
  - Friction: V-JEPA 2-L 0.83 / 0.66, H 0.82 / 0.69, DINOv2 0.20 / 0.14.
    Real rel AUC 0.18 / 0.38 / 0.52 (inverted or chance).
  - Elasticity: V-JEPA 2-L 0.80 / 0.62, H 0.83 / 0.62, DINOv2 0.64 / 0.36.
  - Their V-JEPA 2 row:
    - viscosity 0.98 / 0.69, real 0.61
    - friction 0.87 / 0.56, real rel 0.48
    - elasticity 0.89 / 0.65
  - **We reproduce their protocol.**
- **Finding:**
  - Friction needs motion: the single-frame DINOv2 fails.
  - Every model fails on real friction videos, as in their paper.

### B2. PhysVid, label-free (our method) (2026-12-11; `scripts/bench/physvid_labelfree.py`, `runs/bench/physvid_lf/`)
- **Ran:**
  - The probe reads the same frozen features. It never sees a label.
  - It is trained only so a simple equation reproduces the logged motion:
    - friction: the sliding box's per-frame speed drops by k
    - elasticity: rebound height = e² × drop height
  - The elasticity training split has no simulator logs, so its heights
    come from a point tracker run on the video (CoTracker tracks shipped
    with PhysVid).
- **Model selection without labels:** the probe's learning rate (1e-3,
  3e-4 or 1e-4) is chosen by held-out *equation* error, never by labels.
  (A first pass at a fixed 1e-3 failed on V-JEPA 2-G, 0.26; kept in
  `runs/bench/physvid_lf_v1/`.)
- **Results** (3 seeds; Pearson in-distribution / OOD; label-trained
  readout from B1 in brackets):
  - Friction:
    - V-JEPA 2-L: 0.82 / 0.67 [0.83 / 0.66]
    - V-JEPA 2-H: 0.83 / 0.67 [0.82 / 0.69]
    - V-JEPA 2-G: 0.82 / 0.45 [0.79 / 0.66]
    - DINOv2: 0.11 / 0.09 [0.20 / 0.14]
    - Ceiling, k fitted from true states: 0.997.
  - Elasticity:
    - V-JEPA 2 L / H / G: 0.40 / 0.38 / 0.38 [0.80 / 0.83 / 0.81]
    - DINOv2: 0.36 [0.64]
    - Ceiling, restitution from true states: only 0.48 (Spearman 0.74).
      The bounce equation is a loose stand-in for this label (MPM
      stiffness), and training heights come from a noisy video tracker.
  - Real friction (test3): unstable across seeds and models; no
    conclusion.
- **Finding:**
  - Where the equation captures the property (friction, 0.99 from states),
    label-free reading of frozen V-JEPA 2 (all sizes) matches a readout
    trained with labels in-distribution (0.82–0.83).
  - Where the equation is only a loose proxy (elasticity), label-free
    reading is limited by the equation, not the latent.
  - The probe is only as good as the equation it's trained through.

### B3. Physion++ (Tung et al. 2023), their protocol (2026-12-11; `scripts/bench/physionpp.py`)
- **Ran:**
  - Frozen features of the clip before the cut.
  - Logistic readout (C by 5-fold CV), trained on 800 readout trials.
  - Tested on 768 trials: "will the target touch the zone?", balanced.
- **Results**, accuracy (chance 0.50):
  - V-JEPA 2-L: mass 0.57, friction 0.48, bounciness 0.51, deformability
    0.59, all 0.51.
  - DINOv2: about 0.50 everywhere.
- **Finding:**
  - Near chance, as reported in the Physion++ paper.
  - Predicting an outcome that needs a hidden property is much harder
    than reading the property. Cite as context.

### B4. Real video, label-free (fix 1) (2026-12-11, omen, 3 seeds; `scripts/bench/track_friction.py`, `scripts/bench/physvid_real.py`)
- **Problem:** every readout trained on simulated PhysVid videos fails on
  the real friction clips (pair AUC 0.18–0.48, B1/B2; the PhysVid paper
  gets 0.48 and fixes it with labelled real videos, 0.87).
- **Ran:**
  - **Measure state from the real video itself:**
    - OpenCV optical flow (no install, no labels) tracks the sliding
      object.
    - Speed is in object-sizes per frame, so different camera distances
      are comparable.
  - **The label-free probe:**
    - Trained on frozen V-JEPA 2-L features of the real "train" clips
      (212; labels unused).
    - Trained only so the tracked speeds follow s_{t+1} = s_t − k.
    - Learning rate chosen by held-out equation error.
  - **Test:** the 100 real test pairs.
- **Results** (pair AUC; 0.5 = chance):
  - Our probe, no labels: **0.93** (seeds 0.86 / 0.95 / 0.98).
  - k measured directly from the tracks, no world model: 0.89.
  - PhysVid paper, labelled real-video adaptation: 0.87.
  - Readouts trained on simulated videos with labels: 0.18–0.48.
- **Finding:**
  - Without labels, reading friction from a frozen world-model latent
    transfers to real video. It matches or beats labelled adaptation.
  - The ingredient is measured state (tracking), which real video
    provides.
  - The probe edges out raw tracking, probably because it pools across
    clips and smooths per-clip tracking noise.
  - Caveats:
    - 100 test pairs; wide seed spread.
    - Only friction, one model (V-JEPA 2-L).
    - The paper's 0.87 used their own readout and splits.

### B5. Elasticity with the right equation (fix 2) (2026-12-11, omen, 3 seeds; `scripts/bench/physvid_elastic.py`)
- **Problem:** B2's bounce-ratio equation tops out at 0.48 even from the
  true states, so the label-free probe reached only about 0.38.
- **Ran:**
  - **A contact equation** while the ball is pressed into the floor:
    Δv = −g − K·(depth) − C·v (spring K, damper C).
  - **Equation variants** (spring + damper / spring only / damper only),
    chosen by held-out one-step error on the states. No labels.
  - **The probe:** frozen V-JEPA 2-L features; trained label-free on 70%
    of PhysVid elasticity test1 (700 videos), tested on 300.
- **Results** (Pearson with the label; 3 seeds):
  - Equation selected: spring + damper in every seed. Held-out error
    0.09, against 0.14 (spring only) and 3.99 (damper only).
  - Direct fit of K from true states (ceiling): 0.95 (0.48 with the old
    equation).
  - Our probe, no labels: **0.69** (0.73 / 0.61 / 0.73).
  - Readout trained with labels on the same 700 videos: 0.73 (0.68 /
    0.72 / 0.80).
- **Finding:**
  - The elasticity gap in B2 came from the equation, not the latent.
  - With an equation chosen without labels, label-free reading
    approximately matches labelled reading.
  - The "only as good as its equation" limit is real, but it can be
    diagnosed and fixed without labels.

### E13. Making the predictor use θ (fix 3) (2026-12-12, omen, 3 seeds; `scripts/realwm/theta_cond.py`, `runs/realwm/tc/`)
- **Problem:** the latent carries θ, but LeWM's predictor ignores it on
  Pendulum and CartPole (E3: predictions don't move with θ). The
  submitted grounding method didn't fix this (E7).
- **Ran:**
  - Fine-tuned LeWM's predictor, encoder frozen, on cached latents.
  - θ added to the action embedding through a zero-initialised MLP, so
    training starts exactly at the original LeWM.
  - Three variants, same steps and data:
    - control: no θ
    - probe: θ from our label-free probe, read from each episode's first
      16 steps only
    - oracle: true θ
  - Graded on held-out episodes after step 16 (no overlap with the
    probe's input): 1-step and 5-step autoregressive latent error,
    relative to the untouched LeWM.
  - "Uses θ" check: the same model given another episode's θ.
- **Results** (relative error, 1-step / 5-step; 3 seeds):
  - Pendulum: control 0.92 / 1.11, **probe 0.67 / 0.56**, oracle 0.07 /
    0.08
  - CartPole: control 1.06 / 1.16, **probe 0.73 / 0.51**, oracle 0.67 /
    0.41
  - Reacher: control 0.82 / 0.87, **probe 0.45 / 0.36**, oracle 0.19 /
    0.10
  - Probe beats control (bootstrap CI) in 9 / 9 runs.
  - Another episode's θ raises the error in 9 / 9 runs, so the predictor
    uses θ.
  - An earlier pass let the probe see the whole episode (Pendulum probe
    0.24 / 0.29). It was replaced by this strict version; the old runs
    are in `runs/realwm/tc_v1/`.
- **Finding:**
  - World models see θ but don't use it. Feeding the probe's label-free
    θ back as an input makes them use it.
  - Multi-step prediction error falls about 2–3× on all three tasks.
  - CartPole gets close to the true-θ ceiling. Pendulum and Reacher
    leave room: their θ is harder to read from 8 steps (E9 context).

## 4. Summary (updated 2026-12-12, through E13 and B1–B5)
- **θ is in frozen world-model latents and readable without θ labels**
  (E4, E8–E11):
  - 30–67% below default physics.
  - The controls pass.
  - The ranking of parameters follows identifiability (E11).
- **Robust and useful** (E9, E10): OOD θ, unmodelled physics, rollouts;
  planning success up to +0.46.
- **What puts θ there** (E12): learning this system's dynamics.
  - LeWM beats PLDM, which beats V-JEPA 2 (L ≈ H ≈ G).
  - A no-prediction autoencoder gains nothing on Pendulum.
  - Scale and generic pretraining don't help.
- **Recognised benchmarks** (B1–B5):
  - PhysVid: label-free matches labelled readouts on friction, and on
    elasticity once the equation is right.
  - Real video: label-free AUC 0.93 via OpenCV tracking (labelled
    adaptation 0.87).
  - Physion++: everything near chance.
- **See but don't use, and the fix** (E3, E7, E13):
  - Predictors ignore θ, and grounding (claim B) doesn't change that.
  - Feeding the probe's θ into the predictor cuts 5-step error 2–3×.
- **Limits:**
  - The equation bounds the probe, but it can be chosen without labels
    (B5).
  - In the state-free setting, direct fitting on decoded states is as
    good or better (E10).
  - Pixel noise hurts.
  - Only friction has been tested on real video.

## 5. Caveats
- The decoded-state control uses state labels to train the decoder (the
  v3 paired probe doesn't need it).
- v3 is confirmed on 3 seeds: spread ≤ ±0.002 and the new probe beats
  the old one significantly in all 24 runs. The off-the-shelf Reacher
  model's 3-seed mean is 0.100 (seed 0: 0.097).
- The off-the-shelf LeWM has an unknown action normalisation.
- Data scale was tested only with a frozen world model (E9).
- V-JEPA 2 runs use 8×8-pooled tokens and a 6-layer predictor, not Meta's
  300M AC predictor (E12).
- The PhysVid real-video comparison uses 100 test pairs; the paper's 0.87
  used their own readout and splits (B4).
- Planning (E10): on Reacher, the solver and MuJoCo disagree in 3–7% of
  episodes (joint-limit hits). The "fit" baseline in planning uses true
  measured states, so it is privileged.
