# Run plan for the Jan 6, 2027 deadline (written 2026-12-19)

The paper is claim A only:
1. The latent carries θ.
2. The predictor doesn't use it.
3. θ-conditioning fixes that.

Point 2 is the weakest. It rests on an observational correlation (E3,
LeWM Pendulum −0.01). These runs make it causal, add breadth, and turn
the toy figures into real data.

Where things run:
- **omen:** anything that isn't JEPA, ≤2–3 jobs at a time, one queue
  script.
- **Pod:** all V-JEPA work (no JEPA on omen), plus the heavier training
  runs, so everything finishes in one rental window.

## Cohesion fixes (decided 2026-12-19)
These came from a review of whether the paper holds together.

1. **Headline line contradicts our own V-JEPA result (text only).**
   - "The bottom of the hierarchy is filled; the top does not read it"
     is wrong for generic encoders: V-JEPA 2 is near pixels on 2 of 3
     systems.
   - Reword the abstract, intro and conclusion to: "Learning the dynamics
     fills the bottom of the hierarchy; even then, the top does not read
     it." Generic SSL encoders leave the bottom thin (the original
     framing); dynamics-trained models fill it but don't use it.
2. **"Unused" is scoped wider than the evidence.**
   - The evidence is LeWM and DINO-WM on Pendulum and CartPole. Reacher
     predictions do follow θ (E3 0.68).
   - Fix: R1/R2 on more models (incl. V-JEPA on the pod); make Reacher
     the positive control; word the claim "often don't use".
3. **The fix is shown on one world model.**
   - Add R8 (PLDM θ-conditioning). Optional: planning with the
     conditioned model (`plan.py`).
4. **The real-video / PhysVid section is a detour.**
   - Keep it short; add one linking sentence: the probe needs no labels,
     so the same test applies where labels don't exist.

## Scripts (written and smoke-tested on the Mac, 2026-12-19)
- **New:**
  - `use_test.py`: R1 + R2, redesigned.
  - `fan.py`: R4.
  - `dreamer_wm.py`: R6a, train + extract.
  - `vjepa_layers.py`: P-B, plus the LeWM no-predictor reference.
  - `summarize_r.py`: summarises any results directory.
- **Changed:**
  - `controls.py --width`: R7.
  - `theta_cond.py --save-dir`: R4.
  - `wm_models.py` / `train_wm.py` kind `supvit`: R6b.
- **Queues:**
  - `runs/omen_r.sh`: R1 on LeWM and DINO-WM, R8 PLDM, R4, R7, LeWM
    reference.
  - `runs/pod_r.sh`: P-A, P-B, R6b, R6a.
- **Smoke tests:** all ran end to end on tiny synthetic data (CPU). Not yet
  run on real data or a GPU.

### R1/R2 redesign: what `use_test.py` measures and why
- **The problem:**
  - The predictor sees only 3 frames (HISTORY=3); the probe reads 8
    transitions.
  - A single frame carries little linear θ (E2).
  - So linear erasure from frames, alone, could "not change anything"
    trivially.
  - And "the predictor ignores θ" could really be "θ is not recoverable
    from the 3 frames it sees".
- **A, availability:** R² of log θ from the predictor's 3-frame input vs a
  9-frame window. Says which of the two readings holds.
- **B, attribution:** heads predict the predictor's error from its input
  x, with and without true θ.
  - Reported:
    - How much of the error the predictor's own input explains (unused
      input information).
    - θ's gain beyond x.
    - A shuffled-θ control.
    - The share of θ's effect on the true next latent that is still in
      the error (~1 = ignored, ~0 = used).
  - Runs on any feature file, so V-JEPA, Dreamer and supvit get it too.
- **C, erasure:** LEACE on the whole 3-frame history, frozen predictor
  re-run, vs random erasure of the same rank. Also reports θ decodability
  after erasure.
- **D, steering (exploratory):** shift the history along the direction
  encoding θ_j, then measure how far the prediction moves along the next
  frame's θ_j direction, relative to the true move.
- **Scope:** C and D need a predictor that reads the stored latents
  directly, so LeWM and PLDM only. V-JEPA / DINO-WM feature files hold
  pooled tokens, so they get A and B only.
- **Possible outcome to plan for:** if A shows θ is not recoverable from 3
  frames, the paper says "the predictor cannot see θ in its short window;
  the latent sequence carries it; feeding θ̂ from a longer context is the
  fix". That is still the same story, with a sharper mechanism.

## Phase 0, Dec 19–21: write scripts, smoke-test on omen
- `scripts/realwm/erase.py` (R1), `steer.py` (R2), `fan.py` (R4).
- New `--width` flag in `controls.py` (R7).
- `supenc` encoder in `wm_models.py` (R6b).
- `--save` flag in `theta_cond.py`, and the decoder factored out of
  `principle.py` (R4).
- Each smoke test: one task, one seed, under 10 min.

## Phase 1, Dec 21–26: omen runs (cheap; no training except R6b/R6a)

### R1. Erase θ from the latent, does the predictor notice? (causal "unused")
- **Method:**
  - Fit LEACE on train-episode latents z with labels log θ. True θ is
    used for this analysis only; the probe stays label-free.
  - Apply the eraser to the predictor's input history.
  - Measure the 1- and 5-step latent error of the frozen predictor on
    held-out episodes.
  - Sanity checks:
    - A ridge probe for θ on the erased z has R² ≈ 0.
    - Our label-free probe on the erased z falls to the default-physics
      level.
- **Control:** erase a random subspace of the same rank.
- **Runs:** LeWM and DINO-WM × Pendulum, CartPole, Reacher × 3 seeds =
  18 runs. Minutes each, no training.
- **Expected outcomes and what they mean:**
  - Pendulum and CartPole: error unchanged vs the random control. This is
    causal evidence of "unused".
  - Reacher: error rises, because predictions follow θ there (E3
    0.68). This is the positive control inside the paper, and it shows
    the test can detect use.
  - If Pendulum error rises noticeably, "unused" is wrong for Pendulum.
    Stop and rethink the framing before writing.

### R2. Steer along the θ direction (intervention, Othello-GPT style)
- **Method:**
  - Shift the z history along the θ direction (the LEACE/ridge
    direction from R1) by Δ = the real gap between a low-θ and a high-θ
    episode.
  - Compare how much the frozen prediction moves with how much the true
    next latent moves.
  - The true latent effect comes from E3b's counterfactual re-renders
    (`counterfactual.py`: `zrt − znom`).
- **Report:** the slope and correlation of predicted vs true shift.
- **Same runs as R1:** 18 runs, minutes each.
- **Expected:**
  - Pendulum and CartPole: slope ≈ 0. The knob exists in z, and the
    predictor ignores it.
  - Reacher: slope > 0.
- **Answers:** "why not steer at inference like mINT?" Steering does
  nothing where the predictor never learned to read θ, so it needs the
  trained input from E13.

### R3. Is ignoring θ rational because θ barely matters? (analysis only)
- **No new runs.** E13's oracle row already shows θ explains most of the
  5-step error on Pendulum (0.08 of the original). So θ matters, and the
  predictor still ignores it.
- **To do:** compute and report the effect size (E3 notes: θ's effect is
  5% and 18% of a step on Pendulum and CartPole) next to the oracle
  gain. That pre-empts "the effect is too small to bother with".

### R4. Real prediction fan (figure 4B)
- **Method:**
  - Pick 4 start states. Re-simulate each with low and high damping
    (Pendulum) and low and high mass (CartPole) using
    `counterfactual.py`'s restore-state code.
  - Roll out the frozen LeWM, the θ-conditioned LeWM (E13 checkpoint,
    probe θ̂), and the truth.
  - Decode to angle with the E3 state decoder.
- **Output:** curves for the fan figure, with the fix shown as a third
  colour.
- **Cost:** about 30 min.
- **Note:** `theta_cond.py` does not save the fine-tuned model.
  - Add a `--save` flag and rerun seed 0 for Pendulum and CartPole
    (about 20 min per task).
  - The state decoder is the one trained inline in `principle.py` (the
    `Decoder` from (z_t, z_{t+1}, a) to s_{t+1}, 8k steps). Factor it
    out into a helper so `fan.py` can reuse it.

### R5. Real curves for the other toy figures (plotting from saved feats)
- **Fig 2 inset and fig 5A:** one held-out Pendulum episode, with
  default θ, probe θ̂ and measured states. Panels (1) and (2) use the
  untrained and scrambled-time feats.
- **Fig 3C:** the equation-error surface over (m, c) on a real episode,
  with the probe's per-episode estimates overlaid.
- **Fig 4C:** PCA of LeWM Pendulum z coloured by log θ.
- **Cost:** under 1 h total.

### R6a. A generative / recurrent world model: DreamerV3 RSSM (breadth)
- **Why:** it answers "only SSL encoders?". So far we have frozen SSL
  encoders plus end-to-end JEPA-style models, and no
  reconstruction-trained recurrent model.
- **Method:**
  - Train the DreamerV3 world model only (encoder, RSSM, decoder, no
    actor-critic) offline on our 3 dm_control h5 datasets.
  - Use a PyTorch port (e.g. `dreamerv3-torch`), 64 px.
  - Extract h_t ⊕ z_t as the latent and the prior as the prediction.
  - Then run the usual pipeline: probe, untrained / scrambled controls,
    E3b tracking, R1/R2.
- **Cost:** about 6–10 GPU-h per task on a 4090 (estimate; check after
  1k steps). Run on the pod (R6a moves there) if omen is busy.
- **Risk:** the most engineering of any run. If it isn't training by
  Dec 26, drop it and say so in limitations.

### R6b. A supervised encoder (breadth, cheap)
- **Method:** frozen ImageNet-supervised ViT-B/16 (timm), with the same
  trained action-conditioned predictor as the V-JEPA 2 rows.
- **Runs:** 3 tasks, probe × 3 seeds, plus the AE-style controls.
- **Why:** it separates "SSL vs supervised" from "dynamics-trained vs
  generic". Expect it to sit near V-JEPA and pixels.
- **Cost:** about 2–3 GPU-h total. It's not JEPA, so it can run on omen.

### R7. Probe size sweep (selectivity, Hewitt & Liang)
- **Widths:** 16, 64, 256 (current), 1024, 4096.
- **Latents:** LeWM and untrained LeWM × 3 tasks × 3 seeds.
- **Expected:**
  - LeWM gain is flat across widths.
  - The untrained encoder stays near zero even at 4096. Big probes don't
    invent physics, because the equation bottleneck holds.
- **Cost:** about 90 short probe runs, ~2 h queued.

### R8. θ-conditioning on PLDM (the fix on a second world model)
- PLDM uses LeWM's network, so `theta_cond.py` should work unchanged
  (check `ThetaWM` and `d=192`).
- **Runs:** 3 tasks × 3 seeds × {control, probe, oracle}. About 1 h
  queued.
- **Before running:** copy the PLDM checkpoints to omen. They exist only
  on the Mac, in `ckpt_pod/pldm_*`, 69 MB each.
- **Optional:** DINO-WM needs an adapter, because its predictor differs.

## Pod spec (for renting; sized 2026-12-19)
This is much lighter than the Dec 11 pod: no benchmark downloads and no
V-JEPA predictor training.
- **GPU:** 1× A100 80 GB or H100 80 GB.
  - An L40S / A6000 48 GB also works: only V-JEPA inference and small
    models are trained now.
  - Avoid 24 GB cards: ViT-g with layer caching is tight.
- **vCPU:** 16–32.
- **RAM:** 128 GB. Load one task's frames at a time; last pod OOM'd at
  the 125 GB cap.
- **Disk:** 250 GB persistent volume:
  - dm_control data ~25 GB
  - V-JEPA 2 weights ~15 GB
  - checkpoints ~3 GB
  - layer-wise features ~60 GB
  - Dreamer ~5 GB
  - venv and scratch
- **Time:** about 30 GPU-h of work. Rent for 48 h to include setup, one
  rerun and the copy-off.
  - Setup: ~2 h.
  - P-A: ~6 h.
  - P-B: ~5 h.
  - Dreamer: 3 tasks in parallel on the one GPU, ~10–12 h wall.
  - R6b supervised ViT: ~3 h (moved here to offload omen).
- **When:** rent only after the scripts pass smoke tests on omen, so the
  pod isn't idle while code is written.
- **Missing checkpoint:** `vjepa2_g_pendulum` was not copied off the last
  pod (its result JSONs exist). Don't retrain it (~10 h). Run R1/R2 for
  G on CartPole and Reacher only; L and H cover Pendulum.
- **To copy up:** `ckpt_pod/vjepa2_*` and `ckpt_pod/pldm_*` from the
  Mac (~2.2 GB), plus `data/realwm/*.h5` from omen.

## Phase 2, Dec 26–29: one pod window (V-JEPA work, plus R6a if needed)
- **Hardware:** 1× H100 (or 2× for R6a in parallel).
- **Estimate:** 25–40 GPU-h, ~1.5 days wall time.
- **Setup:** copy the data from omen (~25 GB, as in `pod-plan.md`) and
  the V-JEPA predictor checkpoints from `ckpt_pod/` on the Mac.

### P-A. R1 + R2 on V-JEPA 2-L/H/G
- Re-extract `zcache` (it was deleted on the last pod), then run the
  erasure and steering tests for each size.
- **Cost:** about 6 GPU-h (as P1 last time).

### P-B. Layer-wise probes on V-JEPA 2-L (figure 4D)
- **Method:**
  - Cache pooled tokens from layers 4, 8, 12, 16, 20 and 24.
  - Run the probe with z-only features (no predictor needed per layer),
    and the same z-only probe on LeWM as the reference.
- **Question:** is θ readable at some depth and then washed out?
- **Cost:** about 4–6 GPU-h.

### P-C. R6a Dreamer training
- Here if omen couldn't take it.

### Before stopping the pod
- rsync `runs/`, `runs/logs_pod/` and every new checkpoint back to
  omen and the Mac, then check the file counts.
- Only then is it safe to stop.

## Phase 3, Dec 30–Jan 6: figures and writing
- **Figures:**
  - 6A dumbbell, now with Dreamer and supervised rows.
  - 5C identifiability scatter.
  - Real 4B fan (R4).
  - New: erasure/steering bars (R1/R2) next to the E3 correlation.
- **Text:** `sec:res-use` becomes:
  - Observation (E3).
  - Causal tests (R1/R2), with Reacher as the positive control.
  - The fix (E13).
- **Housekeeping:** related work gains the mINT, Othello-GPT, LEACE and
  amnesic-probing sentences; verify every citation; affiliation; page
  limit.

## Priority if time runs short
1. R1 + R2 (the core claim), plus the rewording in cohesion fix 1.
2. R8 (fix on PLDM).
3. R4 (figure).
4. R6b (supervised row).
5. R7.
6. P-A.
7. R6a Dreamer.
8. P-B layer-wise.

## Round 3: what θ is good for (decided 2026-12-25, do all)
Goal: claim 3 becomes "what you can do with the θ the model ignores": predict better (done), plan
further, adapt to change, imagine counterfactuals, identify actively, flag unfamiliar physics. Plus
the reviewer's suggestions: locate where θ is lost, and try training the model to keep / use θ.
Where: omen (no JEPA), one queue, ≤2 GPU jobs next to Ora. Testbed: dm_control Pendulum / CartPole /
Reacher unless stated. 3 seeds each, paired bootstrap, same targets / episodes across variants.

### R9 Where θ is lost (reviewer item 1) -- ~1 day
- Probe every predictor layer (LeWM, PLDM: hidden states of each transformer block) and the
  predicted latents at rollout steps 1, 2, 4, 8 (autoregressive, no re-encoding).
- Two readouts: label-free probe (as in the paper) and, for analysis only, an MLP readout of log θ
  (R²) so layers / steps are comparable.
- Reference: the same probe on encoded (true) latents at the same future step.
- Output: `runs/realwm/r9_where/`; figure: θ readability vs predictor layer, and vs rollout step
  (imagined vs real latents). Expectation from steering: θ drops after one step.

### R10 Counterfactual imagination -- ~0.5 day
- θ-conditioned LeWM / PLDM (saved `tc_save` models): for each held-out episode, set θ to ×0.5 and
  ×2 of the read value, roll out 15 steps with the logged actions; simulate the same actions in
  MuJoCo at those θ; decode states.
- Metrics: counterfactual state error vs MuJoCo; direction accuracy (does heavier → slower, sign
  of the change per dimension); frozen model as baseline (cannot change, by construction it
  predicts no change); probe-θ vs true-θ conditioned.
- Output: `runs/realwm/r10_cf/`; quantified version of `res_fan`.

### R11 Mid-episode change (adaptation) -- ~1 day
- Episodes of 80 steps; at a random step 30-50 one parameter jumps (×0.5 or ×2, e.g. payload).
- Probe re-reads θ on a sliding 8-step window; conditioned model and planner use the latest θ.
- Metrics: steps until θ estimate is within 10% of new value; prediction error before / after the
  switch; planning success on targets given after the switch (frozen / no θ / probe sliding / probe
  fixed-at-start / true θ).
- Needs a gen_dmc option to switch θ mid-episode and a wm_plan option for the sliding window.

### R12 Long-horizon planning, hierarchical -- ~2.5 days
- High level: world model plans coarse (CEM in latent), proposes a waypoint every K steps (decoded
  to state). Low level: probe θ + differentiable solver, gradient / CEM MPC to the next waypoint,
  re-reads θ each segment.
- Tasks: Reacher, 3-4 targets in sequence; CartPole, waypoints along the track; Pendulum, swing to
  a sequence of angles. Horizon varied by number / spacing of waypoints.
- Variants, full grid:
  - High level: world model | oracle planner (MuJoCo + true θ).
  - Low level: solver default θ | solver probe θ | solver true θ | oracle MPC in MuJoCo.
  - Baselines: no hierarchy (waypoint = goal); straight-line waypoints (no world model); flat world
    model planner frozen and θ-conditioned (existing wm_plan).
- Stress: θ out of range; wrong-physics data (unmodelled friction / lag / gear).
- Also the re-plan interval sweep for the flat planner: re-plan every 1 / 5 / 10 / 25 steps
  (`wm_plan.py --replan-every`), LeWM + PLDM.
- Evaluation (so failures are not blamed on the wrong level):
  - Task success: final state within the existing tolerances, executed in MuJoCo.
  - Low level per segment: reached-state error vs given waypoint.
  - High level: waypoint reachable by the oracle executor? (else infeasible = hallucinated);
    imagination gap (world-model-predicted vs MuJoCo state at the waypoint); plan usefulness
    (goal hit when every waypoint is reached by the oracle).
  - Perception: decoder state error and probe θ error at each re-plan.
  - Failure label per failed episode, in order: perception | infeasible waypoint | θ error
    (true-θ executor reaches it) | solver mismatch (only MuJoCo MPC reaches it) | bad plan.
  - Predictions written down before running: probe ≈ true θ at the low level; gap to default θ
    grows with horizon and out of range.

### R13 Persistence loss (reviewer item 2a) -- ~2-3 days
- Retrain LeWM (+ PLDM if time) with an extra loss: the frozen label-free probe (trained on the
  original model) must read the same θ from predicted latents at rollout steps 1..k as from the
  initial context.
- Controls: same extra training without the loss (matched steps); loss weight sweep (3 values,
  pick by held-out prediction error, no labels).
- Evaluate on the shared suite (below) and against test-time θ conditioning.

### R14 Utilisation loss (reviewer item 2b) -- ~1-2 days
- Extra loss: decoded predicted states must agree with the solver run with the probe's θ.
- This is close to our earlier physics-grounding method, which did not change θ use (Pendulum
  −0.01 → 0.12, same as the matched control). Run it anyway with the stronger use tests
  (attribution, steering vs random, R9) so the comparison is fair; report either way.
- Check that the loss changes the predictor, not only the decoder (freeze decoder variant).

### R15 Active identification -- ~1.5 days
- Before the task, choose a short probing action sequence (8 steps) that minimises the Cramér-Rao
  bound on log θ (we compute it in identifiability.py) vs random / zero / task actions.
- Metrics: probe θ error after the probing window; downstream planning success with the
  conditioned model.

### R16 Unfamiliar-physics flag -- ~0.5 day
- Score = probe θ outside the training range, or equation residual of the probe's fit.
- Data: in-range vs out-of-range episodes (existing OOD sets). Metric: AUROC; compare with
  world-model prediction error as the score.

### R17 PushT-Slide (stretch, after R9-R16)
- PushT with per-episode linear / angular floor drag (block keeps sliding; stock PushT is
  quasi-static, mass has no effect). Exact free-slide equation, contact steps masked.
- Data (scripted push-and-release), LeWM + PLDM, probe, fix, hierarchical planning: high level
  picks where to strike, low level uses drag θ to set how hard.

### Shared evaluation suite for R12-R14
- 5-step / 15-step prediction error (in range, out of range).
- Counterfactual error (R10 protocol).
- Planning success: flat in range / out of range / re-plan intervals; hierarchical (R12).
- Use tests: attribution, steering vs random, R9 readability vs rollout step.

### Not planned (decided)
- Policy conditioned on θ (rapid-motor-adaptation style): crowded area, needs policy training.
- Sim calibration from real video: real-video forecast already failed on the crude equation.

### Order
1. R9 + R10 (quick, strengthen claim 2 / fan figure).
2. R11, then R12 (code), queue R12 runs.
3. R13 + R14 training on omen while R12 runs; R15, R16 in between.
4. R17 if all above are running or done.
5. Paper writing throughout; final pass from Jan 2.
