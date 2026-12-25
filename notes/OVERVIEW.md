# PhysWM: where everything stands (read this first; updated 2026-12-12)

This is the self-contained summary. The other notes have the details:
- `notes/realwm-findings.md`: **main results.** Real world models (LeWM,
  DINO-WM) on real dm_control, E0–E10 (§14 here).
- `notes/claim-stress-test.md`: the one claim, and every test a reviewer
  could ask for, with status.
- `notes/real-world-datasets.md`: real-world datasets, the benchmarks
  similar papers use, and the coverage plan.
- `notes/bench-data.md`: which benchmark data has been downloaded, and
  where.
- `notes/pod-plan.md`: the rented-pod plan and what ran there (Dec 11).
- `notes/paper-blueprint.md`: claims, motivation, evidence, outline.
- `scripts/realwm/README.md`, `scripts/bench/README.md`: what each
  experiment script does and how to run it.
- Older (Nov 11–20, PokeWorld era):
  - `notes/COLLABORATOR-BRIEF.md`: onboarding brief.
  - `notes/gpu-findings.md`: every number from r1–r7.
  - `notes/probe-discussion.md`: how the probe works; model-output vs
    data target.
  - `notes/task-choice.md`: why force/torque tasks beat PokeWorld.
  - `notes/plan-v2.md`, `notes/plan-real-wms.md`: plans.
  - `notes/ICWM-dossier.md`: venue, competitors, positioning.
  - `notes/deform-lessons.md`: methodology lessons from the vruga/deform
    repo.
  - `notes/handoff-2026-11-15.md`: box and run logistics.

---

## 0. Current state (2026-12-12)

- **Goal:** ICWM 2027 resubmission, deadline **Dec 22, 2026**.
- **The paper makes one claim (claim A):** a world model trained on video
  carries the scene's physical parameters θ (mass, damping, friction,
  stiffness) in its latent. A small probe reads them with no θ labels, by
  asking which θ makes a physics equation reproduce the observed motion.
- **Claim B (the submitted grounding method) is dropped.** Tested Nov 23:
  no effect beyond a no-physics control (E7).
- **Evidence** (details in `notes/realwm-findings.md`):
  1. **θ is in the latent** (dm_control, E4–E11):
     - The probe cuts default-physics error 30–67%.
     - Controls pass: untrained encoder, scrambled time, dummy parameter,
       passive motion.
     - Extraction follows identifiability (Spearman −0.75).
     - Robust to OOD θ, unmodelled physics, short context. It helps
       planning (+0.11 to +0.46 success).
  2. **What puts it there: learning this system's dynamics, not scale**
     (E12):
     - LeWM (tiny, task-trained) is best everywhere.
     - PLDM is a little worse.
     - V-JEPA 2 L / H / G are all the same and near pixel level on
       Pendulum and CartPole.
     - A no-prediction autoencoder gets nothing on Pendulum.
  3. **It holds on recognised benchmarks** (B1–B5):
     - **PhysVid:** we reproduce their labelled protocol. Our label-free
       probe matches labelled readouts on friction (0.82 vs 0.83) and,
       with the right equation, on elasticity (0.69 vs 0.73).
     - **Real video:** label-free probe AUC 0.93, against 0.87 for the
       paper's labelled real-video adaptation. State comes from OpenCV
       tracking.
     - **Physion++:** every model near chance. Reading a property is
       easier than using it to predict an outcome.
  4. **Predictors see θ but don't use it, and feeding it back fixes that**
     (E3, E13): giving LeWM's predictor the probe's θ cuts 5-step error
     2–3× on all tasks (9 / 9 runs significant).
- **Honest limits:**
  - The probe is only as good as its equation, but the equation can be
    chosen without labels (B5).
  - Direct fitting on decoded states matches or beats the probe in the
    state-free setting (E10).
  - Pixel noise hurts.
  - Only friction has been tested on real video.
- **Next:** write the paper (`notes/paper-blueprint.md`). Optional: a real
  robot.
- **Rules:**
  - JEPA runs only on a pod.
  - omen: ≤ 2–3 jobs.
  - Nothing heavy on the Mac.
  - Copy everything off a pod before stopping it.

---

## 0b. The Nov 19 30-second version (superseded; kept for history)

- **Goal:** resubmit PhysWM to ICWM 2027 (deadline **Dec 22, 2026**).
  The workshop paper was rejected because the evidence was thin and the
  headline metric was circular.
- **What we did (Nov 14–18):**
  - audited the solvers
  - debugged training
  - ran ~60 GPU jobs (r2–r7) to find out *what actually makes physics
    grounding work*
  - audited 8 dm_control tasks
  - added a Pendulum benchmark
- **Three findings that change the paper:**
  1. **The v1 method trained θ against the model's own prediction (Path A).
     That's why grounding didn't help.** Path A carries ~no information
     about θ. Training against the *real* next state instead makes grounding
     help, and that replicates.
  2. **No label-free prediction objective puts θ into the latent.** Not
     next-step prediction, not SSL, not context prediction. They all learn
     position and speed instead ("representation laziness").
  3. **The best way to get θ is a few solver steps at test time, starting
     from the learned θ** ("semi-amortised inference"). That beats the
     learned θ alone, and beats fitting from scratch, in every cell tested.
- **The revised paper story:**
  - Train the grounding against data, not against your own prediction.
  - Infer θ at test time with the equation, starting from a learned init.
  - Measure what each objective puts in the latent.
- **Latest (r6, Nov 18), see section 12:**
  - The grounding gain on the raw probe replicates and grows with data.
  - After test-time refinement, grounding adds ~nothing.
  - Path A stays θ-blind even at 4096 episodes.
- **Latest (r7 Pendulum, Nov 19), see section 13:**
  - Data-target grounding gain replicates on Pendulum (torque actions):
    positive in 4/4 working runs, biggest under mismatch (+0.0032*).
  - **Path A target fails badly** (probe 8–10x worse than nominal,
    refinement can't rescue it): Path A's error is 2x the whole θ effect.
  - Path A θ-blind on Pendulum too (corr ≈ 0).
  - Attention pooling reveals focus on contact frames.
  - The dm_control audit says Pendulum, Reacher and CartPole are much better
    tasks than PokeWorld.
- **Latest (r7, Nov 18 night), see section 13:**
  - A frozen DINOv2 backbone predicts better but is still θ-blind as a
    teacher (corr ~0.05).
  - Pendulum (torque action, θ matters on most steps) is running. Its
    Path A-target run is *the* fair test of "train against the model's own
    output".
- **Open question (your idea):** can a world model's own prediction be the
  target (pure SSL, no state needed)?
  - Fails so far on PokeWorld for every backbone tried.
  - Being tested on Pendulum, then dose-response and other world models
    (section 9).
- **Biggest risks:**
  - The JEPA backbone (the ICWM selling point) doesn't learn dynamics at
    our scale.
  - Results are mostly PokeWorld; Pendulum is in progress.

---

## 1. Background: what PhysWM is

- A world model with two prediction paths:
  - **Path A:** a neural network predicts the next state from images (the
    usual world model).
  - **Path B:** a small "probe" reads physical parameters θ (mass,
    stiffness, drag) from the latent. A *known physics equation* (the
    solver) then predicts the next state from θ.
- **"Grounding"** means training Path B so its gradients flow back into the
  shared encoder. The hope: the latent becomes physically meaningful
  without θ labels.
- **Benchmark used so far: PokeWorld.** A poker pushes an object around.
  - Each episode has its own mass m, contact stiffness k and drag c.
  - There's a "touch" sensor reading the contact force.
  - The solver is the exact equation, so we can also *break* it on purpose
    (mismatch: drag exponent 2, contact exponent 1.5) to see what happens
    when the physics is wrong.
- **Conditions compared in every run:**
  - **physwm:** grounding on; Path B gradients reach the encoder.
  - **posthoc:** the same probe trained through the solver, but the encoder
    never sees its gradient. This is the "is grounding doing anything?"
    control.
  - Reference numbers: **nominal θ** (default parameters), **true θ**, and
    **oracle_context** (θ fitted per window directly with the solver, no
    labels).
- **Main metric: substitution.** Plug the probe's θ into the solver,
  predict *held-out* next states, and measure the error. Lower is better.
  Every test is on query steps the probe never saw, against real data, so
  it isn't circular.

---

## 2. The audit (what was wrong before any training)

- **FetchPush solver is mismatched:**
  - wrong velocity convention
  - wrong timestep (0.04 vs 0.1 s)
  - the friction knob is a no-op (MuJoCo takes the max with the table's)
  - fix it or drop it
- **PushT:** one parameter is degenerate (only appears in products), and
  the agent is kinematic.
- **CartPole v1 had no θ variation at all.**
  - The `pole_density` knob does nothing.
  - 0.26% of transitions (rail hits) cause 97% of the solver error.
  - Fixable: randomise mass directly and handle the rail.
- **PokeWorld:**
  - The solver is exact.
  - **Identifiability:** from motion alone only the *ratios* k/m and c/m
    can be recovered. Touch pins m and k. Drag is always weakly identified.
  - Only 4.7% of steps involve contact, and stiffness only matters there.
  - The radii sit in θ but never vary; freeze them.
- **The mismatch knobs are weak:** refitting θ absorbs most of the
  mismatch.

## 3. Training debugging

- **The JEPA objective** (latent prediction + SIGReg, the ICWM-friendly
  backbone) **failed on PokeWorld:**
  - Path A was ~3× worse than "predict no change".
  - Pooled SIGReg destroyed position information.
  - Token SIGReg keeps position but never learns velocity.
  - **The whole first GPU grid (round 1) is invalid** because of this.
- **The state objective** (predict the next state directly) works with
  enough data: it beats "no change" at 2048–4096 episodes, not at 1024.
- All later experiments use the state objective with 2048 episodes.

## 4. Finding 1: what Path B trains against decides everything

- **v1 trained Path B to match Path A's prediction.**
  - Result: grounding **hurts** in all 3 runs (gains −0.0026, −0.0077,
    −0.0068, all significant).
  - The probe ends up worse than just using nominal θ.
- **Training Path B against the real next state** (only on context steps,
  then scored on separate query steps):
  - grounding **helps**: positive in 4 of 4 exact-cell runs (3
    significant), and +0.0050* under contact mismatch
  - the probe beats nominal θ
  - the encoder becomes more physics-readable (stiffness R² 0.74 → 0.84)
- **Why (experiment A):** Path A's prediction is essentially uncorrelated
  with the θ-dependent part of the next state (corr 0.03–0.06).
  - Its error is 4–5× bigger than the *entire* θ effect.
  - The θ effect sits almost entirely (96–99%) in the rare contact steps.
  - So distilling from Path A teaches the probe Path A's errors.
  - The grounded probe captures corr ≈ 0.75 of the θ signal.
- Under drag mismatch: no real win (it only ties nominal). θ becomes an
  "effective" number unrelated to the true drag.
- **Without the touch sensor nothing works:** there's no θ in the latent
  and no grounding gain.

## 5. Finding 2: label-free prediction doesn't put θ in the latent

- We asked whether self-supervised learning could find θ, since θ is "what
  stays constant within an episode" (experiment B, `episode_ssl.py`,
  state-based).
- **Episode-invariance SSL** (two windows of the same episode predict each
  other):
  - θ R² ≈ 0
  - it encodes position (R² 0.35–0.46) and speed (0.57) instead
- **Context-conditioned prediction** (one window helps predict another):
  θ R² ≤ 0.09. It encodes position even more.
- **Position-free inputs:** still ≈ 0.
- **The same encoder trained *with* θ labels reaches R² 0.3–0.6,** so the
  architecture can hold θ. The objectives just don't ask for it.
- **Interpretation:** in any prediction loss, θ is a tiny share of what's
  being predicted. Encoders ignore it. Same reason Path A is θ-blind.

## 6. Finding 3: the amortisation gap and test-time inference

- **A puzzle:** fitting θ *per window* with the solver (no labels) gets
  0.0056, but any encoder trained through the same solver gets 0.012–0.013.
  The information is in the equation, but learned encoders don't extract it.
- **Cause, partly confirmed:**
  - a few contact windows dominate the encoder's training gradient
  - rescaling each window's loss (log-MSE) closes 15–40% of the gap
  - training longer doesn't help
- **Fix: semi-amortised inference.** Use the learned θ as a starting point,
  then run K solver steps on the context window.
  - **State-based (experiment B3):** best label-free result is SSL init +
    200 steps = 0.0034, beating nominal-init (0.0057) and even
    supervised-init (0.0041). One seed only, so it needs replicating.
  - **On the real PhysWM probe (r5, 4 cells):** probe-init beats
    nominal-init at every K, everywhere.
    - exact seed 0: probe 0.0147 → refined 0.0080 (nominal-init 0.0098)
    - exact seed 1: 0.0121 → 0.0048 (0.0056)
    - no touch: 0.0102 → 0.0030 (0.0037)
    - **contact mismatch: 0.0203 → 0.0137 (0.0202), and better than the
      400-step oracle (0.0203)**
- **The catch:** after refinement, grounding vs no grounding is roughly a
  tie, except under mismatch, where grounding still wins (0.0137 vs
  0.0159).
  - Honest framing: grounding gives a better starting point, mainly when
    the solver is wrong. Test-time inference does most of the work.
- Not yet significance-tested; the aggregator doesn't read refine numbers.

## 7. Side finding: a label-free mismatch detector

- Fit θ separately *per step* instead of per episode:
  - with an exact solver it's constant
  - with a wrong drag law it tracks speed (r 0.997)
  - with a wrong contact law it tracks overlap (r 0.94)
- So within-episode θ variation **flags which term of the equation is
  wrong**, without labels. This could be a figure in the paper.

---

## 8. What the paper becomes (draft)

- **Method:**
  - Ground against data, not against your own prediction (this ablation
    answers the circularity criticism). On Pendulum the Path A target
    makes θ 8–10x worse than nominal: the clearest version of this ablation.
  - Infer θ at test time with a few solver steps from the learned init.
- **Analysis:**
  - "What does each objective put in the latent?"
  - Prediction, SSL and context prediction are θ-blind; grounding isn't.
  - Holds on both PokeWorld (position actions, contact) and Pendulum
    (torque actions), and with a frozen DINOv2 encoder.
  - The θ-signal metric (corr with solver(true θ) − solver(nominal θ))
    measures this. It needs labels only for evaluation.
- **Extras:**
  - the identifiability analysis (touch as the "known force")
  - the per-step mismatch detector
- **Honest limits:**
  - JEPA at this scale
  - drag mismatch absorbed
  - small grounding gain after refinement (survives only under mismatch)
  - two synthetic benchmarks (PokeWorld, Pendulum); no real robot data

## 9. To-do (updated 2026-12-12)

**Done since Dec 5:**
- Identifiability vs extraction (E11).
- More world models (E12): V-JEPA 2 L / H / G, PLDM, a no-prediction
  autoencoder.
- PhysVid with labels (B1) and label-free (B2).
- Physion++ (B3).
- Real-video label-free (B4).
- Elasticity contact equation (B5).
- θ-conditioned predictor (E13).

**Next, in priority order:**
1. **Write the paper** around the four-part story in §0. Use the outline
   and figure list in `notes/paper-blueprint.md`.
2. **Optional, if time allows:**
   - real-video elasticity / viscosity
   - V-JEPA 2-H / G on real video
   - the θ-conditioned predictor in planning
   - item 14 (visual nuisance)
   - a real-robot rig (SO-101 / YAM)
3. **Paper housekeeping:**
   - Fix the DINO-WM citation (Zhou, Pan, LeCun, Pinto).
   - Cite PhysVid, Physion++, AtariARI, Probe3D, APHYNITY, CoTracker
     (not used: OpenCV tracking).

**Rules:**
- JEPA runs only on a pod.
- omen: ≤ 2–3 heavy jobs; kill only by specific PID.
- No long jobs on the local Mac.
- Copy everything off a pod before it's stopped (RunPod container disks
  are wiped).

## 10. Logistics

- **Real-world-model experiments (current):** `scripts/realwm/` (see its
  README). Results as JSON in `runs/realwm/` (`ctrl/`, `ctrl2/`, `g/`,
  `plan/`, `v7/`). The data (`data/realwm/*.h5`), features and
  checkpoints are on omen only.
- **Pod results (Dec 11):** `runs/realwm/pod/` (dm_control, new world
  models) and `runs/bench/` (PhysVid, Physion++). Logs in
  `runs/logs_pod/`. Trained checkpoints in `ckpt_pod/` (local only,
  git-ignored). The pod itself is gone.
- **omen results (Dec 12):**
  - `runs/realwm/tc/` (θ-conditioned predictor)
  - `runs/bench/physvid_real/`, `runs/bench/physvid_el/`
  - PhysVid real friction and elasticity test1 videos in
    `~/sarayu/bench/physvid` on omen (5.2 GB)
- **Benchmark data on the Mac:** partial download in
  `/Users/sarayu/misstech/physwm-bench-data/` (~25 GB; not needed any
  more).
- **Code (older PokeWorld era):** branch `phy-wm`.
  - New scripts:
    - `scripts/eval/structure_map.py` (main experiment)
    - `scripts/eval/aggregate_structure_map.py` (CIs)
    - `scripts/smoke/solver_audit.py`
    - `scripts/smoke/jepa_debug.py`
    - `scripts/smoke/per_step_theta.py`
    - `scripts/smoke/episode_ssl.py`
  - Tests pass (72/72).
- **Key flags of `structure_map.py`:**
  - `--physics-target dataset` (always use this)
  - `--refine-steps 10,50,200`
  - `--no-tactile`
  - `--drag-exponent`
  - `--contact-exponent`
- **GPU box:** `ssh sra@10.140.40.101`, code in `~/sarayu/stable-worldmodel`,
  results in `runs/r2`–`r5` and `runs/ssl/`.
  - Each job needs ~13 GB RAM (box has 62), so **max 2–3 at once**.
  - Running 6 at once on Nov 15 crashed into out-of-memory and killed
    browser processes in the shared desktop session.
  - The box rebooted around Nov 17. The tmux session is gone. Nothing is
    running.

---

## 11. r6 overnight queue: setup (launched 2026-11-18 13:11 IST, finished 18:01)

tmux session `sarayu-physwm` has two windows. Check progress with
`bash runs/r6_status.sh`.

**GPU lane** (`runs/r6_gpu.sh`):
- Every job uses the real-data target, refinement at K=10/50/200, and the
  teacher battery.
- At most 2 jobs at once, with a free-RAM check before each wave.
- Waves:
  1. exact seed 2, drag 2 (both cells missing from r5)
  2. Path A target exact s0 (does refinement rescue a θ-blind probe?),
     no-touch seed 1
  3. contact 1.5 seed 1, **attention pooling** exact s0
  4. attention pooling on no-touch s0 and contact 1.5 s0
  5. **scaling** at 1024 episodes, attention pooling exact s1
  6. **scaling** at 4096 episodes (alone, needs ~26 GB RAM)
  7. **DINOv2 frozen encoder** exact s0 (alone)
- The final step writes `runs/r6/SUMMARY.txt` with all CIs.
- Expected to finish around 22:00–23:00 IST.

**CPU lane** (`runs/r6_cpu.sh`):
- **Task audit** of 8 dm_control tasks, seeds 0 and 1
  (`runs/task_audit_s*.json`):
  - pendulum, cartpole, acrobot, reacher, point_mass, finger, ball_in_cup,
    hopper
  - For each: θ effect per step, coverage, action-conditioning, Fisher
    identifiability.
- **SSL / amortisation replication** (B3 on seeds 1 and 2, MSE and log-MSE)
  → `runs/ssl/b4_*`.

**New code in this round:**
- `scripts/smoke/task_audit.py`: solver-free dm_control audit. MuJoCo is the
  true equation; it uses finite-difference Fisher information.
- `ThetaProbe(time_pool='attn')` and `structure_map.py --probe-time-pool attn`:
  learned per-frame attention. Each run reports the attention mass on
  contact frames vs the base rate.
- `aggregate_structure_map.py` now gives bootstrap CIs for refinement
  (probe-init vs nominal-init) and for the grounding gain after refinement.
  - Re-checking r5 exact s0 with these: probe-init beats nominal-init
    significantly at K=10 and 50. **After refinement the grounding gain is
    not significant** (K=200: −0.0004 [−0.0029, +0.0020]).
- `transformers` installed in the box venv (needed for DINOv2).

**Early sign from the task-audit smoke test** (2 episodes, so only
indicative):
- **cartpole:** θ matters on ~98% of steps; the top 10% of steps hold only
  31% of the θ effect (PokeWorld: 96–99%). Cart mass is identifiable to
  ~1% from 32 steps. The cart-slider damping knob is a no-op.
- **pendulum:** mass and damping are both identifiable from ~32 steps
  (std of log θ ≈ 0.06–0.11).
- **ball_in_cup:** contact on 74% of steps, with masses identifiable to <1%.

That matches the hypothesis: torque/force tasks are far better suited than
PokeWorld.

## 12. r6 results (finished 2026-11-18 18:01 IST; full numbers in `runs/r6/SUMMARY.txt` on omen)

All jobs finished except DINOv2, which was **OOM-killed** (it used ~63 GB RAM
on its own; it only killed itself). It needs a fix: cache pooled features,
or fewer episodes. Runs were fast today because the box was otherwise
idle. Earlier ~50-minute runs were slowed by contention.

**1. The raw-probe grounding gain replicates strongly** (posthoc − physwm):
- exact s2: +0.0041*
- contact 1.5 s1: +0.0032*
- attention exact s0 / s1: +0.0025* / +0.0026*
- 1024 episodes: +0.0031*
- **4096 episodes: +0.0052*** (it grows with data)
- drag 2: +0.0029*, but physwm is still worse than nominal there
- no touch: −0.0012* (hurts again)
- Path A target: +0.0007 (n.s.), and the probe is worse than nominal*

**2. After test-time refinement, the grounding gain is ~0 everywhere.**
- At K=200 all CIs include 0 (no-touch s1: +0.0002*, negligible).
- This is now a robust finding: refinement absorbs what grounding adds.
- Grounding helps the amortised probe; it doesn't help the final
  refined θ.

**3. Starting refinement from the probe's θ beats starting from nominal**
in most cells:
- exact s2, both contact cells, the attention runs, 4096, no-touch s1
  (mostly significant)
- **Not at 1024 episodes** (n.s., slightly worse) **and not under drag 2**
  (posthoc init worse than nominal*). The init only helps once the probe
  is decent.
- **The Path A target gets rescued:** refined 0.0080, the same as the
  others. The raw probe was 0.0255, worse than nominal.

**4. Scaling 1024 → 2048 → 4096:**
- Path A gets better at prediction (RMSE 0.30 → 0.24 → 0.20).
- But its θ-signal barely moves (corr 0.05–0.09 → 0.04–0.13 → 0.10).
- **Within this range, more data doesn't turn Path A into a usable physics
  teacher.**
- The grounded probe's θ-signal does improve (corr 0.60 → ~0.77 → 0.78).

**5. Attention pooling: the probe learns *where* physics is observable,
when it has to.**
- Contact 1.5 (mismatch): attention mass on contact frames is
  **0.51–0.54 vs a base rate of 0.26**, and entropy drops from 2.20 to
  1.3. This holds for both posthoc and physwm.
- Exact cell: only mild focus (0.28–0.33 vs 0.26).
- No touch: 0.34–0.38 vs 0.29.
- Performance is about the same as mean pooling (exact 0.0146 vs 0.0147;
  contact 0.0193 vs 0.0203).
- So it's an interpretability result, not a performance fix.

**6. The SSL-init replication holds** (state-based; refined K=200 vs
nominal-init):
- SSL init beats nominal-init in 3 of 4 runs:
  - log-MSE s1: 0.0008 vs 0.0019*
  - log-MSE s2: 0.0028 vs 0.0048*
  - MSE s2: 0.0034 vs 0.0048*
  - MSE s1: n.s.
- The supervised init is similar.
- The solver-trained encoder init gives no gain after refinement.
- So the SSL embedding (no linear θ) is a genuinely good init for physical
  inference. That's worth understanding.

**7. Task audit (dm_control, 64 episodes × 200 steps, seeds 0 and 1 agree).**
PokeWorld reference: θ matters on ~5% of steps, and the top 10% of steps
hold 96–99% of the θ effect.
- **reacher-easy (best overall):**
  - θ effect on 100% of steps; top 10% hold 0.47
  - from 32 steps, masses and damping identifiable to 0.3–3% (std of
    log θ 0.002–0.03)
  - torque actions
- **pendulum-swingup (cleanest):**
  - 77–81% coverage; top 10% hold 0.55
  - mass and damping identifiable (0.035–0.10)
  - the best-conditioned (condition number 10^1.4)
  - θ shows up through the action: 24× the effect vs zero action
- **cartpole-swingup:**
  - 94–97% coverage
  - cart mass identifiable to ~1%
  - pole mass and hinge damping weak (~0.3)
  - **slider damping is a no-op** (1.1)
- **finger-spin, ball_in_cup:**
  - full coverage, masses very identifiable
  - contact on 3–6% of steps
  - more complex
- **acrobot:** concentrated (top 10% hold 0.87); weaker.
- **hopper:** contact on 90% of steps, concentrated; complex.
- **point_mass:** unreliable numbers (3% coverage, unstable estimates).
  Ignore it for now.
- **Recommendation:** Pendulum as the clean main benchmark, Reacher as the
  robot-arm benchmark, CartPole (cart mass) as the classic one. Keep
  PokeWorld as the contact/touch case study.

### Revised story after r6
- **Method:** amortised probe (backbone latent → θ) + test-time solver
  refinement.
  - Grounding the trunk improves the probe and the representation (θ-signal
    corr ~0.77). Refinement makes the final θ nearly independent of how
    the probe was trained.
- **Analysis:**
  - Prediction-only world models stay θ-blind even with 4× the data.
  - Attention shows the probe focuses on contact frames when the physics
    demands it.
  - SSL features make good inits despite having no linear θ.
- **Next:** move to Pendulum / Reacher / CartPole (force/torque actions),
  where θ is visible on almost every step, and re-run the core comparisons
  there. Fix DINOv2 memory.

## 13. r7: Pendulum benchmark plus the DINOv2 fix (started 2026-11-18 21:16 IST)

**Why Pendulum:** the dm_control audit (section 12, point 7) ranked torque
tasks far above PokeWorld.
- The action is a known torque, so mass should be identifiable from motion
  alone. No touch sensor is needed.

**New code:**
- `PendulumSim` (data.py) and `PendulumSolver` (solvers.py), registered
  as benchmark `pendulum`.
- State is [angle, omega]. θ = (mass ∈ [0.5, 3], damping ∈ [0.05, 1]).
- The action is a torque in [−1, 1] × gain 2, from a smooth random policy.
- Rendered as a rod + bob at 64×64. The torque isn't drawn.
- The solver matches the sim to 7e-8.
- Mismatch knob: `--drag-exponent p` makes the data's damping
  b·|ω|^p·sign(ω) while the solver stays linear.
- Smoke check: the top 10% of steps hold 67% of the θ effect, vs 99% in
  PokeWorld.

**DINOv2 OOM fix:** the episodes were rendered at 224×224 float32 (~59 GB).
They're now rendered at 64 (`render_size`) and upsampled per batch inside
`DinoV2Encoder`. That's 2.7 GB at 128 episodes. It's slow, though (~3.5 h
per condition at full size), so it runs at 1024 episodes and 20 epochs,
with a matched tiny_cnn run.

**Queue** (tmux windows `r7` and `dino`):
- Pendulum (2048 episodes, posthoc + physwm, refinement, real-data target):
  - exact s0, s1, s2
  - damping exponent 2 (mismatch)
  - Path A target
  - attention pooling
- PokeWorld DINOv2 vs tiny_cnn (1024 episodes, 20 epochs).
- Summary goes to `runs/r7/SUMMARY.txt`.

### r7 result: frozen DINOv2 vs tiny_cnn (PokeWorld exact s0, 1024 episodes, 20 epochs, matched)
- **Path A prediction:** DINOv2 0.318–0.349 vs tiny_cnn 0.404–0.407
  (persistence 0.375). Only DINOv2 beats "nothing moves" at this budget.
- **Path A θ-signal corr:** DINOv2 0.04–0.05, tiny_cnn 0.04.
  **A strong pretrained visual backbone doesn't make the teacher θ-aware.**
- **Grounding gain:** DINOv2 +0.0057*, tiny_cnn +0.0014 (n.s.).
  - With DINOv2 frozen, grounding can only shape the predictor, and it
    still helps more.
  - The posthoc probe on DINOv2 features is poor (0.0287): the generic
    features alone carry little θ.
- Both probes are worse than nominal at this short budget.
- After K=200 refinement everything is ~0.008–0.0098 vs nominal-init 0.0095
  (n.s.). That's consistent with r6: refinement equalises.
- Runtime: DINOv2 43 min vs tiny_cnn 5 min for the same budget.

### r7 Pendulum: bug found and fixed (2026-11-18 22:40)
- **The first Pendulum runs were invalid.** The state stored the angle
  *unwrapped* (reaching −8.4 rad), but pixels only show the angle mod 2π.
  - Result: Path A error 0.57 vs persistence 0.11, and the probe barely
    beat shuffled.
  - The runs were stopped.
- **Fix:** state is now [cos, sin, ω]. The solver converts to an angle
  internally and is still exact (error 9e-8). Smoke check: Path A behaves
  sensibly, using ~3 GB at 256 episodes.
- **Relaunched at 22:48, one job at a time** (the buggy runs used ~27 GB
  each), in tmux window `r7`:
  1. exact s0
  2. **Path A target s0**
  3. exact s1
  4. damping exponent 2
  5. attention
  6. exact s2
- Summary: `runs/r7/SUMMARY.txt`. Roughly 30–60 minutes per job.

### r7 Pendulum results (finished 2026-11-19 05:00 IST; numbers in gpu-findings §14)
- **Grounding with the data target works on Pendulum.**
  - Gain (posthoc − physwm probe RMSE): s0 +0.0014*, s1 +0.0004*,
    damping-mismatch +0.0032*, attention +0.0013*.
  - s2 is −0.0002, but its physwm model's Path A failed to train (0.130 vs
    persistence 0.142). Treat it as a failed run.
  - Grounding raises θ decodability (damping R² ~0.33 → ~0.53).
- **The Path A target (the user's "train against the model's own output"
  idea) fails, more clearly than on PokeWorld.**
  - Probe 0.048–0.064 vs nominal 0.0063, and θ saturates at the bounds.
  - Refinement from that init stays 10x worse than from nominal.
  - Mechanism: Path A's error vs reality (0.017) is about twice the full θ
    effect (0.008). Matching the solver to Path A means making θ imitate
    Path A's mistakes.
  - Implication: a WM can only teach θ if its prediction error is well
    below the θ effect, *and* it actually encodes θ (corr ≈ 0 here). This
    is the "teacher gate" to apply before trying LeWM / DINO-WM / V-JEPA.
- **Refinement:** K=200 reaches 0.0004 in every exact cell (oracle
  0.0002). Probe-init beats nominal-init at K=10/50. Under mismatch,
  grounding still helps after K=200 (+0.0003*).
- **Attention pooling:** no gain over mean pooling (0.0055 vs 0.0052).
- **Next options** (not launched, waiting for the user):
  - rerun s2 (and maybe s3) to replace the failed run
  - dose-response for the Path A target: shrink Path A error (longer
    training, bigger model) or enlarge θ range, and see if the target
    starts to work once error < θ effect
  - stronger mismatch (Coulomb friction), Reacher / CartPole-mass
  - teacher gate across other WMs on Pendulum

## 14. Real world models on real dm_control (2026-11-21; details in `notes/realwm-findings.md`)

**Setup:**
- Real MuJoCo Pendulum, CartPole and Reacher, with masses (and damping)
  scaled ×0.5–2 per episode.
- World models trained once, then frozen:
  - LeWM, from scratch
  - LeWM-Reacher, the public checkpoint (off the shelf, and fine-tuned)
  - DINO-WM
- A probe (no θ labels; trained on next-state error through the equation)
  reads the latent and outputs θ, which drives a
  differentiable copy of MuJoCo. No PokeWorld.

**Findings:**
- **The principle holds on real world models.** The probe on a frozen
  latent beats default physics on every task and model, significantly,
  in all 3 seeds. The gain is 7–37% with the old probe, and 30–67% with
  the fixed one.
- **Fixed probe (v3):** the latent probe had been denied the action and
  the real next latent. Given (latent now, action, latent next, surprise)
  it roughly halves its error.
  - Reacher: 0.21 → 0.10. Pendulum: 0.039 → 0.018, equal to a probe on
    true states.
  - That matches the decoded-state probe, which also needs state labels
    to train its decoder.
- **A world model's own prediction can replace real data as the target
  only if it follows θ.** That's true for LeWM on Reacher (corr 0.68,
  same result as real data). It isn't true for Pendulum or CartPole
  (corr ≈ 0, useless).
- **LeWM > DINO-WM on every task** once the probe is fair. The earlier
  DINO-WM edge on Reacher was a weak-probe artefact.
- **The off-the-shelf LeWM-Reacher predicts badly on varied masses**, but
  its encoder gives the best latent probe on Reacher.
- **The probe's θ is a good warm start** for test-time fitting. With
  the fixed probe, after 10 steps the error is 30–66% lower than starting
  from default θ, on all three tasks.
- **Attention probe (v4):**
  - Big gains on true states (Pendulum 0.018 → 0.003; it now learns
    CartPole pole mass).
  - No gain on the latent.
- **Overfitting check (v5):** every latent probe memorises its training
  episodes (train error 3–12× below test). State probes don't.
  - The gap is largely too few episodes for a wide latent, not (only)
    latent precision.
  - Next: more episodes.
- **State-free training (v6), graded on real physics:**
  - The probe is trained with no ground-truth states: the equation's
    inputs and targets are latents converted to states. Only the decoder
    sees labels.
  - From what the world model *sees*, it keeps 78–99% of the usual
    probe's gain on all 8 world-model × task combinations.
  - From what it *imagines*, only on Reacher (30–51%).
  - LeWM still works with 10% labels (58–76%); DINO-WM mostly doesn't.
- **Grounding test (claim B, 2026-11-23):**
  - Fine-tuning LeWM with the submitted physics path (pathA, or the true
    next state) changes θ-tracking no more than a control that has no
    physics gradient.
  - Probe error: Reacher 0.103 → 0.093 (1 seed); no change elsewhere.
  - Claim B fails; the paper focuses on claim A.
- **"Is it real?" controls (2026-11-24):**
  - Untrained encoder: no gain. Scrambled time: no gain (small Reacher
    leak).
  - Dummy parameter: recovered as 1 for every episode.
  - Passive motion: the probe loses the overall mass scale exactly where
    physics says it is invisible, and keeps the ratios.
  - Raw 16×16 pixels give a third to half of LeWM's gain. The claim
    becomes "world models make θ 2–3× more extractable than raw pixels".
- **Stress tests, batch 2 (2026-11-24, 3 seeds):**
  - The probe beats default in every regime: 1 step of context, θ
    outside the training range, unmodelled friction / delay / motor
    strength (under varying strength it even beats the true θ, by
    absorbing it into an effective mass), and over 7-step rollouts.
  - More episodes (480 → 4480, frozen world model) keep improving test
    error and close the train/test gap. Overfitting was a data problem.
  - Weak spot: pixel noise costs a lot (CartPole loses most of its gain).
- **Planning and direct fit (2026-11-24, 3 seeds):**
  - Planning success, probe θ vs default θ: open loop 0.30 vs 0.19
    (Pendulum), 0.70 vs 0.32 (CartPole), 0.63 vs 0.17 (Reacher). Closed
    loop: CartPole 0.99 vs 0.79, Reacher 0.95 vs 0.76, Pendulum tie.
  - State-free setting: fitting θ directly on decoded states matches or
    beats the probe. The probe is an amortised shortcut, not the source
    of the gain.
- **New world models (2026-12-11, pod, 3 seeds; E12):**
  - Probe error, Pendulum / CartPole / Reacher:
    - LeWM 0.018 / 0.060 / 0.108
    - PLDM 0.025 / 0.075 / 0.155
    - V-JEPA 2 L / H / G about 0.035 / 0.095 / 0.165
    - no-prediction autoencoder 0.044 / 0.093 / 0.149
    - pixels 0.034 / 0.111 / 0.189
  - Learning this system's dynamics puts θ in the latent; scale doesn't.
- **Benchmarks (2026-12-11/12; B1–B5):**
  - PhysVid with labels reproduces their table.
  - Label-free matches labelled on friction (0.82 vs 0.83) and, with a
    spring-damper equation chosen without labels, on elasticity (0.69 vs
    0.73).
  - Real friction video, label-free, AUC 0.93 (paper's labelled
    adaptation 0.87).
  - Physion++: every model near chance.
- **θ-conditioned predictor (2026-12-12; E13):** feeding the probe's θ
  into LeWM's predictor cuts 5-step error 2–3× on all tasks. Another
  episode's θ hurts, so the predictor uses it.
