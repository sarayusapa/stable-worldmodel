# PhysWM: brief for a new collaborator (2026-11-20)

Full details: `notes/OVERVIEW.md`. All numbers: `notes/gpu-findings.md`.

**Newest (2026-11-21), read first:** `notes/realwm-findings.md`.
- The experiments below were redone on real, frozen world models (LeWM,
  DINO-WM) and real dm_control Pendulum, CartPole and Reacher.
- The label-free probe on the latent beats default physics everywhere.
- The latent holds much more θ information than the probe extracts.

## 0. Every experiment in one sentence

1. **Equation check (PokeWorld):** the equation alone is 10x better than
   the copy baseline, but mass is only recoverable with the touch sensor,
   because the action is a position, not a force.
2. **World model check (PokeWorld):** the JEPA world model never learned
   velocity (those runs are invalid); a state-predicting model needs
   ≥ 2048 episodes to beat the copy baseline.
3. **Target choice (PokeWorld):** training the probe against Path A's
   prediction made θ worse than default; training it against the real
   next state made θ better, with no labels.
4. **Does Path A know θ? (PokeWorld):** no. Its predictions don't change
   with θ (tracking 0.03–0.06), and its error is 4–5x θ's whole effect.
5. **Self-supervised embeddings (PokeWorld states):** every label-free
   objective learned position and speed, not θ.
6. **Test-time refinement (PokeWorld):** the probe's guess plus a few
   solver steps beat both the probe alone and refinement from default θ,
   in every setting.
7. **Repeats (PokeWorld):** the real-state result replicated; grounding
   helped most under the wrong contact law and did nothing without the
   touch sensor.
8. **More data (PokeWorld):** Path A predicted better with more data but
   still ignored θ; the grounding benefit grew.
9. **Attention (PokeWorld, Pendulum):** the probe learned to look at
   contact frames, but its accuracy didn't improve.
10. **DINOv2 encoder (PokeWorld):** a pretrained encoder predicted better
    but still ignored θ; grounding helped more on top of it.
11. **Per-step fits (PokeWorld):** fitting θ per step shows which term of
    the equation is wrong, without labels.
12. **Task audit (8 dm_control tasks, no training):** Reacher, Pendulum
    and CartPole suit this method; PokeWorld doesn't.
13. **Pendulum (the only other trained env):** the real-state target works
    again, and the Path A target fails badly (8–10x worse than default θ,
    not fixable by refinement).

## 1. The project

- A **world model** watches images and actions and predicts the next
  **state** (e.g. position and velocity).
- **PhysWM** adds a physics branch:
  - a small **probe** reads the world model's internal vector (the
    **latent**) and guesses physical parameters **θ** (mass, friction...)
  - a known physics equation (the **solver**) turns that θ into a
    next-state prediction
- The probe is never shown the true θ. It learns only by making the
  solver's prediction match a target. True θ is used only for grading.
- **Path A** = the world model's own prediction. **Path B** = probe → θ →
  solver.
- Deadline: ICWM 2027, Dec 22, 2026. v1 was rejected for thin evidence and
  a circular metric.

## 2. Terms

- **Episode:** one recorded run. θ is random per episode, fixed within it.
- **Test window:** 15 steps from an unseen episode. The model sees the
  first 8 (**context**) and is graded on the last 7 (**query**).
- **Error:** the RMS difference between the predicted and the real next
  state on query steps (each state number scaled to its typical size).
  Lower is better. To grade a θ guess, put it in the solver and measure
  this error.
- **Copy baseline:** predict "next state = current state". No model, no
  physics. Path A must beat it.
- **Default θ:** the correct equation with one fixed average θ for all
  episodes (PokeWorld m 1.5, k 1500, c 2.0; Pendulum m 1.5, damping 0.4).
  It means "don't infer θ". A probe must beat it.
- **Best fit:** tune θ directly on each window's 8 context steps (400
  gradient steps, no labels). Roughly the best possible.
- **Grounded** (`physwm`): the probe's training signal also updates the
  world model. **Not grounded** (`posthoc`): the world model is untouched.
  **Grounding benefit** = not-grounded error − grounded error (positive =
  helps).
- **Target:** what the solver's output is compared to during training.
  Either the **real next state** or **Path A's prediction**. Neither uses θ
  labels.
- **Refinement:** at test time, improve the θ guess with K gradient steps
  (10/50/200) on the context.
- **Wrong physics:** the data follows a different law than the solver
  (e.g. drag ∝ speed² vs speed).
- **Readout score (R²):** how well θ can be recovered from a vector with a
  linear map. 1 = perfectly, 0 = not at all.
- **θ-tracking score:** the correlation between how much a prediction
  moves and how much θ should move it. 1 = follows θ, 0 = ignores θ.
- **θ effect size:** how much θ changes the next state at all.
- **`*`** = significant (95% bootstrap range excludes 0). **n.s.** = could
  be noise.

## 3. Experiments

**Scenes:**
- **PokeWorld:** a rod pushes an object.
  - θ = mass, contact stiffness, drag.
  - The action is the rod's *position*, not a force.
  - There's an optional touch sensor (contact force).
  - Contact happens on only ~5% of steps.
- **Pendulum:** motor-driven. θ = mass, damping. The action is a *torque*;
  θ matters every step.
- Default: 2048 episodes, a small image encoder trained from scratch.

**1. Is the equation usable? (PokeWorld, no learning)**
- Ran: the solver on recorded data. Also checked whether θ is uniquely
  determined, by scanning each parameter and refitting the others.
- Results:
  - error: copy baseline 0.273, default θ 0.027, true θ 0
  - without touch, m/k/c can't be determined (only ratios like k/m)
  - with touch, m and k are sharply determined
  - fitting θ on 8 context steps is worse than default θ (0.060), because
    most windows have no contact
- Finding: **position actions only reveal ratios; a measured force is
  needed for absolute mass.** Rare contact makes PokeWorld hard.

**2. Getting a working world model (PokeWorld)**
- Ran: a JEPA world model (predicts future latents), then a
  state-predicting one at 1024/2048/4096 episodes.
- Results:
  - JEPA was 2–3x worse than the copy baseline and never encoded
    velocity. **Those runs are invalid.**
  - The state model vs the copy baseline:
    - 1024 episodes: 0.387 vs 0.375
    - 2048 episodes: 0.31 vs 0.37
    - 4096 episodes: 0.226 vs 0.350
- Finding: **you need at least ~2048 episodes; JEPA didn't learn the
  dynamics at this scale.**

**3. Learn from Path A's prediction or from the real next state? (PokeWorld)**
- Ran: both targets, grounded and not, several seeds.
- Results:
  - **Path A target:** grounding hurts (−0.0026*, −0.0077*, −0.0068*); the
    probe is worse than default θ (0.0267 vs 0.0207).
  - **Real-next-state target:**
    - grounding helps (+0.0023*, +0.0015*, +0.0002 n.s.)
    - the probe beats default θ (0.0150 vs 0.0207; best fit 0.0094)
    - the latent gains θ info (mass readout 0.31 → 0.41)
- Finding: **learn from the real next state.** Still label-free and not
  circular (grading is on unseen query steps).

**4. Does Path A's prediction contain θ? (PokeWorld)**
- Ran: the θ-tracking score of Path A vs the probe.
- Results:
  - **Path A: 0.03–0.06.** Its error (0.24–0.28) is 4–5x the θ effect
    size (0.059).
  - Probe: 0.75 grounded on the real state, 0.48 grounded on Path A.
- Finding: **the world model ignores θ, so it can only teach its own
  errors.** A world model can only teach θ if its error is well below the
  θ effect and its predictions follow θ.

**5. Can self-supervised learning encode θ? (PokeWorld states, no images)**
- Ran: label-free embeddings:
  - "same-episode windows look alike"
  - "predict window 2 from window 1"
  - plus a version trained with θ labels for comparison
- Results:
  - θ readout 0–0.09 (a random network gets 0.02–0.13)
  - they encode position (0.35–0.73) and speed (0.57)
  - with labels the same network works (error 0.0072 vs best fit 0.0056)
- Finding: **motion-prediction objectives learn position and speed, not
  θ**, because θ barely affects their loss.

**6. Refining the θ guess at test time (PokeWorld)**
- Ran: the probe's guess + K solver steps, vs starting from default θ.
- Results (after 200 steps, probe start vs default start):
  - better in all 4 settings: 0.0080 vs 0.0098, 0.0048 vs 0.0056,
    0.0030 vs 0.0037, 0.0137 vs 0.0202
  - under the wrong contact law it even beat the best fit (0.0137 vs
    0.0203)
  - a log-error training loss cut the probe's error by 15–40%
- Finding: **best recipe = the probe's quick guess + a few solver steps.**
  After refinement, grounding matters only when the equation is wrong.

**7. Repeats (PokeWorld)**
- Results:
  - normal seed 2: +0.0041*
  - wrong contact law: +0.0032* (the probe beats default θ, 0.0145 vs
    0.0228)
  - wrong drag law: the probe is still worse than default θ (0.0206 vs
    0.0171). The fitted drag stops meaning real drag.
  - no touch: −0.0012*; the latent has almost no θ (readout 0–0.12)
  - after 200 refinement steps: no significant grounding benefit anywhere
- Finding: **replicates. Biggest help under the wrong contact law;
  useless without a force sensor.**

**8. More data (PokeWorld, 1024 → 2048 → 4096)**
- Results:
  - Path A error 0.36 → 0.28 → 0.23
  - **Path A's θ-tracking stays ~0.1**
  - grounding benefit +0.0031* → ~+0.003 → +0.0052*
- Finding: **more data = a better predictor, not more physics-aware;
  grounding gains more.**

**9. Attention over frames (PokeWorld, Pendulum)**
- Results: it focuses on contact frames (51–54% of weight vs 26% of
  frames), but its error matches plain averaging.
- Finding: **looks at the right frames, no accuracy gain.**

**10. Pretrained DINOv2 encoder (PokeWorld, 1024 episodes)**
- Results:
  - Path A error 0.318 vs 0.407 (small encoder), better
  - θ-tracking still 0.05
  - grounding benefit +0.0057* vs +0.0014 n.s.
- Finding: **a stronger backbone predicts better, still ignores θ;
  grounding helps more on top.**

**11. Per-step θ fits as an error detector (PokeWorld)**
- Ran: fit drag/stiffness separately on every step.
- Results:
  - correct equation: constant
  - wrong drag law: varies with speed (corr 0.997)
  - wrong contact law: varies with press depth (corr 0.94)
- Finding: **a label-free test that shows which term of the equation is
  wrong.**

**12. Which tasks suit this? (8 dm_control tasks, no learning)**
- Ran: randomised masses and friction. Measured the θ effect, the fraction
  of steps affected, and the best achievable precision from 32 steps.
- Results:
  - **Reacher:** largest effect, 100% of steps, masses ±0.3–2.6%
  - **Pendulum:** 81% of steps, mass ±3.5%, damping ±8%
  - **CartPole:** cart mass ±0.7%; rail friction has no effect
  - Acrobot friction is poorly determined; Hopper is contact-dominated
  - PokeWorld: ~5% of steps
- Finding: **good tasks have force/torque actions and θ affecting most
  steps:** Reacher, Pendulum, CartPole.

**13. Pendulum (round 7)**
- Ran: normal (3 seeds), wrong damping law, attention, and the Path A
  target.
- Results:
  - Path A predicts well (0.017 vs copy baseline 0.15), but θ-tracking is
    ~0 and its error is 2x the θ effect (0.008)
  - **real-state target:**
    - grounding +0.0014*, +0.0004*
    - seed 2 is invalid (its world model failed to train)
    - damping readout 0.33 → 0.53
  - **wrong damping law:** grounding +0.0032*; the probe beats default θ
    (0.0094 vs 0.0137)
  - **Path A target:**
    - the probe is 8–10x worse than default θ (0.048–0.064 vs 0.0063)
    - refinement can't fix it (0.0040 vs 0.0004)
  - refinement: 200 steps reach 0.0004 from any start (best fit 0.0002)
- Finding: **the real-state target works on a second scene; the Path A
  target fails even harder**, because θ ends up copying Path A's errors.

**Summary**
1. World models predict motion without representing θ (experiments 4, 8,
   10, 13).
2. Self-supervised motion objectives don't fix that (5).
3. So Path A can't teach θ; learning from it hurts (3, 7, 13).
4. Learning from the real next state works on both scenes, with no labels
   (3, 7, 8, 13).
5. The best θ = the probe's guess + a few solver steps (6, 7, 13).
6. Grounding helps most when the equation is wrong (6, 7, 13).
7. You need force/torque actions (or a force sensor), and θ has to matter
   on most steps (1, 7, 12).

**Weak points:**
- the gains are small
- the probe alone is far from the best fit
- both scenes are simulated
- some results rest on one seed (Pendulum wrong damping, DINOv2, 4096
  episodes)

## 4. Next directions

- **A. Do other world models know θ?** Train LeWM, DINO-WM and Dreamer on
  Pendulum, with TD-MPC2 as a control. Check error vs θ effect and
  θ-tracking. Retry the Path A target only on models that pass.
  V-JEPA 2-AC last (more compute).
- **B. Tipping point for the Path A target.** Widen the θ range or improve
  Path A until its error < θ effect. Does the target start working?
- **C. A better raw probe.** Train it through the refinement steps; use a
  log-error loss.
- **D. Wrong physics** (the strongest claim). Coulomb friction, missing
  terms, maybe a learned correction term.
- **E. New tasks:** Reacher, CartPole with random cart mass.
- **F. Usefulness:** does knowing θ improve control under a mass change?
- **G. Housekeeping:** rerun Pendulum seed 2, add seed 3, commit the code
  (nothing is committed on `phy-wm`), rewrite the paper.

## 5. Where things are

- Main experiment: `scripts/eval/structure_map.py`. Summary with
  significance: `scripts/eval/aggregate_structure_map.py`.
- Model, solvers, data: `stable_worldmodel/wm/physwm/`. Side experiments:
  `scripts/smoke/`.
- Example run (~1 h on a 4090):

  ```
  python scripts/eval/structure_map.py --benchmark pendulum --objective state \
    --conditions posthoc,physwm --physics-target dataset \
    --refine-steps 10,50,200 --episodes 2048 --seed 0 --out runs/x.json
  ```

- Results are on the lab GPU box, `runs/r2`–`r7` (ask Sarayu for access).

## 6. Gotchas

- Always use `--physics-target dataset` unless you're testing the Path A
  target.
- Round 1 (the JEPA runs) is invalid.
- Shared box:
  - ≤ 2–3 jobs at once (~13 GB RAM each)
  - `OMP_NUM_THREADS=4`
  - never `pkill -f` over SSH
- The state must be visible in the images (the Pendulum angle bug).
- Check that Path A beats the copy baseline before trusting a run.
