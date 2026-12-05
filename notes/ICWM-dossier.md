# ICWM 2027 Dossier — PhysWM, the reviews, the venue, the organizers, and what to submit

*Compiled 2026-11-12. Deadline: **Dec 22, 2026 (AoE)**. Companion to
`notes/plan-v2.md` (execution plan) and `progress.md` (run log).*

> **How to read this:** Section 0 is the 2-minute version. Every other
> section is self-contained, so you can jump around. Claims marked
> **[verified]** come from primary pages (arXiv abstract or the ICWM site).
> **[secondary]** means a summary or news write-up. **[inference]** is my
> own reading. Check anything marked secondary before citing it.

---

## 0. TL;DR

1. **Your paper (PhysWM)** grounds a world model's latent in known
   physics. A linear probe reads physical parameters θ off the latent; a
   frozen differentiable solver uses θ to predict the next state; the
   training target is the world model's *own* prediction, so **no
   parameter labels are needed**.
2. **It was rejected (3/2/2).** Everyone liked the idea and your honesty.
   The evidence was thin: the headline number was close to circular,
   there was no planning, a wrong solver where data was plentiful and too
   little data where the solver was right, sloppy references, and no
   reproducibility details.
3. **ICWM is a full archival conference, not a workshop.** It is run by
   **LeCun, Balestriero (LeJEPA/SIGReg; his group wrote this repo's
   platform) and Zadeh (Lambda)**. Papers are 9 pages, single-blind and
   public on submission, with AI-assisted first-round screening and no
   cap on submissions.
4. **The venue is JEPA- and latent-planning-leaning, but not dogmatic.**
   Generative video is "contribution-dependent"; quality-only generation
   is out of scope. The organizers value **theory-grounded, heuristic-free
   methods, reproducibility, identifiability, and planning with learned
   latent models.**
5. **Your exact niche is open, and a published paper asks for it.**
   - Tan et al. (2607.27017) built PokeWorld (your testbed) and name
     *"world models with explicit episode-level latent variables, which
     infer parameters as part of prediction"* as **"the natural next
     test."** That is PhysWM.
   - Neighbouring 2026 papers ground JEPA latents with *supervised*
     proprioception (PSG-JEPA), Fourier heads, or multi-term objectives
     (PhyLatent). **None uses a known equation as a label-free
     structural prior on the latent.**
6. **Submission plan:**
   - **P1:** JEPA-PhysWM structure map, plus a DINOv2 slice and a small
     planning result.
   - **P2:** a physical-grounding benchmark/audit built in
     stable-worldmodel.
   - **P3:** OOD adaptation, or a theory-flavoured identifiability paper,
     only if the results are strong.
   - Section 9 lists the full menu of ideas.

---

## 1. The paper you submitted (PhysWM v1)

**Title:** *PhysWM: Grounding Predictive World Models in Physical Equations*
(file: `FINAL PHYWM.pdf`, NeurIPS-2026 workshop template, 6 pages).

### 1.1 The idea in one diagram

```
pixels ─► encoder ─► z ─► predictor(z, a) ─► ẑ ─┬─► decoder ─────────► s_A      L_A = ‖s_A − s_next‖²
                                                 └─► linear probe ─► θ ─► frozen solver(s_t, a_t, θ) ─► s_B
                                                                                L_B = ‖s_B − stopgrad(s_A)‖²
L = L_A + α·L_B
```

- **Path A** is an ordinary world model: predict the next state from data.
- **Path B** maps a low-capacity *linear* probe to θ (mass, friction,
  gains, ...), then runs a **frozen, zero-parameter, differentiable**
  solver.
- **Path B's target is Path A's stopped prediction, not the label.** The
  question is whether the model's *belief* admits a compact
  equation-based explanation. The gradient reaches the shared trunk only
  through the frozen solver, so θ can improve only by becoming a better
  physical explanation.
- **Grounding criterion (deliberately weak):** a coordinate is
  "grounded" if reading it from the latent lets the fixed equation
  explain held-out dynamics better than a coordinate with no
  episode-specific information.
- **Effective vs semantic parameters.** θ may compensate for solver
  mismatch or non-identifiability (for example, only k/m is identifiable
  from motion), so you call it an *effective coordinate*, not a recovered
  material parameter.

### 1.2 How the probe works exactly (as implemented)

1. Tiny CNN: a 64×64 frame becomes 16 patch tokens × 128-d. PokeWorld
   adds one **touch token** per frame, giving 17 tokens.
2. The predictor produces `ẑ[t]`, which sees frames ≤ t and action t.
3. **Causal split:** the probe reads only context latents `ẑ[0..K]`
   (K = window/2). Metrics are computed on later *query* transitions.
4. Pooling: average the 16 image tokens, keep the touch token separate,
   concatenate (256-d), then average over time. That gives one feature
   vector per window, because physics is episode-level.
5. `Linear(256 → 5)` (about 1.3k parameters), then
   `θ = lo + (hi − lo)·sigmoid(raw)`. The bias is initialised at the
   solver's nominal θ.
6. Solver step, then `L_B`. The gradient flows through the solver into
   the probe and the trunk.

### 1.3 Results as reported (Table 1)

| Benchmark | Metric | Baseline | PhysWM |
|---|---|---|---|
| FetchPush | Prediction RMSE | Persistence 0.648 ± 0.037 | 0.420 ± 0.015 |
| FetchPush | Teacher-match RMSE | "Ungrounded" 8.758 ± 0.398 | 0.752 ± 0.036 |
| PushT-rand | Substitution RMSE | Shuffled 0.267 ± 0.013 | Inferred 0.208 ± 0.011 |
| CartPole | Substitution RMSE | Shuffled 0.339 ± 0.107 | Inferred 0.311 ± 0.155 |
| CartPole | Prediction RMSE | Persistence 0.199 | 0.792 |

Discussion points in the paper:
- **FetchPush:** the solver failed its own adequacy check (oracle-fitted
  0.483 vs persistence 0.411). The probe beat the *true* mass/friction
  (1.535 vs 6.984), meaning it compensated for a bad solver.
- **PushT:** the gains came from the agent's PD controller gains, not
  contact physics. Inferred θ beat nominal in only 2 of 3 seeds.
- **CartPole:** below the data floor. Nominal constants (0.007) beat
  inferred θ (0.311).

### 1.4 Hidden assets you never used (from `progress.md` / `docs/EXPERIMENTS_RUN.md`)

- **PokeWorld at 2048 episodes:** a label-free probe reached **0.818**
  against a **0.802 supervised-oracle ceiling**, per a collaborator
  session's summary. Re-verify before citing. A data-floor sweep covers
  128 to 4096 episodes.
- **At 2048 episodes, PhysWM's own probe partially recovers
  stiffness/mass,** while the plain predictive model doesn't (own-probe
  R² 0.05 vs −0.61).
- **Ablations already run:** B (pre-action latent), C (detached /
  post-hoc probe), C (dataset target), G (MLP probe), H (VQ-θ). There are
  3 seeds at 2048 episodes on PokeWorld; on FetchPush they are seed 0
  only.
- **FetchPush shuffled control** (the reviewer's main question): probe
  1.535, shuffled 7.357, nominal 22.36 (seed 0).
- **α = 1.0 everywhere;** AdamW lr 3e-4, weight decay 1e-4, 60 epochs,
  batch 32.

---

## 2. The reviews, decoded

**Decision: Reject.**
- Scores: R1 = 3 (accept), R2 = 2 (weak reject), R3 = 2 (weak reject).
- The meta-review: *clean, interesting idea; the reviewers appreciated
  the effective-vs-true parameter distinction. But the evidence is
  small-scale, some evaluations are tied to the training objective,
  solver inadequacy complicates interpretation, and there is no planning
  or control.*

### 2.1 What every reviewer liked ✅

- **The design:** frozen solver, stop-gradient teacher, linear probe, no
  test-time optimisation. R3: *"the stop-gradient direction is the right
  one."*
- **Honesty:** separating effective from semantic parameters; reporting
  failures. R2 called it *"rare academic integrity."*
- **The substitution protocol** (swap only θ: inferred / shuffled /
  nominal / true) was called *"sensible and reusable."*
- **The FetchPush solver-adequacy check.** R3 called it *"the paper's
  best piece of work,"* a negative result about your own setup.
- **The causal context/query split.**

### 2.2 What sank it ❌

**1. The core trap.** R2: *"the method lacked data where the solver was
correct, while the solver itself was incorrect where data was
available."*

**2. A circular headline.** "8.758 → 0.752" is the training loss of
Path B against an untrained Path B. R3: *"8.758 is not a baseline, it is
an initialisation."* The missing control was a **shuffled-episode θ on
FetchPush.**

**3. No closed-loop planning or control.** All 3 reviewers raised this.

**4. Number inconsistency.** FetchPush persistence appears as 0.648 in
Table 1 and 0.411 in the text, measured on different windows without
saying so.

**5. A degenerate metric.** Task success was 0.03125 = 1/32 for every θ
source, including the true one.

**6. No reproducibility details:** no α, learning rate, architecture,
probe size, bounds, solver equations, training budget or code.

**7. Missing ablations and baselines:**
- no α sweep
- no probe capacity comparison
- the "pre-action routing ablation" was referenced but never shown
- no GradSim or PIWM comparison
- no strong ungrounded baseline (fitting θ on a frozen *ungrounded*
  latent)

**8. Self-defined criteria only half-reported.** The semantic R² and
multi-horizon numbers were missing.

**9. References:**
- [11] DINO-WM had 4 of 5 authors wrong. The real authors are Zhou, Pan,
  LeCun, Pinto.
- Annotation notes were left inside [8] and [9].
- Only 11 citations. Missing: HNN, Lagrangian NNs, E2C, PINNs,
  DiffTaichi, system identification and identifiability.
- R1: *"suggest partly AI-assisted drafting that was not carefully
  checked."*

**10. Unaddressed design question.** When the solver is wrong, does
grounding actively steer the latent toward the wrong equation?

**R3's constructive suggestion:** *"reframe around what it did
establish: the solver-adequacy diagnostic and the effective-coordinate
distinction."*

### 2.3 Reviewer questions, with the answers we now have or will have

| Question | Status |
|---|---|
| Shuffled-episode substitution on FetchPush? | Seed 0 exists (probe 1.535, shuffled 7.357). `structure_map.py` now computes shuffled-*probe* θ for every run. |
| Which window gives 0.411 vs 0.648? | 0.411 is the functional/adequacy run (8 context + 7 rollout); 0.648 is the 8-frame A run. Must be stated explicitly. |
| What is α? | 1.0. An α sweep is planned. |
| Why is task success constant? | It's a degenerate metric. Drop it and replace with real closed-loop planning. |
| Supervised linear probe on CartPole? | Planned: CartPole slice with recorded randomised θ. |

---

## 3. What we built after the reviews (status 2026-11-12)

- **`scripts/eval/structure_map.py`** runs one cell of the
  mismatch × data map. Every condition gets the same **non-circular
  battery**, scored on held-out query transitions against the *real*
  next state:
  - Conditions:
    - `predictive` (α = 0)
    - **`posthoc`** (probe trained through the solver with its input
      detached; this is the strong ungrounded baseline the reviewers
      wanted)
    - `physwm`
    - `theta_oracle` (ceiling)
  - θ sources:
    - probe
    - **probe-shuffled across episodes**
    - true
    - nominal
    - **oracle_context** (free θ fitted on the same context; the best any
      identifier could do)
    - **oracle_query** (the solver-adequacy bound)
  - Also reported:
    - paired win-rate against the shuffled control
    - open-loop multi-horizon rollouts
    - **adequacy gap** = oracle_query ÷ persistence
    - residual ‖s_A − s_B‖
    - R² for raw θ and for the identifiable ratios (k/m, c/m)
- **Solver-mismatch settings in PokeWorld:**
  - `drag_exponent` (already existed)
  - new `contact_exponent`, a Hertz-like contact law. Note that Tan et
    al.'s original PokeWorld uses a **Hertzian** contact law (§6.1), so
    `contact_exponent = 1.5` is closer to their environment.
- **`--objective jepa`:**
  - The trunk is trained only by LeWM-style latent prediction plus
    **SIGReg**.
  - The state decoder becomes a *stopped* readout, so no state label ever
    reaches the trunk.
  - The physics path is then the only state-aware signal shaping the JEPA
    latent.
  - 4 new tests; 72/72 PhysWM tests pass.
- **Blocking:** GPU access. A full cell takes hours on the M1.

---

## 4. ICWM 2027 — the venue, in facts [verified, icwm.cc]

| Item | Detail |
|---|---|
| Name | **International Conference on World Models (ICWM 2027)**, the first edition |
| When / where | May 23–26, 2027 (main program May 24–26), New York Marriott Marquis |
| Created by | **Randall Balestriero** (Brown / AMI), **Amir Zadeh** (Lambda), **Yann LeCun** (NYU / AMI) |
| Sponsors | **Advanced Machine Intelligence (AMI Labs)**, **Lambda** |
| Submission deadline | **Dec 22, 2026 AoE** |
| Phase-1 rejections | Jan 8, 2027 |
| Reviews / rebuttal | Reviews Feb 9; public rebuttal Feb 9–16 |
| Decisions / camera-ready | Decisions Mar 2; camera-ready Mar 23, 2027 |
| Format | Any clear academic template; **≤9 pages** including figures and tables (camera-ready ≤10); references and appendix unlimited; ≥10pt; searchable PDF (they say to check with `pdftotext`) |
| Self-contained | Essential evidence must be in the main paper; reviewers need not read appendices |
| Anonymity | **Single-blind.** Include names; submissions and authors are **public immediately** |
| Archival | **Yes**, published proceedings |
| Multiple submissions | **No limit** per author; concurrent review allowed (other venues' rules still apply) |
| Reviewing duty | At least one author per submission must review |
| LLM policy | AI tools unrestricted, no disclosure needed; authors are fully responsible. *"AI use does not excuse errors, fabricated references, or unsupported claims."* |

### 4.1 Review pipeline

- **Phase 0:** automated compliance checks (pages, font, PDF validity).
- **Phase 1 (Dec 23 – Jan 8):** **AI-assisted assessment that human
  reviewers must approve.**
  - A clear negative assessment means an Area Chair confirms rejection
    or rescues the paper.
  - Mixed or positive assessments go to Phase 2.
- **Phase 2:** full human review.
- **Phase 3:** **public rebuttal** on OpenReview; identifiable users can
  comment.
- **Phase 4:** decision.

**Implication [inference]:** the first reader is effectively an LLM
plus a skimming human. You need:
- a clear claim in the abstract
- explicit controls
- *no* overclaiming
- correct references (an automated reference check is likely)
- the key result visible in one figure

### 4.2 Scope [verified]

- **In scope:**
  - latent dynamics and predictive world-model architectures
  - model-based RL, planning and control
  - learned simulators
  - world-model evaluation, benchmarks and theory
- **Contribution-dependent:**
  - video generation that models dynamics
  - 3D reconstruction that supports reasoning about change
  - VLAs where world modelling is central
  - predictive representation learning that advances world modelling
- **Out of scope:**
  - generic LLM reasoning or instruction tuning
  - standard classification or detection
  - model-free RL with no world-model contribution
  - **visual-quality-only generation**
  - robotics where world modelling is incidental
- **"World modeling must be the paper's central scientific
  contribution."**

### 4.3 Submission areas (pick one primary)

1. Theory & foundations
2. **Identifiability, causality & counterfactual reasoning** ← PhysWM-P1
3. Representations & architectures
4. Dynamics, prediction & simulation
5. **Planning, control & decision-making** ← P3
6. **Generalization, scalability & robustness** ← P1 alternative
7. **Benchmarks, datasets & evaluation** ← P2
8. Applications

---

## 5. The organizers — what they believe, build, and push

### 5.1 Yann LeCun (NYU; Executive Chairman, AMI Labs)

**The program: objective-driven AI with world models**
- The 2022 position paper *A Path Towards Autonomous Machine
  Intelligence* (OpenReview `BZ5a1r-kVsf`) proposes six modules:
  configurator, perception, **world model**, cost, actor, short-term
  memory. Agents act by **planning, i.e. optimising actions against a
  cost through the world model.**
- Hierarchical JEPA (H-JEPA): low levels predict short-term in detail,
  high levels predict long-term in abstraction. [secondary for module
  details]

**His well-known recommendations (from talks)** [secondary; check exact
wording against the original slides]
- **Generative → joint-embedding (JEPA).** Don't predict every pixel;
  predict in representation space and drop unpredictable detail.
- **Probabilistic → energy-based models.**
- **Contrastive → regularised methods** (VICReg, now **SIGReg**), which
  avoid needing many negatives.
- **RL → model-predictive control.** Use RL only when planning
  mispredicts, to fix the world model or critic.

**On generative video as a world model**
- On Sora (Feb 2024), widely reported: *"Modeling the world for action by
  generating pixels is as wasteful and doomed to failure as the
  largely-abandoned idea of 'analysis by synthesis'."* [secondary; the
  original X post wasn't retrieved]
- To MIT Tech Review: *"JEPA is not generative AI."* [secondary]

**Nuance: he is not dogmatic in practice** [verified]
- He co-authored **Navigation World Models** (Bar, Zhou, Tran, Darrell,
  LeCun, CVPR 2025 oral), a **1B-parameter conditional diffusion
  transformer** that plans by simulating video.
- ICWM's CFP keeps video generation as "contribution-dependent."
- **[inference]** Generative work is admissible *if it advances world
  modelling for prediction or action*. Pure visual quality is not.

**JEPA world-model papers he co-authored** [verified unless noted]

| Paper | ID | One line |
|---|---|---|
| DINO-WM (Zhou, **Pan**, LeCun, Pinto) | 2411.04983 | Frozen DINOv2 patch features plus a predictor; zero-shot planning (correct authors!) |
| V-JEPA 2 / V-JEPA 2-AC | 2506.09985 | >1M h video pretraining; an action-conditioned post-train on <62 h of DROID; zero-shot Franka pick-and-place by planning with CEM to image goals |
| Intuitive physics emerges from SSL on natural videos (Garrido et al.) | 2502.11831 | V-JEPA tells physically implausible videos apart (IntPhys 98% zero-shot); pixel and text generative models are near chance; *"challenges the idea that core knowledge needs to be hardwired"* |
| PLDM (Sobal, Zhang, Cho, **Balestriero**, Rudner, LeCun), NeurIPS 2025 | 2502.14819 | Reward-free offline data: a planning JEPA latent model generalises best to unseen layouts and is more data-efficient; model-free RL wins with lots of high-quality data |
| What drives success in JEPA-WM planning? (Terver, Yang, Ponce, Bardes, LeCun) | 2512.24497 | Ablates architecture, objective and planner; beats DINO-WM and V-JEPA-2-AC |
| LeWorldModel (Maes, Le Lidec, Scieur, LeCun, **Balestriero**) | 2603.19312 | End-to-end JEPA from pixels with **2 losses (prediction + SIGReg)**, 1 hyperparameter; ~15M params; a few GPU-hours; up to 48× faster planning; latents encode physical structure (probing); "surprise" detects implausible events |
| Causal-JEPA (Nam, Le Lidec, Maes, LeCun, Balestriero) | 2602.11389 | Object-level masking as latent interventions; counterfactual VQA +~20% |
| When does LeJEPA learn a world model? (Klindt, LeCun, Balestriero) | 2605.26379 | **Linear identifiability** of world latents under stationary, additive-noise transitions; Gaussian is the unique case; orthogonal identifiability enables optimal latent planning |
| H-JEPA (Zhang, Terver, Rabbat, LeCun, Balestriero) | 2610.06805 | End-to-end hierarchical JEPA world models; Visual AntMaze 18% → 73% with 3 levels; higher levels "discard fast, unpredictable detail" |
| Platonic Representation via JEPAs (Balestriero, LeCun) | 2610.39302 | JEPAs on different modalities learn the same representation up to rotation, given "good views" |

**AMI Labs** [secondary]
- Paris-based; LeCun is Executive Chairman, Alex LeBrun is CEO.
- About **$1.03B seed** (Mar 2026).
- Builds world models that predict in representation space, partnering
  with industry (manufacturing, biomedicine, robotics).
- AMI is an ICWM sponsor, and both LeCun and Balestriero list AMI
  affiliations.

### 5.2 Randall Balestriero (Brown University, GalilAI group; AMI)

**What he builds**
- **LeJEPA** (with LeCun, 2511.08544): a theory of JEPAs giving the
  **SIGReg** regulariser. It sketches isotropic-Gaussian matching over
  random 1-D projections and uses characteristic functions (the
  Cramér–Wold principle).
  - **One hyperparameter, no stop-gradient, no teacher-student, no
    heuristics.**
  - Linear cost in batch size and dimension.
  - In-domain pretraining on small data (e.g. Galaxy10) beats DINOv2/v3
    transfer.
- **"Learning by reconstruction produces uninformative features for
  perception"** (with LeCun, ICML 2024, 2402.11337): reconstruction
  spends capacity on high-variance, perceptually useless subspaces. This
  is the theoretical case against pixel reconstruction.
- **Tools and infrastructure:**
  - **stable-pretraining** (NeurIPS 2025, 2511.19484), whose stance is
    that *ad-hoc practice is the problem*: log everything, use built-in
    probes, kNN and collapse metrics (RankMe, LiDAR), and reproducibility
    first.
  - **stable-worldmodel** (Maes, Le Lidec, …, LeCun, Balestriero;
    2602.08968 v1 and the 2605.21800 platform paper). **This repo is a
    fork of it.** It has Lance data, baselines (DINO-WM, LeWM, PLDM,
    GCBC, GCIVL, GCIQL), planners, and environments with controllable
    factors of variation.
- **Other GalilAI work:**
  - **AnyGoal** (Nam, Mahajan, Le Lidec, Balestriero, Klindt;
    2610.26844): compositional generalisation of world models beyond
    expert rollouts, built on stable-worldmodel.
  - `stable-challenge-world-models`: a world-model challenge repo, with
    no details public yet.
  - **LLM-JEPA** (Huang, LeCun, Balestriero, ICLR 2026).

**His evident values [inference from body of work]**
- Theory-first.
- Few hyperparameters.
- Provable claims.
- **Anti-heuristic.**
- Reproducibility and open tooling.
- Identifiability.
- Small, single-GPU models that work.
- Rigorous probing and evaluation.
- **Distrust of reconstruction objectives.**

### 5.3 Amir Zadeh (Lambda)

- **Background:** multimodal ML (the CMU-MOSI/MOSEI line).
- **Recent work** [secondary]:
  - co-author of **Latent Particle World Models** (ICLR 2026; Daniel,
    Qi, Haramati, Zadeh, Li, Tamar, Pathak, Held), on object-centric
    stochastic latent dynamics
  - Bifrost-1 (MLLM ↔ diffusion)
  - diffusion models in data-constrained settings (NeurIPS 2025)
- **Mila–Lambda World Modeling Workshop (2026) keynote:** stressed
  *"high-quality data, simulation environments"* and solving real-world
  multimodal problems as stepping stones.
  - At the same workshop, Shirley Ho argued for a *"polymathic world
    model, grounded in scientific reasoning"* that integrates physics
    knowledge. **[relevant to PhysWM]**
- **Lambda's blog** (Oct 2026, by J. Xie, recapping CVPR WMAS):
  *"generating the world is not the same as acting in it"*; *"looking
  right is not the same as being actionable"*; evaluation must test
  whether predictions *succeed when executed*.
- **[inference]** He is more open to generative and multimodal work
  than LeCun, and keen on data, simulators, real-world multimodality
  (touch!) and actionable evaluation.

### 5.4 What ICWM will likely reward vs penalise [inference, triangulated]

| Likely rewarded | Likely penalised |
|---|---|
| Latent/JEPA world models; planning in latent space (MPC/CEM) | Pixel generation judged by visual quality |
| Principled objectives with few hyperparameters (SIGReg-style) | Multi-term heuristic losses with many knobs and no theory |
| Identifiability claims with tests or proofs | "We recovered mass" without controls |
| Evaluation that is **actionable** (planning success, interventions) | Circular or self-referential metrics |
| Reproducible code (bonus if built on stable-worldmodel) | Missing hyperparameters or code |
| Small models with careful science | Scale for its own sake without insight |
| Honest negative results with diagnostics | Overclaiming, fabricated references |
| Physics/science grounding (Ho, the "intuitive physics" line) | Robotics papers where the world model is incidental |

---

## 6. The 2026 landscape around PhysWM (closest work — must cite and position)

### 6.1 The single most important prior: PokeWorld

**Tan et al., "What Can Latent World Models Know? Physical Information in
Multimodal Predictive Representations," arXiv 2607.27017 (v4 Sep 26,
2026)** [verified from the full HTML]

**Setup**
- A force-controlled finger pokes an object in 2D.
- Per-episode **mass (0.5–3, log-uniform), drag (0.5–4, uniform),
  stiffness (500–6000, log-uniform)**.
- The parameters are **invisible in the pixels.**
- **Hertzian** contact law.
- Touch statistics with noise.

**Models**
- A JEPA-style latent world model with a CNN encoder, a 4-layer causal
  transformer with AdaLN action conditioning, and multi-horizon latent
  heads (1/4/16 steps).
- **SIGReg** anti-collapse.
- Controls: a pixel-reconstruction model and a direct
  parameter-supervision model.

**Findings (ridge R² on frozen latents)**
- Mass 0.29 (vs 0.71 recoverable from the inputs).
- Drag 0.12 (vs 0.41).
- Stiffness 0.50 (vs 0.78).
- **Stiffness is readable only when touch is a *prediction target*,
  not just an input.**
- Multi-horizon heads help.
- **Readout and forecast use can dissociate:** a model can read drag
  well while its forecasts move in the *wrong direction* with drag
  (release-slope ratio 0.12 vs 1).
- RH20T real robot data reproduces the input/target dependence.

**Limitations they state**
- 2D, with only three hidden parameters.
- About 5M-parameter models.
- Some models get the true state.
- No parameter labels on real data.

**Their future work, verbatim gist:** *world models with explicit
episode-level latent variables that infer parameters as part of
prediction* are **"the natural next test."**

**→ This is PhysWM, almost word for word.** Your code's PokeWorld
reimplements their environment (the solver docstring references
"latent-world-model-identifiability"). **Cite it as the source of
PokeWorld and frame P1 as running "the natural next test."** Also note
your differences:
- linear contact by default
- uniform rather than log-uniform sampling
- touch as a log-peak channel

### 6.2 JEPA "physical grounding" papers (Aug–Sep 2026) — your competitors

| Paper | ID | Mechanism | Labels? | Equation? |
|---|---|---|---|---|
| **PSG-JEPA**, *Is Forward Prediction Enough? Physical State Grounding for JEPA World Models* (Yan et al.) | 2608.06799 | Training-only losses tying latents to **proprioceptive state** and multi-horizon joint-angle changes; evaluated by probing, planning and a real robot | **Supervised** (proprioception) | No |
| **PhyLatent** (Zeng et al.) | 2608.05720 | Multi-pathway objective against 3 "collapses" (invariance, distinguishability, counterfactual dynamics); OGBench-Cube MPC +12 pp | Partly (state grounding) | No |
| **Spectral-Target Physical Latent Structuring** (Zhu et al.) | 2609.04264 | Defines **"physical representation laziness"** in LeWM (SIGReg prevents collapse, not laziness); Fourier auxiliary head; big gains in dynamic environments and low data | Physically informed targets | No |
| PIWM (Mao, Umasudhan, Ruchkin) | 2412.12870 | Weakly supervised physical latents with a learnable partial dynamics model | Weak labels | Partial, learned |
| gradSim (Jatavallabhula et al., ICLR 2021) | — | Differentiable sim + render for system ID from video | No | Yes, but optimised per scene, not a world-model latent |

**PhysWM's unique slot [inference]:**
- a **known equation family used as a label-free structural prior on a
  JEPA latent**
- **episode-level** physical parameters (mass, stiffness, drag), not
  per-step state
- a built-in **solver-adequacy diagnostic** that says when the equation
  is wrong
- **functional (interventional) evaluation** that directly targets Tan
  et al.'s "readout ≠ use" dissociation

None of the above has all four.

### 6.3 Theory hooks from the organizers

- **Klindt–LeCun–Balestriero (2605.26379):** LeJEPA latents are
  *linearly identifiable* under **stationary, additive-noise**
  transitions.
  - **[inference / hypothesis]** Episode-level physical parameters enter
    the dynamics **multiplicatively** (a = F/m; drag c·v/m). That breaks
    the additive-noise assumption, so plain LeJEPA has **no guarantee**
    of linearly exposing θ. Tan et al.'s weak mass and drag readouts are
    consistent with this.
  - **An equation prior is a principled fix exactly where the theory's
    guarantee ends.** This is a strong, organizer-aligned framing for P1.
- **Physical representation laziness (2609.04264):** SIGReg prevents
  collapse but not laziness. PhysWM is an equation-based anti-laziness
  prior that needs no labels.
- **V-JEPA intuitive physics (2502.11831):** physics knowledge can
  *emerge* from SSL. **The Q3 tension, to state honestly:** what must be
  built in vs what emerges. P1's DINOv2 slice tests this.
- **Kang et al., ICML 2025 (2411.02385):** scaling video *generation*
  doesn't discover physical laws OOD ("case-based" generalisation). This
  supports a structural prior.

### 6.4 Related-work list P1 must cite (fixes reviewer W4)

**Physics-structured models**
- HNN (Greydanus et al. 2019)
- Lagrangian NNs (Cranmer et al. 2020)
- Interaction Networks / VIN
- PINNs (Raissi et al. 2019)
- DiffTaichi (Hu et al. 2020)
- gradSim
- Physics-as-inverse-graphics (Jaques et al. 2020)

**Structured latent dynamics**
- E2C (Watter et al. 2015)
- PlaNet / Dreamer (V1–V3)
- TD-MPC2

**JEPA world models**
- LeJEPA, LeWM, DINO-WM, V-JEPA 2, PLDM, C-JEPA, H-JEPA, JEPA-WM (Terver)

**Physical grounding of latents**
- Tan et al. (PokeWorld), PSG-JEPA, PhyLatent, Spectral-Target, PIWM

**Identifiability**
- Klindt–LeCun–Balestriero
- classic system-ID identifiability (Ljung)
- the nonlinear ICA / CRL line

**Probing**
- the linear-probe caveats
- Tan et al.'s readout/forecast dissociation

**Every reference must be checked against arXiv or DBLP. The Phase-1
AI screen will catch errors.**

---

## 7. Refined direction for the main paper (P1)

**Working title:** *Known Equations as a Label-Free Prior for JEPA World
Models: When Physical Grounding Helps, and How to Tell.*

**Pitch (abstract skeleton)**
1. JEPA world models trained with SIGReg avoid collapse but need not
   expose episode-level physical parameters. Tan et al. show they're
   weakly readable and that readout ≠ use. Identifiability theory
   (Klindt et al.) covers additive-noise state, not multiplicative
   physical parameters.
2. We attach a known equation family as a label-free prior: a linear
   probe reads θ from the JEPA latent, and a frozen differentiable solver
   must explain the model's own stopped prediction.
3. In a controlled sweep of **solver correctness × data**, grounding
   - improves parameter readout *and* functional use (interventional
     substitution), when the equation is adequate;
   - is detected as harmful or useless by a label-free **adequacy gap**
     when the equation is wrong.
4. It also helps (or doesn't) latent planning and OOD adaptation, and
   the effect shrinks or persists with DINOv2 features.

**Experiments (from `plan-v2.md`)**
- **A:** the PokeWorld map.
  - Mismatch: drag exponent {1, 1.5, 2} × contact exponent {1, 1.5}.
  - Data: {256, 1024, 2048} episodes.
  - Conditions: predictive / posthoc / physwm / theta_oracle.
  - 3 seeds, JEPA objective.
  - Plus a CartPole slice.
- **D-slice:** frozen DINOv2 tokens on 2 cells.
- **B-lite:** CEM latent planning push-to-goal, grounded vs ungrounded,
  plus solver-with-inferred-θ planning; one OOD-mass test.
- **Must-have controls:**
  - shuffled-probe θ
  - post-hoc probe
  - oracle-fit θ
  - α sweep
  - linear vs MLP probe
  - ≥3 seeds with CIs

**Primary area:** 2 (Identifiability, causality & counterfactual
reasoning). Alternative: 6.

**Key figure:** a heatmap of grounding gain (posthoc − physwm
substitution error) over mismatch × data, with the adequacy gap
overlaid.

---

## 8. The rejected paper's lessons as a submission checklist

- [ ] Abstract claims match Table 1 exactly; no number appears twice
      with different values.
- [ ] No circular metric is used as evidence. Path-B-vs-teacher is a
      diagnostic only.
- [ ] Every result has: shuffled-probe θ, post-hoc probe, nominal, true,
      oracle fit.
- [ ] ≥3 seeds, mean ± CI, a paired test, and what "n" means.
- [ ] No degenerate metric (any metric equal for every source is cut).
- [ ] Hyperparameter table in the **main** paper. ICWM says reviewers
      can skip the appendix.
- [ ] Code link to a public repo, built on stable-worldmodel.
- [ ] References verified one by one; no annotation text inside the
      bib.
- [ ] PokeWorld credited to Tan et al. 2607.27017.
- [ ] The PDF passes `pdftotext`; ≥10pt; ≤9 pages.
- [ ] One author registered as a reviewer.
- [ ] A Limitations section that answers "what if the equation is
      wrong?" with the adequacy gap.

---

## 9. Research-idea menu for more ICWM papers

The ranking weighs **fit to the organizers × feasibility by Dec 22 ×
novelty**.

### ⭐ P1 — JEPA-PhysWM structure map (Section 7)
- **Area:** 2.
- **Status:** code done; needs a GPU.

### ⭐ P2 — "Readable ≠ used": a physical-grounding benchmark for world models
- **Area:** 7 (Benchmarks & evaluation).
- **What:** a protocol plus environments, in stable-worldmodel, to test
  whether *any* world model's latent represents hidden physical
  parameters **and uses them**.
- **Battery:**
  - supervised readout R² (and identifiable ratios)
  - **interventional substitution** (swap θ-bearing context between
    episodes and measure forecast change)
  - solver-adequacy oracle
  - planning success under parameter shift
- **Models audited:** LeWM, PLDM, DINO-WM, TD-MPC2, C-JEPA (all in or
  near the platform), plus PhysWM as a reference point.
- **Why it fits:**
  - It extends Tan et al.'s readout/forecast dissociation into a
    standard benchmark.
  - It uses the organizers' own platform.
  - It answers the CFP's call for physical-consistency evaluation.
  - It doesn't overlap with P1's claim. P1 is the method; P2 is the
    measurement science.
- **Risk:** it needs trained checkpoints per environment. Check the
  stable-worldmodel model zoo first.

### P3a — θ-based adaptation for latent planning under dynamics shift
- **Area:** 5 or 6.
- **What:**
  - Train on mass ∈ [0.5, 3]; test on [4, 6].
  - Re-infer θ from K context steps with no gradient, vs fine-tuning the
    whole world model on N episodes.
  - Measure CEM planning success.
- **Go / no-go:** submit separately only if the gains are large;
  otherwise fold a small version into P1.

### P3b — When is a physical parameter linearly identifiable in a LeJEPA world model?
- **Area:** 1 or 2.
- **What:**
  - Extend the Klindt et al. analysis to transitions with
    **multiplicative episode-level parameters** (a = F/m).
  - Show the failure in a toy, then show that an equation prior (or
    log-reparameterisation) restores identifiability.
- **Fit:** extremely high with Balestriero.
- **Risk:** it needs real theory; 6 weeks is tight. It could be a short
  theory + toy paper.

### P4 — Physical surprise: detecting mid-episode parameter changes
- **Area:** 2 or 7.
- **What:**
  - Change the mass or drag mid-episode.
  - Compare LeWM's latent "surprise" (prediction error) against PhysWM's
    θ jump and adequacy residual as detectors.
  - Report detection latency and false alarms.
- **Why:** it connects to LeWM's surprise evaluation and the V-JEPA
  intuitive-physics line. It's cheap once P1 models exist.

### P5 — Physics as the slow variable in hierarchical JEPA
- **Area:** 3 or 5.
- **What:** in H-JEPA, higher levels keep slow, task-relevant state.
  Episode-level θ is the slowest physical variable. Ground H-JEPA's top
  level with the equation prior and test long-horizon planning.
- **Risk:** it depends on the H-JEPA code; it's more of a 2027 idea than
  a Dec 22 one.

### P6 — Touch as target vs input in JEPA-PhysWM (multimodal)
- **Area:** 3.
- **What:** Tan et al. found stiffness readable only when touch is
  *predicted*. In JEPA mode, our touch token is part of the predicted
  latent. Test whether the equation prior removes the need to predict
  touch, i.e. whether physics substitutes for the extra modality target.
- **Fit:** Zadeh (multimodal).
- **Size:** small; possibly an ablation inside P1 rather than its own
  paper.

### P7 — Real-world: equation-grounded driving world models
- **Area:** 8 (Applications).
- **What:** a kinematic bicycle model as the frozen solver. θ = effective
  steering ratio, lag, drag per vehicle or drive. Use comma2k19 or
  nuPlan/Waymo offline. Same non-circular battery.
- **Fit:** "real-world multimodal" (Zadeh).
- **Timing:** too big for Dec 22. It's a 2027 follow-up, or a stretch
  goal only if A is done early.

### Not pursuing
- **C — a physics + neural residual model:** user decision.
- **Pure generative video physics:** off-venue taste.

### Recommended portfolio for Dec 22

- **Submit P1 + P2.**
- **Add P3a or P4 only if** P1's models are trained by about Dec 5 *and*
  the effect is clear.
- Two strong papers beat four thin ones. Phase-1 AI screening
  fast-rejects thin work, and each paper costs one reviewing slot.

---

## 10. Timeline (6 weeks)

| Week | Dates | P1 | P2 |
|---|---|---|---|
| 1 | Nov 12–18 | GPU; sweep launcher + aggregator; PokeWorld JEPA pilot | Inventory the stable-worldmodel checkpoints; design the protocol |
| 2 | Nov 19–25 | Full A grid (54 jobs) | Train or obtain the world models on PokeWorld + 1–2 platform envs |
| 3 | Nov 26–Dec 2 | DINOv2 slice; α / probe ablations; CartPole slice | Run the battery on all models |
| 4 | Dec 3–9 | Planning B-lite + 1 OOD test | Planning-under-shift column |
| 5 | Dec 10–16 | Write P1 | Write P2 |
| 6 | Dec 17–22 | Reference audit, `pdftotext`, internal review, submit | Same |

---

## 11. Risks and mitigations

| Risk | Mitigation |
|---|---|
| No GPU soon | Shrink the grid (2 mismatch × 2 data); the PokeWorld sim is CPU-cheap |
| Grounding gain is null in JEPA mode | That's still a result: the adequacy gap plus the "readable ≠ used" findings become P2's core, and P1 reframes as a diagnosis |
| Overlap between P1 and P2 | P1 claims the *method's* effect; P2 claims *the measurement* and audits others. No shared headline numbers. |
| Being scooped by PSG-JEPA / PhyLatent / Spectral-Target | Position explicitly: label-free, equation-based, episode-level, with an adequacy diagnostic |
| Reference or claim errors caught publicly (open review) | One-by-one reference audit; claims phrased to match the evidence |
| PokeWorld seen as "someone else's environment" | Credit it and use it as the shared testbed: running "the natural next test" is a feature |

---

## 12. Sources

**Venue**
- ICWM home — https://icwm.cc
- Call for papers — https://icwm.cc/call-for-papers/
- Review process — https://icwm.cc/review-process/
- About — https://icwm.cc/about/
- Sponsors — https://icwm.cc/sponsors/

**Organizers' papers and tools**
- LeJEPA — https://arxiv.org/abs/2511.08544
- LeWorldModel — https://arxiv.org/abs/2603.19312
- When does LeJEPA learn a world model? — https://arxiv.org/abs/2605.26379
- H-JEPA — https://arxiv.org/abs/2610.06805
- Causal-JEPA — https://arxiv.org/abs/2602.11389
- Platonic Representation via JEPAs — https://arxiv.org/abs/2610.39302
- Learning by reconstruction → uninformative features — https://arxiv.org/abs/2402.11337
- PLDM — https://arxiv.org/abs/2502.14819
- JEPA-WM planning (Terver et al.) — https://arxiv.org/abs/2512.24497
- V-JEPA 2 — https://arxiv.org/abs/2506.09985
- Intuitive physics from V-JEPA — https://arxiv.org/abs/2502.11831
- Navigation World Models — https://arxiv.org/abs/2412.03572
- LLM-JEPA — https://arxiv.org/abs/2509.14252
- stable-pretraining — https://arxiv.org/abs/2511.19484
- stable-worldmodel platform — https://arxiv.org/abs/2605.21800
- GalilAI group — https://github.com/galilai-group
- AnyGoal — https://github.com/galilai-group/AnyGoal
- LeCun position paper — https://openreview.net/pdf?id=BZ5a1r-kVsf

**Closest related work**
- PokeWorld (Tan et al.) — https://arxiv.org/abs/2607.27017
- PSG-JEPA — https://arxiv.org/abs/2608.06799
- PhyLatent — https://arxiv.org/abs/2608.05720
- Spectral-Target / representation laziness — https://arxiv.org/abs/2609.04264
- JEPA generalization theory (Cui et al.) — https://arxiv.org/abs/2606.27014
- Video generation & physical laws (Kang et al.) — https://arxiv.org/abs/2411.02385
- LaLa-World (incl. L. Maes) — https://arxiv.org/abs/2610.27851

**People and context** [secondary]
- AMI Labs — https://techcrunch.com/2026/01/23/whos-behind-ami-labs-yann-lecuns-world-model-startup/
- LeCun on Sora (as quoted) — https://the-decoder.com/metas-chief-ai-researcher-says-openais-world-simulator-sora-is-a-dead-end/
- Mila–Lambda workshop wrap-up — https://lambda.com/blog/mila-world-modeling-workshop-wrap-up
- Lambda on active agents — https://lambda.com/blog/world-models-active-agents-physical-ai
- Zadeh's publications — https://mlanthology.org/authors/z/zadeh-amir/
