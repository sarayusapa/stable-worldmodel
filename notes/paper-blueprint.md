# Paper blueprint: claim, motivation, evidence (updated 2026-12-12)

Built only from experiments already run (`notes/realwm-findings.md` E0–E13,
B1–B5). Numbers are 3-seed means unless marked. "Error" is next-state
error on held-out episodes; lower is better.

---

## 1. One-paragraph pitch

World models are judged by how well they predict and plan. Nobody checks
whether they know *why* things move as they do: the mass, damping,
friction and stiffness behind the motion.
- We show that video world models carry these hidden physical parameters
  in their latents, scene by scene.
- A small probe reads them out with **no parameter labels**. It is trained
  only to make a known physics equation reproduce the observed motion.
- This works on a controlled testbed, on the PhysVid benchmark (matching
  readouts trained with labels), and on **real video** (beating the
  labelled adaptation used in the PhysVid paper).
- What puts the parameters there is learning the system's dynamics, not
  scale: a tiny task-trained model beats V-JEPA 2 at every size.
- The twist: predictors mostly *ignore* the parameters they encode.
  Feeding the probe's reading back into the predictor makes it use them,
  and multi-step prediction error falls 2–3×.

---

## 2. Working titles
- "World Models See Physics They Don't Use"
- "Reading and Using Physical Parameters in World-Model Latents, without
  Labels"

---

## 3. The problem (motivation)
1. **World models are evaluated on outputs, not understanding.** A model
   can predict "average physics" well and still break when mass,
   friction or a payload changes.
2. **Physical parameters are invisible in a single frame.** They show only
   in how things respond to forces. Knowing them means inferring them
   from motion.
3. **Existing probes need labels or probe the wrong thing.**
   - Physics probes (PhysVid, Physion++) need property labels.
   - World-model probes (AtariARI, IRIS / DIAMOND / Dreamer) read state,
     not the parameters behind the dynamics.
   - Real-world parameter labels are rare; states can be measured
     (tracking, proprioception).
4. **Our own starting point:** grounding a world model through a physics
   path (our rejected v1) did nothing. The predictor ignored θ. Is θ
   absent, or present but unused?

---

## 4. Claims
- **C1. θ is in the latent, readable without labels.** The probe cuts
  default-physics error by 30–67% on every task and model (E4).
- **C2. It's physics, not a shortcut.**
  - Untrained encoder, scrambled time, other-episode context: no gain.
  - A dummy parameter is recovered as its true value.
  - Passive motion loses exactly the scale physics says is invisible.
  - Extraction follows identifiability, Spearman −0.75 (E8, E11).
- **C3. Learning the dynamics puts it there, not scale** (E12):
  - LeWM 0.018 / 0.060 / 0.108; PLDM 0.025 / 0.075 / 0.155.
  - V-JEPA 2 L / H / G all about 0.035 / 0.095 / 0.165.
  - A no-prediction autoencoder gets 0.044 / 0.093 / 0.149 (Pendulum: no
    gain).
  - Pixels 0.034 / 0.111 / 0.189.
- **C4. It holds on a recognised benchmark and on real video** (B1–B5):
  - PhysVid, label-free vs label-trained:
    - friction 0.82 vs 0.83
    - elasticity 0.69 vs 0.73, with a spring-damper equation chosen
      without labels
  - Real friction video: label-free AUC 0.93. The paper's labelled
    real-video adaptation gets 0.87; sim-trained readouts 0.18–0.48.
- **C5. It's useful** (E9, E10):
  - Planning success with probe θ vs default: +0.11 to +0.46.
  - Rollouts 2.3–3.3× better.
- **C6. See but don't use, and the fix** (E3, E7, E13):
  - Predictors ignore θ on Pendulum and CartPole, and grounding doesn't
    help.
  - θ-conditioning on the probe's θ: 5-step error falls to 0.56 / 0.51 /
    0.36 of the original. The control without θ gets 1.11 / 1.16 / 0.87.
  - A wrong θ hurts in 9 / 9 runs.

**Don't claim:**
- "No labels at all": the probe needs measured states.
- "Better than fitting θ directly": with states, direct fitting matches
  or beats the probe (E0, E10). The probe is amortised.
- "Grounding improves world models": claim B failed.
- "Real-world validated" beyond friction.

---

## 5. Contributions
1. A label-free physical probe: frozen world-model latent → θ →
   differentiable equation, trained on next-state error.
2. A controlled testbed with exact differentiable MuJoCo replicas, plus a
   battery of controls (C2).
3. A comparison across world models showing that dynamics learning, not
   scale, makes θ readable (C3).
4. Label-free parameter reading on PhysVid and real video, including
   label-free equation selection (C4).
5. "See but don't use", and θ-conditioning that makes predictors use θ
   (C6).

---

## 6. Related work (cite; how we differ)
- **Probing world models:** AtariARI; "What Do World Models Learn in
  RL?"; DreamerV3 on Crafter. They probe state, not parameters, and use
  labels.
- **Physics in frozen video models:** Physion / Physion++, PhysVid
  (closest), IntPhys 2 probing. They use labels or outcomes; we use
  equation consistency.
- **System identification from video:** ∇Sim, PAC-NeRF, PIN-WM, PIWM.
  They optimise per scene; we amortise from a world model and compare
  against direct fitting.
- **Hybrid models:** APHYNITY, DeLaN, HNN / LNN.
- **Adaptation:** RMA, domain randomisation.
- **World models used:** LeWM, DINO-WM (Zhou, Pan, LeCun, Pinto), PLDM,
  V-JEPA 2.
- **Methodology:** Probe3D.

---

## 7. Method
- **Setup:** frames, actions, states s_t, unknown episode parameters θ.
  The frozen world model gives z_t and predictions ẑ_{t+1}.
- **Probe:** per context step [z_t, a_t, z_{t+1}, z_{t+1} − ẑ_{t+1}] → MLP
  → mean → log θ (an attentive version for video benchmarks).
- **Training signal:** ‖f(s_t, a_t; θ̂) − s_{t+1}‖² on query steps. θ is
  never seen.
- **Equation choice without labels:** candidate equations are compared by
  held-out motion error (B5).
- **Real video:** states from OpenCV optical-flow tracking, scale-free
  units (B4).
- **θ-conditioning:** the probe's θ (from the first 16 steps) is added to
  the predictor's action embedding through a zero-initialised MLP, then
  fine-tuned (E13).

---

## 8. Experimental setup
- **dm_control:** Pendulum, CartPole, Reacher; θ ×0.5–2 per episode; 1000
  episodes.
- **World models:**
  - LeWM, DINO-WM, LeWM-Reacher (public), PLDM
  - V-JEPA 2 L / H / G with a trained action-conditioned predictor
  - a no-prediction autoencoder
  - pixels and an untrained encoder (controls)
- **Benchmarks:**
  - PhysVid (friction, elasticity, viscosity; synthetic and real)
  - Physion++ (mass, friction, bounciness, deformability)
- **Baselines:** default θ, true θ, direct fit from states, label-trained
  readouts.

---

## 9. Results → claims
- **C1:** E4 numbers (probe 0.018 / 0.060 / 0.108 vs default 0.044 /
  0.146 / 0.297).
- **C2:** E8 controls; E11 identifiability.
- **C3:** E12 table.
- **C4:** B1 (protocol reproduction), B2 / B5 (label-free on PhysVid), B4
  (real video), B3 (Physion++ near chance, as context).
- **C5:** E9 robustness, E10 planning.
- **C6:** E3 (predictors ignore θ), E7 (grounding fails), E13
  (θ-conditioning fixes it).

---

## 10. Figures and tables
1. **Teaser:** "sees but doesn't use". Probe θ is accurate; the
   predictor's output barely moves with θ until θ-conditioned.
2. **Method diagram.**
3. **Main table:** probe error per world model and task (C1, C3).
4. **Controls panel** (C2) and the identifiability scatter (E11).
5. **PhysVid:** label-free vs labelled per property; the equation-choice
   inset (B2, B5).
6. **Real video:** AUC bars (sim-trained, tracking only, label-free probe,
   paper's labelled adaptation) (B4).
7. **θ-conditioning:** 1- and 5-step error, control / probe / oracle per
   task (E13).
8. **Planning success bars** (E10).

---

## 11. Limitations
- **Needs measured states:** from a simulator, or tracking on real video.
- **Needs an equation:** chosen without labels, but candidates must
  exist.
- **Direct fitting:** with states, it matches or beats the probe in the
  state-free setting.
- **Real video:** friction only; 100 test pairs; wide seed spread.
- **V-JEPA 2 setup:** pooled tokens and a small predictor (not Meta's
  300M).
- **Pixel noise** hurts; some parameters are hard to identify.
- **Physion++:** no model, ours included, predicts outcomes well.

---

## 12. Reviewer questions
- **"Is the probe doing system identification itself?"** An untrained
  encoder and an autoencoder give little or no gain; the latent matters.
- **"Is a bigger model better?"** No: V-JEPA 2 L / H / G are equal and
  below LeWM.
- **"Real video?"** Yes, for friction: label-free AUC 0.93.
- **"Is the equation a crutch?"** It bounds the probe, but it can be
  selected without labels (B5).
- **"Does the predictor peek at the future in E13?"** No: θ comes from
  steps 0–15, and grading starts at step 16.

---

## 13. Section outline (6–8 pages)
1. Introduction: problem, question, twist (C6), contributions.
2. Related work.
3. Method: probe, equation selection, tracking for real video,
   θ-conditioning.
4. Setup.
5. Results:
   - 5.1 θ is in the latent (C1, C2)
   - 5.2 what puts it there (C3)
   - 5.3 benchmarks and real video (C4)
   - 5.4 useful (C5)
   - 5.5 see but don't use, and the fix (C6)
6. Limitations.
7. Conclusion.
