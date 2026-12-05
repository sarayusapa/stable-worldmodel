# How the probe works, what we optimise, and the self-supervised question

Written 2026-11-18 in response to:
- "Does the probe use the right parts of the latent?"
- "Should it match Path A's latent instead?"
- "I don't want to optimise against ground truth."
- "We should leverage the pretrained backbone."

## 1. What the probe actually is (from the code)

- **Input: `z_hat`, the backbone's *predicted*, action-conditioned
  latents** over the context frames (`probe_source='predicted'`).
  - So the probe *already* reads the world model's action-conditioned
    latent, not raw pixels.
- **Pooling:** mean over all patches *and* all context frames → one vector
  per episode.
- **Map:** one linear layer (`probe_hidden=0`) → raw θ → sigmoid into
  physical bounds [lo, hi].
- **Solver step:** `s_B = solver(s_t, a_t, θ)`, using the observed current
  state s_t.
- **Loss:**
  - `|s_B − target|²` on context transitions
  - target = Path A's prediction (v1) or the observed s_{t+1} (now)
- **What gets optimised:**
  - the probe's linear weights, always
  - the backbone too in `physwm` (gradients flow into the trunk)
  - not the backbone in `posthoc` (input detached)

**"Does it take the right parts of the latent into account?"** Only as far
as the gradient tells it. The linear weights grow on exactly the latent
directions that help the solver explain the transitions. That's the point
of training *through* the equation: the solver decides what's relevant,
and we don't hand-pick it. We measure whether it worked with the θ-signal
metric (corr ≈ 0.75 for the grounded probe) and the R² against true θ.

**But there's a real design flaw you're sensing: the pooling.**
- Mean-pooling over time averages the ~5% of frames with contact together
  with the 95% without.
- Contact frames are where stiffness and mass are visible at all
  (stiffness gradients exist on only 5% of transitions).
- So the probe's input dilutes the evidence ~20×, before the linear layer
  even sees it.
- This is likely part of the amortisation gap: a per-window solver fit
  doesn't suffer from it.
- Fix candidates:
  - attention pooling, where each frame's weight is learned (the model can
    learn "look at contact frames")
  - or sensitivity weighting, i.e. weight frames by how much θ would change
    their prediction (solver Jacobian norm)

## 2. "I don't want to optimise against ground truth"

**Important: the real-data target is not ground truth in the labelling
sense.**
- **Labels** would be θ (mass, stiffness, drag). We never train on those.
  They're used only to *evaluate*.
- **The target `s_{t+1}`** is simply the next observation in the recording.
  It's exactly what Path A itself trains on, and what every world model
  (LeWM, Dreamer, V-JEPA) trains on.
- So "Path B against the observed next state" is **self-supervised in
  precisely the same sense as world-model pretraining**. There's no
  annotation, just "predict what happens next".
- The win you want (no data labelling) is already there.

**The genuine "label-like" cost is different:** the solver works in
*physical state* (positions, velocities, touch).
- We need s_t and s_{t+1} measured, e.g. from tracking or proprioception.
- That's a sensing requirement, not a labelling one. Robots log their own
  joint states for free; object pose needs tracking.
- If you want a pixels-only pipeline, the options are:
  1. Decode state from the latent (Path A's readout). That needs state for
     training the readout once, but not θ.
  2. Render-and-compare (differentiable rendering, like gradSim). Heavy.
  3. Compare in latent space, which is your proposal. See below.

## 3. "Should the probe's output match Path A's (action-conditioned) latent?"

That is, run the solver with θ, map the result into latent space, and
match `z_hat`. It's a natural idea, but **the experiments say it can't
work at our scale, for an information reason, not a tuning reason:**
- **A student can't learn from a teacher what the teacher doesn't contain.**
  - Path A's predictions are θ-blind: corr 0.03–0.06 with the θ-dependent
    part of the next state.
  - Its error is 4–5× the whole θ effect.
  - Matching it in *latent* space instead of state space doesn't add
    information. The latent prediction `z_hat_{t+1}` comes from the same
    θ-blind predictor.
- That is exactly the v1 method (target = Path A), and it **hurt in 3 of 3
  runs** (gains −0.0026*, −0.0077*, −0.0068*). The probe learned
  "nominal + Path A's errors".
- A latent-space version adds a second problem: both sides can move.
  Without care, the latent bends to agree with the solver (collapse or
  shortcut), which SIGReg-style regularisation has to fight.

**When it *would* make sense:** if the backbone's prediction were itself
θ-aware.
- Then Path A would be a good teacher, and matching it in latent space
  would be fully self-supervised, with no state needed.
- That's testable: measure Path A's θ-signal as data grows (1024 → 4096 →
  more).
- If it rises, there's a crossover point, and that's a nice result in its
  own right ("when does the world model become a usable physics teacher?").

## 4. "Should we optimise the model at all, or only the probe?"

**Your instinct is supported by the data.**
- `posthoc` = frozen backbone, and only the probe trains through the solver.
- After test-time refinement (r5), posthoc ≈ physwm in the exact and
  no-touch cells (2–2). Grounding into the trunk only clearly wins under
  solver mismatch (0.0137 vs 0.0159).
- So the simplest pipeline is also nearly the best:
  1. **Pretrain the world model normally** (any backbone, frozen). Its
     action-conditioned latent is the probe's input. This is the "leverage
     the backbone" part.
  2. **Train only the probe through the solver** on observed transitions.
     It's self-supervised and needs no θ labels.
  3. **At test time, refine θ** with a few solver steps from the probe's
     output.
- Grounding the trunk becomes an *optional* extra that helps when the
  equation is wrong. That's an honest and interesting claim.

**Does optimising the probe make sense?** Yes. The probe is **amortised
system identification**: a learned shortcut for "fit θ to these
transitions with the solver". Its known weaknesses, and their fixes:
- **Identifiability:** only k/m and c/m without touch. Report the ratios.
- **Effective vs semantic θ:** under mismatch, θ becomes "whatever makes
  the wrong equation fit". It's useful for prediction, not a true mass.
- **Gradient heterogeneity:** contact windows dominate. The log-MSE loss
  helps.
- **Pooling dilution:** see section 1. Use attention or sensitivity pooling.
- **Amortisation gap:** test-time refinement closes it.

## 5. How the backbone is leveraged

- **As the probe's input:** the frozen action-conditioned latent already
  carries partly decodable θ (stiffness R² ≈ 0.74 from the trunk with
  touch). The probe turns that into physical numbers.
- **As the predictor where physics doesn't matter:** Path A stays the
  world model for the 95% of steps where θ barely matters. Path B
  corrects or explains the rest.
- **As a better init for test-time inference:** the learned θ beats
  nominal as a starting point in every cell, so the backbone buys real
  accuracy.
- **Future: θ-conditioned Path A.** Feed the probe's θ *into* the
  predictor, so the world model has to use it.
  - Physics then flows from the solver into the world model, instead of
    being distilled out of a θ-blind one.

## 6. Proposed experiments from this discussion

1. **Pooling:** mean vs attention vs sensitivity-weighted. Does the raw
   probe close the gap to refinement?
2. **Frozen backbone + probe only + refinement** as the headline pipeline,
   with physwm (trunk grounding) as the ablation. Mostly already measured;
   needs seeds and CIs.
3. **Teacher crossover:** Path A's θ-signal vs data size. Is latent-space
   matching ever viable?
4. **θ-conditioned Path A** (later).

## 7. Follow-up: "why not train on the model's output, if it matches ground truth?"

**Clarification:** neither option uses θ labels. The question is only which
*next state* the solver's prediction is compared to: the recorded one, or
Path A's guess of it.

- **In principle there's nothing wrong with a model-output target.** If
  Path A were accurate where θ matters, the two targets would be
  equivalent. The model target would even be better in one way: it works
  without measured state.
- **The problem is quantitative: our Path A does *not* match the ground
  truth at the scale that matters.**
  - The θ effect is the difference between solver(true θ) and
    solver(nominal θ). It's about 0.06 RMSE overall, and about 0.19 on
    contact steps.
  - Path A's error is about 0.27 overall, and about 0.57–0.66 on contact
    steps. It's only ~25% better than "nothing moves" (0.37).
  - So the teacher's error is 3–5× the *entire signal* the probe is meant
    to learn. It's like calibrating a 1 kg difference against a scale that's
    off by ±4 kg.
- **What "matches the ground truth" hides:** the loss is an *average*.
  - 95% of steps have no contact. There, Path A is fine, and θ is
    irrelevant anyway.
  - Contact steps are where θ lives, and that's exactly where Path A is
    worst. A low average loss tells you nothing about those steps.
- **Rule:** a model-output target works only if the teacher's error on
  θ-sensitive steps is ≪ the θ effect.
  - The `teacher` battery measures this directly (θ-signal slope and corr).
  - Today: corr 0.03–0.06.
- **Scaling is the right suspect for the teacher.** Path A improved from
  0.39 to 0.23 going from 1024 to 4096 episodes.
  - Experiment: Path A's θ-signal at 1024 / 2048 / 4096 (and higher if RAM
    allows).
  - If it climbs toward the probe's ~0.75, the model-output target becomes
    viable. Your original design then works and needs no state measurement.

## 8. Which parts of the latent should the probe weigh?

**Code fact:** `ThetaProbe.features` mean-pools over patches, then
`h.mean(dim=1)` over time. The touch token skips patch pooling but is still
averaged over time. A linear layer on a mean *cannot* weigh frames
differently, so the probe has no way to focus on contact even if the
gradient wanted it to.

Three options, from "the probe figures it out" to "we tell it":

1. **Attention pooling (learned; recommended).**
   - Each (frame, token) gets a score `s = w·z + b`.
   - Softmax over all frames and tokens, weighted sum, then the linear head.
   - About 1 extra vector of parameters.
   - The probe decides what matters, and the attention map *is* the
     answer to "which parts of the latent".
   - We can check it against reality: how much attention falls on contact
     frames compared with the 5% base rate, and how much on the touch token
     vs the object patches.
   - Downsides:
     - Attention isn't proof of causal importance. Verify with ablation:
       zero the top-attended frames and see whether θ breaks.
     - It can become peaky or unstable when a window has no contact at all
       (nothing useful to attend to → noise).
     - Slightly more capacity → slightly more room for shortcuts.
2. **Sensitivity weighting (equation-guided, no learning).**
   - Weight frame t by how much θ changes the solver's prediction there:
     |∂s_B/∂θ| at nominal θ.
   - It's label-free and principled. It's what per-window fitting
     implicitly does.
   - Downsides:
     - It hard-codes relevance, so the model doesn't "understand" anything.
     - The weights depend on θ (chicken-and-egg; use nominal).
     - Less interpretable as a finding about the latent.
3. **Per-frame θ, then a confidence-weighted average** (`probe.mode='step'`).
   - Each frame proposes a θ and a confidence. Combine them like
     independent measurements.
   - This also gives the per-step mismatch detector for free (section 7 of
     OVERVIEW).
   - Downsides: more parameters; the confidence needs its own training
     signal.

**Recommendation:** implement (1). It answers your question directly (it's
an interpretability tool) and is likely a performance fix. Use (2) as a
baseline, and check whether learned attention rediscovers the equation's
sensitivity. If the learned attention correlates with |∂s/∂θ|, that's a
clean result: "the probe learns where physics is observable".

### 7b. Result (2026-11-19): the Path A target on Pendulum

- Pendulum is the friendliest case for the idea: torque actions, θ
  matters on every step, and Path A is good (5–9x better than
  persistence).
- It still fails, and more clearly than on PokeWorld:
  - probe 0.048 (posthoc) / 0.064 (physwm) vs 0.0063 for nominal θ
  - θ pushed to the bounds (up to 27% saturated)
  - 200 refinement steps from that init stay 10x worse than from nominal
- **Same rule, now with numbers:** Path A's error vs reality is 0.017;
  the whole θ effect is 0.008. Teacher error ≈ 2x the signal, and the
  teacher's θ-signal corr is ≈ 0. The probe learns to imitate Path A's
  mistakes.
- **Scaling hasn't helped so far:** PokeWorld Path A corr stayed at
  0.03–0.13 from 1024 to 4096 episodes; DINOv2 frozen at ~0.05.
- **Where the idea can still live:** a teacher whose error is well below
  the θ effect *and* whose predictions move with θ. That's the teacher
  gate (OVERVIEW §9, item 4). The dose-response run (item 2) tests whether
  shrinking the error is enough, or whether θ-blindness is the real block.
