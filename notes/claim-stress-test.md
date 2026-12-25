# One claim, stress-tested (2026-11-23)

**The claim:** a world model trained on video carries the scene's physical
parameters θ (mass, damping, friction) in its latent. A probe can recover
them, with no θ labels, by asking which θ makes the physics equation
reproduce the observed motion.

Each test below answers one question a reviewer could ask. ✓ = done,
◐ = partly, ☐ = to do. Results so far: `notes/realwm-findings.md`.

## A. Is it really physics, not a shortcut?
1. ✓ **Other-episode shuffle.** Give each window another episode's θ.
   The probe's gain disappears.
2. ✓ **A single frame has no θ** (E2 single-frame R² ≈ 0). Masses don't
   change how anything looks, so θ must come from motion.
3. ✓ **No-motion / scrambled-time control.** Done: gain disappears (small Reacher leak, 17%). Shuffle frame order or
   actions within an episode; the probe should fail. Proves it reads
   cause and effect, not the visual style of the episode.
4. ◐ **Episode-recognition shortcut.** Covered indirectly: test episodes are unseen, other-episode context kills the gain, more data closes the gap (E9). Can a classifier tell which
   episode a single latent comes from? Pairs with the v5 overfitting
   result: does more data close the gap?
5. ✓ **Untrained-encoder control.** Done: untrained = no gain; raw pixels = a third to half of LeWM's gain. The same probe on a random-init ViT
   and on raw downsampled pixels. If these also work, the result is about
   the probe, not about what the world model learned. **The most
   important missing control.**
6. ✓ **Dummy parameter.** Done: fixed gravity / arm length recovered as ~1, no invented variation. Add a θ the dynamics ignore (or rely on Reacher
   arm mass, which is barely identifiable). The probe must stay at
   default and must not invent a value.
7. ✓ **Extraction follows identifiability.** Done (E11): Spearman −0.75 (LeWM), −0.91 (true states). Parameters that motion
   reveals well (low CRLB) should be extracted best. We have CRLB and R²
   per parameter; they need correlating.

## B. Does it survive an imperfect equation? (real life)
8. ✓ **Unmodelled effects in the data:** Done (friction, delay): the probe always beats default. nonlinear friction, motor lag,
   backlash, sensor noise.
9. ✓ **Missing term:** Done via motor delay. the solver lacks a physical effect that varies.
10. ✓ **An unmodelled varying parameter:** Done (motor strength): the probe beats the true θ by absorbing it. reality varies something the
    solver can't express.

## C. Does it hold across regimes?
11. ✓ **θ outside the training range** Done: error about halves vs default; extrapolation is partial. (train ×0.5–2, test ×0.25 or ×4).
12. ✓ **Context length** Done: smooth; even 1 step beats default. 1 / 2 / 4 / 8 / 16 steps.
13. ✓ **Excitation:** Done: passive scale R² ≈ 0 (as physics predicts), ratios 0.77–0.95. no actions (passive) vs random pushes. Physics
    predicts mass is invisible without forces, so the probe must fail
    passively. A positive control for the physics reading.
14. ☐ **Visual nuisance:** changed lighting, textures or camera at test
    time.
15. ✓ **Noisy or dropped frames.** Done: still beats default, but noise is costly (weak spot).
16. ✓ **Data scale:** Done with a frozen world model: test error keeps falling and the gap closes. 1k → 5k → 10k episodes (also the overfitting test).

## D. Which world models?
17. ✓ LeWM (task-trained), DINO-WM (frozen generic encoder), off-the-shelf
    LeWM-Reacher, fine-tuned LeWM.
18. ✓ **Bigger / pretrained:** Done (E12): V-JEPA 2 L / H / G all about equal and below LeWM. Scale doesn't help.
19. ◐ **World model trained with fixed vs varied θ:** off-the-shelf
    LeWM-Reacher was trained on fixed physics and still carries θ (0.100).
    Test cleanly per task.

## E. Which physics?
20. ✓ Free multi-body dynamics with actuation (Pendulum, CartPole,
    Reacher).
21. ✓ **Contacts and friction:** Done on PhysVid (B2, B5): sliding friction and bounce contact (spring-damper).
22. ✓ **Real video with measured properties:** Done for friction (B4): label-free AUC 0.93. (Physics 101, or own
    ramp/spring videos). PhysVid / Physion++ / Physics 101 data partly
    downloaded (`notes/bench-data.md`).

## F. Is it useful, and how much supervision does it need?
23. ✓ **Prediction on real physics** beats default θ everywhere (v3).
24. ✓ **State-free training** (v6): keeps 78–99% of the gain.
25. ✓ **Direct per-episode fitting on decoded states.** Done: direct fit matches or beats the state-free probe. The fair
    system-identification baseline for the state-free setting.
26. ✓ **Planning / control** Done: probe beats default (open loop +0.11 to +0.46 success). with probe θ vs default θ, measured by
    success rate (all 3 reviewers asked for this).
27. ✓ **Multi-step rollouts** Done: a 2.3–3.3× advantage over 7 steps. (currently one step ahead).

## G. Claim B (grounding), tested separately
- ✓ **Does fine-tuning the world model with the physics path make its
  predictions follow θ** where they don't (Pendulum, CartPole)?
  - `scripts/realwm/ground_wm.py`, three modes:
    - **control:** same heads, no gradient into the latent
    - **pathA:** the submitted method
    - **data:** strongest version
  - Evaluated with the same pipeline as the frozen models.
- **Prediction:** pathA ≈ control, because a target that ignores θ gives
  no reason to encode θ. Data grounding may help the latent but not the
  predictor.
- **Result (2026-11-23, 1 fine-tune seed, all 9 runs):** grounding does
  not make the predictor follow θ. Any change in θ-tracking also appears
  in the control, so it comes from extra training.
  - θ-tracking (frozen → control / pathA / data):
    - Pendulum: −0.01 → 0.12 / 0.12 / 0.12
    - CartPole: 0.03 → 0.05 / 0.05 / 0.04
    - Reacher: 0.68 → 0.76 / 0.76 / 0.76
  - Probe error (frozen → control / pathA / data):
    - Pendulum: 0.018 → 0.019 / 0.019 / 0.018 (no change)
    - CartPole: 0.060 → 0.059 / 0.059 / 0.056 (data slightly better)
    - Reacher: 0.108 → 0.103 / 0.096 / 0.093
  - The only hint of an effect: on Reacher, grounding makes θ slightly
    easier to read from the latent (0.103 → 0.093). This is one seed. The
    probe's own seed spread is ±0.002, but the fine-tune's spread is
    unknown, so it needs 2 more fine-tune seeds before it counts.
  - Prediction quality (÷ copy):
    - CartPole got worse in all fine-tunes, 0.25 → 0.34–0.36.
    - Pendulum and Reacher unchanged or slightly better.
  - **Verdict:** claim B (the submitted method) fails as a way to put
    physics into the predictor. Keep the paper on claim A.

## New tests added (Dec 11–12)
28. ✓ **No-dynamics encoder** (autoencoder) and **another objective**
    (PLDM): prediction training is what puts θ in (E12).
29. ✓ **Recognised benchmarks:** PhysVid with labels and label-free;
    Physion++ (B1–B3).
30. ✓ **Equation choice without labels:** spring-damper contact selected
    by held-out motion error (B5).
31. ✓ **Make the predictor use θ:** θ-conditioned predictor, 2–3× lower
    5-step error (E13).

## Status and what's left (2026-12-12)
- Done: 1–3, 5–13, 15–18, 20–31, G. Partly done: 4.
- Left (optional):
  - 14 (visual nuisance)
  - 19 (world model trained with fixed vs varied θ)
  - real video beyond friction
