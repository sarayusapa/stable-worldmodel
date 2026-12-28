# Checklist for the Jan 6, 2027 deadline (updated 2026-12-28)

Details for each run: `notes/run-plan-jan.md`.
- `[x]` done, results on the Mac in `runs/`.
- `[ ]` still to do.

## Status (2026-12-28): Round 3 moves to a pod, driven from omen
- **Next step: `notes/HANDOFF-POD-R3.md`** (for a Claude session on omen: pull, check what omen
  finished, copy models/features/data to a rented pod, run the rest with `BG=1 SLOTS=10`, sync back).
- omen ran Round 3 from 2026-12-26 00:00 (laneA + laneB, then laneD / laneC via `runs/omen_r3_after.sh`).
  The Mac lost access ~Dec 26 (ZeroTier compromised), so those results are only on omen.
- Models, features and dm_control data exist only on omen (the Mac has result JSONs to Dec 22,
  pod results, PhysVid real-video features).

## Status (2026-12-22 16:20 IST)
- **Pod (A100 80 GB, Dec 22): all done, copied to the Mac, safe to stop.** 132 / 132 results in
  `runs/realwm/pod2`, 36 / 36 real-video results in `runs/bench/physvid_tc{,_rand}`, logs in
  `runs/logs_pod/pod2`, supvit checkpoints in `ckpt_pod/supvit_*`, real-video features in
  `feats/physvid_real/tc_*.pt`.
  - Lessons: one upload stream from the Mac was ~85 KB/s; 4 MB chunks, 24 at a time, checksum-checked,
    worked (`--partial` resumes corrupted ~30 chunks). On the pod, many jobs at once ran out of GPU
    memory: `run()` in `runs/pod_r.sh` now has GPU slots (4) and retries on CUDA OOM.
- **omen:** PLDM planning robustness. Out of range 9 / 9 and probe context 18 / 18 done (copied);
  θ-model seeds 1 / 2 done 6 / 6 (copied, Dec 22 21:04). omen has nothing of ours running.
  Real-video random split for LeWM / PLDM / Dreamer done (`runs/bench/omen/physvid_tc_rand`).
- [x] omen DINO-WM θ fix 9 / 9 (Dec 22 06:41).
- **Lesson:** two Dreamer trainings at once run out of GPU memory next to the
  Ora sglang server (17 GB). Run one at a time (`runs/omen_dreamer_seq.sh`).
- **Copied to the Mac:** every result JSON, the omen logs (`runs/logs_omen/`),
  and the Dreamer training curves (`ckpt_omen/dreamer_*/meta.json`).

## Results we have
### Before this round (everything in the current paper draft)
- [x] Main probe, 3 seeds (`runs/realwm/ctrl2`): LeWM, DINO-WM, pixels
  16/32, untrained LeWM, scrambled time.
- [x] PLDM, autoencoder, V-JEPA 2 L/H/G, 3 seeds (`runs/realwm/pod`).
- [x] V-JEPA scrambled time, 1 seed (missing: G Pendulum).
- [x] LeWM controls (`ctrl2`): dummy θ, passive vs pushed, context 1/2/4/8
  (also DINO-WM), pixel noise, dropped frames, θ out of range, unmodelled
  friction / lag / gear, data scale.
- [x] Identifiability vs Cramér-Rao (numbers in `make_figs.py`).
- [x] Predictions ignore θ, E3 / E3b (`runs/realwm/v2`–`v5`): LeWM, DINO-WM.
- [x] θ-conditioning fix on LeWM, 3 × 3 (`runs/realwm/tc`).
- [x] PhysVid friction / elasticity, real friction video (`runs/bench/`).

### New this round (Dec 19–20, omen)
- [x] **R1 use tests** (`runs/realwm/use`, v2 script), 3 tasks × 3 seeds:
  LeWM, DINO-WM, PLDM.
  - Attribution (θ explains the predictor's error, shuffled θ ≈ 0): LeWM
    Pendulum 19%, CartPole 24%, Reacher 7%.
  - Steering: Pendulum keeps 7–10% of a push along θ; CartPole / Reacher
    30–48%.
  - **Erasure: drop from the paper.** Erasing θ also erases a state variable
    (Pendulum R² 1.00 → 0.51, CartPole 1.00 → 0.38).
  - **Availability heads: weak, don't headline.** Use the existing context
    k=2 probe result instead (27–40% of default error removed).
  - Old (broken) v1 results kept in `runs/realwm/use_v1`; don't use them.
- [x] **R8 θ-conditioning on PLDM** (`runs/realwm/tc_pldm`), 3 × 3. 5-step
  error vs original, probe θ / true θ: CartPole 0.56 / 0.44, Reacher
  0.68 / 0.19, Pendulum 0.95 / 0.25 (weak).
- [x] **R4 fan data** (`runs/realwm/fan/lewm_{pendulum,cartpole}.npz`) and
  saved θ-conditioned LeWM (`runs/realwm/tc_save`; checkpoints on omen
  `ckpt/realwm/tc_lewm_*`).
- [x] **R7 probe width** (`runs/realwm/width`): LeWM 50–66% at every width
  16–4096; untrained ≈ 0 even at 4096.
- [x] **LeWM no-predictor reference** (`runs/realwm/layers`), 3 × 3.
- [x] **R6a Dreamer, 30k steps** (`runs/realwm/dreamer`), 3 × 3. Probe
  trained / untrained / scrambled:
  - Pendulum 77.5 / 13 / −8.
  - CartPole 83 / 30 / 14.
  - Reacher 74 / 45 / 14 (untrained is high: report the gain).
  - Attribution: θ explains Pendulum 10%, CartPole 7%, Reacher 0% of error.
  - 15k-step version kept in `runs/realwm/dreamer_15k` (not for the paper).

- [x] **Planning through the world model** (`scripts/realwm/wm_plan.py`,
  `runs/realwm/wmplan`, 3 tasks × 3 seeds, 100 episodes each; θ-conditioned
  models from seed 0). Success, re-plan every step, frozen / no-θ fine-tune /
  probe θ / true θ:
  - Pendulum 0.28 / 0.25 / 0.33 / 0.34.
  - CartPole 0.74 / 0.73 / 0.92 / 0.94.
  - Reacher 0.63 / 0.67 / 0.85 / 0.86.
  - Probe θ beats frozen in all 18 task × seed × mode cases (smallest +0.01).
- [x] **Planning, θ-model trained with seeds 1 / 2** (`wmplan_tcseeds`).
  Same picture as seed 0. Re-plan success, frozen / probe θ / true θ:
  - CartPole 0.69–0.78 / 0.91–0.92 / 0.95–0.97.
  - Reacher 0.63–0.64 / 0.85–0.88 / 0.89–0.90.
  - Pendulum 0.26–0.31 / 0.31–0.35 / 0.32–0.36 (gain not significant).
- [x] **Planning, θ out of the training range** (`wmplan_ood`, 3 × 3).
  Frozen drops a lot, and the probe gain grows. Re-plan, frozen / probe θ / true θ:
  - CartPole 0.36–0.48 / 0.69–0.71 / 0.82–0.91 (gain +0.21 to +0.35).
  - Reacher 0.21–0.24 / 0.30–0.46 / 0.56–0.68 (gain significant in 2 / 3 seeds).
  - Pendulum 0.19–0.22 / 0.23–0.27 / 0.26–0.35 (not significant).
  - Gap to true θ is larger out of range: the probe extrapolates only partly.
- [x] **Planning, probe context** (`wmplan_ctx`, 3 × 3). Re-plan success, probe θ:
  - CartPole: context 2 0.83–0.90, 4 0.86–0.96, 8 0.91–0.93.
  - Reacher: context 2 0.73–0.78, 4 0.81–0.86, 8 0.82–0.87.
  - Pendulum: 0.30–0.35 at every context.
- [x] **PLDM planning** (`wmplan_pldm`, 3 × 3). Re-plan success, frozen /
  no-θ / probe θ / true θ:
  - CartPole 0.67–0.74 / 0.67–0.72 / 0.92–0.93 / 0.93–0.94 (gain +0.19 to +0.25).
  - Reacher 0.55–0.61 / 0.52–0.62 / 0.69–0.75 / 0.74–0.83 (gain +0.13 to +0.16).
  - Pendulum 0.26–0.28 / 0.20–0.26 / 0.30–0.34 / 0.29–0.33 (+0.03 to +0.06).
  - Probe gain significant in 8 / 9. Same picture as LeWM.
- [x] **PLDM probe context** (`pldm_ctx`, 3 × 3). % of default error
  removed from 1 / 2 / 4 transitions:
  - Pendulum 4–7 / 16–17 / 33–34.
  - CartPole 1–4 / 15–17 / 32–34.
  - Reacher 14–15 / 31 / 38–40.
  - Like LeWM: θ is available to a predictor-sized window (k=2).
- [x] **DINO-WM θ fix** (`tc_dinowm`, 3 × 3), the third architecture
  (patch tokens). 5-step error vs the original model, no θ / probe θ / true θ:
  - CartPole 0.89–0.96 / 0.74–0.79 / 0.72–0.78.
  - Pendulum 0.84–0.87 / 0.69–0.76 / 0.35–0.51.
  - Reacher 0.97–1.00 / 0.76–0.78 / 0.63–0.67.
  - Probe θ beats the no-θ fine-tune in 9 / 9; θ from another episode
    hurts in 9 / 9 (the predictor uses it). Probe R² of log θ only
    0.21–0.37, yet it still helps.
- [x] **PLDM planning robustness** (`wmplan_pldm_ood`, `wmplan_pldm_ctx`), matches LeWM:
  - θ out of range, re-plan success frozen / no θ / probe θ / true θ: CartPole 0.37–0.49 /
    0.42–0.47 / 0.64–0.67 / 0.75–0.82; Reacher 0.14–0.19 / 0.19–0.26 / 0.32–0.39 / 0.45–0.52;
    Pendulum 0.15–0.20 / 0.15–0.18 / 0.21–0.26 / 0.25–0.33. Probe > frozen significant 8 / 9.
  - Probe context 2 / 4 (8 = main 0.92–0.93 / 0.69–0.75 / 0.30–0.34): CartPole 0.84–0.93 /
    0.90–0.94, Reacher 0.60–0.66 / 0.64–0.72, Pendulum 0.29–0.35 at both.
  - θ-model seeds 1 / 2 (`wmplan_pldm_tcseeds`), re-plan success frozen / no θ / probe θ / true θ:
    CartPole 0.67–0.70 / 0.69–0.73 / 0.92 / 0.93–0.94; Reacher 0.55–0.61 / 0.54–0.61 / 0.72–0.73 /
    0.74–0.83; Pendulum 0.26–0.28 / 0.21–0.22 / 0.29–0.33 / 0.29–0.34. Same picture as seed 0.
- [x] **V-JEPA 2-L θ fix** (`pod2/tc_vjepa2_l_*`, 3 × 3), 4th architecture (frozen big video
  encoder). 5-step error vs original, no θ / probe θ / true θ:
  - CartPole 0.99–1.06 / 0.84–0.91 / 0.82–0.89.
  - Reacher 0.98–1.01 / 0.84–0.85 / 0.79–0.80.
  - Pendulum 0.94–1.00 / 0.89–0.94 / 0.70–0.80.
  - Probe θ beats no-θ in 8 / 9; θ from another episode hurts in 9 / 9.
- [x] **V-JEPA L/H/G use tests + context 2** (`pod2/use_*`, `pod2/ctx2_*`). Weaker "unused" evidence
  than the trained-from-scratch models:
  - Attribution θ-gain ≈ 0–0.01 (shuffled ≈ 0); LeWM was 7–24%.
  - Context 2, % of default error removed: Pendulum 1–6, CartPole 4–9, Reacher 28–31
    (LeWM / PLDM: 15–40). Frame V-JEPA as "frozen encoder: θ less available, fix still helps".
- [x] **Layer-wise V-JEPA 2-L** (`pod2/layer_*`, 6 layers × 3 × 3). % removed rises with depth, no
  mid-depth peak: CartPole 5 → 10–11 (L4 → L20/24), Pendulum 2 → 6, Reacher 32 → 37. Contrast with
  the mid-depth Physics Emergence Zone (Joseph et al.) for kinematics.
- [x] **Supervised ViT-B** (`pod2/supvit_*`): probe removes 29–30% (Pendulum, CartPole), 52%
  (Reacher); scrambled time −19 / 4 / 7%. Readable, and from the dynamics.
- [x] **Real video: θ fix on PhysVid friction** (`scripts/bench/physvid_tc.py`,
  `runs/bench/physvid_tc` = author split, `_rand` = random 50/50 clip split; v1/v2 kept, not used).
  Frozen encoder → 8 steps (frames 0–63) → small predictor ± probe θ (from steps 0–2 only).
  - The probe reads friction well: agreement with tracked k, corr 0.91–0.97 (random split) for
    V-JEPA L/H/G, DINOv2, supvit, pixels.
  - **θ does not reliably help the predictor.** Random split: V-JEPA-L −7.5% / −0.1% / −2.8%,
    H and G within ±10% both ways, DINOv2 / supvit mostly worse. Author split (test = unseen
    objects; train is one object family): predictors only beat copy-last for V-JEPA, θ mixed.
  - Reading: on real clips the predictor's own context (object already slowing, surface visible)
    carries friction. Report as a limit, not a result. LeWM / PLDM / Dreamer encoders (sim-only):
    random split, probe agrees with tracking 0.90–0.94, θ helps in 1 / 3 seeds each (same null).
- [x] **Steering vs random direction** (`use_v3`). Push the history along θ,
  or along a random direction of the same size (20 draws). Share of the
  push the next prediction carries, θ vs random:
  - LeWM: CartPole 0.40–0.52 vs 0.25–0.27; Reacher 0.28–0.33 vs 0.19–0.21;
    Pendulum 0.06–0.10 vs 0.01–0.02. θ above random by ~1–2.5 sd.
  - PLDM: CartPole 0.22–0.26 vs 0.12–0.13; Reacher 0.18–0.26 vs 0.09–0.10;
    Pendulum 0.03–0.04 vs 0.00–0.01. θ above random by ~2–5 sd.
  - **Change in the paper:** the old "30–48% carried" is partly generic
    (random pushes carry 20–27% on LeWM). Report θ minus random.
- [x] Dreamer context length 1/2/4 (`runs/realwm/dreamer/*_ctx*`): 72–74%
  removed already from 1 transition (LeWM: 14–26%).
- [x] Real-video forecast (`scripts/bench/physvid_forecast.py`): tried on the
  existing features, **dropped**. Even the full-track ceiling loses to one
  average k; the constant-slowdown equation is too crude for real sliding.

## Dreamer vs the other models (cross-check)
- [x] Main probe, untrained, scrambled time, dummy θ (inside the probe
  JSONs).
- [x] Use test: availability + attribution.
- [x] Context length 1/2/4.
- Not done, and not needed (say so in the paper if asked):
  - Steering / erasure: need our own predictor code path; erasure is dropped
    anyway.
  - θ-conditioning fix: shown on LeWM + PLDM; Dreamer is a different code
    base. Optional.
  - E3 / E3b (predictions ignore θ): LeWM and DINO-WM only. Attribution now
    covers the same question for all models.
  - Pixel noise, dropped frames, OOD θ, unmodelled physics, data scale:
    LeWM only by design (robustness of the probe, not of the model).

## Narrative and experiment matrix (2026-12-21)
**Story:** world models learn physical parameters they do not use; their own
label-free probe can hand θ to the predictor, which makes them predict and
plan better.
1. **Readable.** θ is readable, without labels, from every learned world
   model; not from untrained, scrambled-time or pixel baselines. Holds under
   the robustness controls, at any probe width, and on real video (friction,
   AUC 0.93). Layer-wise V-JEPA vs the Physics Emergence Zone (Joseph et al.
   ICML 2026): kinematics appear mid-depth; do hidden parameters?
2. **Unused.** The predictor's errors still depend on θ (attribution) on
   Pendulum / CartPole for every model; θ is inside the predictor's window
   (context k=2); a push along θ vanishes, unlike a random push (steering +
   random control). Reacher is the positive control (θ used).
3. **Fix.** Condition the predictor on its own probe's θ: lower prediction
   error (LeWM, PLDM, V-JEPA 2-L on the pod) and higher planning success
   (LeWM, PLDM), also for θ outside the training range and from few frames.

**Matrix** (x done, r running/queued, p pod, - not planned):
- LeWM: readable x, k=2 x, width x, attribution x, steering+random x,
  fix x, planning x (+OOD x, ctx x, seeds x), fan x.
- PLDM: readable x, k=2 x, attribution x, steering+random x, fix x,
  planning x.
- DINO-WM: readable x, k=2 x, attribution x, steering - (patch latents),
  fix x.
- Dreamer: readable x, k=2 x, attribution x, steering -, fix -.
- V-JEPA 2 L/H/G: readable x, k=2 x, attribution x, fix x (L only),
  layer-wise x (L).
- Supervised ViT: readable x, attribution x.
- Baselines (AE, pixels, untrained, scrambled): readable x.
- Real video: readable x; forecast dropped; θ-fix on real video tried, no reliable gain (limit).

**Related work to add** (abstracts read; check full PDFs before citing):
- Joseph et al., "Interpreting Physics in Video World Models", ICML 2026
  (PMLR v306): layer-wise probing of video encoders, Physics Emergence Zone.
- Esmati et al., "The Invisible Hand of Physics: When Video Diffusion Models
  Know More Than They Show", arXiv 2606.05328 (in refs.bib, not cited yet).
- Alam, "Causal Physics Steering in Video World Models via Concept
  Activation Vectors", arXiv 2605.24322, CVPR 2026 workshop.
- Liu & Sun, "mINT", Hedra blog, Nov 18 2026 (concurrent; random-head
  controls inspired our random-direction steering control).

## What to scale to all world models (plan, 2026-12-21)
The rule: scale a test to every model only if it carries a paper claim.
Keep the rest on LeWM (+ one second model) and say so.

**Scale to every model (claims 1 and 2):**
- Probe readable vs untrained / scrambled: done for all except supvit (pod).
- Use test, attribution (θ explains the predictor's error): done for LeWM,
  PLDM, DINO-WM, Dreamer. Pod adds V-JEPA L/H/G and supvit. After that the
  table is complete; this is the main "unused" evidence across models.
- Context k=2 availability: LeWM, DINO-WM, Dreamer done. V-JEPA: optional
  (probes only, cheap if the pod re-extracts anyway; add `--ctx 2` probes to
  laneV).

**Scale to a third architecture (claim 3, the fix), worth it if time:**
- θ-conditioning fix: LeWM + PLDM now (same predictor family). A different
  family would make the fix general:
  - V-JEPA 2-L (pod): frozen big encoder + our predictor. Needs `ThetaWM`
    generalised to the patch-token predictor (θ added to the action
    embedding, ~1 h code) and the full latents (re-encode on the pod).
  - DINO-WM (omen, DINOv2 is not JEPA): same code change; needs full patch
    latents (~10 GB per task), not the pooled feats. ~3–4 h code + runs.
  - Pick ONE. V-JEPA 2-L is the stronger story (big pretrained video
    model); DINO-WM is cheaper and can run on omen.

**Keep at LeWM + PLDM (claim 3 applied: planning):**
- Planning through the world model, OOD θ, context length, seeds. Planning
  with patch-token models costs ~100× more per CEM step, and two models
  with the same result is enough for a workshop paper.

**Don't scale:**
- Erasure (confounded), real-video forecast (equation too crude), Dreamer
  θ-conditioning (different code base), robustness controls (probe
  robustness, LeWM only by design), width sweep (one model answers it).

**Order:** finish omen A–D → pod (P-A, P-B, R6b, + V-JEPA 2-L fix if
coded in time) → figures → paper.

## Pod runs (Dec 22): all done
- [x] P-A V-JEPA use tests + context 2 (8 models), P-B layer-wise V-JEPA 2-L (54 probes), R6b
  supervised ViT (train, probes, scrambled, use tests), V-JEPA 2-L θ fix (3 × 3), real-video θ fix.
- Scripts: `runs/pod_par.sh` (parallel lanes), `runs/pod_r.sh` (functions + GPU slots / OOM retry),
  `runs/pod_rescue.sh`, `runs/pod_layerfinal*.sh`, `runs/pod_pvtc.sh`, `runs/pvtc_rand.sh`.

## Figures
- [x] **Result figures from runs/** (`paper/figures/results/make_results.py` -> `res_*.pdf/png`;
  re-run after omen finishes; palette validated: frozen = grey outline, no θ #3B6FB6,
  probe θ #2E9E44, true θ #8A4FB0; context length = one-hue ramp):
  - `res_readable`: % removed per model vs scrambled time / untrained / pixels.
  - `res_ctx`: % removed from 1 / 2 / 4 / 8 steps, 7 models.
  - `res_steer`: push along θ vs random direction (LeWM, PLDM).
  - `res_fix`: 5-step error ÷ original, 4 architectures × 3 tasks.
  - `res_plan`: planning success in range / out of range / probe context (LeWM, PLDM;
    PLDM out-of-range and context fill in when omen finishes).
  - `res_layers`: V-JEPA 2-L layer-wise (encoder only, no predictor term: lower than the
    main V-JEPA number by design; say so in the caption).
  - `res_attr`: % of the predictor's error explained by θ vs shuffled θ, 8 models.
    **Wording fix for the paper:** strong only for LeWM (Pendulum 19, CartPole 24, Reacher 7%),
    Dreamer (10 / 7 / 0) and PLDM CartPole (16); ≈ 0 for DINO-WM, V-JEPA, supvit. Do not write
    "for every model": claim "unused" where attribution shows it, use context + fix for the rest.
  - `res_fan`: Pendulum is the clean panel (truth splits with damping, frozen flat, +θ tracks);
    CartPole is spiky (pole falls) -> appendix.
  - `res_width`: trained 50–66% at every width 16–4096, untrained ≤ 4%.
  - `res_realvideo`: probe agrees with tracked k at 0.91–0.96 for all 9 encoders; effect of θ on
    real-video prediction scattered around 0 (one DINOv2 seed +73%, off-scale, labelled).
- [ ] Dreamer training curves (optional appendix).
- [ ] Concept figures (TikZ / catalog): teaser + probe already in the paper; pick the rest from
  `paper/figure_catalog/catalog.pdf`.
- [ ] R3: θ effect size vs the oracle gain (numbers exist; write up).

## Known gaps (decided)
- [ ] V-JEPA 2-G Pendulum: no scrambled-time control, checkpoint lost.
  Leave out and say so.

## Paper work (no runs)
- [ ] Rewording: "Learning the dynamics fills the bottom; even then the top
  does not read it" (abstract, intro, conclusion).
- [ ] Scope "unused" to the evidence; Reacher as the positive control (now
  holds on LeWM, PLDM and Dreamer).
- [ ] `sec:res-use`: observation → use tests (attribution, steering,
  context k=2) → fix (LeWM + PLDM). Mention erasure only as tried and
  confounded, or leave it out.
- [ ] Figures: 6A dumbbell (+ PLDM, Dreamer, supvit), 5C identifiability
  (fix labels), 1A towers as teaser left panel, real 4B fan.
- [ ] Related work: probing vs use (Ravichander et al., amnesic probing,
  LEACE), Othello-GPT, mINT (concurrent), Dreamer (Hafner et al.).
- [ ] Verify every citation: `lewm2026`, `wmlearn2026rl`, mINT, new ones.
- [ ] Affiliation and email.
- [ ] Writing-rules pass (`paper/README.md`), 9-page check.
- [ ] Commit (when asked).

## Paper rewrite (Dec 22 evening)
- [x] `results.tex` rewritten around the 3 claims with `res_*` figures: readable (fig), what puts θ in
  (Dreamer, supvit, layer-wise vs Joseph et al., cited from the PMLR version, Dec 22), benchmark + real video, unused
  (E3 observation, attribution scoped to end-to-end models, context k=2, steering vs random),
  fix on 4 architectures (35 / 36 beat no-θ, 36 / 36 use θ), planning (LeWM + PLDM, OOD, context,
  seeds), real-video fix as a limit.
- [x] `method.tex`: patch-token conditioning, use tests, planning through the world model.
- [x] `experimental_setup.tex`: supervised ViT-B (+ dosovitskiy2021vit bib), Dreamer.
- [x] `sections/appendix.tex`: width, layers, context, steering + fan, real video, Physion++.
- [ ] **Length: main text ends on page 10, limit 9.** Candidates: tab:main to appendix,
  shorter PhysVid-with-labels paragraph, trim intro / related work.
- [ ] Abstract, intro, limitations, conclusion still tell the old story (one encoder for real video,
  "two- to threefold" only on LeWM). Rewrite next.

## Round 3 (decided Dec 25, do all; specs in `notes/run-plan-jan.md`, "Round 3")
- Code (Dec 25, written on the Mac, not yet tested; omen unreachable from the Mac at the time):
  `scripts/realwm/r9_where.py`, `r10_cf.py`, `r11_switch.py`, `r12_hier.py`, `r13_aux.py` (R13 + R14),
  `r15_active.py`, `r16_flag.py`, `pusht_slide.py` + `PushTSlideSolver` in `dmc_physics.py`;
  `wm_plan.py --replan-every`, `--switch` (variants probe_stale / probe), loads partial tc dirs.
  Queue: `runs/omen_round3.sh smoke|laneA|laneB|laneC|laneD` (2 GPU slots, OOM retry, skips done).
  Mac -> omen mirror: `runs/sync_to_omen.sh` (no deletes, keeps newer omen files, backs up replaced ones).
- [ ] R9 where θ is lost: predictor layers + rollout steps 1/2/4/8 (LeWM, PLDM).
- [ ] R10 counterfactual imagination, quantified (θ ×0.5 / ×2 vs MuJoCo).
- [ ] R11 mid-episode θ change: detection time, prediction, planning after the switch.
- [ ] R12 hierarchical long-horizon planning (world model waypoints + θ / solver executor),
  oracle-swap grid, per-level metrics, failure labels; plus flat re-plan interval sweep 1/5/10/25.
- [ ] R13 persistence loss (LeWM, + PLDM if time), matched control, weight sweep.
- [ ] R14 utilisation loss, matched control, decoder-frozen check.
- [ ] R15 active identification (probing actions from the Cramér-Rao bound).
- [ ] R16 unfamiliar-physics flag (AUROC, in vs out of range).
- [ ] R17 PushT-Slide (stretch).
- [ ] Paper: claim 3 section "what θ is good for"; final pass from Jan 2.

## Pod 3 (Dec 28 01:30–07:30 IST, A100, no omen): Round 3 seed-0 results
Results in `runs/pod3/realwm/` (logs `runs/logs_pod/pod3/`), summary: `python3 runs/pod3_summary.py`.
Scheduler `runs/pod3_sched.py` + job list `runs/pod3_jobs.py` (priority DAG; MPS needed for GPU sharing).
- Models: PLDM = paper checkpoints (θ fix reproduces: Pendulum 1-step 0.2934 vs 0.2932). LeWM retrained with the
  original recipe (final loss 0.26311 vs 0.26306; θ fix probe 0.0371 vs 0.0374), saved to `ckpt_pod3/`, `feats/pod3/`.
- PushT-Slide: solver bug fixed (state must be the block's centre of gravity, not `body.position`); now exact
  (median 2e-6). Data generated; models not trained in time.
- θ fix (5-step rel. error, no-θ = 1): LeWM probe 0.37–0.61, PLDM 0.56–0.93; control 0.94–1.21.
- R9: θ peaks in the middle predictor blocks (36–61% removed) and drops at the output (10–36%); in imagined
  rollouts it decays within 2–8 steps (Pendulum negative by k=2).
- R10: counterfactual direction (cosine) frozen 0.16–0.48 -> probe 0.49–0.93 (oracle 0.56–0.96); same at x0.25/x4.
- R11: after a switch, re-reading θ halves 5-step error vs stale θ (e.g. LeWM Pendulum 0.17 vs 0.36);
  planning after the switch: probe beats frozen by +0.04 to +0.26 (PLDM Reacher +0.26*).
- R16: out-of-range θ flagged, episode AUROC 0.90–0.97 (probe residual), also V-JEPA-L 0.97. Unmodelled physics:
  actuator lag flagged (0.87–0.99); dry friction and gear NOT (0.48–0.73): the probe absorbs them into θ
  (friction episodes: probe still removes 46–59% of default error).
- Planning (retrained LeWM): CartPole +0.21*, Reacher +0.10, Pendulum +0.04*; out of range: CartPole +0.30*,
  Reacher +0.22*, PLDM Reacher +0.19*; 2-step context keeps most of the gain.
- R12: Pendulum saturated (all ~0.97). Reacher: θ matters at the low level: wm+default 0.93 vs wm+probe 1.00*
  (line high level 0.83 vs 0.97). CartPole runs did not finish (partial success lines in the job logs:
  wm+default 0.73–0.75). Harder variant (`_ol`: re-plan every 5, tolerance x0.5) queued, not reached.
- R13/R14: aux losses do NOT help: 5-step error 1.05–1.69x the original (vs 1.08–1.25x for matched extra
  training); imagined-rollout θ R² stays negative. Supports conditioning over auxiliary losses.
- Later the same morning (two pods, stopped 09:30 IST): PushT-Slide done for both models x3 seeds but NULL
  (oracle θ x1.06–1.15, probe worse than default; see HANDOFF-POD4). R15: random probing already
  identifies θ well (fit R² ~1 on Pendulum/CartPole mass); designed probing results in r15_active.
  R13 planning: persistence-loss models plan much worse (PLDM CartPole 0.77 -> 0.26). Many seed-1/2
  cheap runs done. V-JEPA-L: probe 23% removed (Pendulum), out-of-range flag AUROC 0.97.
- **Remaining 448 jobs and how to finish them on a fresh pod: `notes/HANDOFF-POD4.md`.**
