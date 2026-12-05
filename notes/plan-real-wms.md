# Plan: test the principle on real world models (2026-11-20)

**Goal:** show that physical parameters θ can be extracted from the latent
of a real, pretrained world model, without θ labels. Hold the world model
fixed and compare DINO-WM vs LeWM. No PokeWorld.

## Tasks (real dm_control MuJoCo, per-episode physics)

- **Pendulum:** θ = pole mass (+ joint damping)
- **CartPole:** θ = cart mass, pole mass (+ slider damping)
- **Reacher:** θ = arm mass, hand mass (+ joint damping)

Settings:
- Masses scaled ×0.5–2 per episode, by setting `model.body_mass` and
  `body_inertia` directly.
  - The repo wrappers' density knobs are no-ops for the Pendulum pole and
    the CartPole pole, because the XML fixes `mass=`.
  - The Reacher arm density does work.
- Rendered by MuJoCo at 224 px, the same camera LeWM-Reacher was trained
  on.
- Frameskip 5. Smooth random (OU) actions.

## World models (the backbone stays fixed once trained)

1. **LeWM, pretrained:** `quentinll/lewm-reacher` (HF, 72 MB).
   - JEPA, ViT-tiny encoder trained from scratch on real dm_control
     Reacher, 3-frame history.
   - Used off-the-shelf first (no training).
   - Its dataset (24 GB) isn't needed.
2. **DINO-WM** (repo `prejepa`):
   - frozen DINOv2 encoder
   - predictor trained once per task on our varied-θ data, then frozen
3. **LeWM trained on our varied-θ data** per task (repo `lewm`), so it's a
   fair comparison with DINO-WM.

## Experiments, per task × world model

0. **Equation check (CPU, no learning).** The analytic solver vs MuJoCo:
   - copy baseline, default θ, true θ, best fit from 8 steps
   - whether θ is uniquely determined
   - This tells us how good the solver is on real MuJoCo.
1. **World model quality.** Decode the predicted latent to the state
   (small readout on the frozen latent) and compare with the copy
   baseline.
2. **Is θ in the latent?** θ readout score from:
   - the encoder latent (single frame)
   - the predictor's features over the history
3. **Does the world model's prediction follow θ?** The θ-tracking score,
   plus a context swap (give it another episode's history: does the
   prediction shift the right way?).
4. **The probe on the frozen world model, trained through the solver
   with no labels.** Target = real next state vs the world model's own
   prediction. This is the core test.
5. **Test-time refinement** (K solver steps from the probe's guess).
6. **Later:**
   - grounding (fine-tune the world model with the probe signal)
   - wrong physics (solver missing a term)
   - world-model data scaling

## Order

1. Now, CPU only (doesn't touch the other person's GPU job):
   - the data generator
   - MuJoCo-calibrated solvers
   - experiment 0
2. GPU, when free:
   - off-the-shelf LeWM-Reacher (experiments 1–4)
   - train DINO-WM and LeWM on each task
3. GPU: experiments 1–5 for all 3 tasks × 2–3 world models.

## Constraints

- /home has ~40 GB free. At 224 px, ~1000 episodes × 50 frames ≈ 7–8 GB
  per task (uint8).
- DINOv2 features are cached once per task, because the encoder is frozen.

## Status (2026-11-20 23:52 IST): built and launched

**Code** (`scripts/realwm/`):
- `dmc_physics.py`: differentiable copies of the 3 MuJoCo models. They
  replicate MuJoCo's integrators: Euler with implicit damping for
  Pendulum and Reacher, RK4 for CartPole.
  - Verified against real MuJoCo: with the true θ, the error is under 0.1%
    of the copy baseline.
  - θ effect (default θ error ÷ copy error): Pendulum ~5%, CartPole ~27%,
    Reacher ~32%.
  - Joint limits aren't modelled. Rows that hit them are flagged and
    masked; this is common on Reacher (~15–20% of rows).
- `gen_dmc.py`: real dm_control via the repo's swm wrappers.
  - Masses (and damping) are scaled ×0.5–2 per episode.
  - 224 px renders, gzip-compressed HDF5 (~20–30 KB per frame).
  - One row = one world-model step = 5 wrapper steps × 2 physics steps.
- `wm_models.py`: LeWM and DINO-WM from the repo modules, plus a loader
  for the HF LeWM checkpoint. Its ViT key names are remapped from
  transformers 4 to 5.
- `train_wm.py`: training without Lightning. Actions are z-scored with
  the dataset's stats.
- `extract.py`: frozen world model → per-frame pooled latents z and
  predicted latents ẑ (DINO: 4×4 grid × 384).
- `principle.py`: experiments E0–E5, plus a probe on raw context states
  as the "no world model" control.
- `summarize.py`: writes `runs/realwm/SUMMARY.txt`.

**Queue** (`runs/realwm_queue.sh`, tmux window `realwm`):
1. Data: 1000 episodes × 50 steps per task.
2. Lane A, DINO-WM: 10 epochs per task, then extract, then principle.
3. Lane B, LeWM:
   - the off-the-shelf pretrained Reacher model first
   - LeWM from scratch, 30 epochs, per task
   - then the pretrained Reacher model fine-tuned on our varied-mass data
     for 10 epochs
- Logs: `runs/logs/realwm/`. Results: `runs/realwm/*.json` and
  `SUMMARY.txt`.

**Caveat:** for the off-the-shelf LeWM, its original action normalisation
isn't known (it isn't in the checkpoint). We z-score with our own data,
which is a mild mismatch.

**Lane C** (`runs/realwm_extra.sh`, tmux window `realwm_extra`, launched
2026-11-21 00:15):
- As each `runs/realwm/<name>.json` appears, it reruns `principle.py`
  with seeds 1 and 2, writing to `runs/realwm/seeds/`.
- It only starts a job when ≥ 12 GB of GPU memory is free, so it can't
  push the training lanes out of memory.
- At the end it writes `runs/realwm/SUMMARY_seeds.txt`.

**First result:** the off-the-shelf pretrained LeWM-Reacher, evaluated
2026-11-21 00:04. Numbers are in `runs/realwm/lewmpre_reacher.json`.
- On our varied-mass data, Path A is 1.4x worse than the copy baseline.
- θ readout from the latent: R² ≈ 0. Path A's θ-tracking: corr 0.015.
- The probe through the equation (target = real next state) gets 0.19 vs
  0.30 for default θ (significant). With target = Path A it gets 0.61,
  2x worse than default.
- The no-world-model probe on raw states gets 0.065, better than the
  latent probe.
- Refinement from the probe beats refinement from default θ at
  K = 10/50/200.

## Status (2026-11-21 ~13:30 IST): v2 results in

- LeWM (all 5 models × 3 seeds) and DINO-WM Pendulum/CartPole are done.
- DINO-WM is done too (13:52): all 24 runs (8 world-model × task
  combinations × 3 seeds). Earlier attempts had hit an fp16 bug, then GPU
  memory.
- Results and findings: `notes/realwm-findings.md`.
