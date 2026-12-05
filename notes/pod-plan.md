# Pod plan (2026-11-26)

Goal: run every V-JEPA job, plus the benchmark data and evals, on one rented
pod. omen keeps the small LeWM/DINO jobs. Nothing heavy runs on the Mac.

## Hardware to rent
- **GPU:**
  - Recommended: 1× H100 80 GB (or A100 80 GB).
  - Works, but slower and with smaller batches: L40S / A6000 48 GB.
  - Avoid 24 GB cards: the V-JEPA 2 ViT-g encoder (1B params) plus
    training the action-conditioned predictor (300M) is too tight.
- **vCPU:** 16 minimum, 32 preferred (video decoding for benchmark clips).
- **RAM:** 128 GB. A single task's frames are 7.7 GB raw; loading several
  at once plus video decode workers needs headroom.
- **Disk:** 500 GB persistent volume. 1 TB if we also want the PhysVid
  training sets (107 GB) and all of comma2k19 (97 GB).
- **Budget:** ~60–80 H100-hours over ~3–4 days of wall time.

## Disk budget (~380 GB at 500 GB)
- dm_control data and variants (copied from omen): ~25 GB
- LeWM / DINO-WM checkpoints: ~5 GB
- V-JEPA 2 weights (ViT-L, ViT-H, ViT-g, AC): ~15 GB
- Benchmarks:
  - PhysVid test splits + real sets: 19 GB
  - Physion++: 37 GB
  - Physics 101: 5 GB
  - IntPhys 2: 2 GB
  - CLEVRER: 19 GB
  - ComPhy: ~10 GB
  - comma2k19, 2 chunks: 19 GB
  - Physics-IQ: 14 GB
- Extracted features: ~60 GB
- New V-JEPA-AC checkpoints: ~30 GB
- Scratch: ~120 GB

## What runs on the pod, in order

### P0. Setup (~1–2 h, mostly downloads)
- Clone the `phy-wm` branch; build the venv.
- Copy `data/realwm/*.h5` and the checkpoints from omen.
- Download the V-JEPA 2 weights from Hugging Face.
- Start the benchmark download queue (moved from the Mac).

### P1. Frozen V-JEPA 2 encoder on dm_control (~6 GPU-h)
Question: does a big pretrained video model carry θ? (stress-test item 18)
- Extract features with ViT-L, ViT-H and ViT-g on Pendulum, CartPole and
  Reacher.
- Encoder only, with no action-conditioned predictor, so the probe uses
  [z_t, a_t, z_{t+1}].
- Same probe and controls as LeWM: untrained-encoder, scrambled time,
  dummy parameter, passive. 3 seeds.
- Shows whether model scale helps.

### P2. V-JEPA 2-AC trained on our tasks (~30–40 GPU-h)
Question: does a large action-conditioned world model carry θ? This is
the main new world model for the paper.
- Train the action-conditioned predictor on each dm_control task with
  the encoder frozen (the same recipe they used on DROID robot data).
  ~10 h per task.
- Then run the full pipeline: probe, controls, the OOD / unmodelled /
  noise variants, rollouts, state-free plus direct fit, and planning
  (`plan.py`). 3 seeds.

### P3. Recognised benchmarks (~15 GPU-h, mostly feature extraction)
Run with V-JEPA 2, plus LeWM / DINO-WM where the inputs fit.
- **PhysVid:** read out elasticity, viscosity and friction, synthetic
  and real. Head-to-head with the closest prior work.
- **Physion++:** their readout protocol (mass / friction-dependent
  outcomes).
- **Physics 101:** real ramp / spring video. Passive, so the prediction
  is that only friction (ramp) and stiffness/mass (spring) can be read.
- **IntPhys 2:** plausibility scores, cite-level.
- **comma2k19:** does the latent predict real speed / yaw changes from
  steering and throttle? (driving dynamics)
- CLEVRER / ComPhy: only if time allows.

### P4. Optional, if time allows
- Off-the-shelf V-JEPA 2-AC (trained on DROID): probe on real robot
  video; prepares the SO-101 / YAM rig.
- Meta-World / Robosuite: does probe θ help a policy under changed
  physics?

## Not on the pod
- LeWM / DINO-WM reruns and small probes stay on omen (≤ 2–3 jobs).
