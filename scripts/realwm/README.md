# scripts/realwm: θ from real world-model latents

Claim tested: a frozen world model's latent carries physical parameters
θ. A probe can read θ with no θ labels, by making a differentiable copy
of the MuJoCo equation reproduce the next state. Results:
`notes/realwm-findings.md`.

## Pipeline
1. `gen_dmc.py`: generate dm_control episodes (Pendulum / CartPole /
   Reacher) with θ scaled per episode → `data/realwm/<task>.h5`.
   - `--policy {random,passive}`: random or zero actions.
   - `--kick`: random initial velocity.
   - `--theta-ood`: θ outside the training range.
   - `--unmodelled {friction,lag,gear}`: physics the solver can't
     express.
2. `train_wm.py`, `wm_models.py`: train / load the world models:
   - LeWM, DINO-WM, off-the-shelf LeWM-Reacher
   - `pldm`: LeWM's network with the VCReg objective
   - `vjepa2_l` / `_h` / `_g`: frozen V-JEPA 2 plus a trained
     action-conditioned predictor. Frame latents are cached to
     `zcache.pt` and reused by `extract.py`.
3. `extract.py`: run a frozen world model over a dataset → latents `z`
   and predicted latents `zh` (`feats/*.npz`).
   - Stress flags: `--shuffle-frames`, `--pixel-noise`, `--drop-frames`.
4. `dmc_physics.py`: differentiable solvers that exactly replicate
   MuJoCo. `with_dummy(task)` adds a parameter the data never varies.

## Experiments
- `principle.py`: core probe (E4 v3–v5), refinement (E5),
  world-model-target benchmark.
- `statefree.py`: state-free probe training (E6), plus the direct-fit
  baseline (E10).
- `controls.py`: all "is it real" controls and stress tests (E8, E9):
  `--dummy`, `--ctx k`, `--add-train`, `--extra-eval`.
- `pixel_feats.py`: raw-pixel and untrained-LeWM baselines.
- `ae_feats.py`: the no-dynamics control (LeWM encoder trained as a frame
  autoencoder; E12).
- `identifiability.py`: the Cramér-Rao bound vs probe R² (E11).
- `theta_cond.py`: θ-conditioned predictor (control / probe θ / true θ),
  1- and 5-step error, wrong-θ test (E13).
- `ground_wm.py`: claim B grounding fine-tune (E7). Modes
  control / pathA / data.
- `plan.py`: planning with probe / default / fitted / true θ (E10).
- `counterfactual.py`, `check_solver.py`: helper checks.
- `summarize.py`, `summarize_ctrl.py`: aggregate the JSON results over
  seeds.

## Where things are
- Results (JSON, small): `runs/realwm/{ctrl,ctrl2,g,plan,v7,pod,tc}/`
  (`pod` = the Dec 11 pod runs; `tc` = θ-conditioning).
- Pod / omen queue scripts: `runs/pod_*.sh`, `runs/omen_*.sh`.
- Data, features and checkpoints: on omen only
  (`~/sarayu/stable-worldmodel/{data,feats,ckpt}/realwm`).

## Example
```
python scripts/realwm/extract.py --wm ckpt/realwm/lewm_pendulum \
    --data data/realwm/pendulum.h5 --out feats/lewm_pendulum.npz
python scripts/realwm/controls.py --feats feats/lewm_pendulum.npz \
    --out runs/realwm/ctrl2/lewm_pendulum_s0.json --seed 0 --dummy
```
