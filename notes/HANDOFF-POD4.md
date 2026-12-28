# Handoff: finish Round 3 on a fresh pod (written 2026-12-28 09:45 IST)

Anyone (or any Claude session) can continue from here with a fresh GPU pod. omen is NOT needed.
Paper deadline Jan 6, 2027 AoE; results wanted by ~Jan 1.

## Where things stand
- Round 3 seed-0 results are done for almost every experiment (R9–R16, both models), plus many
  seed-1/2 runs and all of PushT-Slide: **266 result files in `runs/pod3/realwm/`** (in git).
  Logs: `runs/logs_pod/pod3/` (pod A), `runs/logs_pod/pod3b/` (pod B). Headline numbers:
  `python3 runs/pod3_summary.py`; written up in `notes/checklist-jan.md`, section "Pod 3".
- Models used: PLDM = the paper's checkpoints; LeWM retrained on the pod with the original recipe
  (matches the omen models: final loss 0.26311 vs 0.26306, θ-fix numbers within ~2%). Keep using these
  exact checkpoints, or results won't line up.
- **448 jobs left** (~330 job-hours; ~24 h at 14 parallel jobs on a 16-vCPU pod, ~10 h with 32+ real
  CPUs and 2 GPUs). By family:
  - R12 hierarchy: seed 0 CartPole/PLDM Reacher (9), seeds 1–2 (48, 50 episodes), harder `_ol`
    variant seed 0 (24), out-of-range `_ood` and friction `_fric` seeds 0–2 (72). ~70–150 min each.
  - R13 aux losses: seed 0 weights 0.1 / 10 (24), seeds 1–2 all weights (84). ~45 min each.
    (Seed 0 already says the losses don't help; this sweep is the first thing to cut if short on time.)
  - R13 planning with the aux models (35), re-plan sweep seeds 0–2 (108). ~10–25 min each.
  - Small: R9 seeds 1–2 (12, ~85 min), R15 seeds 1–2 (6), R11 switch planning seeds 1–2 (7),
    LeWM planning (2), V-JEPA-L probe / flag runs (16), PushT PLDM θ fix seed 1 (1, rerun).
  The job list is `runs/pod3_jobs.py` (priority order at the bottom, `PRI`); edit it live.

## How to start (about 1 h until the queue is at full speed)
1. Rent: as many REAL CPUs as possible (the jobs are CPU-bound simulation: check
   `cat /sys/fs/cgroup/cpu/cpu.cfs_quota_us` / 100000; a "16 vCPU" RunPod pod gives 13.6), one
   48–80 GB GPU (A100 / L40S / A6000; V-JEPA jobs need ~28 GB each), 64+ GB RAM, 100 GB disk.
2. Code on the pod: `git clone -b phy-wm <repo> /workspace/swm` (or rsync this repo there).
3. From the Mac (the checkpoints are not in git): `bash runs/pod4_push_ckpts.sh "ssh -p PORT -i ~/.ssh/id_ed25519" root@IP`
   (~1.1 GB: PLDM x3, LeWM x3, PushT x2, V-JEPA-L predictors x3; checks sizes, marks them done).
   Without these the queue retrains LeWM / PushT (2 h, and different models from the results so far).
4. On the pod: `cd /workspace/swm && bash runs/pod4_setup.sh`. It installs the env, starts NVIDIA MPS,
   copies the committed results into `runs/realwm/`, and starts the scheduler in tmux `sched`.
   Every job is idempotent (skips when its outputs exist), so it first regenerates the data (~5 min),
   features, and the θ / aux models the remaining jobs load (~1 h), then runs the 448 jobs.

## Running it
- Status: `runs/logs/pod3/status.txt`; events: `runs/logs/pod3/events.log`; per-job logs: `runs/logs/pod3/jobs/`.
- Parallel jobs: `echo N > runs/logs/pod3/slots` (live). ~1 per real CPU.
- Failed job: `runs/logs/pod3/failed/<name>` (delete the file to requeue). CUDA OOM is retried 6x;
  V-JEPA jobs are capped at 1 at a time (`CAPS`), they hold all features on the GPU.
- Copy results back to the Mac often: `rsync -az root@IP:/workspace/swm/runs/realwm/ runs/pod3/realwm/`
  (and `runs/logs/pod3/` -> `runs/logs_pod/pod4/`). **Copy everything before stopping a pod**: the
  container disk is wiped.

## Lessons from Dec 28 (don't repeat)
- Turn on MPS before launching jobs (pod4_setup.sh does). Without it 17 jobs were serialised on the
  GPU and LeWM training went from 141 s to 880 s per epoch.
- Kill jobs by PID only, never `pgrep -f` with a pattern that also matches your own ssh command
  (that killed the controlling shell once).
- Disk: V-JEPA features are 3.3 GB per task + 0.66 GB per variant; `rm -rf ~/.cache/uv` frees 7 GB.
- PushT-Slide: block state must be the centre of gravity (`body.local_to_world(center_of_gravity)`),
  not `body.position` (fixed). `pw_rmse` needed an epsilon inside the sqrt (exact predictions at
  rest gave NaN gradients; fixed in `principle.py`).

## Open questions for the paper
- PushT-Slide is a null result as set up: even oracle θ doesn't improve prediction (x1.06–1.15),
  the probe is worse than default physics. Drag barely changes the frames in 50 steps. Either
  redesign (longer free slides, wider drag range) or report as a limit.
- R12: Pendulum saturates (~0.97 success for every variant); Reacher shows θ matters at the low level
  (0.93 -> 1.00). The `_ol` variant (re-plan every 5 steps, tolerance x0.5) is the test meant to
  make θ matter more; not run yet.
- R13 planning: persistence-loss models plan much worse (PLDM CartPole 0.77 -> 0.26).
