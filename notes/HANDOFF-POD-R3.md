# Handoff: finish Round 3 on a rented pod (written 2026-12-28 on the Mac)

> **Superseded (Dec 28 09:45 IST): use `notes/HANDOFF-POD4.md`.** omen is no longer needed; the
> Round 3 runs moved to pods without it.

For a Claude Code session running **on omen** (`~/sarayu/stable-worldmodel`). The user (Sarayu) will
give you the SSH details of a rented GPU pod. Your job: get everything Round 3 needs from omen onto
the pod, run every remaining Round 3 job there as fast as possible, and bring all results back to
omen. Deadline for the paper is **Jan 6, 2027 AoE**, so results are needed by ~Jan 1.

Read this file top to bottom before doing anything. Then read, as needed:
- `notes/run-plan-jan.md`, section "Round 3: what θ is good for" (what each run R9–R17 measures).
- `notes/checklist-jan.md` (status of everything, Round 3 checklist at the end).
- `runs/omen_round3.sh` (the queue; every job, its flags, and its output path).
- `notes/OVERVIEW.md` (the whole project, if you need background).

## 0. Ground rules (from the user, all standing)
- **omen is shared** with a collaborator and the Ora sglang server (~17 GB of the 24 GB 4090).
  - At most 2 of our GPU jobs on omen at a time. Check `nvidia-smi` and `free -g` first.
  - Kill only by specific PID after listing processes (`ps -u $USER -o pid,etime,cmd`).
    Never `pkill -f`, never a pattern-kill loop.
  - Don't touch files outside `~/sarayu/`. Don't change system or network settings.
- **No JEPA (V-JEPA) runs on omen.**
- **Pods: copy everything off before saying the pod is safe to stop.** If anything is not yet copied
  back and verified, the first line of your message must be, in bold, "DON'T stop the pod yet: X
  isn't saved". RunPod container disks are wiped on stop. Sync results back while jobs run, not
  only at the end.
- **Git:** commit only when the user asks, one big commit, user is the sole author (no
  Co-Authored-By trailer). Never commit `feats/`, `ckpt*/`, `data/`, `.h5`, `.pt`, `.npz`, secrets.
- **Chat style:** short, scannable bullets, key point first. **No markdown tables.**
- **Security:** the user said the ZeroTier network was compromised (that is why the Mac lost
  access to omen on ~Dec 26). Don't use or reconfigure ZeroTier. If you notice anything odd on omen
  (unknown keys in `~/.ssh/authorized_keys`, unknown cron jobs or processes, odd logins in `last`),
  report it to the user; don't fix it yourself.

## 1. Pulling this commit on omen (careful)
omen's working copy got many files by rsync from the Mac (`runs/sync_to_omen.sh`, Dec 25) that are
now also in git. A plain `git pull` may abort with "untracked working tree files would be
overwritten" or "local changes would be overwritten". Do this:
1. `git status --short | head -50`, `git log -1 --oneline`, `git fetch origin phy-wm`.
2. Back up first: `tar czf ~/sarayu/pre_pull_$(date +%Y%m%d_%H%M).tgz scripts runs/*.sh notes paper`.
3. `git pull --ff-only origin phy-wm`. If it aborts and lists files, for each listed file compare
   omen's copy with `git show origin/phy-wm:<file>`:
   - identical (came from the Mac by rsync): move it to `~/sarayu/pull_moved/` and retry the pull;
   - different: omen's copy may be newer (omen kept producing results). Keep omen's copy
     (move it aside, pull, move it back) and tell the user which files.
4. Never delete omen-only results: everything under `runs/realwm/{r9_where,r10_cf,r11_switch,
   r11_plan,replan,r16_flag,r12_hier,r13_aux,r15_active,pusht,tc_save}`, `runs/logs/realwm/r3/`.
5. `runs/omen_r3_after.sh` exists only on omen (it chains laneD after laneA, laneC after laneB).
   Keep it; include it in the next commit when the user asks for one.

## 2. Find out where Round 3 stands on omen
- Lanes started 2026-12-26 00:00 (`runs/omen_r3_midnight.sh`: laneA + laneB in parallel, then
  `runs/omen_r3_after.sh` starts laneD after laneA and laneC after laneB).
- `tail -50 runs/logs/realwm/r3/queue.log`; `grep -c "rc=0" …`; `grep "rc=[1-9]" …` for failures
  (read those job logs in `runs/logs/realwm/r3/`, they are named `<dir>_<name>.log`).
- Is anything still running? `ps -u $USER -o pid,etime,cmd | grep -E "omen_r3|omen_round3|scripts/realwm" | grep -v grep`.
- Count outputs per directory: `for d in runs/realwm/{r9_where,r10_cf,r16_flag,r11_switch,r11_plan,replan,r12_hier,r13_aux,r13_plan,r15_active,pusht}; do echo $d $(ls $d/*.json 2>/dev/null | wc -l); done`.
  Expected totals: r9 18, r10 18, r16 18, r11_switch 18, r11_plan 18, replan 108, r12_hier 36,
  r13_aux 126, r13_plan 18 (new, Dec 28), r15 9, pusht 24.
- Tell the user the status in a few bullets before moving anything.
- **Before starting the pod lanes, stop omen's queue** so the two machines don't run the same jobs:
  list the PIDs of the `bash runs/omen_round3.sh lane…` / `omen_r3_after.sh` runners and kill those
  PIDs only; let the python job each was running finish (or kill its PID too if the user agrees).
  Delete leftover `*.json.tmp` partial outputs. The queue skips finished outputs, so whatever omen
  completed is not redone on the pod.

## 3. The pod
Sizing (told to the user Dec 27): the jobs are small on the GPU and heavy on the CPU (MuJoCo and
pymunk simulation, rendering).
- GPU: any of A100 / L40S / A6000 / 4090. Per job ~1.5–3 GB VRAM, R12 up to ~5 GB, PushT world-model
  training 6–10 GB. 24 GB fits ~8 jobs, 48–80 GB fits 10+.
- **vCPU matters most: 32–64.** RAM 64–128 GB (each job loads one task's features). Disk ~250 GB.
- Wall time: ~125 job-hours of work, ~16–24 h at 8–10 jobs in parallel, plus 1–2 h setup.

### 3a. SSH from omen to the pod
- omen needs its own key on the pod: `ssh-keygen -t ed25519 -f ~/.ssh/id_ed25519_pod -N ""` (if
  missing), show the user the `.pub`, and ask them to add it to the pod (RunPod: paste it into the
  pod's `~/.ssh/authorized_keys` via the web terminal, or the account's SSH keys before starting).
- Use the "SSH over exposed TCP" address (`ssh root@<ip> -p <port> -i ~/.ssh/id_ed25519_pod`), which
  supports rsync/scp. The proxied `ssh.runpod.io` address does not.
- Work dir on the pod: `/workspace/swm` (the persistent volume).

### 3b. What to copy omen → pod (rsync -a --partial, check sizes after)
- Code: `scripts/ stable_worldmodel/ runs/*.sh pyproject.toml uv.lock README.md` (or `git clone` the
  `phy-wm` branch, then rsync omen's `scripts/` on top in case omen has newer edits).
- Models: `ckpt/realwm/{lewm,pldm}_{pendulum,cartpole,reacher}/`, `ckpt/realwm/tc_{lewm,pldm}_*/`
  (all seeds), and if laneD/laneC already made them, `ckpt/realwm/*pusht_slide*` and `ckpt/realwm/aux_*`.
- Features: `feats/{lewm,pldm}_{pendulum,cartpole,reacher}.npz`, `feats/{lewm,pldm}_*_ood.npz`, and
  `feats/*pusht_slide*.npz` if they exist.
- Data: `data/realwm/{pendulum,cartpole,reacher}.h5`, `data/realwm/*_ood.h5`,
  `data/realwm/pusht_slide*.h5` if they exist. (If the upload is slow, the dm_control `.h5` files can
  be regenerated on the pod with `scripts/realwm/gen_dmc.py`, same seeds as `runs/pod_setup.sh`;
  but the features must come from omen because they were extracted from omen's checkpoints.)
- Finished results, so the queue skips them: `runs/realwm/` (all of it, JSONs only, small) and
  `runs/logs/realwm/r3/`.
- Not needed: DINO-WM, Dreamer, autoencoder, V-JEPA checkpoints and features; `zcache.pt`.

### 3c. Environment on the pod
- `runs/pod_setup.sh` has the recipe used on the Dec 22 pod (apt EGL/OSMesa libs, `uv venv` with
  Python 3.12, `uv pip install -e ".[train]" dm_control==1.0.50 mujoco==3.17.0 h5py ...`). Only the
  env part is needed (skip its data generation and V-JEPA downloads).
- PushT-Slide (laneD) also needs pymunk (omen has 7.3.1) and whatever `stable_worldmodel`'s PushT env
  imports; match omen's versions: `.venv/bin/pip freeze | grep -iE "pymunk|pygame|shapely|gymnasium|torch|mujoco|dm.control"` on omen.
- Check: `MUJOCO_GL=egl .venv/bin/python -c "import gymnasium as gym, stable_worldmodel; ..."` renders a
  frame for each task, and `torch.cuda.is_available()`.

### 3d. Run
- Smoke first: `REPO=/workspace/swm bash runs/omen_round3.sh smoke` (~10 min; every line must say
  rc=0, see `runs/logs/realwm/r3/queue.log`).
- Then all lanes at once, inside tmux, jobs in parallel inside each lane:
  `cd /workspace/swm; for l in laneA laneB laneC laneD; do REPO=/workspace/swm SLOTS=10 OMP=3 BG=1 bash runs/omen_round3.sh $l & done; wait`
  - SLOTS = parallel GPU jobs across all lanes (lock files `/tmp/sarayu_r3_slot*.lock`). Pick it so
    SLOTS × OMP ≈ number of vCPUs and VRAM fits (watch `nvidia-smi`, `free -g`, `uptime` for the
    first 20 min; the queue retries CUDA OOM up to 6 times).
  - Without `BG=1` each lane runs one job at a time (that is how omen ran).
- **Time the first full-size R12 run** (`runs/logs/realwm/r3/r12_hier_*.log`). If one run takes over
  ~1.5 h, tell the user and propose `--episodes 50` instead of 100.
- **laneD gate:** read `runs/logs/realwm/r3/pusht_check.log` first. The PushT-Slide solver
  (`PushTSlideSolver` in `scripts/realwm/dmc_physics.py`) was never checked against pymunk. If the
  check shows the solver doesn't match pymunk on free-slide steps, the laneD results are not valid:
  stop laneD, report the numbers to the user.

### 3e. Bring results back while it runs
- Every ~1–2 h: rsync pod → omen `runs/realwm/`, `runs/logs/realwm/r3/`, and the new
  `ckpt/realwm/{aux_*,*pusht_slide*}`, `feats/*pusht_slide*`, `data/realwm/pusht_slide*.h5` (no
  deletes, `--partial`). Results must end up on omen; the Mac can't reach omen now, so the user
  will get them via a git commit (JSONs + logs only) when they ask.
- When everything is done: final rsync, compare file counts and sizes pod vs omen, only then tell the
  user the pod is safe to stop.

## 4. Checks on the results (report these, short)
- Failures: any `rc=` other than 0 in the queue log, with the error line from the job log.
- **R12:** the Dec 25 smoke run had world-model waypoints "reached" 100% of the time, which may
  mean the waypoints are trivial (too close to the start). On the full runs compare the
  `wm` high level's final distance to the goal with `line` and `none`; if waypoints are reached but
  the goal is not approached, say so; a progress-toward-goal metric may need adding to
  `scripts/realwm/r12_hier.py`.
- **R13:** does persistence/utilisation beat `none` (matched extra training) on 5-step error,
  imagined R², and planning (`r13_plan`)? Which weight?
- **R10, R11, R16:** headline numbers per model and task (oracle vs probe vs frozen; detection time
  after the switch; AUROC).
- Then update `notes/checklist-jan.md` (Round 3 section: tick items, add numbers) and
  `notes/realwm-findings.md`. Don't edit the paper (`paper/`): that is done on the Mac.

## 5. Facts you may need
- Story of the paper: world-model latents carry the physical parameters θ, readable without labels
  by a probe through a differentiable solver; the predictor doesn't use θ; conditioning the
  predictor on the probe's θ fixes prediction and planning. Round 3 asks what θ is good for.
- omen: RTX 4090 24 GB, 62 GB RAM, 32 cores, `/home` nearly full (check `df -h` before writing
  big files). Repo `~/sarayu/stable-worldmodel`, venv `.venv/bin/python`, `MUJOCO_GL=egl`.
- θ-conditioned models: `ckpt/realwm/tc_{lewm,pldm}_{task}` (seed 0), `..._s1`, `..._s2`, each with
  `control.pt`, `probe.pt`, `oracle.pt` (`scripts/realwm/theta_cond.py`).
- Smoke status: all scripts passed on omen on Dec 25–26 after three fixes (R11 window offsets,
  R12 and wm_plan elite counts). Those fixes are in this commit.
- New in this commit (Dec 28): `BG=1` parallel mode in `runs/omen_round3.sh`; laneC now also plans
  with the aux-loss models (`runs/realwm/r13_plan/`, 18 runs).
