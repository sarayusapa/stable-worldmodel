# Benchmark data on disk (started 2026-11-26)

**Update 2026-12-12:** the Mac download below was superseded.
- Benchmarks were downloaded on the pod (Dec 11, now gone).
- Then onto omen (Dec 12): PhysVid real friction (test3) plus elasticity
  test1, in `~/sarayu/bench/physvid` (5.2 GB, straight from Hugging
  Face).
- The Mac copy (`/Users/sarayu/misstech/physwm-bench-data/`, ~25 GB) isn't
  needed any more and can be deleted.

**Status (2026-11-26 17:50): stopped.** It shouldn't have run on the Mac,
and the network was slow (0.2–6 MB/s). To be resumed on the pod
(`notes/pod-plan.md`).
- **Complete:**
  - PhysVid: test1 splits plus the real-world sets, 19 GB
  - IntPhys 2: 1,416 videos
  - ComPhy train/val videos: 10,000 (the ".zip" is really a tar)
  - code repos
  - simulators
- **Partial (resumable):**
  - Physics 101: 2.5 of 4.8 GB
  - comma2k19 chunk 1: ~0.9 of 8.7 GB. Hugging Face's Xet transfer
    failed; use `HF_HUB_DISABLE_XET=1`.
- **Not started:** Physion++, CLEVRER, the rest of ComPhy.
- **Dead links:** MIT Push and Omnipush on Dropbox return an HTML page.
- **Lessons for the pod:**
  - Pass `hf download --include` once per pattern.
  - Don't delete zips inside an `hf --local-dir` (`hf` re-downloads
    them).
  - Never edit a running bash script.

Location: `/Users/sarayu/misstech/physwm-bench-data/` (outside the repo).
- Queue: `queue.sh`; log: `logs/queue.log`. Restartable: finished files
  are skipped and partial downloads resume.
- Local bandwidth is ~5–9 MB/s (18–32 GB/h). omen was unreachable, and it
  only has 47 GB free, so everything goes local.
- Each zip is extracted, then deleted once extraction succeeds.

## Phase 1 (~48 GB, ~2.5 h at ~5 MB/s)
- **PhysVid** (`physvid/`, HF `Oliver-Ma/IDPP-Data`; `physvid_trim.sh`)
  - Synthetic test1 split per property (elasticity, friction,
    viscosity; absolute and relative), plus the real-world "test3" sets
    (~19 GB).
  - Trimmed because the link only gives ~5 MB/s. Not downloaded yet:
    the test2 splits (~16 GB) and the training sets (~107 GB).
- **Physics 101** (`phys101/`, 4.8 GB): real video, measured mass and
  volume.
- **IntPhys 2** (`intphys2/`, 1.8 GB): plausibility videos. Licence:
  evaluation only, non-commercial.
- **Physion++** (`physionpp/`): readout (3.0 GB), test (3.9 GB), human.
- **CLEVRER** (`clevrer/`): validation videos and annotations, plus the
  questions.
- **comma2k19** (`comma2k19/`): chunk 1 of 10 (8.7 GB), plus demo
  parquet files.
- **MIT Push** (`mitpush/`): 4 surfaces plus meshes. Poses and
  force/torque, no video.
- **Omnipush** (`omnipush/`): only the parts that survived a 2021 hack:
  object models, parts, and the video-prediction set. The full set (with
  mass labels) is only available by emailing the authors.
- **ComPhy** (`comphy/`): train/val videos, references, annotations,
  questions (from Google Drive).
- **Code** (`repos/`): cloned, not run. idpp, sim-parameter-estimation
  (SiPE), CLEVRER, ComPhy, IntPhys2, physics-IQ, pdproc, PAC-NeRF,
  atari-representation-learning (AtariARI), comma2k19, physion_v2.
- **Simulators** (`.venv-tools`): metaworld, robosuite,
  gymnasium[atari] + ale-py. Episodes for these are generated, not
  downloaded.

## Phase 2 (starts after phase 1)
- Physion++ training set (30 GB), CLEVRER training annotations.

## Not downloaded, and why
- **Physion v1.5:** 2+ TB (each scenario is 60–300 GB). Physion++ covers
  the hidden-property part.
- **Physics-IQ Verified** (14 GB): its Hugging Face access gate has to be
  accepted with the user's account.
- **VehDyn:** not released ("after acceptance").
- **REALM, PAC-NeRF data:** no direct link (project page / Box share).
- **nuScenes, SSv2, Epic-Kitchens:** need registration.
- **comma2k19 chunks 2–10** (~88 GB), **PhysVid training sets**
  (~107 GB): can be queued next.
