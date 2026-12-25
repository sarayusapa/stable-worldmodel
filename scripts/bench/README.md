# scripts/bench: recognised benchmarks

Frozen video encoders (V-JEPA 2 L / H / G, DINOv2-S) on PhysVid and
Physion++, plus our label-free probe. Results:
`notes/realwm-findings.md` B1–B5.

- `physvid.py`: PhysVid with the paper's protocol (B1).
  - `feats`: 16 frames, pooled tokens.
  - `eval`: attentive readout trained with labels; Pearson (absolute) and
    pair AUC (relative).
  - Decodes with PyAV, or OpenCV if PyAV is missing.
- `physvid_labelfree.py`: label-free probe on PhysVid (B2).
  - friction: s_{t+1} = s_t − k
  - elasticity: bounce height ratio, superseded by B5
  - Learning rate chosen by held-out equation error.
- `physvid_elastic.py`: elasticity through a spring-damper contact
  equation. The variant is chosen by held-out motion error, no labels.
  Includes a same-data labelled reference (B5).
- `track_friction.py`: state from real video. OpenCV optical flow on the
  sliding object; speed in object-sizes per frame (B4).
- `physvid_real.py`: label-free probe trained on tracked real clips; pair
  AUC on the real test pairs (B4).
- `physionpp.py`: Physion++. Logistic readout on features of the clip
  before the cut; accuracy per property group (B3).

Results: `runs/bench/{physvid,physvid_lf,physvid_lf_v1,physvid_el,physvid_real,physionpp}/`.
Queue scripts: `runs/pod_physvid*.sh`, `runs/pod_physionpp.sh`,
`runs/omen_real.sh`, `runs/omen_elastic.sh`.
