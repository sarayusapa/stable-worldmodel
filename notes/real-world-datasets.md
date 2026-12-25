# Real-world testing grounds: dataset shortlist (2026-11-24)

**Update 2026-12-12, what was actually used:**
- PhysVid: synthetic and real friction; elasticity; viscosity.
- Physion++.
- Results: `notes/realwm-findings.md` B1–B5.
- Real video works label-free for friction (B4).
- Not yet used: Omnipush (Dropbox links dead), Physics 101, comma, VehDyn
  (not released).

**What a dataset needs for our test.** The probe is never trained on θ;
it is trained by making the equation reproduce the next *measured* state.
So:
1. Video, plus a measured state per frame (this is the supervision).
2. The actions or commands that were applied.
3. An equation linking state, action and θ.
4. θ that varies between episodes.
5. Enough episodes (hundreds or more).
6. Optional: measured θ (a bonus for validation).

Nothing below has been downloaded or checked beyond its paper or page.
Licences and access still need checking.

## Manipulation / objects
- **Omnipush** (MIT, 2019): 250 objects × 250 pushes.
  - Has: RGB-D video at 30 Hz, precise object tracking, pusher motion
    (actions). Objects are built from magnetic modules, so mass and mass
    distribution are known by construction.
  - Equation: quasi-static planar pushing.
  - **Best single fit:** real video, actions, state and θ.
  - https://web.mit.edu/mcube/omnipush-dataset
- **MIT Push dataset, "More than a million ways to be pushed"** (2016):
  11 objects, 4 surface materials.
  - Has: Vicon poses, force/torque at the contact.
  - Friction varies by surface: a clean friction test.
  - Video: not confirmed.
  - https://web.mit.edu/mcube/push-dataset/
- **Physics 101** (MIT, 2016): 101 objects, ~17k clips.
  - Has: real video, measured mass and volume; ramp, spring, fall and
    liquid scenarios.
  - No actions, so it matches our passive finding:
    - ramp: only friction is identifiable (mass cancels)
    - spring: only stiffness/mass
  - A real-video version of the passive test.
  - https://phys101.csail.mit.edu/
- **ViTacPhys** (2026): 60 objects, wrist video + tactile, measured mass,
  stiffness and friction.
  - Human demonstrations; release status unclear.
  - https://arxiv.org/abs/2608.21355
- **Weaker fits:**
  - UMI gripper grasping: GelSight + force, no mass/friction labels.
  - OpenRIF: robot torques, F/T, no video.
  - KUKA KR300 identification benchmark: video + motor torques; payload
    variation unconfirmed.
  - IBM double pendulum: real video + marker positions, but θ fixed.

## Driving
- **comma.ai:**
  - **comma2k19:** 33 h, one route, ~2k one-minute segments.
    - Has: video + CAN (speed, steering angle, wheel speeds) + raw GNSS.
    - Real state supervision, but θ barely varies (few cars).
  - **comma5k / comma1M:**
    - Has: segments from many users' cars, with video + localisation.
    - If the car model is recorded per segment, then θ (mass, wheelbase,
      steering ratio) varies across cars. openpilot keeps per-car
      parameters (`carParams`, also in commaCarSegments), which would give
      θ ground truth. To verify.
  - **commaVQ:** tokenised video only, no poses. Not useful.
- **nuScenes CAN-bus expansion:**
  - Has: speed, IMU, steering, throttle, brake, torque, wheel speeds.
  - One car type; θ varies only weakly (weather/rain per scene).
- **RACECAR** (Indy Autonomous Challenge): high-speed, RTK GNSS + IMU.
  CAN-level speed/steering unconfirmed. CC BY-NC.
- **VehDyn** (2026):
  - CARLA visuals + CarSim vehicle dynamics; 10,080 configurations
    across vehicle types and tyre-road conditions, with ground-truth
    vehicle states.
  - Simulated, but the best **physics-ground-truth** driving option.
  - Release to check.
  - https://arxiv.org/abs/2609.33264
- **Measured tyre-road friction:** no public real driving dataset pairs
  video with measured μ.
  - RSCD: friction *levels* from images, no actions.
  - FrictionMap: simulated.

## Suggested use
1. **Omnipush:** the main real-world manipulation ground (mass
   distribution).
2. **Physics 101:** the real-video passive test (friction from ramps).
3. **comma (2k19 or 5k) + VehDyn:**
   - comma: real driving with state supervision (does probe θ predict
     real speed/yaw better than default?)
   - VehDyn: driving with known θ
4. **Own SO-101/YAM rig** (shuffleboard friction, hanging load), if the
   datasets fall short.

# Benchmarks similar papers use (the field's standard)
Found 2026-11-24 from paper pages and abstracts; details not verified
against full texts.

## Closest to our claim (reading physics out of frozen video models)
- **PhysVid**, Zhan, Ma, Xie, Zisserman (Oxford VGG), "Inferring Dynamic
  Physical Properties from Video Foundation Models", arXiv 2510.02311:
  - θ: elasticity, viscosity, dynamic friction.
  - Data: synthetic train/test plus a real-world test split.
  - Method: a trained readout on frozen generative and self-supervised
    video models, vs a classical-vision oracle vs MLLMs.
  - Finding: generative ≈ self-supervised, both below the oracle.
  - **The most direct prior work. Must cite and compare; ideally evaluate
    on PhysVid.**
  - Difference from us (probably): their readout is trained with property
    labels, and their models are not action-conditioned. Check.
- **"Interpreting Physics in Video World Models"**, arXiv 2602.07050:
  probing V-JEPA 2 and VideoMAE-v2. Physical variables are not stored in
  separate dimensions the way a physics engine stores them.
- **"How Do Video Foundation Models Encode Intuitive Physics?"**
  (NeurIPS 2026): layer-wise probes on V-JEPA, VideoMAE and LTX-Video,
  evaluated on IntPhys 2.

## Hidden-property physics benchmarks (mostly synthetic)
- **Physion++** (NeurIPS 2023):
  - θ: mass, friction, elasticity, deformability.
  - Format: an inference clip, then a yes/no prediction of whether two
    objects collide.
  - Finding: standard models don't infer latent properties.
  - The standard "does the model use hidden physics" benchmark.
- **ComPhy** (ICLR 2022; v2 adds real video): hidden mass and charge
  from a few reference videos, scored by question answering.
- **CLEVRER**: collisions plus questions (no hidden θ). **IntPhys 2**:
  violation-of-expectation, with models near chance.
  - Both test intuitive physics, not θ extraction. Cite only.
- **Physics 101**: real video, measured mass and volume (see above).

## System identification from video (differentiable physics)
- **∇Sim / gradSim** (ICLR 2021): mass, friction, elasticity from video
  via differentiable simulation and rendering. Synthetic rigid, deformable
  and cloth scenes.
- **PAC-NeRF** (ICLR 2023): multi-view video, elastic, plasticine, sand,
  fluids. Its dataset is the standard; MASIV and Spring-Gaus compare
  on it.
- **PIN-WM** (2025): 3D rigid-body identification from video for
  non-prehensile manipulation.
- **PIWM** (arXiv 2412.12870): latents aligned with physical quantities,
  learnable physical parameters, trajectory prediction.

## What this means for us
- dm_control Pendulum/CartPole/Reacher is not a standard θ-from-video
  benchmark. It is our controlled testbed, fine as such, but reviewers
  will want a recognised benchmark too.
- Recommended additions:
  1. **PhysVid:** head-to-head with the closest prior work, including its
     real split.
  2. **Physion++:** mass/friction, the recognised hidden-property
     benchmark.
  3. **Omnipush or Physics 101:** real data with measured θ.
- Caveat for 1–2: these have no actions, so (as our passive test shows)
  only some θ are identifiable from motion. That is a prediction we can
  state and check.

# Benchmarks for "what does a world model's latent know?" (2026-11-24)
Found from abstracts and project pages, not full texts.

## A. Latent-probing benchmarks (freeze the model, train a small readout)
- **AtariARI** (Anand et al. 2019): linear probes for game *state*
  (object positions, score). The classic latent-probing benchmark.
  - Recent: "What Do World Models Learn in RL?" (ICLR 2026 workshop)
    probes IRIS / DIAMOND on Atari, with causal interventions along probe
    directions; DreamerV3 probed on Crafter.
  - Probes state, not physical parameters. Cite as the tradition.
- **Physion / Physion v1.5:** frozen video features plus a logistic-
  regression readout for object contact. The standard protocol for
  "physics in frozen video models". **Physion++** adds hidden mass,
  friction, elasticity and deformability.
- **V-JEPA 2 evaluation suite** (frozen encoder, attentive probes):
  - Something-Something v2 (motion), Epic-Kitchens-100 (anticipation)
  - IntPhys 2 (plausibility; near chance)
  - MVPBench (minimal-change pairs)
  - CausalVQA (counterfactuals)
  - V-JEPA 2-AC: planning on real Franka arms
- **Probe3D** (CVPR 2024): frozen-feature probes for 3D (depth, normals,
  multi-view consistency) across 26 checkpoints. A methodological
  template for "probe many models, same protocol".
- **PhysVid** (Oxford, 2025): readout of elasticity, viscosity and
  friction from frozen video models; real-world split. The closest to us.
- **IntPhys-2 probing** (NeurIPS 2026, "How Do Video Foundation Models
  Encode Intuitive Physics?"): layer-wise linear / MLP / attentive probes.

## B. Physics in *generated* video (tests outputs, not latents; mostly out of scope)
- **Physics-IQ** (real videos of 66 physical experiments), WorldModelBench,
  VideoPhy / VideoPhy-2, PhyGenBench, WorldBench, PhyGround.
- Physics-IQ is the one with real footage. It is a possible "real
  phenomena" ground, but has no θ labels and no actions.

## C. Is the latent useful for control?
- Frozen-encoder robot benchmarks: Meta-World, Franka Kitchen, Robosuite,
  RoboCasa, Robomimic, scored by policy success. Large studies compare
  14+ pretrained encoders; sim results mostly carried over to real robots.
- V-JEPA 2-AC: model-predictive planning with a frozen encoder on real
  Franka arms.

## D. Real-robot system identification (θ from real interaction)
- **SiPE** (arXiv 2011.08985): simulator parameter estimation from real
  trajectories (mass, friction). Open benchmark.
- **REALM** (arXiv 2512.19562): real-to-sim validated manipulation
  benchmark; identifies joint friction / armature on a DROID robot.
- **KUKA KR300 identification benchmark:** video + motor torques.
- Legged-robot sysID (SPI-Active, differentiable MJX sysID).

## Coverage plan: one claim, many kinds of testing ground
1. **Controlled sim, known θ:** dm_control (done).
2. **Recognised hidden-property benchmarks:** Physion++ (mass, friction),
   PhysVid (friction, viscosity, elasticity), ComPhy (mass, charge).
3. **Real video with measured θ:** PhysVid real split, Physics 101,
   Omnipush.
4. **Real-world use case: real-to-sim calibration.** Use the world
   model's latent to set a simulator's θ from video, and score how well
   the calibrated sim predicts the real system (SiPE, REALM, Omnipush,
   own SO-101/YAM rig).
5. **Real-world use case: control under unknown physics.** Our planning
   test (probe θ vs default θ, success rate), then a real robot with
   unknown payload / friction.
6. **Real-world use case: driving dynamics.** VehDyn (simulated, known
   θ), comma (real, state-supervised).
7. **Methodological standard:** report like Probe3D / Physion (many
   checkpoints, same frozen protocol, linear vs nonlinear readout) and
   AtariARI (per-variable R²).
