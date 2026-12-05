# PhysWM v2 — plan (A + B + D, then E)

## Target: ICWM 2027 (icwm.cc) — deadline **Dec 22, 2026 AoE**

Archival conference (not a workshop). Organisers: Balestriero (LeJEPA /
SIGReg), Zadeh, LeCun. 9-page main paper, self-contained (appendix
optional for reviewers). Single-blind and public on submission. Phase-1
AI-assisted screening, so references and claims must be airtight.
Concurrent review is allowed, with no per-author submission cap; one
author per paper must review.

| Paper | Content | Primary area |
|---|---|---|
| **P1 (core)** | JEPA + physics grounding: structure map (A) + DINOv2 slice (D) + one small planning result (B-lite) | 2 Identifiability / 6 Generalization |
| **P2 (eval)** | Physical-grounding audit of existing WMs (LeWM, DINO-WM, PLDM, TD-MPC2) with the non-circular battery + solver adequacy | 7 Benchmarks & evaluation |
| P3 (only if B is strong) | θ-based OOD adaptation for latent planning | 5 Planning |

Timeline: wk1 GPU + launcher + pilots · wk2–3 A grid, D slice, P2 runs ·
wk4 planning + CartPole · wk5 write · wk6 polish, ref check, `pdftotext` check, submit.

**One-line story:** *A JEPA world model learns physics-free latents. When
does asking those latents to also explain a known equation help, how can you
tell from the model itself, and what does it buy you for adaptation and
latent planning?*

**Venue fit (LeCun workshop):** the backbone is a JEPA (LeWM objective:
latent prediction + SIGReg, no pixel or state reconstruction). With
`--objective jepa` the state decoder is a *stopped* readout, so no state
label ever reaches the trunk; the physics probe is the only state-aware
signal shaping the latent. Pitch: physics as a structural prior on JEPA
latents.

Workshop questions covered: Q1 (data efficiency), Q3 (built-in vs scale),
Q4 (adapt/generalize), Q5 (evaluation). D is the "scale" leg of Q3.

---

## Ground rules (from the reviews — every run must obey these)

1. **No circular headline metrics.** Never report Path-B-vs-teacher as
   evidence of grounding. Every claim is scored against the *real* next
   state on held-out query transitions.
2. **Every result has the four controls:** inferred θ vs **shuffled
   inferred θ** vs nominal θ vs true θ, plus the **solver oracle** (a free θ
   fitted per window on the same context transitions = best any identifier
   could do with this solver).
3. **A strong ungrounded baseline:** `posthoc` = same architecture, probe
   trained through the solver but with its input detached, so the trunk is
   shaped by prediction only. That isolates "grounding changed the
   representation" from "a probe was fitted afterwards".
4. **≥3 seeds (5 for headline cells), paired tests, CIs.** Everything
   logged in `progress.md` with commit + config.
5. **Metrics that can discriminate.** No metric that returns the same value
   for every θ source (the 0.03125 problem).

---

## Testbeds

| Env | Why | Solver | GT θ | Mismatch knob |
|---|---|---|---|---|
| **PokeWorld** (main) | fully controlled; data floor known (~2048 ep) | exact at `drag_exponent=1` | yes | `drag_exponent`, `contact_exponent` |
| **CartPole** (dm_control) | real sim, exact analytic solver | `CartpoleSolver` | randomize & record | drop damping / wrong inertia |
| **PushT-rand** (secondary) | contact-rich, realistic misfit | disc approx | k_p/k_v only | natural |

FetchPush is dropped as a headline; kept only as the "inadequate solver"
cautionary point on the map.

---

## Phase A — the structure map (Q3, Q5)  ← START HERE

Grid on PokeWorld: **mismatch × data × condition**.

- mismatch: `drag_exponent ∈ {1.0, 1.5, 2.0}`, `contact_exponent ∈ {1.0, 1.5}`
- data: `{256, 1024, 2048}` episodes (+4096 for the exact cell)
- conditions: `predictive` (α=0), `posthoc`, `physwm` (α=1), `theta_oracle` (ceiling)
- objective: **`jepa` for the full grid** (primary); `state` (original
  PhysWM, decoder shapes trunk) on the exact + one mismatched cell only
- seeds: 0,1,2

Per job report (script: `scripts/eval/structure_map.py`):
- Path A vs persistence (query transitions)
- θ R² and identifiable-ratio R² (own probe + supervised ridge ceiling)
- substitution RMSE vs real s_next: probe / probe-shuffled / true / nominal / oracle-fit
- open-loop multi-horizon solver rollout on the query segment
- **adequacy gap** = oracle-fit RMSE ÷ persistence RMSE (mismatch detector)
- **residual** ‖s_A − s_B‖ on query (does it track mismatch? — label-free detector)

Small add-ons at one cell (exact, 2048 ep): α ∈ {0.1, 0.3, 1, 3}; probe linear vs MLP.

**Expected figure:** 2-D heatmap (mismatch × data) of "grounding gain"
= substitution(posthoc) − substitution(physwm), with the adequacy gap
overlaid. This turns the reviewers' "trap" into the finding.

Then repeat a thin slice on CartPole (exact vs misspecified solver, 3 data budgets).

## Phase B — adaptation + closed-loop planning (Q1, Q4)

- **Task:** PokeWorld push-to-goal (poker is the actuator); CartPole balance.
- **Planner:** CEM/MPPI from `stable_worldmodel.planning`, receding horizon.
- **Models planned with:** JEPA latent rollout with a goal-embedding cost
  (LeWM/DINO-WM style; grounded vs ungrounded latent) · solver+inferred θ ·
  solver+nominal · solver+true (oracle) · solver+shuffled.
- **Adaptation test:** train on mass ∈ [0.5, 3]; test on mass ∈ [4, 6]
  (OOD). θ re-inferred from K context steps, no gradient. Compare to
  fine-tuning the whole WM on N ∈ {1, 4, 16} new episodes.
- **Metrics:** success rate, final distance, steps-to-goal; vs N episodes.

## Phase D — JEPA at scale: does structure still matter? (Q3)

- JEPA backbones: LeWM-style `tiny_cnn` trained end-to-end (Phase A) vs
  frozen `dinov2-small` patch tokens + DINO-WM predictor (already
  implemented) vs `dinov2-base`.
- Rerun the exact + one mismatched cell of Phase A, 2 data budgets.
- Question: does the predictive-only latent already encode θ (ridge R²)
  with a big encoder, and does the grounding gain shrink?
- Note: PokeWorld pixels are θ-invariant by design, so physics must come
  from dynamics (+touch) — a clean test of "emerges from scale".

## Phase E — real-world data, no hardware needed (Q1, Q3 at scale)

Offline logged data only; the substitution / oracle battery needs no GT θ.

- **Primary: driving + kinematic bicycle model.** The equation is known and
  roughly adequate, θ is a per-vehicle/per-drive *effective* coordinate
  (steer ratio, wheelbase, actuation lag, drag), data is huge. Candidate
  datasets: comma2k19 (video + CAN speed/steer), nuPlan / Waymo Open Motion
  (states only → `state` encoder). New `BicycleSolver` + loader.
- **Secondary: real manipulation logs** (LeRobot / Open-X / DROID via the
  existing `lerobot` loader). Contact-heavy → expect the solver adequacy
  check to fail; that is still a useful point on the map.
- **Stretch: YAM arms** (if access materializes) — only for a Phase B
  closed-loop demo, never on the critical path.

Gate: start E only after the Phase A map shows a clear pattern.

## Paper fixes (do while GPU jobs run)

- Fix ref [11] (Zhou, Pan, LeCun, Pinto), strip annotations in [8]/[9],
  add HNN, LNN, E2C, PINNs, DiffTaichi, system-ID/identifiability refs.
- Reconcile FetchPush persistence 0.648 vs 0.411 (different windows).
- Drop the degenerate task-success metric.
- Appendix: α=1.0, lr=3e-4 AdamW wd=1e-4, 60 epochs, batch 32, encoder &
  predictor dims, probe bounds, solver equations, code link.
- Report the existing PokeWorld 2048-ep results (label-free 0.818 vs
  supervised ceiling 0.802) and B/C/G/H ablations.

## Order & checkpoints

1. ✅ plan · ✅ `structure_map.py` + `contact_exponent` knob + local smoke run
   · ✅ `--objective jepa` (LeWM latent loss + SIGReg, stopped readout)
   + 4 tests (72/72 passing) · ⏳ waiting on GPU access
2. Sweep launcher + aggregator (paired stats, CIs, heatmap)
3. Phase A pilot (1 seed, small) → sanity check the controls behave
4. Phase A full grid on GPU: 6 mismatch × 3 data × 3 seeds = 54 jobs
   (4 conditions each), JEPA objective; + `state` objective on 2 cells
5. Phase B planning harness on PokeWorld → OOD adaptation
6. Phase D DINOv2 slice
7. Phase E (only if A shows a clear pattern): driving + bicycle solver
8. Write-up (paper fixes in parallel)
