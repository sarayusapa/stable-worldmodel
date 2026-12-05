# Are our tasks right for "action-conditioned physics parameters"? (2026-11-18)

## What an apt task needs

1. **The action is a force or torque, not a position.**
   - If the action is a commanded position (PokeWorld's poker, PushT's
     kinematic agent), the action carries no force units.
   - Then motion only determines *ratios* like k/m and c/m, never m itself.
     This is the scaling degeneracy in the profile likelihood.
   - With a known force, a = F/m pins m absolutely. This is the deform
     lesson: you need a known force to get absolute scale. In PokeWorld only
     the touch sensor supplied it.
2. **θ matters on most steps.**
   - θ must shape the response to *every* action, not only on rare events.
   - PokeWorld: contact on 4.7% of steps, and the stiffness gradient exists
     on 5%. That is the root of the laziness, pooling and teacher problems
     we keep hitting.
3. **θ varies across episodes and is identifiable from a short context**
   (a few action→response pairs).
4. **A known equation exists** (needed for grounding), and we can make it
   wrong on purpose (needed for the mismatch axis).
5. **World models are known to work there.** Ideally pretrained checkpoints
   exist ("leverage the backbone").
6. **Knowing θ pays off downstream:** planning or control improves under
   parameter shift.

## How our current tasks score

- **PokeWorld:**
  - fails (1): position action
  - fails (2): contact on 5% of steps
  - passes (3) and (4)
  - (5): no world models trained on it
  - Good as a contact/tactile case study, poor as the main benchmark.
- **PushT:**
  - fails (1): kinematic agent
  - weak on (2)–(3): friction appears only in products, and the block is
    quasi-static
  - passes (5): the standard world-model benchmark (DINO-WM, LeWM)
- **FetchPush:**
  - partial (1): position-controlled gripper
  - (2): contact only
  - (4) broken: the solver is mismatched
- **CartPole:**
  - passes (1): the action is a force on the cart
  - passes (2): mass divides every acceleration
  - (3) was broken in v1 (no variation) but is fixable
  - (4): known equations
  - (5): DMC is a standard world-model domain
  - **The best of the four, and it was the one we broke.**

## Better candidates (all in the repo's dm_control envs)

- **CartPole** with cart and pole masses randomised (via `body_mass`
  directly), plus damping, plus rail handling.
- **Pendulum:**
  - torque action
  - θ = mass, length, damping
  - one equation, everything identifiable
  - the cleanest testbed
- **Acrobot / Reacher** (2-link arm):
  - torque actions
  - θ = link masses, lengths, joint damping
  - known Lagrangian dynamics (DeLaN territory)
  - closest to the robotics pitch
- **Finger / Ball-in-cup:** contact plus actuation, harder. Later.
- Every DMC task has a world-model track record (TD-MPC2, Dreamer, DINO-WM
  style). The repo has a `tdmpc2` module. I believe public TD-MPC2 DMC
  checkpoints exist; verify before relying on it.

## Suggested plan

1. Run the solver audit before any training on 2–3 candidates (CartPole,
   Pendulum, Reacher):
   - gradient coverage
   - profile likelihood with vs without a known force
   - signal vs solver error
   - θ effect per step
   - About an hour of CPU, as we did for PokeWorld.
2. Pick the main benchmark from the audit. Keep PokeWorld as the
   contact/touch case study (it has real findings: touch as the known force,
   the mismatch detector).
3. Run the teacher gate (Path A θ-signal and context swap) on the new
   benchmark before using any world model as supervision.

## Outcome (updated 2026-11-20)

- **Audit done** (`scripts/smoke/task_audit.py`, gpu-findings §13).
  - Reacher, Pendulum and CartPole (cart mass) are far more apt than
    PokeWorld.
  - CartPole slider damping is a no-op.
  - point_mass numbers are unreliable.
- **Pendulum implemented** as a benchmark: state [cos, sin, ω], θ = mass +
  damping, torque action, exact solver. The first version stored the
  unwrapped angle, which pixels can't show; this was fixed.
- **Pendulum results (r7):**
  - θ is highly identifiable from context (oracle_context 0.0002 vs
    nominal 0.0063, about 30x better), unlike PokeWorld.
  - The data-target grounding gain replicates.
  - The Path A target fails.
  - See OVERVIEW §13.
- **Next tasks:** Reacher, then CartPole with cart-mass randomisation.
  PokeWorld stays as the contact/touch case study.
