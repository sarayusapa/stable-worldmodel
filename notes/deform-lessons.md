# Lessons from `vruga/deform` for the PhysWM solver

Source: https://github.com/vruga/deform. I read the README, `docs/full_log.md`,
`code/identifiability.py`, `code/tyre_ring_fast.py` and the results JSONs. The
repo was not cloned; files were fetched read-only.

---

## 0. TL;DR

- **What they did:** fit a physics model of a squeezed rubber tyre from phone
  video, then predict squeezes the model has never seen.
- **Main idea 1, identifiability:** from video alone, only **stiffness ÷
  damping** can be measured, not the two separately. They proved this with a
  scaling argument and a *profile likelihood* plot. One extra measurement with
  a known force (a weight) fixes the absolute scale.
- **Main idea 2, honesty:** the fancy physical model was **not** more accurate
  than a one-line exponential. They said so, backed it with paired bootstrap
  confidence intervals, and split the error into noise floor, model error and
  unexplained variation.
- **For us:** PokeWorld has exactly the same structure (motion gives only
  k/m and c/m; the touch channel plays the role of their weight test). Their
  checks (profile likelihood, error decomposition, simple-baseline ladder,
  unit and convergence checks) are the "solver audit" we need, and they
  answer the reviewers' rigour complaints.

---

## 1. The setup

- A toy rubber tyre (75.8 mm across) lies flat. A hand pinches it to about
  half its width, holds it, and lets go.
- It's filmed top-down at 240 fps, with a 10 mm ArUco marker for scale.
- Per frame they measure the tyre's short-axis width $w(t)$ and normalise it:

$$z(t) = \frac{w(t)}{w_\text{rest}}, \qquad z = 1 \text{ means undeformed.}$$

- A "squeeze event" is one pinch-and-release. They used 12 clean events: 6 for
  training (clips 1–2) and 6 for testing (clips 3–4).
- The task: **given only the squeezed width $z_0$ at the moment of release,
  predict $z(t)$ for the next 1.2 s.**

---

## 2. Their models, from simplest to most physical

### 2.1 Null model (the "do nothing" baseline)

$$\hat z(t) = z_0$$

The tyre stays squeezed. This is the analogue of our **persistence** baseline.
Held-out error: 0.343.

### 2.2 First-order model (one time constant)

Start from a spring and a damper with a mass $m$:

$$m\ddot x + c\dot x + kx = 0$$

For soft rubber the mass term is tiny compared with the others (the system is
**overdamped**), so drop it:

$$c\dot x = -kx \quad\Rightarrow\quad x(t) = x_0\, e^{-t/\tau}, \qquad \tau = \frac{c}{k}$$

In terms of the width, with $r$ = the level the tyre settles at:

$$\hat z(t) = r - (r - z_0)\, e^{-t/\tau}$$

There are only **2 parameters**, $\tau$ and $r$. Fitted values: $\tau = 0.143$ s
and $r = 0.978$. Held-out error: **0.036**, which turned out to be the best of
all their models.

### 2.3 Second-order model, and why it collapsed

They kept the mass term. Then the behaviour is set by the damping ratio

$$\zeta = \frac{c}{2\sqrt{mk}}.$$

- $\zeta < 1$: the tyre oscillates (bounces).
- $\zeta \gg 1$: it creeps back with no overshoot, and the slow decay rate is
  $\approx k/c$, the same as the first-order model.

The fit pushed $\zeta$ to **its upper bound** (12 in one fit). That is the
data saying "there is no inertia to see here": $m$ cannot be identified, and
the model reduces to 2.2.

> **Lesson:** a parameter running into its bound is a signal that it is not
> identifiable. It is not a value to report.

### 2.4 The ring model (the physical one)

The tyre's cross-section is modelled as a ring of $N = 16$ nodes
$\mathbf x_i \in \mathbb R^2$. The energy has three parts:

$$E = \underbrace{\tfrac12 k_s \sum_i (\ell_i - \ell_0)^2}_{\text{stretch}}
 + \underbrace{\tfrac12 k_b \sum_i (\theta_i - \theta_0)^2}_{\text{bending}}
 + \underbrace{\tfrac12 k_c \sum_i \max\!\big(0, |y_i| - \tfrac g2\big)^2}_{\text{finger plates}}$$

- $\ell_i$ is the length of edge $i$ and $\ell_0$ its rest length. $k_s = 100$ is
  fixed, so the ring is nearly inextensible.
- $\theta_i$ is the turning angle at node $i$, and $\theta_0 = 2\pi/N$ for a
  circle. They use true large-rotation angles, so the ring **stiffens as it
  flattens**.
- $g(t)$ is the gap between two flat "finger" plates. The plates close to the
  measured $z_0$, then open at a release speed $v$. $k_c$ is a penalty
  stiffness, fixed at 100.

**Dynamics:** overdamped, so there is no $m\ddot x$. Each node slides downhill on
the energy:

$$c\,\dot{\mathbf x}_i = -\frac{\partial E}{\partial \mathbf x_i}$$

Integration uses explicit Euler, with a step chosen for stability
(`dt = min(0.4 / (4 k_s + 110 k_b + 100), 1e-3)`, a CFL-style bound).

**Output:** the ring's vertical extent, times $r$, compared against $z(t)$.

**Free parameters:** $k_b$ (really $k_b/c$, see section 4), the release speed
$v$, and the rest level $r$. **Nothing is fitted per event.**

Result: held-out error 0.040. That's **not better** than the exponential
(0.036). What the ring adds is **physical units and a 3D shape**, not
accuracy. They also stacked 5 rings along the tread (a 3D model); with
full-width contact it moves identically.

---

## 3. How they fit

**Loss: robust least squares (soft-L1).** With residual $\rho_t = \hat z(t) - z(t)$:

$$\min_\theta \sum_t f^2 \cdot 2\left(\sqrt{1 + (\rho_t/f)^2} - 1\right), \quad f = 0.05$$

This behaves like a squared error for small residuals and like an absolute
error for large ones, so pixel-quantisation outliers don't dominate.

**Other fitting details:**
- **Log parameterisation:** they optimise $\log k_b$ and $\log v$, which keeps
  the parameters positive and scales them sensibly. This is the same idea as
  our sigmoid bounds.
- **Multiple starts** (6–12 random initial points), keeping the best one.
  Their first "best" ring variant changed when they added starts, which showed
  its parameters were weakly determined.
- **Frozen after training.** Test clips are never used for fitting.

---

## 4. Identifiability: the core idea

### 4.1 The scaling argument

Take the overdamped law and scale *both* constants by any $\alpha > 0$:

$$(\alpha c)\,\dot x = -(\alpha k)\,x \;\Longleftrightarrow\; c\,\dot x = -k x$$

The trajectory $x(t)$ is **identical**, so no amount of video can tell
$(k, c)$ from $(2k, 2c)$. Only the ratio $k/c = 1/\tau$ is *identifiable*.

### 4.2 Checking it with data: profile likelihood

To test whether parameter $\theta_j$ is identifiable:

1. Fix $\theta_j$ at a value on a grid.
2. Re-optimise **all other** parameters: $\;\text{PL}(\theta_j) = \min_{\theta_{-j}} L(\theta_j, \theta_{-j})$.
3. Plot $\text{PL}(\theta_j) - \min \text{PL}$ against $\theta_j$.
4. Draw a **noise band**: the bootstrap standard deviation of the mean error,
   from resampling events with replacement (about 0.003 here).

How to read it:
- **A V shape rising well above the band:** the data pins $\theta_j$.
- **A flat curve inside the band:** the data can't tell those values apart, so
  $\theta_j$ is not identified.

Their result (`results/identifiability.json`):
- $k_b$: within noise only on $[1.46, 2.79]$, so it is **pinned**.
- Release speed: within noise from 2.46 to 300 (the grid edge), so it is **not
  identified** above about 2.5 diameters/s.

### 4.3 Breaking the tie with a known force

A static weight test supplies the missing scale.
- A 333 g mass ($F = 3.27$ N) sags the standing tyre by $\delta = 7.6$ mm, so

$$K = \frac F\delta \approx 0.43\ \text{N/mm}.$$

- Now $K$ is known in real units. Combined with the video's $\tau$:

$$c = K\tau \approx 430\ \tfrac{\text{N}}{\text{m}} \times 0.145\ \text{s} \approx 60\ \text{N·s/m}.$$

- Thin-ring theory turns $K$ into a bending stiffness $B = EI \approx 2.8\times
  10^{-3}$ N·m², then a Young's modulus of about 0.5–1 MPa.
- They first got $B$ wrong by 2×, because of a coarse mesh and using the outer
  radius instead of the wall centreline. They found it, fixed it, and
  documented it.

> **Pattern: dynamics give ratios; one known force gives the scale.**

---

## 5. How they evaluate (the protocol)

- **Train/test split:** fit on clips 1–2, freeze, test on clips 3–4.
- **Leave-one-clip-out (LOCO):** train on 3 clips and test on the 4th, rotating
  through all four. Every event serves as a test case once. This is the
  primary number, because 6 test events is very few.
- **Exclusion rules decided in advance:** squeezes held < 0.3 s (flicks), and
  events where the hand clearly hadn't let go. They also reported that most
  of the improvement came from these exclusions, not from a better model.
- **No per-event parameters in reported results.** A per-event fit was run
  *once*, as a diagnostic only.
- **Paired bootstrap CI for model comparisons:** for each test event $i$, take
  $d_i = e_i^{\text{model}} - e_i^{\text{baseline}}$. Resample the $d_i$ 4000
  times and take the 2.5% and 97.5% percentiles of the mean. If the interval
  excludes 0, the difference is real. Example: ring A minus first-order =
  +0.0021 [+0.0008, +0.0036], so the ring is **significantly worse**.

---

## 6. How they explain the leftover error (error decomposition)

They split the error into three numbers:
- **Training error ≈ 0.025 for every model.** It doesn't move with model
  complexity, so it is a **measurement floor** (stair-stepped pixel signal).
- **Shared-parameter held-out error ≈ 0.036.** This is what the model really
  achieves on new events.
- **Per-event fit ≈ 0.020.** If each squeeze gets its own τ, the error halves.
  Recovery time varies about 14× between squeezes.

So most of the remaining error is **event-to-event variation the model
cannot explain** (hand release? rubber nonlinearity? contact?). They say
plainly that they could not determine the cause, and that a per-event fit
improves *any* model just by adding a free parameter.

---

## 7. Sanity checks they ran

- **Frame rate from the data:** the 100 Hz room-light flicker shows up at 0.416
  cycles/frame, which proves 240 fps. The file metadata said 30 fps.
- **Gradient check:** the analytic bending force matched a numerical gradient
  of the energy to 1e-8.
- **Mesh convergence:** at 16 vs 96 nodes, predictions changed by ≤ 0.005.
- **Simplicity check:** an instant release (no release parameter at all)
  scored within 0.001 of the fitted release speed, so they dropped the
  parameter.
- **Unfitted output:** the model predicts the tyre's *length*, which was never
  fitted. It gets the direction right and about 60% of the size.

---

## 8. What to take for PhysWM

### 8.1 PokeWorld has the same identifiability structure

Our PokeWorld solver is

$$m\,\dot{\mathbf v} = k\cdot\text{overlap}\cdot\hat{\mathbf n} - c\,\mathbf v
\quad\Longleftrightarrow\quad
\dot{\mathbf v} = \tfrac km\,\text{overlap}\,\hat{\mathbf n} - \tfrac cm\,\mathbf v$$

Scale $(m, k, c) \to (\alpha m, \alpha k, \alpha c)$ and the motion is
unchanged, just like the tyre's $(k, c)$. **From motion alone, only $k/m$ and
$c/m$ are identifiable.**

The touch channel is $\text{touch} = \log(1 + k\cdot\text{overlap}_{\max})$. It
contains $k$ *by itself*, not divided by $m$. So touch plays the role of their
weight test: a direct force reading that sets the scale. Once $k$ is known,
$m = k/(k/m)$ and $c = m\cdot(c/m)$ follow.

What to do:
- Run the probe **with and without the touch token**. Prediction: without
  touch, the R² for the raw θ $(m, k, c)$ collapses, while R² for $(k/m, c/m)$
  stays high.
- This gives the paper a one-paragraph, intuitive explanation of why touch
  matters. It's consistent with Tan et al. (2607.27017), who found stiffness
  readable only when touch is a prediction target.

### 8.2 Profile likelihood for every solver

Define the solver's fit loss over context windows:

$$L(\theta) = \sum_{\text{windows}} \big\| \text{solver}(s_t, a_t; \theta) - s_{t+1} \big\|^2$$

Profile each θ coordinate as in section 4.2, with a bootstrap noise band over
episodes. Predicted outcomes:
- **PokeWorld radii:** flat, because they are never varied. Freeze them.
- **PushT `contact_stiffness` vs `mobility_lin/ang`:** the solver only uses the
  products $k_c\cdot\mu_\text{lin}$ and $k_c\cdot\mu_\text{ang}$. Under
  $(k_c, \mu) \to (\alpha k_c, \mu/\alpha)$ nothing changes, so the profile is
  **perfectly flat**. Merge them into the products.
- **Fetch friction:** flat over [0.05, 1], because MuJoCo uses the max of the
  table's and the object's friction.

This replaces my earlier Jacobian-SVD idea. It's easier to read and gives a
figure reviewers understand.

### 8.3 Error decomposition instead of one adequacy ratio

Report four numbers per environment, all against the real $s_{t+1}$:

1. **Noise floor:** solver with true θ on the *simulator's own* noise, or 0 for
   deterministic simulators. This is the floor no model can beat.
2. **Oracle per-window θ:** the best any identifier could do with this solver.
   This is our `oracle_query`.
3. **Probe θ:** what PhysWM achieves.
4. **Nominal θ:** what you get without inferring anything.

How to read the gaps:
- (2) − (1) = **solver inadequacy**, the part of the error caused by the
  equation itself.
- (3) − (2) = **identification gap**, the part caused by the probe and latent.
- (4) − (3) = **value of inference**, what knowing θ buys you.

The reviewers' "trap" becomes a clean statement: on Fetch, (2) − (1) is large;
on CartPole, (4) − (3) ≤ 0 because θ never varied.

### 8.4 A ladder of simple baselines

Their headline honest result was that the physical model did not beat the
exponential. Our version:

1. Persistence: $\hat s_{t+1} = s_t$.
2. Constant velocity: $\hat x_{t+1} = x_t + \Delta t\, v_t$.
3. **Per-episode local linear model:** fit $s_{t+1} \approx A s_t + B a_t + b$ by
   least squares on the *same context window* the oracle uses.
4. Solver + oracle θ.
5. Solver + probe θ.

If (4) doesn't beat (3), the equation adds interpretability but not accuracy.
That's still a fine claim, as long as it's stated honestly.

### 8.5 Statistics: paired bootstrap over episodes

For every "A beats B" claim (probe vs shuffled, physwm vs posthoc):
- Compute per-episode differences $d_i$.
- Resample the $d_i$ 4000 times and report the mean with a 95% CI.

This is cheap and directly fixes the reviewers' "no significance tests"
complaint (ground rule 4 in `plan-v2.md`).

### 8.6 Sanity checks to add as unit tests

- **Unit/frame consistency:** check $\max |(x_{t+1} - x_t)/\Delta t - v_t|$ on
  logged data. **This would have caught the Fetch bug immediately**: Fetch
  velocities are relative to the gripper and multiplied by $\Delta t$.
- **dt convergence:** halve `dt` and double `substeps`. Predictions should
  barely move. PokeWorld with $k$ up to 8000 is the case to check.
- **Gradient check:** `torch.autograd.gradcheck` on each solver with respect to θ.
- **Bound saturation:** report the fraction of probe θ within 1% of `lo`/`hi`.
  As with their ζ, saturation means the parameter is unidentified or the
  bounds are wrong.
- **Knob sensitivity:** change true θ in the *simulator* and confirm the data
  actually changes. This catches the Fetch friction no-op.

### 8.7 Keep only identifiable parameters

They dropped the release speed once an instant release worked as well. For us:
- Freeze or remove θ dimensions with flat profiles.
- Reparameterise to identifiable combinations where needed: $k/m$, $c/m$ without
  touch, and $k_c\mu$ for PushT.
- Fewer, identifiable parameters make "effective coordinates" a precise claim
  rather than a hedge.

### 8.8 A calibration episode (a new idea)

Their weight test turned a ratio into physical units. Our analogue:
- PhysWM's θ are "effective coordinates", correct up to a transformation.
- Give it **one labelled episode** and fit the map from effective to physical
  (e.g. one scale per parameter).
- Then report how well physical θ are recovered on all other episodes.

This turns the reviewer-praised "effective vs semantic" distinction into a
measurable capability: label-free plus one-shot calibration.

### 8.9 Real-world data without a robot (optional, Phase E-lite)

Their pipeline is a phone at 240 fps, an ArUco marker for scale and a hand as
the actuator. A few hundred filmed pushes or squeezes could give a small
real-world PhysWM data point.
- Downside: the hand occludes the object (their pouch failed for this reason).
- Only worth doing if Phase A finishes early.

---

## 9. What does *not* transfer

- **No learning.** They fit shared parameters per object by optimisation. We
  infer per-episode θ from pixels with an amortised probe, which is harder and
  a different claim.
- **Tiny data:** 12 events and one object. Their CIs are wide, and ours will be
  tighter.
- **Overdamped, inertia-free physics.** PokeWorld and CartPole have real
  inertia, so the second-order terms matter for us.

---

## 10. Concrete next steps

1. Write `scripts/smoke/solver_audit.py` with:
   - profile likelihood (8.2)
   - error decomposition (8.3)
   - local-linear baseline (8.4)
   - unit, dt and gradient checks, bound saturation, knob sensitivity (8.6)
2. Run it on PokeWorld locally, then on CartPole with mass randomisation turned on.
3. Add paired bootstrap CIs to the Phase A aggregator (8.5).
4. Add a touch on/off ablation to Phase A (8.1).
5. Calibration-episode experiment (8.8): one extra eval mode, no retraining.
