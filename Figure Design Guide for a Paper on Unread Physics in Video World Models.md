# Intuitive figures for "The bottom of the hierarchy is filled; the top does not read it"

The figure set I recommend for this paper extends the reference blog's "abstraction hierarchy" drawings with one new case: a tower whose bottom floor is full but sealed off from the floors above. Each later figure then uses one recurring toy, a damped pendulum or a block sliding with friction, and one small set of icons: a magnifying-glass probe, a locked equation box, a frozen-model snowflake and parameter dials. Most published probing figures (Othello-GPT, the space/time world map) show *what* can be decoded. Yours also has to show *why decoding is forced to be physically meaningful*, and the cleanest way to do that is the lock-and-key / "only the right knobs reproduce the motion" picture used by analysis-by-synthesis work (Galileo, gradSim, Physics-as-Inverse-Graphics).

## TL;DR

- **Reuse the reference blog's visual grammar and add a fourth case.** The jchencxh post draws three towers: a full hierarchy, a weak top and a weak bottom. Your paper's claim is a new case, "filled but disconnected": the bottom floor is full of physics dials and the upper floors are present but don't read them. Make that Fig. 1, and close the paper with the same tower plus the feedback arrow (prediction error ÷2–3 at 5 steps).
- **The probing figure should show the probe as a key and the fixed equation as the lock, not as a pipeline.** A small lens reads two or three dials (mass, damping, friction) off a frozen latent. The dials go into a padlocked ODE box, which redraws the motion over measured dots. Default physics (grey dashed) misses the dots and recovered physics (orange) hits them, with 59–64% of the error removed. Add a dial that isn't wired to anything (your dummy parameter) to make the capacity argument visible, in the spirit of Hewitt & Liang's control tasks.
- **Make the evidence figures small multiples built on the same toy.** That means a four-panel controls lineup (untrained encoder, scrambled time, dummy dial, passive motion); a dumbbell chart from raw pixels through V-JEPA 2 L→G to small dynamics-trained models; a latent "phase portrait" coloured by damping, showing that the predictor's output stays constant along the friction direction; and a companion blog with three slider-driven explorables built in D3/Observable, with Manim for the videos.

## Key Findings (what the references teach)

1. **The reference post's metaphor is about height and width.** James Chen's post states the hypothesis that "all scalable objectives fill the abstraction hierarchy as you scale". It wants scaling to compose "both higher level semantics, and the lower level abstractions which support them". It asks "why do we want both this height (builds up) and width (filled at each level)", and it illustrates three images: "Full abstraction hierarchy", "Weak top" (Case 1, which it attributes to MAE) and "Weak bottom" (Case 2, attributed to DINO). It notes that DINO's CLS interface "makes credit assignment hard" for lower-level abstractions. Graphics are credited to (James) Wu Changyang.\[1\] Your abstract's "tall but thin at the bottom" is exactly the post's Case 2. Your result adds a Case 3 the post doesn't draw: **the bottom is filled, but nothing connects it to the top.** That is the single most valuable figure idea here, because it plugs your paper into a vocabulary readers of that blog already have.

2. **Probing figures that work show the decoded object in its native geometry.** Li et al.'s Othello-GPT probe results are shown as an Othello board rather than a table. Gurnee & Tegmark's Figure 1 is a literal world map, with each point "the layer 50 activations of the last token of a place… projected on to a learned linear probe direction".\[2\] The lesson for you: show recovered friction as a *block sliding a recovered distance*, not as an R² bar.

3. **The "decodable vs. used" distinction has a canonical visual form: intervene, then watch behaviour change.** In Li et al.'s intervention figure, one tile is flipped in the probed board and the legal-move heatmap changes.\[3\] Elazar et al.'s amnesic probing "focuses on how the information is being used, rather than on what information is encoded".\[4\] Your feedback-loop experiment is the constructive mirror image of amnesic probing. Amnesic probing removes information to show it was used; you *insert* the probe's estimate to show it *would be* useful but currently isn't read.

4. **Capacity arguments are visualised as two curves or two bars per probe.** Hewitt & Liang define selectivity as task accuracy minus control-task accuracy. In their example, a default MLP probe scores 97.3% on POS but also 92.8% on random control labels (selectivity 4.5). A constrained probe scores 97.2% vs 80.6% (selectivity 16.6).\[5\] Voita & Titov's MDL post plots learning curves where real labels are learned from little data and random labels only by memorisation.\[6\] Your dummy-parameter and untrained-encoder controls are the physics analogues, and they deserve the same "real vs. control" pairing.

5. **Analysis-by-synthesis papers draw a closed loop: guess → simulate → render → compare → update.** gradSim (Jatavallabhula, Macklin, Golemo et al., ICLR 2021) asks on its project site, "Can we accurately identify physical parameters by backpropagating from video pixels, through the simulator?" and reports that "gradSim obtains precise material parameters within 200 iterations of gradient descent". Galileo puts "a 3D physics engine" at the core of its generative model, applied to objects sliding down a ramp.\[7\] Physics-as-Inverse-Graphics estimates parameters "where the differential equations governing the scene dynamics are known, but labeled states or objects are not available".\[8\] Your contribution is to amortise that loop into a *probe on a frozen latent*. The figure should keep the loop but make the probe the only learnable piece.

6. **Recent world-model interpretability work already gives you a "top doesn't read it" precedent.** Joseph et al. (arXiv:2602.07050, ICML 2026) bill their paper as "the first interpretability study to directly examine physical representations inside large-scale video encoders". In V-JEPA 2 and VideoMAE-v2 they find a sharp intermediate-depth "Physics Emergence Zone", and "Physics-related representations peak shortly after this transition and degrade toward the output layers". Esmati et al.'s "Invisible Hand of Physics" paper (arXiv:2606.05328, June 2026) reports that physical plausibility is linearly decodable from video diffusion transformer states, "reaching around 81.27% average accuracy and outperforming dedicated representation-learning baselines such as V-JEPA and VideoMAE" (for the 1.3B Wan model). The signal is absent from the VAE latent input and emerges inside the denoising transformer, "even when their generated outputs violate the same physical laws". Both are natural citations for a "present but unused" panel.

---

## Details: figure-by-figure inspiration and proposed layouts

### Global visual vocabulary (use across all figures)

| Concept | Icon / encoding | Colour |
|---|---|---|
| Low-level physical parameters (mass, damping, friction) | Physical dials/knobs with tick marks; one dial per parameter | Warm amber/orange |
| High-level semantics / predictor | Upper floors of the tower; "next-frame" speech bubble | Cool blue |
| Frozen encoder / world model | Snowflake badge on the box; desaturated fill | Ice blue outline |
| Probe | Small magnifying glass / jeweller's loupe, deliberately tiny | Green |
| Fixed physics equation | Box with padlock, equation printed inside (e.g. ẍ = −(g/l)sinθ − c·θ̇) | Neutral grey |
| Measured motion | Black dots (optical-flow states) | Black |
| Default physics rollout | Dashed grey line | Grey |
| Recovered physics rollout | Solid orange line | Orange |
| Dummy parameter | A dial whose wire ends in mid-air (unplugged plug icon) | Light grey |
| Error | Vertical "gap bars" between line and dots, or a shrinking red ribbon | Red, low saturation |

Keep one toy per figure, and use the same toy in Figs 1–3: a **damped pendulum** (damping dial) and a **block sliding with friction on a ramp** (friction dial). The ramp has a nice built-in equation for the reader. The IRIS benchmark paper gives friction ground truth as μ = tan α − a_measured/(g cos α), which you can print in the padlocked box.\[9\]

---

### Figure 1 — Teaser: "Filled at the bottom, unread from the top"

**References**
- **Filling the hierarchy (reference post)**, https://jchencxh.github.io/blog/filling-the-hierarchy-part-1/. This is a three-tower vocabulary of full / weak top / weak bottom, where height = composition into semantics and width = how filled each level is.\[1\] It works because it's a single, reusable shape: once readers learn "tower = abstraction hierarchy", every later figure can be read at a glance. Caveat: I could read the post's alt text and prose but not see the image pixels, so the colours and exact shapes of its towers should be checked against the originals.
- **The Platonic Representation Hypothesis, Figure 1**, https://arxiv.org/abs/2405.07987 (project page https://phillipi.github.io/prh/). Its caption reads: "Images (X) and text (Y) are projections of a common underlying reality (Z)."\[10\] The figure draws a small real-world scene (Z) feeding a camera branch and a text branch, each ending in an embedding space. It works because one concrete scene anchors an abstract claim, and the reference post itself calls itself "a love letter" to this paper, so the visual lineage is coherent.\[1\]
- **Kenneth Li, "Do Large Language Models learn world models or just surface statistics?" (The Gradient)**, https://thegradient.pub/othello/. The figures show probe geometry for a randomly-initialised vs. trained Othello-GPT, then an intervention case: the "world state in the model's mind before the intervention" vs. after, with changed move predictions.\[11\] It works because the teaser makes the *question* visible: is the board in there?

**Proposed layout (two alternatives)**

*Option A — "Four towers" (recommended).* A horizontal strip of four small towers in the reference post's style:
1. "Ideal": full and tall.
2. "Tall but thin at the bottom" (labelled "what people assume about SSL video encoders"): the bottom floor is nearly empty.
3. **"What we find: filled but unread"**: the bottom floor is full of amber dials (m, c, μ). The upper blue floors are full too, but a visible *gap* or broken staircase separates them, and the predictor's speech bubble says "next frame ✓" while a thought bubble says "why? ✗".
4. "Connected (our feedback)": the same tower with a green magnifying glass reading the dials and an arrow up into the predictor. Annotate it "5-step error ÷2–3".

Underneath, a one-line caption: "The model knows what happens next but not the physics of why. The physics is present; the predictor doesn't read it."

*Option B — "Same next step, different why".* Two sliding blocks start identically: one on ice (low μ), one on rubber (high μ). Top row: the world model's predicted trajectories, which are near-identical ghost outlines (insensitive to μ). Bottom row: the true trajectories, which diverge. To the right, a frozen-snowflake encoder box with a tiny green loupe pulling out the μ dial, which correctly reads "low" vs "high". Headline: "The latent contains μ. The predictor ignores it."

Why this works for your paper: Option A carries the *conceptual* claim in the language of the reference post. Option B carries the *empirical* claim with a toy that needs no explanation. You could use A as Fig. 1 and B as the first panel of Fig. 2.

---

### Figure 2 — The probing process: "a small key for a fixed lock"

**References**
- **gradSim**, https://gradsim.github.io/. The pipeline is simulation guess → differentiable physics → differentiable rendering → compare with video → gradient back to parameters.\[12\] It works because the loop is drawn as a cycle, so the "fit by reproducing motion" logic is visible without equations.
- **Physics-as-Inverse-Graphics (Jaques, Burke, Hospedales, ICLR 2020)**, https://arxiv.org/abs/1905.11169. An encoder → physics engine → coordinate-consistent decoder runs end-to-end on ball-spring, 3-body and pendulum videos, with known ODEs and no labels.\[13\]\[14\] It is the closest precedent for "the equation is fixed; the network has to supply quantities the equation can use".
- **Galileo (Wu, Yildirim, Lim, Freeman, Tenenbaum, NeurIPS 2015)**, https∶//papers.nips.cc/paper/5780-galileo-perceiving-physical-object-properties-by-integrating-a-physics-engine-with-deep-learning. This is analysis-by-synthesis with a physics engine on objects sliding down a ramp and colliding.\[15\] It works because of its concrete, everyday scenario, which also suits your friction story.
- **Hamiltonian Neural Networks blog (Greydanus)**, https://greydanus.github.io/2019/05/15/hamiltonian-nns/. Its Figure 1 is a phase-space comparison: the baseline's orbit spirals inward because of model error, while the HNN's orbit closes.\[16\] The paper reports energy MSE of 0.38 for the HNN against 170 for the baseline on the mass-spring task.\[17\] It works because one glance at a curve's *shape* tells you which model respects physics. Borrow the "shape of the trajectory is the evidence" idea.

**Proposed layout (left → right, one row, plus an error inset)**
1. **Frozen world model** (snowflake badge) receiving a short filmstrip of a damped pendulum. Its latent is drawn as a horizontal strip of coloured cells.
2. **Tiny green loupe** over a few cells. Make it visibly small, a third the height of the encoder. Out of it come **three amber dials**: m, c (damping), plus a **fourth grey dial "d"** whose wire dangles unplugged (the dummy parameter).
3. **Padlocked equation box** with θ̈ = −(g/l) sin θ − (c/m) θ̇ printed inside. The padlock says "fixed, not learned". Only the wired dials enter it.
4. **Output plot**: angle vs. time. Measured states are black dots (from optical flow). Default physics is a dashed grey sinusoid that decays too slowly. Recovered physics is a solid orange curve through the dots. Red gap bars between the dashed line and the dots shrink to slivers for the orange line. Annotate: "−59–64% error vs default physics".
5. A **gradient arrow** curving back from the error to the loupe *only* (not to the encoder or the equation), labelled "train the probe only".

**Caption suggestion**: "No parameter labels. A small probe reads dials from a frozen latent, a fixed equation turns them into motion, and the only training signal is whether that motion matches what was measured."

---

### Figure 3 — Why the bottleneck forces meaning (the capacity argument)

This is the figure most papers skip and reviewers most want. Draw it as its own small figure or as a boxed inset next to Fig. 2.

**References**
- **Hewitt & Liang, "Designing and Interpreting Probes with Control Tasks" (EMNLP 2019)**, https://arxiv.org/abs/1909.03368. Selectivity = task accuracy − control accuracy, where control tasks assign random labels that "can only be learned by the probe itself".\[18\] The memorable numbers: an expressive probe gets 97.3% vs 92.8% (selectivity 4.5), while a constrained one gets 97.2% vs 80.6% (16.6).\[5\] It works because high accuracy plus high control accuracy is shown to be uninformative.
- **Voita & Titov, MDL probing**, paper https://arxiv.org/abs/2003.12298, blog https://lena-voita.github.io/posts/mdl_probes.html. The blog explains that "the linguistic task labels can be learned from a small amount of data, but random labels can be learned (memorized) well only using a large dataset", and plots real vs. control learning curves.\[6\] It works because it turns "is the information there?" into "how much effort does it take to extract it?". That is your argument too: a small probe means little effort, so only information that is truly present counts.
- **Belinkov, "Probing Classifiers: Promises, Shortcomings, and Advances"**, https://arxiv.org/abs/2102.12452. Useful framing text: linear probes tend to have high selectivity and non-linear probes low selectivity.\[19\]

**Proposed visual metaphors (pick one; all three use your exact setup)**
- **Lock and key.** The padlocked equation is a lock with a fixed shape. The probe is a blank key that can only be filed a little (low capacity). A key that opens the lock (reproduces motion) must match the lock's pins, which are the *physical* parameters. A big probe would be "a crowbar": it could force motion matching through any channel, but your equation has no channel except m, c, μ. The dummy dial is a key tooth that touches no pin, so its value doesn't matter and stays flat.
- **Radio with three knobs.** The song (measured motion) can only be matched by turning the knobs that are wired to the circuit. A fourth knob (dummy) is unwired, so turning it does nothing, and a probe that "learns" it shows nothing.
- **Error landscape.** A 2D contour plot of reproduction error over (damping, friction) for one clip. There is a single bowl whose minimum sits on the true parameter (a star). The probe's estimates for many clips are dots clustered at their respective bowl minima. Next to it, the same plot for the dummy dimension is a flat valley: no minimum, no information. This is the most "physics-paper" version and pairs well with the HNN-style "the shape is the evidence" reading.

**Recommended**: the error-landscape panel in the paper, with the lock-and-key as the blog/talk version.

---

### Figure 4 — What the world model's latent contains: "knows what, not why"

**References**
- **Ha & Schmidhuber, "World Models" interactive article**, https://worldmodels.github.io/. A VAE encodes each frame into a low-dimensional z (R^32 for CarRacing), and interactive demos let readers load screenshots and see them reconstructed from z.\[20\]\[21\] The agent can also drive "inside of its own dream".\[22\] It works because the latent is made tangible: you can *see* what z keeps and what it throws away.
- **DreamerV3 (Hafner et al.)**, https://arxiv.org/abs/2301.04104. Figure 4 is a filmstrip with "True" over "Model" rows: given 5 context images and the full action sequence, the model "predicts 45 frames into the future without access to intermediate images". Figure 3 shows the world model encoding inputs into discrete latents z_t, and the actor-critic learning "from trajectories of abstract representations predicted by the world model".\[23\] This is the best template for "the latent predicts what happens next" and so for showing that your predictor *does* get the next frames right.
- **Gurnee & Tegmark, "Language Models Represent Space and Time" (ICLR 2024)**, https://arxiv.org/abs/2310.02207. Figure 1: "Each point corresponds to the layer 50 activations of the last token of a place (top) or event (bottom) projected on to a learned linear probe direction."\[2\] The world map emerges from the probe outputs. It works because the readout is plotted in the target's native coordinates.
- **Joseph et al., "Interpreting Physics in Video World Models" (ICML 2026)**, https://arxiv.org/abs/2602.07050. Layerwise probes on V-JEPA 2 and VideoMAE-v2 show a sharp mid-depth "Physics Emergence Zone", after which "physics signals peak and then weaken toward the output layers".\[24\]\[25\] This is a direct precedent for a layer-wise "where the physics lives vs. where the output is" curve.
- **HNN pixel-pendulum latent plots** (Greydanus et al., https://arxiv.org/abs/1906.01563). The paper notes "the learned latent space bears a strong resemblance to the true phase space of a pendulum".\[26\] It is a template for phase-portrait views of a learned latent.

**Proposed layout (three panels)**
- **(a) "What happens next" — the predictor is good.** A DreamerV3-style filmstrip: true pendulum frames over predicted frames, nearly identical. A small inset prediction-error bar is short.
- **(b) "...but it doesn't care why" — sensitivity test.** Take one start state and *swap* the damping dial (low c vs high c). The true futures diverge (two trajectories fanning apart). The predictor's rollouts from the corresponding latents almost overlap. Draw it as two ghosted pendulum arcs, or as two curves on an angle-vs-time plot where the predicted pair sits between the true pair. Label it "prediction is insensitive to c".
- **(c) Latent geometry.** PCA (or a 2D projection) of latents from many clips. Colour by damping on an amber gradient and draw trajectories as thin lines, so the dominant axes trace a phase-portrait spiral (state). The damping gradient runs along a *thin, low-variance* direction: the "bottom floor" is there, but narrow. Overlay the predictor's iso-output contours (or the gradient of the predicted next state) as faint blue lines running *parallel* to the damping direction. The point: moving along damping doesn't change the prediction. Add a green arrow for the probe's direction, which sits almost orthogonal to the predictor's sensitive directions.

This panel visualises "present but unused" geometrically. The information axis exists (the probe finds it), but the predictor's readout is flat along it. If the real geometry is messier, show (c) as a schematic and put the empirical PCA in the appendix.

**Alternative perspective (a layer-wise "elevator" plot).** The x-axis is encoder depth and the y-axis is the probe's error reduction. Draw the curve rising and then falling toward the output, echoing Joseph et al.'s emergence-zone shape if your data show it. Shade the region "read by the predictor" in blue and the peak "where the physics is" in amber. The gap between them is the paper's thesis.

---

### Figure 5 — Controls and sanity checks: "what the probe can and can't see"

**References**
- **Li et al., Emergent World Representations (ICLR 2023)**, https://arxiv.org/abs/2210.13382, plus the Gradient post. Probe error is reported as falling "from 26.2% on a randomly-initialized Othello-GPT to only 1.7% on a trained Othello-GPT", a randomly initialised model used as the control.\[27\] This is the template for your untrained-encoder control.
- **Hewitt & Liang** (above) for random-label controls, which map to your dummy parameter.
- **Garrido et al., "Intuitive physics understanding emerges from self-supervised pretraining on natural videos"**, https://arxiv.org/abs/2502.11831. The violation-of-expectation paradigm uses paired possible/impossible clips, and the model's surprise is used as a test.\[28\]\[29\] It is a good reference for how to show *paired* clips as a control.

**Proposed layout: a 2×2 small-multiples "lineup"**, the same toy in every panel and the same axes (angle vs time, black measured dots), with an icon in each corner:
1. **Untrained encoder** (icon: TV static in the encoder box). The orange curve collapses toward the grey default; a gap bar shows "≈ no gain".
2. **Scrambled time** (icon: shuffled filmstrip). Frames are shuffled before encoding, and the fit degrades, which shows that the probe reads *motion*, not a single frame's appearance.
3. **Dummy parameter** (icon: unplugged dial). A histogram of the dummy's estimates is flat or uncorrelated with anything. Next to it, the real dials' estimates fall in a tight cloud versus ground truth.
4. **Passive motion** (icon: a pendulum swinging with no actuation, with a "hands-off" symbol). Report what your result shows here. The pattern to communicate is "the probe reads dynamics from how things move".

Put one number above each panel (error reduction vs default physics), with a common baseline line at 0% and your main result's 59–64% band shaded behind for reference. The eye reads "only the real condition reaches the band" in under two seconds.

**Alternative**: a single horizontal bar chart with the same four icons as row labels, which is cheaper but less intuitive. Use it only if space is tight.

---

### Figure 6 — Encoder comparison: "who fills the bottom floor?"

**References**
- **Joseph et al. (2026)**, https://arxiv.org/abs/2602.07050, for layerwise probe curves across V-JEPA 2 sizes (L/H/G) as a precedent for scale comparisons.\[24\]\[25\]
- **The PhysVid benchmark paper, "Inferring Dynamic Physical Properties from Video Foundation Models"**, https://arxiv.org/abs/2510.02311. It introduces PhysVid with synthetic and real videos for elasticity (bouncing), viscosity (flowing liquid) and dynamic friction (sliding), and evaluates oracle methods, generative and self-supervised encoders and MLLMs.\[30\]\[31\] Note the **name collision**: a different 2026 paper, "PhysVid: Physics Aware Local Conditioning for Generative Video Models" (https://arxiv.org/abs/2603.26285), is a video *generator*.\[32\] Cite the 2510.02311 benchmark explicitly to avoid confusion.
- **The reference post's towers**, re-used as glyphs.

**Proposed layout — dumbbell/slope chart with tower glyphs**
- Rows: **raw pixels → V-JEPA 2-L → V-JEPA 2-G → small dynamics-trained model → task-trained world model**.
- X-axis: % of default-physics error removed. One marker shape per dm_control system (circle, triangle, square).
- Draw a **thin connector between L and G** that is nearly vertical or flat, and annotate it "scale doesn't help". Draw raw pixels and V-JEPA 2 as near-neighbours on two of three systems, and the dynamics-trained models far right.
- At the left of each row, a **mini tower glyph** whose bottom-floor fill level equals the row's mean score. Readers instantly map the chart back onto the hierarchy metaphor: generic encoders have thin bottoms, dynamics-trained models full ones.

**Alternative perspective — "what the probe sees"**: for each encoder, show a strip of 3 frames plus a heat overlay of which latent tokens the probe weights most. For raw pixels this lights up the object; for dynamics-trained models it lights up the motion. Use it sparingly; it's an appendix figure.

---

### Figure 7 — Connecting the levels: the feedback loop

**References**
- **Li et al. / Nanda et al. intervention figures**. Nanda's post reports negating the probe direction for one square "and it just worked", changing the model's legal moves (https://www.neelnanda.io/mechanistic-interpretability/othello; paper https://arxiv.org/abs/2309.00941). \[33\] Li et al. show pre/post-intervention move heatmaps.\[34\] Both work because a before/after pair of *behaviour* closes the causal loop.
- **Elazar et al., Amnesic Probing (TACL 2021)**, https://arxiv.org/abs/2006.00995. It argues that high probing performance "does not mean that the probed information is used for predicting the main task".\[35\] This is the conceptual foil for your "present but unused" claim.
- **V-JEPA 2 Figure 1**, https://arxiv.org/abs/2506.09985. The caption describes freezing the video encoder and training "a new action-conditioned predictor… on top of the learned representations".\[36\] This is a precedent for drawing a frozen encoder with a new readout that connects to prediction.

**Proposed layout**
- **Left**: the Fig. 1 tower again, now with a green loop arrow: the loupe reads the amber dials and feeds them *up* into the blue predictor floor (a plug-into-socket icon).
- **Right**: a **rollout fan** plot. Ground truth is black. Without feedback, five-step predictions for low-c and high-c clips are near-identical blue lines. With feedback, they split and track their true curves (orange). Under it, a two-bar inset: "5-step error: without vs with", with a bracket "÷2–3".
- Caption idea: "The bottom of the hierarchy was full all along; one wire from the probe to the predictor lets the top read it."

**Alternative metaphor**: a building with a **dumbwaiter or elevator** whose shaft was missing. The probe installs the shaft, and the parcels (physical parameters) finally reach the upper floors. This works well in a blog post.

---

### Figure 8 (optional) — Transfer without labels

**References**: PhysVid benchmark (https://arxiv.org/abs/2510.02311). IRIS (https://arxiv.org/abs/2603.16432) gives a real-video physical-parameter benchmark with friction ground truth via μ = tan α − a/(g cos α), and also documents that damping ground truth is "fitted" rather than directly measured.\[9\] That caveat is worth mirroring when you describe your real-friction labels.

**Proposed layout**: a paired-dot plot with two dots per property. "Label-free probe (ours)" is drawn as a hollow circle with a crossed-out tag icon. "Label-trained readout" is a filled circle with a tag icon. Rows: PhysVid friction (0.82 vs 0.83 Pearson), PhysVid elasticity (0.69 vs 0.73), real friction video (0.93 vs 0.87 pair AUC). Near-overlap is the message, and on real friction the label-free dot sits *to the right*. Add a thumbnail of the real sliding clip with optical-flow arrows to show where "measured states" come from.

---

## Recommendations: companion blog visualisers (interactive/animated)

These follow the reference post's and Distill's spirit: one concrete toy, direct manipulation, and moving "up and down" between a single example and aggregate views.

1. **"Turn the dial" (core explorable).** A canvas shows a damped pendulum clip (black dots = measured). Sliders for damping and length drive a live ODE integration (orange). A grey dashed default-physics trace stays fixed, and an error meter updates live. A "Let the probe guess" button snaps the sliders to the probe's estimate, so readers feel that the probe's job is exactly "find the slider positions that reproduce the motion". Add a fourth slider labelled "dummy" that visibly changes nothing. This is Bret Victor's prescription in miniature. His essay argues that a designer "needs direct, interactive control over the independent variables of the system", and that "every point on a visual abstraction typically corresponds to a particular concrete state" (https://worrydream.com/LadderOfAbstraction/). \[37\]
2. **"Up the ladder": from one clip to the error landscape.** Next to explorable 1, a 2D heatmap of error over (damping, friction) for the current clip, with the slider state as a draggable point on it. One level up again: a scatter of probe estimate vs true value across many clips, where hovering a dot loads that clip into the pendulum view. This is Victor's "each abstraction from earlier can be seen as a slice" idea applied to your setup.\[37\]
3. **"Probe capacity slider" (Hewitt & Liang made tactile).** One slider grows the probe from linear to a large MLP. Two bars update: the real-parameter fit and the dummy/scrambled-time fit. Readers watch selectivity collapse as capacity grows. If you don't want to train live, precompute 5–6 capacity checkpoints.
4. **"Hierarchy filler" tower.** A tower in the reference post's style with a dropdown of encoders (raw pixels, V-JEPA 2-L, V-JEPA 2-G, dynamics-trained, task-trained). Floor fill levels animate to the measured scores. A toggle "connect probe → predictor" draws the feedback wire and animates the rollout fan collapsing onto truth.
5. **"Same next frame, different physics" side-by-side.** Two blocks (ice vs rubber) play the world model's rollout and the true motion simultaneously. A "scramble time" toggle shuffles frames to show the control.
6. **Latent explorer (Ha & Schmidhuber-style).** A 2D projection of latents, colour-coded by a parameter. Brushing a region plays the clips inside it, and clicking a point decodes or replays its clip. This mirrors the World Models article's demos that let readers load screenshots and see them reconstructed from z.\[21\]

**Tools**
- **Paper figures**: matplotlib (with a fixed style sheet using the palette above) for data panels; TikZ or Figma/Illustrator for the tower, dials, padlock and loupe icons. Draw icons once in Figma and export as SVG so they're identical across all figures.
- **Blog explorables**: D3.js or Observable Plot inside an Observable notebook, or Svelte + D3 for a standalone page. A pendulum or sliding-block ODE needs only a few lines of RK4 in JavaScript, so no physics engine is required for the toys. Precompute model outputs (probe estimates, rollouts, PCA coordinates) as JSON.
- **Animations/videos**: Manim, which describes itself as "an engine for precise programmatic animations, designed for creating explanatory math videos" (https://github.com/3b1b/manim; community edition on PyPI as `manim`).\[38\]\[39\] Use it for the "turn the dial until the curve fits" animation and the "tower gets connected" sequence.
- **Distill-style layout**: margin notes, figures interleaved with text, one idea per figure. Distill's "Research Debt" (https://distill.pub/2017/research-debt/) argues that good explanation is real research work ("research distillation is the opposite of research debt").\[40\] Cite it when you justify the blog.

## Recommendations: general craft rules for this paper's figures

- **One toy, one palette, one icon set across all figures.** The reference post's strength is a single reusable shape; your pendulum/block plus tower plays that role.
- **Plot readouts in native coordinates.** Show recovered friction as distance slid and recovered damping as an envelope decay, not only as R², following Gurnee & Tegmark's map and Li et al.'s board.
- **Always pair "real" with "control" in the same panel.** Do this à la Hewitt & Liang and Voita's real-vs-random learning curves.
- **Show behaviour change, not just decodability, for any "used/unused" claim.** Follow the Othello-GPT intervention figures and amnesic probing.
- **Make the probe visually small.** Its smallness is half your argument, so draw the loupe far smaller than the encoder.
- **Lock the equation visually** (a padlock or grey fill), so readers see that the only learnable thing is the probe.
- **Lead with the claim in the caption's first sentence**, e.g. "The physics is present but unread", then explain the encodings.
- **Borrow teaser structure from strong conceptual Figure 1s.** Platonic Representation Hypothesis (one concrete scene → two projections → shared Z), Toy Models of Superposition (https://transformer-circuits.pub/2022/toy_model/index.html: a row of 2D arrow plots where feature geometry changes from two orthogonal arrows to antipodal pairs to a pentagon as sparsity increases), and DreamerV3 (True-vs-Model filmstrip).\[41\] All three use small multiples of a single simple object.

## Caveats

- **Reference images not directly inspected.** I could read the reference post's text and image alt text ("Full abstraction hierarchy", "Weak top…", "Weak bottom…") but not the image pixels. Check the exact visual style (colours, block shapes) against the originals before mimicking it, and credit the graphics' author (Wu Changyang) if you adapt them closely.
- **Some figure descriptions are from captions and prose, not images.** These cover Platonic Rep. Figure 1, Toy Models, V-JEPA 2 Figure 1, DreamerV3 and Gurnee & Tegmark. Verify colour and layout specifics before citing them as "in the style of".
- **Several cited works are recent preprints.** These include Joseph et al. (arXiv:2602.07050, at ICML 2026), "The Invisible Hand of Physics" (arXiv:2606.05328, submitted 3 June 2026) and IRIS. Their numbers are as reported by the authors and not independently replicated.
- **"Decodable ≠ hidden".** A late-2026 preprint ("Probing Physics in Motion Diffusion Models Against Their Own Estimate", https://arxiv.org/abs/2611.24423) argues that "know more than they show" comparisons can measure "how easily a readout extracts the information" rather than whether the model hides anything.\[42\] Your feedback-loop result (it improves prediction) is the right defence, so make Fig. 7 prominent.
- **Control tasks have known limits.** "Probing via Prompting" (https://arxiv.org/abs/2207.01736) shows control-task accuracy also depends on the representation, not only on the probe's expressivity.\[43\] Present the dummy-parameter and untrained-encoder controls as complementary, not as a single selectivity number.
- **The latent-geometry panel (Fig. 4c) is a hypothesis-shaped schematic.** Draw it from your actual PCA/probe directions. If the parameter direction isn't low-variance or orthogonal to the predictor's sensitivity in your data, change the drawing rather than the data.

## Sources

1. [Are all scalable objectives alike?](https://jchencxh.github.io/blog/filling-the-hierarchy-part-1/)
2. <https://arxiv.org/html/2310.02207>
3. [(A) explains how we intervene on a board tile. Here, we only want to...](https://www.researchgate.net/figure/A-explains-how-we-intervene-on-a-board-tile-Here-we-only-want-to-flip-one-tile-eg_fig1_364690347)
4. [\[2006.00995\] Amnesic Probing: Behavioral Explanation with Amnesic Counterfactuals](https://arxiv.org/abs/2006.00995)
5. [Designing and Interpreting Probes with Control Tasks](https://www.alphaxiv.org/abs/1909.03368)
6. [Information-Theoretic Probing with MDL](https://lena-voita.github.io/posts/mdl_probes.html)
7. [Galileo: Perceiving physical object properties by integrating a physics engine with deep learning - Korea Advanced Institute of Science and Technology](https://pure.kaist.ac.kr/en/publications/galileo-perceiving-physical-object-properties-by-integrating-a-ph/)
8. [Physics-as-Inverse-Graphics: Unsupervised Physical Parameter Estimation from Video - University of Edinburgh Research Explorer](https://www.research.ed.ac.uk/en/publications/physics-as-inverse-graphics-unsupervised-physical-parameter-estim/)
9. [IRIS: A Real-World Benchmark for Inverse Recovery and Identification of Physical Dynamic Systems from Monocular Video](https://arxiv.org/pdf/2603.16432)
10. [The Platonic Representation Hypothesis](https://arxiv.org/html/2405.07987)
11. [Large Language Model: world models or surface statistics?](https://thegradient.pub/othello/)
12. [gradSim: Differentiable simulation for system identification and visuomotor control](https://gradsim.github.io/)
13. [\[PDF\] Physics-as-Inverse-Graphics: Unsupervised Physical Parameter Estimation from Video](https://www.semanticscholar.org/paper/Physics-as-Inverse-Graphics%3A-Unsupervised-Physical-Jaques-Burke/27dc822af71403897cbee3594d9866b935adee39)
14. [Physics-as-Inverse-Graphics: Unsupervised Physical Parameter Estimation from Video — Lacuna](https://lacuna.tiptreesystems.com/work/physics-as-inverse-graphics-unsupervised-physical-parameter-estimation-from/wrk_bb4c3d50f135340cf462f1a0df768249)
15. [Galileo: Perceiving Physical Object Properties by Integrating a Physics](https://pdfs.semanticscholar.org/d725/f6ac9ad1168ccc779607c31199caebb1983f.pdf)
16. [Hamiltonian Neural Networks Sam Greydanus Google Brain sgrey@google.com](https://proceedings.neurips.cc/paper/2019/file/26cd8ecadce0d4efd6cc8a8725cbd1f8-Paper.pdf)
17. [Hamiltonian Neural Networks — Lacuna](https://lacuna.tiptreesystems.com/work/hamiltonian-neural-networks/wrk_07a247accf6a3a49c34fd6bfe00d9a4e)
18. [Information-Theoretic Probing with Minimum Description Length](https://arxiv.org/pdf/2003.12298)
19. [Probing Classifiers: Promises, Shortcomings, and Advances](https://arxiv.org/pdf/2102.12452)
20. [World Models](https://worldmodels.github.io/)
21. [World Models](https://arxiv.org/pdf/1803.10122)
22. [World Models](https://zenodo.org/records/1207631)
23. <https://arxiv.org/pdf/2301.04104>
24. [Interpreting Physics in Video World Models](https://arxiv.org/html/2602.07050v1)
25. [Interpreting Physics in Video World Models](https://www.alphaxiv.org/abs/2602.07050)
26. [Hamiltonian Neural Networks Sam Greydanus Google Brain sgrey@google.com Misko](https://arxiv.org/pdf/1906.01563)
27. [That Kenneth Li Othello paper is great. The accompanying blog post https://thegr...](https://news.ycombinator.com/item?id=34797618)
28. [\[PDF\] Intuitive physics understanding emerges from self-supervised pretraining on natural videos](https://www.semanticscholar.org/paper/Intuitive-physics-understanding-emerges-from-on-Garrido-Ballas/c5e7e68a6214f5f2726b5d1845968e5f93fcef1c)
29. [\[Literature Review\] Intuitive physics understanding emerges from self-supervised pretraining on natural videos](https://www.themoonlight.io/en/review/intuitive-physics-understanding-emerges-from-self-supervised-pretraining-on-natural-videos)
30. [Inferring Dynamic Physical Properties from Video Foundation Models](https://arxiv.org/pdf/2510.02311)
31. [\[Literature Review\] Inferring Dynamic Physical Properties from Video Foundation Models](https://www.themoonlight.io/en/review/inferring-dynamic-physical-properties-from-video-foundation-models)
32. [PhysVid: Physics Aware Local Conditioning for Generative Video Models](https://www.alphaxiv.org/abs/2603.26285)
33. [Actually, Othello-GPT Has A Linear Emergent World Representation — Neel Nanda](https://www.neelnanda.io/mechanistic-interpretability/othello)
34. [Published as a conference paper at ICLR 2023 EMERGENT WORLD REPRESENTATIONS:](https://arxiv.org/pdf/2210.13382)
35. [Amnesic Probing: Behavioral Explanation with Amnesic Counterfactuals](https://direct.mit.edu/tacl/article/doi/10.1162/tacl_a_00359/98091/Amnesic-Probing-Behavioral-Explanation-with)
36. [V-JEPA 2: Self-Supervised Video Models Enable Understanding, Prediction and Planning](https://arxiv.org/html/2506.09985)
37. [Up and Down the Ladder of Abstraction](https://worrydream.com/LadderOfAbstraction/)
38. [manim · PyPI](https://pypi.org/project/manim/)
39. [GitHub - 3b1b/manim: Animation engine for explanatory math videos · GitHub](https://github.com/3b1b/manim)
40. [Distillation and research debt — EA Forum](https://forum.effectivealtruism.org/posts/EbvJRAvwtKAMBn2td/distillation-and-research-debt)
41. [Toy Models of Superposition](https://transformer-circuits.pub/2022/toy_model/index.html)
42. [Probing Physics in Motion Diffusion Models Against Their Own Estimate](https://arxiv.org/pdf/2611.24423)
43. [Probing via Prompting](https://arxiv.org/pdf/2207.01736)
