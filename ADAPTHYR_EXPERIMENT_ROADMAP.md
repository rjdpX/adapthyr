# ADAPTHYR — Incremental Research and Experiment Guide

> Intelligence Beyond Fixed Weights.

**Project:** Learning Reusable Movement Representations through Generative Adapter Spaces for Continual Robotic Skill Learning  
**Purpose:** A practical, step-by-step guide for learning, implementing, and validating the research idea.  
**Status:** Proposed plan; experiments have not yet been executed.

## 1. What are we trying to prove?

Our main research question is:

**Can a robot learn a reusable space of neural network parameters from previous tasks, so that learning a new, related task requires less new data or training?**

Normally, we train separate adapter parameters for each task. In ADAPTHYR, we want to learn a shared generator (a hypernetwork) that produces those parameters from a small task representation, called a latent vector.

$$
\Delta\theta_i = G_\phi(z_i)
$$

- $z_i$: a small vector representing task $i$.
- $G_\phi$: the hypernetwork, with trainable parameters $\phi$.
- $\Delta\theta_i$: the adapter parameters generated for task $i$.
- $\theta_0$: the frozen backbone parameters shared by all tasks.

The resulting model uses the frozen backbone and the generated adapter to perform the task.

```mermaid
flowchart TD
    Z[Task latent vector z] --> G[Hypernetwork G]
    G --> A[Generated adapter parameters]
    X[Input or robot observation] --> P[Backbone with adapter]
    A --> P
    B[Frozen backbone parameters] --> P
    P --> Y[Prediction or robot action]
```

### What would count as promising evidence?

A generator trained on previous tasks helps us learn unseen tasks using fewer observations or less adaptation effort than appropriate baselines, while maintaining comparable accuracy. Later, we will investigate whether previously learned skills survive sequential training.

**What does not count as proof:** generating weights successfully, fitting training tasks, or making a visually attractive latent-space plot. These are useful checks, but they do not establish transfer, movement reuse, continual learning, or novelty.

## 2. Overall plan

| Level | Environment | Question | Main checkpoint |
|---|---|---|---|
| 1 | Synthetic functions | Can generated parameters help learn unseen functions? | Few-shot adaptation comparison |
| 2 | 2D point robot | Can the same mechanism help learn new movements? | Held-out movement rollout performance |
| 3 | LIBERO | Does the mechanism help real robotic manipulation tasks in simulation? | Held-out task success and retention |

LIBERO environment exploration (E00) can run independently of Level 1. Do not integrate neural networks into LIBERO until the relevant foundations are understood.

## 3. How to work through this guide

For every step, follow this cycle:

1. Understand the objective and mathematics.
2. Write down the expected inputs, outputs, and behavior.
3. Review the smallest possible implementation plan.
4. Approve the plan before implementing it.
5. Implement only that component.
6. Read the code and explain each important line, tensor shape, and trainable parameter.
7. Run the tests and compare expected behavior against actual behavior.
8. Record results, failures, and questions.
9. Approve the checkpoint before starting the next step.

A successful run is not enough. We must understand why it works. If a test fails, investigate it before adding another component. If the scientific hypothesis is not supported, record that result rather than hiding it.

---

# Level 1 — Learning a family of functions

## 4. Experiment setup

Start with the following simple family:

$$
f_a(x)=a\sin(x), \qquad x\in[-\pi,\pi]
$$

| Task | Amplitude | Function | Role |
|---|---:|---|---|
| A | 1 | $\sin(x)$ | Training |
| B | 2 | $2\sin(x)$ | Training |
| C | 3 | $3\sin(x)$ | Training |
| D | 1.5 | $1.5\sin(x)$ | Held-out interpolation |
| E | 4 | $4\sin(x)$ | Held-out extrapolation |

Interpolation means learning a task between previously seen tasks. Extrapolation means learning outside that range. Neither D nor E should be used to train the shared generator or choose its hyperparameters.

This is intentionally a very easy problem. A single observation away from a sine zero can identify the amplitude analytically if the function family is known. Therefore, this experiment is a debugging and learning exercise, not proof of a novel research method.

### Suggested initial settings (not fixed requirements)

| Setting | Starting value |
|---|---|
| Device | CPU |
| Python library | PyTorch |
| Training samples per source task | 128 |
| Dense test samples per task | 256 |
| Backbone | MLP: 1 → 32 → 32 → 1, tanh activations |
| Loss | Mean squared error (MSE) |
| Optimizer | Adam |
| Learning rate | 0.001 |
| Initial seed | 42 |
| Training steps | Start with 1,000; inspect convergence before changing |

These are proposed defaults. Keep settings fixed across comparisons where appropriate and document any changes. Use distinct training and test inputs. For held-out tasks, use a small adaptation set and a separate test set. Never tune on test results.

## 5. E01.1 — Train a single-task MLP

**Objective:** Learn how a neural network approximates a simple function.

### E01.1a — Generate data (start here)

Generate scalar inputs $x$ and calculate their target values $y=\sin(x)$.

$$
X\in\mathbb{R}^{N\times 1},\qquad Y=\sin(X)\in\mathbb{R}^{N\times 1}
$$

A tensor of shape `(128, 1)` contains 128 examples with one feature per example.

**Do:** Create a small script that produces reproducible training samples, a separate test grid, prints the shapes and a few values, and plots the training points and true sine curve. Use the analytical checks $\sin(0)=0$, $\sin(\pi/2)=1$, and $\sin(-\pi/2)=-1$.

**Check:** Correct shapes, finite values, correct numerical examples, no shared training/test samples (within numerical tolerance), and the expected sine curve.

**Understand:** Why do we use two-dimensional tensors? Why do we need a separate test set?

- [ ] I understand how the data is generated and can run the script myself.
- [ ] Data checks pass and I approve the next step.

### E01.1b — Create the MLP and inspect the forward pass

A linear layer calculates $h=Wx+b$. An activation such as tanh introduces nonlinearity. Our full model produces $\hat y=f_\theta(x)$.

**Do:** Create the small MLP. Pass a batch through it without training. Print input/output shapes and parameter shapes.

**Check:** A batch of shape `(N, 1)` produces predictions of shape `(N, 1)`. All outputs are finite. Confirm which parameters are trainable.

**Understand:** What are weights and biases? Why do we need nonlinear activations?

- [ ] I can explain the forward pass and approve the next step.

### E01.1c — Calculate the loss

$$
\mathcal L=\frac{1}{N}\sum_{j=1}^N(\hat y_j-y_j)^2
$$

**Do:** Calculate MSE for the untrained model and verify a tiny example manually (targets `[0, 1]`, predictions `[1, 1]`, MSE `0.5`).

**Check:** The loss is a nonnegative scalar; identical targets and predictions give zero loss.

- [ ] I understand the loss and approve the next step.

### E01.1d — Perform one training update

**Do:** Understand `optimizer.zero_grad()`, the forward pass, `loss.backward()`, and `optimizer.step()`. Inspect gradients and compare weights before and after one update.

**Check:** Gradients are finite, at least one trainable parameter changes, and gradients have the expected shapes. A single update need not always decrease loss.

**Understand:** Backpropagation calculates gradients; the optimizer uses them to update parameters.

- [ ] I understand one training update and approve the training loop.

### E01.1e — Train and evaluate

**Do:** Repeat the update, record training loss, evaluate on held-out inputs, and plot predicted versus true sine curves.

**Check:** Loss improves from initialization and held-out predictions closely match the target. A provisional target is test MSE below 0.01; review this threshold before running. Save the trained model, settings, and plots.

- [ ] I can explain the complete training loop and reproduce the result.
- [ ] E01.1 approved.

## 6. E01.2 — Freeze the backbone and introduce one adapter

**Objective:** Adapt the trained model without changing its original parameters.

A simple illustrative adapter is a linear map on frozen hidden features $h(x)$:

$$
\hat y=f_{\theta_0}(x)+w^\top h(x)+b
$$

Here $w,b$ form the trainable adapter. The exact adapter design is provisional; a scalar output correction is another simpler option, but may make the later transfer comparison trivial.

**Do:** Load the trained Task A model, freeze it, introduce a small adapter, and train only the adapter for Task B.

**Check:** Compare backbone parameters before and after training; they must remain identical. Confirm adapter parameters update, test error improves, and Task A's original model remains usable.

**Understand:** Why freeze the backbone? What is the difference between an adapter and the entire network?

- [ ] E01.2 approved.

## 7. E01.3 — Learn independent task adapters

**Objective:** Establish a reference method against which generated adapters can be compared.

**Do:** Keep the same frozen backbone. Train separate adapters for B and C. Use the original Task A policy or its zero residual adapter as the A reference. Store the task-to-adapter mapping and evaluate each task.

**Check:** Selecting the correct adapter produces the appropriate amplitude; training C does not change B's saved adapter. Record test MSE and adapter parameter counts.

- [ ] E01.3 approved.

## 8. E01.4 — Learn how a hypernetwork generates weights

**Objective:** Understand the mechanism before connecting it to the backbone.

If an adapter needs $P$ parameters and the task vector has dimension $d$, a hypernetwork maps $\mathbb R^d$ to $\mathbb R^P$.

**Do:** Build a tiny MLP that takes a scalar task descriptor and returns a vector of adapter parameters. Inspect the vector and reshape it into the required weight and bias tensors. Test the gradient path from a small downstream loss back into the generator.

**Check:** Correct output size, finite gradients, and generator parameters update when trained. Do not copy generated tensors into parameters using operations that detach them from the computation graph. Use functional tensor operations.

- [ ] E01.4 approved.

## 9. E01.5 — Train generated adapters on known tasks

**Objective:** Check if one shared generator can represent multiple task adapters.

Use the initial task descriptors $z_A=1$, $z_B=2$, and $z_C=3$.

$$
\Delta\theta_i=G_\phi(z_i)
$$

Train the generator using prediction error on A, B, and C, with the backbone frozen. For the initial experiment the descriptors are fixed and supplied; they are not learned semantic embeddings.

**Do:** Start with one task, verify the forward and backward pass, then add the other tasks to training. Evaluate each generated adapter separately.

**Check:** Generated adapters achieve comparable errors to independent adapters under an agreed tolerance. Record errors for every task, not only the average. Confirm the backbone stays frozen.

- [ ] E01.5 approved.

## 10. E01.6 — Test adaptation to an unseen function (key checkpoint)

**Objective:** Test whether previously learned parameters help us adapt to a new task.

Freeze the backbone and trained hypernetwork. Give the model only $K$ observations from Task D, without supplying its true amplitude. Initialize a new latent vector and optimize it:

$$
z_D^*=\arg\min_z\frac{1}{K}\sum_{k=1}^K\left[f_{\theta_0,G_\phi(z)}(x_k)-y_k\right]^2
$$

**Do:** First run a smoke test with a few observations, for example $K=5$. Verify that only the latent vector changes. Evaluate predictions on separate inputs. Repeat with Task E only after the interpolation protocol is understood.

**Check:** Adaptation loss and held-out test error, unchanged generator/backbone parameters, finite latent gradients, and sensitivity to latent initialization. Ensure samples are not all near sine zeros.

### E01.6a — Compare four methods

| Method | What is trained before adaptation? | What changes for a new task? |
|---|---|---|
| Independent adapter | Shared backbone and source adapters | New adapter weights |
| Direct latent conditioning | Shared task-conditioned model on A/B/C | New latent vector |
| Untrained generator | Shared backbone; random frozen generator | New latent vector |
| ADAPTHYR | Shared backbone and trained generator on A/B/C | New latent vector |

Add a simple analytical sine-amplitude fit as a sanity-check reference, not as a neural architecture baseline. It exposes how easy this particular problem is.

Implement and validate each comparison method separately. For direct conditioning, use the same task descriptors and source data where practical; freeze the conditioned model during target adaptation. For independent adapters, disclose initialization and optionally compare both fresh and source-informed initialization. Use the same target samples and test set for each method. Report total stored parameters and new-task trainable parameters separately. Match adaptation data, use comparable capacity where practical, and report optimization steps and runtime; do not claim exact fairness if the models differ.

### E01.6b — Repeat and evaluate

Start with $K=5$ and one seed to debug. Once correct, consider $K=1,2,5,10,20,50$ and five seeds, using identical adaptation samples across methods for each seed. Add multiple held-out amplitudes and eventually a harder family (for example amplitude and phase variation) after approval. Keep development tasks separate from final test tasks.

| Metric | Why it matters |
|---|---|
| Held-out test MSE | Accuracy on the new task |
| Error versus number of observations | Sample efficiency |
| Error versus optimization steps | Adaptation efficiency |
| Adaptation runtime | Practical cost |
| Trainable and total parameters | Model size and adaptation cost |
| Mean and variability across seeds/tasks | Reliability |

**Promising result:** The trained generator consistently improves low-data test error over the independent and random-generator baselines, with competitive performance against direct conditioning. Report if the advantage disappears against stronger baselines. Faster convergence without better test error is a different result from improved sample efficiency.

**If it fails:** Check data leakage, adapter capacity, gradient flow, latent initialization, optimization settings, and generator generalization. Do not change the test protocol after viewing results to manufacture a positive outcome.

**Interpretation:** Success on sine functions validates the mechanism under a controlled setup. It does not establish robotics novelty. Failure is a reason to diagnose this setup, not proof that every possible generative adapter method fails.

- [ ] All four methods validated independently.
- [ ] Comparisons repeated and recorded.
- [ ] Results reviewed; decision made whether to advance, revise, or stop.

---

# Level 2 — Learn reusable movements

## 11. Move from functions to a 2D point robot

No physics engine is necessary at first. Represent position by $s_t=[x_t,y_t]$ and velocity action by $u_t=[v_x,v_y]$.

$$
s_{t+1}=s_t+\Delta t\,u_t
$$

An expert controller can create demonstrations using $u_t=k_p(g-s_t)$, where $g$ is the goal. Choose a stable step size, optionally clip velocity, and stop when the goal is reached within a chosen tolerance.

Train on several directions (for example 0°, 30°, 60°, 90°) and hold out 45°. Start at the same position, then introduce varied starting positions only after the first rollout works.

| Step | Objective and small action | Validation gate |
|---|---|---|
| E02.1a | Build the point dynamics and expert controller | Numerical one-step check; expert reaches goal |
| E02.1b | Generate state-action demonstrations and train one policy | Low action error and successful closed-loop rollouts |
| E02.1c | Train independent and generated adapters for several targets | Each known target is reached reliably |
| E02.2 | Adapt to a held-out direction using few demonstrations | Compare rollout success, final position error, data and adaptation cost |
| E02.3a | Introduce curved trajectories and movement segments, if useful | Track trajectory error and completion |
| E02.3b | Learn tasks sequentially without a retention mechanism | Measure how old-task performance changes |
| E02.4 | Introduce one retention mechanism, such as preserving generated adapter outputs for old latents | Compare new-task performance and old-task retention against no retention |

Include a conventional goal-conditioned policy with access to equivalent task information, as simple reaching can be solved easily without generated parameters. Distinguish target-coordinate conditioning from learning a latent vector using demonstrations; report what information each method receives.

For continual learning, evaluate all previously learned tasks after each training stage. Keep a performance matrix $R_{i,j}$: performance on task $j$ after learning task $i$. For a higher-is-better metric, forgetting for task $j$ can be measured as the best past score minus its final score. Use the opposite convention for error metrics. Independent frozen adapters provide a useful retention and storage reference.

**Gate to Level 3:** Demonstrate correct closed-loop behavior and a credible adaptation comparison. If transfer is weak, diagnose it before adding robotic complexity. Curved movements and composition are optional extensions, not prerequisites for basic LIBERO integration.

---

# Level 3 — Minimal LIBERO experiments

## 12. E00 — Connect to LIBERO (independent learning track)

**Objective:** Understand how ADAPTHYR communicates with the robot simulator. No neural network training.

```mermaid
flowchart TD
    A[ADAPTHYR Python script] --> B[LIBERO benchmark and task]
    B --> C[robosuite environment and controller]
    C --> D[MuJoCo physics simulation]
    D --> C
    C --> A
```

Inspect the existing environment, Python version, dependencies and installed LIBERO API before installing or modifying anything. Use the actual supported API rather than assumed method signatures.

- [ ] Import LIBERO and list available benchmark suites and tasks.
- [ ] Select a single task and initialize its environment.
- [ ] Reset and inspect observation keys, shapes, and meanings.
- [ ] Inspect the action dimensions, valid ranges and controller semantics.
- [ ] Send one valid, simple action and inspect the returned observation, reward and termination information.
- [ ] Render or save a frame and close the environment properly.

**Gate:** I can explain the reset/step cycle and observation/action flow. One script and a README are enough.

## 13. Robotic learning steps

| Step | Objective | What to do | Validation gate |
|---|---|---|---|
| E03.1 | Understand demonstrations | Load one recorded trajectory; inspect state, action, length and data format | Correctly visualize or inspect observation-action pairs |
| E03.2 | Establish a single-task policy | Train a small behavioral cloning model; use low-dimensional observations if suitable | Evaluate actual simulator rollouts, not only training loss |
| E03.3 | Adapt to related tasks | Freeze backbone; train independent adapters | Compare task success and frozen parameter checks |
| E03.4 | Introduce generative adapters | Use the already validated generator mechanism | Check gradients, generated weights and known-task success |
| E03.5a | Test held-out robotic tasks | Adapt using limited demonstrations; compare baselines | Compare success rate, adaptation data/time, and storage |
| E03.5b | Test continual learning | Introduce new tasks sequentially and evaluate old tasks | Measure forgetting and retention, with and without the retention mechanism |

Choose actual LIBERO tasks only after inspecting the available suites and demonstrations. Prefer a small set of related tasks with consistent observations/actions. Keep held-out tasks and evaluation episodes separate from training. Use consistent initial-state evaluation protocols and multiple seeds where feasible. Avoid large vision-language models, camera encoders, or costly training until needed.

---

# 14. Master progress tracker

Use the following identifiers consistently in filenames and research notes. The substeps in this guide refine the earlier 16-milestone roadmap without renumbering the main milestones.

- [ ] E00 — LIBERO environment exploration (parallel track)
- [ ] E01.1 — Single-task MLP
- [ ] E01.2 — Frozen backbone and adapter
- [ ] E01.3 — Independent adapters
- [ ] E01.4 — Hypernetwork fundamentals
- [ ] E01.5 — Generated adapters for known tasks
- [ ] E01.6 — Unseen-task adaptation and baseline comparisons **(first scientific checkpoint)**
- [ ] E02.1 — 2D movement learning
- [ ] E02.2 — Unseen movement adaptation
- [ ] E02.3 — Sequential learning (optional movement complexity first)
- [ ] E02.4 — Retention mechanism
- [ ] E03.1 — LIBERO demonstrations
- [ ] E03.2 — Single-task robotic policy
- [ ] E03.3 — Independent robotic adapters
- [ ] E03.4 — Robotic generative adapters
- [ ] E03.5 — Robotic transfer and retention

# 15. Minimal codebase organization

Preserve existing files and follow the approved repository structure. The following is an example of what we need when starting implementation, not a request to scaffold everything immediately.

```text
adapthyr/
├── AGENTS.md
├── README.md
├── ROADMAP.md
├── src/
│   └── adapthyr/
│       └── models/                 # Add reusable models when needed
├── experiments/
│   ├── synthetic/
│   │   └── e01_1_single_task_mlp/
│   │       ├── README.md
│   │       └── run.py
│   └── robotics/
│       └── e00_libero_exploration/  # Only when approved
│           ├── README.md
│           └── run.py
├── tests/                          # Add tests with each component
├── outputs/                        # Generated results; Git ignored
├── research/
│   ├── PROJECT_CONTEXT.md
│   ├── PAPER_INDEX.md
│   ├── PROGRESS.md
│   └── DECISIONS.md
└── closely-connected-papers/       # Preserve existing papers
```

Keep mathematical components in `src/adapthyr/` once they need reuse. Experiment scripts should assemble those components rather than duplicate their implementation. For the first data-generation exercise, a single script is sufficient. Avoid premature abstractions, classes, configuration systems and dependencies.

# 16. Record each experiment

Use this template in the experiment README or existing progress document:

```markdown
## Experiment ID and title
- Research question:
- Objective:
- Prerequisites:
- Mathematical formulation:
- Expected input/output shapes:
- Files changed:
- Run command:
- Configuration, seed and environment:
- Expected behavior and acceptance criteria:
- Actual results (including failures):
- Trainable/frozen parameters:
- Tests performed:
- Result locations and Git commit, if available:
- What I learned:
- Open questions:
- Status: proposed / approved / implemented / validated / reviewed
- Next step (requires approval):
```

Store actual metrics, plots, checkpoints and run metadata separately from source code. Save exact data splits, seed, software versions and experiment settings. Record literature-derived claims with original paper references. Do not invent results or citations.

# 17. Your immediate next action

Start with **E01.1a only**. Do not implement an MLP yet. First create and understand the dataset. In Pi, from your existing ADAPTHYR workspace, use this prompt:

> Read AGENTS.md and the existing ADAPTHYR research context. Follow the incremental experiment guide and focus exclusively on E01.1a: synthetic data generation for y = sin(x). First inspect the existing workspace and propose the smallest possible implementation using the existing environment. Explain how to generate reproducible training samples and a separate test grid over [-pi, pi], the mathematical formulation, tensor dimensions, expected plots, and validation checks. Propose the exact file paths and run command. Do not write code or install dependencies until I approve. After approval, implement only the data-generation component, walk me through the code, validate numerical examples and data shapes, show the actual results, update the research progress record, and stop. Do not introduce the neural network, adapters, hypernetwork, or other future steps yet. Use the verified adaptive model router if available, without bypassing approval checkpoints.

Once the data-generation step is understood and approved, proceed to E01.1b. Do not move ahead just because Pi is capable of implementing the full experiment at once.

---

**Guiding principle:** Understand → Design → Approve → Implement → Validate → Learn → Progress.

Our first milestone is not building the entire ADAPTHYR framework. It is obtaining the smallest credible piece of evidence that justifies continuing the research.
