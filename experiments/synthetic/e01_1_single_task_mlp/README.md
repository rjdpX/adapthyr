# E01.1a–d — Sine data, MLP, MSE, and one update

Status: E01.1d implemented and validated; awaiting user code inspection.
Exactly one optimizer update; no training loop.

## Purpose and configuration

Create y = sin(x), with x in [-pi, pi] radians. All experiment settings are at
the top of `run.py`: 128 random training inputs, 256 evenly spaced interior test
inputs, seed 42, float32, no noise, minimum train/test gap strictly above 1e-6
radians. Each input and target tensor has shape (number of samples, 1).
There are no trainable parameters or gradients. Tasks B–E are not generated.

Inputs AND sine targets are generated on CPU using a dedicated generator, then
moved to CUDA when available. This intentionally replaces the earlier CUDA RNG
sample sequence. CPU/GPU return identical data in the tested environment; exact
reproducibility across software versions is not guaranteed. Device is printed;
CPU fallback is allowed. Excluding grid endpoints does not guarantee separation:
the explicit distance check rejects near-collisions, without resampling.

## Run from workspace root

```bash
PYTHONPATH=src .venv/bin/python experiments/synthetic/e01_1_single_task_mlp/run.py
MPLBACKEND=Agg PYTHONPATH=src .venv/bin/python -m unittest discover -s tests -p 'test_e01_1*.py' -v
```

`PYTHONPATH=src` exposes the local model module and replaces inherited ROS paths.
No package installation or new dependency is needed. SHOW_PLOT is
False by default; no interactive display or headless show warning is expected.
Use MPLBACKEND=Agg for headless execution if needed.

## Verified results

- Python 3.13.12, torch 2.7.1+cu128, Matplotlib 3.10.3.
- NVIDIA GeForce RTX 4080 Laptop GPU; driver 580.178.04; CUDA runtime 12.8.
- Shapes (128, 1) and (256, 1); all runtime checks passed.
- Nine unittest tests passed: data contract, exact repeatability, CPU/CUDA data
  equality, ordered/even grid, malformed shapes, nonfinite values, invalid input
  ranges, injected overlap, and targets against independent scalar math.sin.
- Each runtime assertion was exercised with deliberately invalid data.
- First pair: approximately (2.4019, 0.6741).
- Inspected plot: outputs/e01_1a_task_a_data_refined.png, 1200 x 675.
- Original plot outputs/e01_1a_task_a_data.png preserved as the earlier result.
- Earlier bug: generic cuda versus cuda:0 comparison rejected valid data; fixed.
- Root has no Git repository; supplied benchmark revisions/trees remain unchanged.

Runtime assertions are intended for normal Python execution, not `python -O`,
which disables them. The data checks establish neither learning nor transfer.
Do not use test feedback later to tune a model; approve a separate validation
protocol before model selection.

## E01.1b — Untrained MLP forward pass

Approved scope: create and inspect the model only. Model implementation:
`src/adapthyr/models/mlp.py`; experiment inspection stays in `run.py`.

For row-batched inputs, a linear layer computes H = X W^T + b. Two tanh hidden
layers provide nonlinearity; the output layer is linear so the scalar prediction
is not restricted to [-1, 1]. Batch shapes: (N, 1) → (N, 32) → (N, 32) → (N, 1).
Parameter shapes: (32, 1), (32,), (32, 32), (32,), (1, 32), (1,).
Count: 64 + 1056 + 33 = 1153; all weights/biases trainable, tanh has no parameters.

Model initialization uses a dedicated seeded CPU generator's state temporarily
inside `torch.random.fork_rng`, because nn.Linear initializes using the default
CPU RNG. The caller's RNG state is restored; the model is then moved to CUDA.
No cross-version or bitwise CPU/GPU forward-output equivalence is promised.

The inspection uses torch.no_grad(): parameters remain trainable, but this
forward pass builds no gradient graph and performs no update. No loss,
optimizer, backpropagation, checkpoint or prediction-quality criterion yet.

Observed on cuda:0: finite (128, 1) predictions, first five approximately
[-0.2650, -0.2620, 0.2182, -0.2581, 0.1992]. These are not accurate sine
predictions and are not expected to be before training. Existing data plot is
preserved, not overwritten.

### E01.1c — Mean squared error

For predictions and targets of equal shape (N, 1), compute
L = mean((prediction - target)^2), a scalar nonnegative loss. `run.py` prints
MSE for the untrained model on training samples; this measures initial error,
not progress or generalization. The hand-check `[0, 1]` versus `[1, 1]` gives
(1 + 0)/2 = 0.5. No loss.backward(), optimizer, gradients, or updates are used.
A shape check prevents accidental broadcasting of mismatched predictions and
labels.

Observed untrained training MSE: 1.120074. This value is one seeded run, not a
performance result or acceptance threshold. Four MSE tests passed: hand example,
zero error, known batch average 2.5, and mismatch rejection.

19 total tests passed in 0.250 s (nine E01.1a, six E01.1b, four E01.1c).
No gradient/update behavior is part of this checkpoint.

## E01.1d — Backpropagation and one Adam update

Approved scope: inspect exactly one update, not a training loop. The marked
E01.1d block in `run.py` recomputes predictions with gradient tracking enabled.
`zero_grad(set_to_none=True)` clears any stored gradients; `loss.backward()`
uses the chain rule to compute each parameter gradient without changing weights.
For scalar outputs, dL/d(prediction_i) = 2*(prediction_i-target_i)/N; gradients
propagate through the final linear layer, tanh and earlier layers to all 1153
parameters. Each gradient has the same shape as its parameter.

Adam uses gradient statistics to choose updates; unlike plain gradient descent,
its update is not simply learning_rate * current_gradient. The learning rate
is the roadmap default 0.001. `optimizer.step()` executes once. The second
no_grad forward pass measures the result; it performs no further update.

Observed on cuda:0: training MSE 1.120074 → 1.008529. All six parameter tensors
had finite gradients and changed; maximum changes rounded to 0.001000.
A single update need not always decrease loss. This is not convergence or a
held-out accuracy result; test inputs do not contribute to the update.

23 total tests passed in 0.734 s. Four E01.1d tests check the analytical MSE
prediction gradient, exactly one Adam step with changed parameters, rejection
of missing/nonfinite gradients, and rejection of a no-op update. Assertions for
gradient shapes also run on the real model; PyTorch normally enforces matching
gradient shapes itself. No new dependencies or checkpoint/output files.

Next: inspect the marked block yourself. E01.1e (training loop and held-out
evaluation) requires separate approval.
