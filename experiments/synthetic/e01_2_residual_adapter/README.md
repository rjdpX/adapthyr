# E01.2 — Frozen backbone and residual linear head

Approved adapter: y_hat = f_0(x) + w^T h(x) + b. Here h(x) is the trained Task A
MLP's final tanh activation. Shapes: x (N,1), h (N,32), correction/output (N,1).
Trainable: w (1,32), b (1,), 33 parameters. Frozen: 1153 backbone parameters.
Zero initialization preserves the base prediction. Frozen features/base output
are computed under no_grad; the adapter operation remains tracked. Adam receives
only adapter parameters. No new custom classes, dependencies or package setup.

## Run (workspace root)

```bash
MPLBACKEND=Agg PYTHONPATH=src .venv/bin/python -m experiments.synthetic.e01_2_residual_adapter.run
MPLBACKEND=Agg PYTHONPATH=src .venv/bin/python -m unittest discover -s tests -p 'test_e01*.py' -v
```

The module command makes experiment imports available without path manipulation.
Settings are at the top of run.py. Task B uses twice E01.1's sine labels and the
same seed-42 inputs: 128 training points, 256 disjoint interior grid points.
No Task C/D/E is constructed. GPU required; 1000 adapter-only Adam updates at
0.001, adopting E01.1's budget. Data are stored in the adapter checkpoint.
Initialization and data are reproducible within this environment; GPU kernels
and software versions can affect numerical reproducibility across environments.

## Observed result

Run: outputs/e01_2/task_b_20261129T174654_199103Z/

- Initial/final B training MSE: 0.54324877 / 0.00070825.
- Initial/final B test MSE: 0.50424796 / 0.00068070.
- Original A test MSE: 0.00018113, unchanged.
- Zero adapter reproduces base predictions exactly. Backbone parameters and
  original A predictions bitwise unchanged; no backbone gradients accumulated.
- Four new tests passed, 29 total regression tests passed. Tests cover CPU/GPU
  freezing and updates, analytic adapter gradients, zero initialization, exact
  representational ability to double the backbone, and invalid width.
- Saved adapter safely reloaded with weights_only=True; CPU reconstruction test
  MSE 0.0006807021 agrees with GPU result within 1e-7. Plot inspected.
- TensorBoard event file verified: 101 training entries, one final test scalar.
  Dashboard at http://127.0.0.1:6006 now serves outputs/ (E01.1 and E01.2).

Files in the run: config.json, metrics.json, adapter.pt, adapter_results.png,
and TensorBoard events. Supplied checkpoint/outputs and benchmarks unchanged.
Environment: Python 3.13.12, torch 2.7.1+cu128, CUDA runtime 12.8, RTX 4080
Laptop GPU. Additional configuration is saved with the run.

## Interpretation and next gate

This verifies adapter-only fitting and gradient isolation, not generator reuse,
continual-learning retention, novelty or robotic transfer. Task A is preserved
by selecting the original backbone without B's adapter; keeping B's adapter
active is not expected to preserve Task A outputs. A linear residual head can
already scale the original output layer, making the sine family especially easy.

Review residual_head.py, then the freeze/optimizer lines in run.py. E01.3 needs
separate approval; no independent Task C adapter or generator implemented.
