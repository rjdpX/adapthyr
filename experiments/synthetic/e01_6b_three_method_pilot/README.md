# E01.6b — Approved three-method Task D pilot

Scope: trained generator, frozen architecture-matched random generator, fresh
independent adapter. Direct latent conditioning explicitly excluded by user.
No E, seed sweep, additional amplitudes, or test-driven tuning.

## Protocol and equations

Reuse actual five observations and 256-point test grid from the original
E01.6a adaptation.pt (paths at top of run.py), not the later source run.
All methods share the Task A backbone. Frozen hidden features h: (N,32), base
predictions: (N,1). Generators map z: (1,1) to a vector (1,33), split into w:
(1,32) and b: (1,). Prediction is f_0(x) + h w^T + b.

Minimize the five-observation mean squared error. Each method gets 500 Adam
updates at 0.02; generators freeze their 593 weights and optimize only z,
initialized at 2.0. Independent head starts at zero and optimizes 33 parameters.
Random generator seed 42 reproduces the source generator's pretraining
initialization in this environment. Latents are unconstrained; no projection or
regularizer. Test labels are used only for final evaluation. Frozen features
are cached identically for all methods. No amplitude is passed to optimization.

## Run from workspace root

```bash
MPLBACKEND=Agg PYTHONPATH=src .venv/bin/python -m experiments.synthetic.e01_6b_three_method_pilot.run
MPLBACKEND=Agg PYTHONPATH=src .venv/bin/python -m unittest discover -s tests -p 'test_e01_6b*.py' -v
```

CUDA required; dedicated CPU initialization and saved observations aid
repeatability, but GPU/software-version bitwise reproducibility is not promised.
TensorBoard at http://127.0.0.1:6006 serves outputs/. Every 10 updates the writer
flushes adaptation MSE; test MSE is logged once after each method finishes.

## Verified run

outputs/e01_6b/pilot_20261129T220053_015886Z/

| Method | Adaptation parameters | Final adaptation MSE | Final test MSE | Loop seconds* |
|---|---:|---:|---:|---:|
| Trained generator | 1 | 0.0004483815 | 0.0005774749 | 0.386 |
| Random generator | 1 | 0.1392699033 | 0.1928155720 | 0.209 |
| Independent adapter | 33 | 2.1296e-9 | 0.0005898655 | 0.151 |

*GPU-synchronized loop time includes validation/logging, excludes loading and
feature caching; sequential single measurements, not a reliable speed benchmark.
Frozen shared parameter counts: generators 1746 (=1153+593); independent head
1153. Per-task state adds one latent or 33 adapter values; this pilot does not
show total-storage savings. Pretraining cost is not included in loop timings.
Final latents: trained 1.5108353; random -0.0485631.

Runtime checks confirm backbone/frozen-generator weights are bitwise unchanged,
no frozen gradients, finite adaptation gradients/predictions, and updates occur.
Four new tests pass (short paired GPU run/checkpoint/event reload, independent
finite-difference latent gradient, malformed data rejection, CUDA/budget guards).
All 40 experiment tests pass. Full 500-step saved states independently reloaded
on CPU; scalar-calculated test MSEs agree within 1e-6. Event files verified:
51 adaptation entries and one final test entry per method. Plot inspected.
Matplotlib/pyparsing emitted deprecation warnings; no failures or new installs.
Supplied checkpoints/outputs and benchmark repos were not modified.

## Interpretation and limits

The trained generator strongly outperforms this random realization but is nearly
tied with independent adaptation on test MSE. Independent adaptation fits the
five labels much more closely and has a shorter measured loop. No superiority,
sample-efficiency, or semantic/robotic claim follows. Random-generator failure
may reflect optimization or representational limits; this does not separate them.
Source descriptors numerically equal amplitudes, and the sine basis is unusually
easy. Initialization, capacity, and differing gradient paths confound equal-step
comparisons; the same learning rate need not suit every method. One seed, one
observation set, one target task: no uncertainty estimates or initialization
sensitivity study yet. Do not choose better settings from these test errors.

Next gate: user review; any repetition or added baseline requires approval.
