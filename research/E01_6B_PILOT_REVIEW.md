# E01.6b — Task D three-method pilot review

**Status:** Verified one-run pilot; not a final comparison or a research conclusion.

## Question tested

After learning Tasks A, B, and C, can the frozen trained generator adapt to the
unseen interpolation Task D, `1.5 sin(x)`, from five labeled observations?

We compared three methods using the **same five observations**, the same 500
Adam updates, and learning rate 0.02. The dense 256-point Task D grid was held
out until final evaluation. Direct latent conditioning was excluded by user
decision.

## Architecture schematic

![Three Task D adaptation methods: trained generator, random generator, and independent adapter](figures/e01_6b_three_method_adaptation.svg)

**Figure 1.** The three methods receive the same five Task D observations and
use the same frozen Task A backbone, \(\pi_A\). In (a) and (b), the prediction
loss updates only scalar \(z\), which indirectly changes the generated
33-parameter adapter \(\theta=G_\phi(z)\); generator weights \(\phi\) stay
frozen. In (c), the 33 adapter values are optimized directly. The held-out test
grid is used only after adaptation and sends no update signal. The SVG is an
editable vector figure: [open/download SVG](figures/e01_6b_three_method_adaptation.svg).

## Methods in simple words

| Method | What changed for D? | Trainable values during adaptation |
|---|---|---:|
| Trained generator | One new latent value passed into the generator trained on A/B/C | 1 |
| Random generator | One new latent value passed into a same-shaped but untrained frozen generator | 1 |
| Independent adapter | A new task-specific residual head | 33 |

All use the same frozen Task A backbone. The generator methods contain 593
frozen generator parameters in addition to the 1,153 frozen backbone parameters.
The independent-adapter method uses only the frozen backbone plus its 33 new
parameters. These are not equal-capacity systems.

## Result

| Method | Initial adaptation MSE | Final adaptation MSE | Final held-out D MSE |
|---|---:|---:|---:|
| Trained generator | 0.148231 | 0.000448 | **0.000577** |
| Random generator | 0.685107 | 0.139270 | 0.192816 |
| Independent adapter | 0.143982 | 0.000000002 | **0.000590** |

Lower MSE is better.

### Plain-language reading

- The **trained generator** adapted very well and was much better than this
  particular random generator.
- The **independent adapter** adapted equally well on held-out inputs. Its test
  error is very close to the trained generator’s error.
- The independent adapter fit the five adaptation labels more closely. That is
  expected because it optimizes 33 values rather than one latent value.
- Therefore, this pilot verifies that the trained-generator mechanism works in
  this setup, but **does not show it is better than independent adapters**.

## What was checked

- The trained and random generators stayed frozen during latent adaptation.
- The Task A backbone stayed frozen for all methods.
- Only the intended latent or adapter parameters received gradients and changed.
- Saved final states were reloaded on CPU; independently calculated errors
  matched the recorded test errors within `1e-6`.
- TensorBoard contains 51 adaptation-loss entries and one final test-loss entry
  for each method.
- The final prediction/loss plot was inspected.
- All 40 experiment tests passed at the time of this review.

## Important limits

1. **One run only:** one fixed random seed, one D target, and one choice of five
   observations. It provides no uncertainty estimate.
2. **Very easy function family:** all tasks differ only by amplitude. The source
   descriptors were numerically equal to source amplitudes.
3. **Not a matched-compute comparison:** all methods had equal update counts and
   learning rate, but different trainable dimensions, architectures, gradient
   paths, and pretraining costs.
4. **Random-generator result is narrow:** it is one random initialization, not
   proof that every untrained generator fails.
5. **No robotics or continual-learning result:** this does not establish robotic
   skill reuse, latent semantics, retention under generator updates, or novelty.
6. **Do not tune on this test result:** the held-out D grid must not be used to
   select better hyperparameters for this same pilot.

## Evidence and reproducibility links

- [Pilot implementation](../experiments/synthetic/e01_6b_three_method_pilot/run.py)
- [Pilot validation tests](../tests/test_e01_6b_pilot.py)
- [Pilot README with full protocol and limits](../experiments/synthetic/e01_6b_three_method_pilot/README.md)
- [Pilot configuration](../outputs/e01_6b/pilot_20261129T220053_015886Z/config.json)
- [Pilot numerical metrics](../outputs/e01_6b/pilot_20261129T220053_015886Z/metrics.json)
- [Pilot saved data, states, curves, and predictions](../outputs/e01_6b/pilot_20261129T220053_015886Z/pilot.pt)
- [Pilot prediction and loss plot](../outputs/e01_6b/pilot_20261129T220053_015886Z/pilot.png)
- [Pilot TensorBoard event data](../outputs/e01_6b/pilot_20261129T220053_015886Z/)
- [Original trained-generator D adaptation](../outputs/e01_6a/task_d_20261129T214628_086889Z/)
- [Known-task generator training run](../outputs/e01_5/known_abc_20261129T192632_273305Z/)
- [Independent-adapter B/C reference](../outputs/e01_3/independent_20261129T182916_974392Z/)
- [Project progress record](PROGRESS.md)
- [Approved decisions and limits](DECISIONS.md)

To inspect curves interactively while the local server is running, open
[TensorBoard](http://127.0.0.1:6006). It is a local link, not a permanent shared
web address.

## Decisions for the next step

No next experiment is authorized by this note. Possible options to discuss:

1. **Repeat the pilot** with several predeclared seeds and/or several fixed,
   matched observation sets for Task D; report mean and variation. This is the
   strongest next step if we want a more reliable comparison.
2. **Add the analytical amplitude-fit reference** specified by the roadmap. It
   would show how little data is theoretically needed when the sine family is
   known. It is a sanity reference, not a neural baseline.
3. **Test Task E extrapolation** using a separately approved protocol. Do not
   assume the Task D result transfers outside the A/B/C amplitude range.
4. **Stop or revise this synthetic family** before making stronger claims; its
   structure may be too simple to distinguish methods.

**Current recommendation (assistant suggestion):** discuss Options 1 and 2
before moving to Task E. They would clarify whether the apparent trained-vs-
random difference is robust and how demanding this toy problem really is.
