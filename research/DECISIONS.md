# ADAPTHYR decision log

**Status legend:** `PROPOSED` is not a decision; `APPROVED` requires an explicit user approval. No research or architecture choice is approved by this log's initial contents.

| ID | Status | Decision/topic | Evidence/justification | Open items |
|---|---|---|---|---|
| D-000 | PROPOSED (source hierarchy) | Use `High_level_project_proposal_revised.pdf` as primary source for current project framing. | User designated revised proposal as primary; it states scope, question, stages, baselines and metrics. | Confirm proposal/timeline and any later changes. |
| D-001 | PROPOSED (workspace) | Keep the initial workspace lightweight: `AGENTS.md`, `README.md`, `ROADMAP.md`, and four focused `research/` notes. | User requested these as the initial minimal document set. | User approval before creating any files. |
| D-002 | PROPOSED (experiment ordering) | Learn/evaluate a single-task BC baseline before implementing adapters; test independent adapters before direct latent conditioning/generation. | Dependency needed to interpret incremental effects; aligns with proposal's baseline-first staged method. | Confirm task, checkpoint, and fair-comparison protocol. |
| D-003 | PROPOSED (minimal core) | Prioritize independent task-specific adapters and a minimal hypernetwork-generated adapter on a manageable LIBERO subset; treat optional discovery/probabilistic sampling/complex composition as extensions. | Explicit proposal §8 scope. | Confirm schedule/compute and exact task sequence. |
| D-004 | PROPOSED (tool routing) | Use only verified adaptive Codex routes (Luna `gpt-6-luna`, Terra `gpt-5.6-terra`, Sol `gpt-6.1-sol`, Astra `gpt-6-astra`) where helpful; model choice never bypasses user learning/approval gates. | Installed Pi router audit/readme and actual model registry; `ROUTER_VALIDATION.md`. | Manual effort, context sizes, scopes may change; check before use. |

## E01.1 environment decisions — 2026-11-29

- **D-005 — APPROVED:** Create a project-local `.venv` and `requirements.txt`; prefer the host RTX 4080 12 GB GPU over the guide's CPU default. Approval: user request, “Create .venv and generate requirements.txt … Use the host device's RTX4080 12GB VRAM GPU.” No experiment implementation authorized by this setup request.
- **Implementation choices:** `.venv` uses the current Python 3.13.12 interpreter. Requirements pin `torch==2.7.1+cu128` from the official PyTorch CUDA 12.8 wheel index and `matplotlib==3.10.3`. Standard-library unittest avoids another dependency. These package choices are not runtime-validated yet; the file pins direct dependencies, not the full transitive environment.
- **APPROVED AND VERIFIED:** After separate user approval, installed requirements with `PYTHONPATH` unset. PyTorch `2.7.1+cu128` and Matplotlib `3.10.3` import; `pip check` is clean. CUDA is available (runtime 12.8, NVIDIA GeForce RTX 4080 Laptop GPU). A tiny CUDA autograd check at x=2 returned the expected derivative 4. This verifies basic environment functionality only, not E01.1 results. GPU preference does not guarantee speedup for this tiny workload or bitwise CPU/GPU agreement.
- **Revisit if:** Wheels are unavailable for this interpreter, CUDA verification fails, or later benchmark requirements require a separate environment. Do not mix LIBERO dependencies into this environment without approval.

- **D-006 — APPROVED:** Implement E01.1a only, following `research/ADAPTHYR_EXPERIMENT_ROADMAP.md`; user approval: “yes” (2026-11-29 conversation). Settings follow guide: seed 42, 128 random training samples, 256 dense test points, interval `[-pi, pi]`; use already-approved CUDA GPU when available. No model/training authorized by this approval.
- **Verified outcome:** `experiments/synthetic/e01_1_single_task_mlp/run.py` passes embedded checks on RTX 4080 Laptop GPU; expected shapes, sine examples, finiteness, bounds, no train/test near-collision, and repeated initial sample values observed. Plot saved/inspected at `outputs/e01_1a_task_a_data.png`. Noninteractive backend emits a `show()` warning though PNG save succeeds. No learning or research hypothesis outcome inferred.

## E01.1a refinement and coding standard — 2026-11-29

- **APPROVED:** User requested “Now, refine the code” after specifying the research-code standard. Apply correctness → reproducibility → simplicity → efficiency, flat scripts/plain functions, visible settings, minimal meaningful checks, useful assertion messages, real execution and negative-input tests. Preserve separate focused tests and component approval gates. No skill file has been created; a project Pi skill remains an option requiring approval.
- **Implementation:** Generate inputs and targets on CPU before GPU transfer, explicit float32, seed 42. This deliberately changes earlier CUDA RNG data, not merely code formatting. Preserve original plot and write refined output separately. CPU/CUDA returned tensors verified identical on this environment; cross-version guarantees are not claimed.
- **Evidence:** Refined script executed successfully on cuda:0. Nine tests passed, including malformed data for each runtime assertion and scalar math.sin comparison. Plot inspected; README records settings and limits. E01.1b remains unapproved.

- **APPROVED:** Store the research-code quality standard in the existing root `AGENTS.md`, not a separate Pi skill file/directory, to keep project guidance local and avoid extra workspace structure. Approval: user “Yes.” The standard is concise and supplemental to incremental approval rules.

## E01.1b — Approved and validated

- **User approval:** “Okay, then let's do E01.1b only for now.” Implement the proposed 1 → 32 → 32 → 1 MLP with tanh hidden layers and inspect the untrained forward pass only.
- **Implementation:** Reusable plain model builder in `src/adapthyr/models/mlp.py`; assembly/printing in existing experiment `run.py`. Model seed 42; CPU float32 initialization using a dedicated generator's state inside a restoring RNG context. CUDA used for experiment forward pass; no gradients recorded during inspection, all 1153 parameters remain trainable.
- **Evidence:** GPU script completed; 15 tests passed (nine data regressions plus six model tests). Experiment README records commands, shapes, predictions and limits. Existing output PNG preserved. No training/transfer conclusion; E01.1c remains unapproved.

## E01.1c — MSE approved and validated

- **User approval:** “Yes” after proposal of E01.1c only. Implement MSE calculation and hand-check; no backpropagation, optimizer, or update.
- **Implementation/evidence:** Shape-checked `mean_squared_error` in experiment script; observed initial training MSE 1.120074; manual `[0,1]` vs `[1,1]` MSE 0.5. Four new tests pass; 19 total experiment tests pass. Initial MSE is not evidence of learning. Next E01.1d requires separate approval.

## E01.1d — One update approved and validated

- **Approval:** User “Yes. I want to inspect the code myself.” Implement backpropagation and one optimizer update only.
- **Configuration:** Adam, learning rate 0.001 (roadmap default), same seeded model/data; all 1153 parameters trainable. Tracked training-data forward, scalar MSE, backward, gradient checks, one step; no loop or test-driven tuning.
- **Evidence:** Script on cuda:0 reports MSE 1.120074 → 1.008529; all six parameter tensors change with finite gradients. 23 tests passed including four E01.1d tests. Single-step decrease is observed, not guaranteed. No held-out accuracy or learning convergence claim. Next E01.1e remains unapproved.

## E01.1e — Training and evaluation approved and completed

- **Approval:** User approved 1,000 Adam steps at LR 0.001, provisional final test MSE <0.01, CUDA requirement, and TensorBoard; separately approved installing TensorBoard.
- **Dependency:** TensorBoard 2.20.0 added to requirements and installed. Its CLI initially failed because latest setuptools removed `pkg_resources`; environment resolved to setuptools 80.10.2 (<81). `pip check` clean. No TensorFlow installed.
- **Protocol:** GPU-only; full-batch Task A train set, 1,000 total updates including E01.1d's initial step; TensorBoard logs training MSE every 10 updates, test MSE only once after training. No test-driven tuning.
- **Evidence:** One seeded run on RTX 4080 Laptop GPU: train MSE 1.120074 initial, 1.008529 after first update, 0.000182 final; dense-grid test MSE 0.000181, provisional target met. Plot inspected. 25 tests passed before the full run, including short GPU/TensorBoard integration tests. TensorBoard event file independently inspected (102 training scalar entries, steps 0–1000; final test scalar). One test issue with TorchVersion serialization fixed by storing version as string.
- **Artifacts/dashboard:** `outputs/e01_1e/task_a_seed42_20261129T172623Z/`; dashboard `http://127.0.0.1:6006`. Single seed/task; this is pipeline feasibility, not transfer or novelty evidence.
- **Next:** Review E01.1 results and code; E01.2 requires separate approval.

## E01.2 — Residual head approved, implemented and validated

- **Approval:** User “Okaym, do it” after recommendation of a 33-parameter residual linear head (not constant offset or scalar gain). Formulation: f_0(x) + w^T h(x) + b, with 32 frozen hidden features and zero initialization. Preserve the 1153-parameter Task A backbone.
- **Implementation protocol:** Task B check; reuse E01.1's 1000-update Adam 0.001 budget on CUDA, same input samples and doubled labels. This numerical budget was an assistant implementation choice announced before execution, not a separate architecture decision or tuned result. No C/D/E, hypernetwork or independent-adapter sequence.
- **Evidence:** B held-out MSE 0.50424796 → 0.00068070; A original backbone output unchanged (MSE 0.00018113). Four new tests pass; all 29 pass. Saved adapter/data, config, metrics, events, plot in `outputs/e01_2/task_b_20261129T174654_199103Z/`. Checkpoint reload, analytic gradients and actual TensorBoard events independently checked. Backbone weights bitwise unchanged, gradients absent.
- **Interpretation:** Easy scaling family; no generator or robotic/continual learning claim. A preservation means using the original backbone, not B's adapted output on A. E01.3 remains unapproved.

## E01.6b — Approved three-method Task D pilot

- **User approval:** “I approve three-method pilot now. I do not want direct latent conditioning to be included now.” Implement only trained generator, random frozen generator and independent adapter. Same five saved observations, 500 Adam updates and LR 0.02, final-only evaluation; preserve source artifacts. Random seed 42, zero independent head, scalar latents initialized at 2.0. No sweep or E task.
- **Evidence:** GPU run `outputs/e01_6b/pilot_20261129T220053_015886Z/`; final test MSE trained/random/independent: 0.0005774749 / 0.1928155720 / 0.0005898655. Four new tests and all 40 regressions pass, full saved-state CPU predictions independently checked, event files and plot inspected. Frozen-state checks pass.
- **Limits:** Independent adaptation is nearly tied on test error and better on adaptation fit; no superiority claim. Equal learning rate/update count is not matched compute/capacity; timings include checks/logging and exclude pretraining. Single seed/target/observation set. Direct conditioning, analytic reference, sweeps and Task E remain outside this pilot's approval.
- **Documentation:** User requested a plain-language, linked decision-support review; recorded in `research/E01_6B_PILOT_REVIEW.md`.

## Unified uv environment and third-party layout — 2026-11-30

- **D-007 — APPROVED AND VERIFIED:** Unify ADAPTHYR and LIBERO into one teammate-shareable `uv` environment (`pyproject.toml` + `uv.lock`) on Python `3.10.20` (Linux x86_64 + NVIDIA GPU), superseding the Python 3.13 `.venv` from D-005, and relocate `LIBERO/` and `LIBERO-PRO/` into `third_party/`. Approvals: user approved dry-run verification, then approved Option A (`third_party/LIBERO/`), moving `LIBERO-PRO/` to `third_party/LIBERO-PRO/`, creating `pyproject.toml`/`uv.lock`/`.gitignore`/`src/adapthyr/__init__.py`, syncing `.venv`, running verification, and using unsandboxed `/snap/bin/uv` for `uv lock`/`uv sync`. Root `git init` deferred per user (“We'll do git a bit later”).
- **Why local `third_party/LIBERO` (`editable_mode=compat`) instead of a Git wheel URL:** Testing `uv pip install git+https://github.com/Lifelong-Robot-Learning/LIBERO.git@8f1084e3132a39270c3a13ebe37270a43ece2a01` in a scratch venv produced an empty wheel (`libero-0.1.0.dist-info/RECORD` contained zero `.py` files) because upstream `LIBERO/setup.py` calls `find_packages()` without a `libero/__init__.py`. Using `libero = { path = "third_party/LIBERO", editable = true }` with `[tool.uv.config-settings-package] libero = { editable_mode = "compat" }` avoids forking or editing upstream `LIBERO`.
- **Key compatibility pins:** `torch==2.5.1+cu124` and `torchvision==0.20.1+cu124` (`<2.6` avoids `torch.load(..., weights_only=True)` failing on LIBERO `init_states` at `third_party/LIBERO/libero/libero/benchmark/__init__.py:164`), `mujoco==2.3.7` (newer `mujoco==3.17.0` failed `robosuite==1.4.0` `binding_utils.py:521` `mjJNT_HINGE` assertion), `numpy==1.23.5`, `robosuite==1.4.0`, `robomimic==0.2.0`, `bddl==1.0.1`, `gym==0.25.2`, `hydra-core==1.2.0`, `transformers==4.21.1`, `opencv-python==4.6.0.66`, `matplotlib==3.5.3`, `tensorboard==2.21.0`.
- **Verified outcome:** `uv lock` and `uv sync` built 103 packages into `.venv` (`adapthyr==0.1.0` and `libero==0.1.0`). All 40 `tests/test_e01_*.py` tests passed in 2.732 s (`env -u PYTHONPATH`). With `LIBERO_CONFIG_PATH=.libero` and `MUJOCO_GL=egl`, `OffScreenRenderEnv` (`libero_spatial` task 0) reset, loaded `init_states`, stepped, and rendered `(128, 128, 3)` `uint8` frames on `NVIDIA GeForce RTX 4080 Laptop GPU`; `libero.lifelong` policy/algo registries imported cleanly. `third_party/LIBERO` (`8f1084e3132a39270c3a13ebe37270a43ece2a01`) and `third_party/LIBERO-PRO` (`eafdb809426b13153aa1e4c42d6601844217dfec`) remain clean Git trees.
- **Limits/notes:** `requirements.txt` remains in the root from D-005 as historical reference, now superseded by `pyproject.toml` + `uv.lock`. Local `.libero/config.yaml` and `datasets/` are gitignored; no LIBERO demonstration `.hdf5` datasets have been downloaded yet. Shells with ROS2 sourced must unset `PYTHONPATH` (`env -u PYTHONPATH`) when running `.venv/bin/python` or `uv run`.

## E03.2 Substep A — Shared `BCTransformerPolicy` split, BERT embeddings, and timing check (2026-11-30)

- **D-008 — APPROVED AND VERIFIED:** User approved the `E03.2` Substep A plan (`Go ahead.`): `libero_spatial` source tasks `(0, 2, 5, 8)` (`200` demos, `22,709` length-10 sequences) vs. held-out tasks `(1, 3)` (`100` demos), `bert-base-cased` cached embeddings (`datasets/libero_spatial/task_embs_bert.pt`, shape `(10, 768)`), `BCTransformerPolicy` (`5,383,307` trainable parameters), and a 2-epoch GPU + 2-episode rollout smoke check.
- **Implementation & verification:** `experiments/libero/e03_2_shared_policy/run.py` and `tests/test_e03_2_shared_policy.py` (44 total tests pass). Run `outputs/e03_2/shared_bc_seed42_20261130T214418_714408Z/`: Epoch 1 `bc_nll=-8.1962` (`240.15 s`), Epoch 2 `bc_nll=-13.4323` (`236.09 s`), peak CUDA memory `4,679.72 MiB`, 2-episode/task smoke rollouts `~31.3–34.9 s` per task (`0.0` success after 2 epochs, expected for a smoke check). `policy.pt` safe-reload (`weights_only=True`) and TensorBoard scalars verified.
- **Timing note for Substep B:** At `~238 s/epoch` with `hdf5_cache_mode="low_dim"` and `num_workers=4`, 25–50 epochs would take ~1.7–3.3 hours plus rollout eval. Full training requires explicit approval.

## E03.2 Substep B — Shared `BCTransformerPolicy` medium-budget baseline (2026-11-30)

- **D-009 — APPROVED AND VERIFIED:** User approved the `bf16` medium budget (`--epochs 25 --n-eval 10 --bf16 --checkpoint-every 5`) after an earlier `bf16` attempt aborted on a host GPU driver reset (resolved by reboot).
- **Observed outcome (`outputs/e03_2/shared_bc_seed42_20261201T005643_989284Z/`):** `bc_nll` converged from `-8.5649` (epoch 1) to `-18.3146` (epoch 25) at `163.67 s/epoch` mean (`2,652.83 MiB` peak CUDA memory). Closed-loop MuJoCo rollouts (`10` episodes/task, `600` max steps) achieved **`90.0%` source mean success** (`0`: `0.9`, `2`: `1.0`, `5`: `0.9`, `8`: `0.8`) and **`5.0%` held-out zero-shot success** (`1`: `0.1`, `3`: `0.0`).
- **Artifacts verified:** `policy.pt` (`weights_only=True`), periodic `checkpoints/epoch_{005,010,015,020,025}.pt`, `config.json`, `metrics.json`, and TensorBoard events. This `policy.pt` serves as the candidate frozen shared backbone $\theta_0$ for `E03.3`+ adapter comparisons (single seed `42`, `10` eval episodes/task).

## Decision-entry format

For every future decision record date, exact choice, status, user approval reference, alternatives, evidence and citations (paper section/page/equation or run/config IDs), assumptions, trade-offs, and conditions for revisiting. A model-generated suggestion is not approved until the user explicitly approves it.
