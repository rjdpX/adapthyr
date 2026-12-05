# ADAPTHYR progress

## Current checkpoint — E03.2 Substep B shared-policy baseline completed (2026-11-30)

- **Approval (`D-009`):** User executed approved medium-budget `E03.2` run (`--epochs 25 --n-eval 10 --bf16`, default `checkpoint_every=5`) after rebooting the host GPU.
- **Run (`outputs/e03_2/shared_bc_seed42_20261201T005643_989284Z/`):**
  - Training/VRAM: `bc_nll` `-8.5649` (epoch 1) → `-18.3146` (epoch 25); mean `163.67 s/epoch`; peak CUDA memory `2,652.83 MiB`.
  - Source task rollouts (`10` eps/task, `600` max steps): Task `0` `9/10` (`0.9`, `167.3` mean steps), Task `2` `10/10` (`1.0`, `111.1`), Task `5` `9/10` (`0.9`, `150.6`), Task `8` `8/10` (`0.8`, `208.2`) → **`90.0%` source mean**.
  - Held-out zero-shot rollouts (`10` eps/task): Task `1` `1/10` (`0.1`, `577.6` mean steps), Task `3` `0/10` (`0.0`, `600.0`) → **`5.0%` held-out mean**.
  - Verified `policy.pt` (`weights_only=True`), `checkpoints/epoch_{005..025}.pt`, `config.json`, `metrics.json`, and TensorBoard scalars (`25` train + `6` eval).
- **Interpretation:** Strong source-task competence (`90%`) with a clear adaptation gap (`5%`) on held-out spatial tasks `1` and `3`—validating `policy.pt` as a working shared policy baseline $\theta_0$ (single seed `42`, `10` rollouts/task).
- **Next requested approval:** Before implementing `E03.3` (independent adapters) and `E03.4` (direct conditioning / generative adapters), decide whether to (a) review `TAIL_Task_specific_adapters.pdf` / `Continual_learning_with_hypernetworks.pdf` first to ground adapter parameterization/placement, or (b) propose the exact `E03.3` independent-adapter module and few-shot protocol on frozen `policy.pt`.

## E03.2 Substep A shared-policy smoke check (2026-11-30, historical)

- **Approval (`D-008`):** User approved `E03.2` Substep A (`libero_spatial` source tasks `(0, 2, 5, 8)` vs. held-out `(1, 3)`, `bert-base-cased` embeddings, 2-epoch GPU + 2-episode rollout smoke check).
- **Files:** `experiments/libero/e03_2_shared_policy/run.py` and `README.md`, `tests/test_e03_2_shared_policy.py`; cached BERT embeddings in `datasets/libero_spatial/task_embs_bert.pt` (`(10, 768)` float32, finite).
- **Tests:** All `44` tests pass (`40` `test_e01_*` + `4` `test_e03_2_shared_policy`).
- **Observed Substep A run (`outputs/e03_2/shared_bc_seed42_20261130T214418_714408Z/`):**
  - Model/data: `BCTransformerPolicy`, `5,383,307` trainable parameters, `22,709` sequences (`710` batches/epoch, `batch_size=32`, `num_workers=4`, `hdf5_cache_mode="low_dim"`).
  - Training/VRAM: Epoch 1 `bc_nll = -8.1962` (`240.15 s`), Epoch 2 `bc_nll = -13.4323` (`236.09 s`, mean `238.12 s/epoch`); peak CUDA memory `4,679.72 MiB`.
  - Smoke rollouts (`2` episodes/task, `600` max steps, `~31.3–34.9 s`/task): `0.0` success across source and held-out tasks after 2 epochs. `policy.pt` (`weights_only=True`) and TensorBoard events verified.
- **Speedup diagnostic (2026-11-30, user-approved Option 1):** Inspected `robomimic.SequenceDataset.load_dataset_in_memory`: `hdf5_cache_mode="all"` casts uint8 images to `float32` (~`8.9 GiB` before `getitem_cache`, unsafe with `10 GiB` available RAM), and 40-batch profiling with `low_dim` + `num_workers=4` showed `data_wait = 0.01 s` out of `10.86 s` (`117.8 samples/s`). Thus `99.9%` of epoch time is GPU compute (two ResNet-18 encoders over `seq_len=10`), not disk I/O. With `torch.amp.autocast("cuda", dtype=torch.bfloat16)` (`bs=32, nw=4`), throughput rose to `169.5 samples/s` (`~134 s/epoch` est., ~1.44× faster, finite decreasing loss). `bs=64` did not improve throughput further (`118.2 samples/s` FP32; `168.7 samples/s` bf16+cudnn).
- **Substep B attempt (2026-11-30, user-approved medium budget `--epochs 25 --n-eval 10 --bf16 --checkpoint-every 5`):** Added `--bf16` and `--checkpoint-every` to `experiments/libero/e03_2_shared_policy/run.py` (`44/44` tests passed in `13.587 s`). Launched `outputs/e03_2/shared_bc_seed42_20261130T232043_293724Z/`, which reached `epoch 1 batch 400` (`avg_loss = -6.2192`) before aborting with exit code `134` (`c10::Error: CUDA error: unspecified launch failure`). Subsequent `nvidia-smi` reported `ERR!` on Fan/Compute M. (`72C`, `1727 MiB / 12282 MiB`) and `torch.cuda.is_available()` became `False` (`RuntimeError: No CUDA GPUs are available`). Run blocked on host GPU driver recovery (reboot needed).
- **Next requested approval:** After rebooting/restoring CUDA, confirm how to proceed—e.g., verify `nvidia-smi` + `test_e03_2_shared_policy.py` first, optionally test 1 full `--bf16` epoch (or `--batch-size` / FP32 fallback / `--resume` support) before re-launching the 25-epoch Substep B run.

## `libero_spatial` download & E03.1 demonstration inspection (2026-11-30, historical)

- **Approval:** User approved Option 2 (downloading `libero_spatial` and running `E03.1` demonstration inspection).
- **Dataset downloaded:** `datasets/libero_spatial/` (`5.9G`, 10 `.hdf5` files from HuggingFace `yifengzhu-hf/LIBERO-datasets` via `libero.libero.utils.download_utils`). All 10 tasks contain `50` demonstrations each; median trajectory lengths range from `95` (task 0) to `148` (task 4), min `75`, max `197`.
- **E03.1 HDF5 schema verified (Task 0, `demo_0`, `98` steps):** `actions` `(98, 7)` `float64` in `[-1, 1]`; `obs/agentview_rgb` & `obs/eye_in_hand_rgb` `(98, 128, 128, 3)` `uint8` (`macros_image_convention: opengl`); `obs/ee_pos` `(98, 3)`, `obs/ee_ori` `(98, 3)`, `obs/ee_states` `(98, 6)`, `obs/gripper_states` `(98, 2)`, `obs/joint_states` `(98, 7)` `float64`; `robot_states` `(98, 9)`, `states` `(98, 92)`, sparse `rewards` & `dones` (`sum = 1`).
- **Loader verified:** `libero.lifelong.datasets.get_dataset` (`seq_len=10`) loaded Task 0 (`50` demos, `5068` sequences) cleanly with `actions (10, 7)`, `agentview_rgb (10, 3, 128, 128)`, `eye_in_hand_rgb (10, 3, 128, 128)`, `gripper_states (10, 2)`, `joint_states (10, 7)`.
- **Next requested approval:** Choose the next scoped step—e.g., (a) Phase 2 paper review (`Continual_learning_with_hypernetworks.pdf`, `TAIL_Task_specific_adapters.pdf`, or `Robotic Policy Adaptation via Weight-Space Meta-Learning - 2606.07217v1.pdf`), (b) Phase 3 protocol/task-subset selection on `libero_spatial` before `E03.2` shared policy baseline, or (c) inspecting `LIBERO` policy architectures (`bc_rnn_policy` / `bc_transformer_policy`) read-only.

## Unified uv environment & E00 LIBERO readiness (2026-11-30, historical)

- **Team context:** User confirmed three teammates on Linux x86_64 systems with NVIDIA GPUs; root `git init` deferred for later.
- **E00 read-only findings:** `third_party/LIBERO` (`8f1084e`) contains `assets/`, `bddl_files/`, and `init_files/` for all 5 suites; no demonstration `.hdf5`/`.h5` files or `.pth`/`.ckpt` policy checkpoints are present locally (`/home` has 2.1 TiB free).
- **Approved setup (`D-007`):** Created `pyproject.toml`, `uv.lock`, `.gitignore`, and `src/adapthyr/__init__.py`; moved `LIBERO/` and `LIBERO-PRO/` into `third_party/`; created local gitignored `.libero/config.yaml` (non-interactive paths); synced `.venv` to Python `3.10.20` (`torch==2.5.1+cu124`, `mujoco==2.3.7`, `robosuite==1.4.0`, `numpy==1.23.5`, `adapthyr==0.1.0`, `libero==0.1.0` editable compat).
- **Verified:** All 40 `tests/test_e01_*.py` tests pass in 2.732 s inside `.venv` (`env -u PYTHONPATH`). `OffScreenRenderEnv` (`libero_spatial` task 0, `MUJOCO_GL=egl`, `LIBERO_CONFIG_PATH=.libero`) reset, loaded `init_states`, stepped, and rendered `(128, 128, 3)` `uint8` frames on RTX 4080 Laptop GPU; `libero.lifelong` policy/algo classes imported cleanly. Both `third_party/LIBERO` and `third_party/LIBERO-PRO` remain clean Git trees.
- **Note on prior Level-1 files:** `experiments/synthetic/e01_6b_loss_scan/run.py` and `outputs/e01_6b_loss_scan/random_z_scan_20261129T232754_753347Z/` exist from prior work on the random generator scan and were left untouched.
- **Next requested approval:** Choose the next scoped step—e.g., (a) Phase 2 literature review of a first paper in `closely-connected-papers/` (`Continual_learning_with_hypernetworks.pdf` or `TAIL_Task_specific_adapters.pdf`), (b) downloading one small LIBERO demonstration suite and inspecting `E03.1` demos, or (c) any remaining Level-1 / Level-2 check.

## E01.6b three-method pilot (historical)

- **Approval:** User explicitly approved trained generator, untrained frozen generator and independent adapter; excluded direct latent conditioning. No seed sweep or E task approved.
- **Protocol:** Reused the exact five D observations and 256 test inputs from `outputs/e01_6a/task_d_20261129T214628_086889Z/adaptation.pt`, and generator from `outputs/e01_5/known_abc_20261129T192632_273305Z/`. Same 500 Adam updates at LR 0.02. Both generators frozen, scalar latent initialized at 2.0; independent head zero-initialized with 33 trainable parameters. All models use the same frozen Task A backbone. Only final test evaluation, no tuning.
- **Files/run:** `experiments/synthetic/e01_6b_three_method_pilot/run.py` and README, `tests/test_e01_6b_pilot.py`; run `outputs/e01_6b/pilot_20261129T220053_015886Z/`. Saved exact data, model/latent states, metrics, configuration, curves, predictions, events and inspected plot.
- **Observed held-out MSE:** trained generator 0.0005774749, random generator 0.1928155720, independent adapter 0.0005898655. Adaptation MSE: 0.0004483815, 0.1392699033, 2.1296e-9 respectively. Frozen backbone and generators checked unchanged/no gradients. Single measured adaptation-loop seconds including checks/logging: 0.386/0.209/0.151; not a reliable compute comparison.
- **Verification:** Four new tests pass; 40 total experiment tests pass. Finite-difference latent-gradient check, short paired GPU integration, negative data/guard tests, safe checkpoint reload. Full-run CPU/scalar test MSE independently reproduced within 1e-6, TensorBoard verified (51 adaptation entries and one final test per method); HTTP dashboard responds. Matplotlib/pyparsing deprecation warnings remain; no dependency changes. Benchmarks clean at original revisions.
- **Interpretation:** Strong improvement over this random generator but practically similar test MSE to independent head; independent head fits observations better and measured loop is shorter. No demonstrated superiority or sample efficiency over independent adapters. One fixed seed/data set, source amplitude descriptors, unequal capacity; no uncertainty or initialization sensitivity tested.
- **Decision-support note:** Plain-language pilot findings, limits, linked evidence and possible next options are in `research/E01_6B_PILOT_REVIEW.md` (user requested). It now includes an editable, CVPR-style vector schematic at `research/figures/e01_6b_three_method_adaptation.svg`, showing the shared data/backbone, method-specific trainable variables, frozen states, loss feedback, and evaluation boundary. SVG XML and the Markdown link verified. No next experiment authorized.
- **Next requested approval:** User reviews pilot before any repetitions, other baselines, E task or further component.

## E01.2 frozen backbone + residual linear head (historical)

- **Approval:** User “Okaym, do it” after recommendation of the zero-initialized 33-parameter residual linear head. Reused small E01.1 budget (1000 Adam updates at 0.001 on CUDA) for the roadmap's Task B check; no C/D/E or generator work.
- **Files:** `src/adapthyr/models/residual_head.py`, `experiments/synthetic/e01_2_residual_adapter/run.py` and README, `tests/test_e01_2_adapter.py`.
- **Verified:** Initial predictions exactly equal original A backbone; 1153 backbone parameters remain bitwise unchanged with no gradients; only 33 adapter parameters optimized. B train MSE 0.54324877 → 0.00070825; B held-out MSE 0.50424796 → 0.00068070. Original A output/error unchanged (MSE 0.00018113) when using original backbone without B adapter.
- **Evidence:** GPU run `outputs/e01_2/task_b_20261129T174654_199103Z/`; saved adapter, actual data, config, metrics, events and inspected plot. Four new tests pass; 29 total tests pass. Analytic adapter-gradient check and scaling-capacity test pass. Safe saved-adapter reload on CPU reproduces B test MSE within 1e-7. TensorBoard entries inspected (101 train, one final test scalar).
- **Dashboard:** Restarted the existing local TensorBoard server with `--logdir outputs` so both experiments appear at http://127.0.0.1:6006; HTTP verified. No benchmark/source checkpoint changes or dependency installation.
- **Limits/next gate:** Single easy task; adapter capacity includes simple output scaling. This is a mechanism check, not transfer/continual-learning evidence. Await user code review and conceptual check; stop before E01.3.

## E01.1e trained/evaluated on Task A (historical)

- **Approval:** User approved 1,000 updates, provisional held-out MSE target <0.01, GPU execution, and TensorBoard; TensorBoard dependency installation separately approved.
- **Implementation:** `run.py` requires CUDA, continues from the E01.1d first update to 1,000 total full-batch Adam updates, logs train MSE every 10 updates with flushes, evaluates held-out grid only after training, creates a two-panel fit/loss plot, saves config/checkpoint/events in a unique run directory. TensorBoard server running at `http://127.0.0.1:6006`.
- **Observed run:** RTX 4080 Laptop GPU (`cuda:0`), seed 42, 128 train samples, dense 256-point test grid, Adam 0.001. Initial train MSE 1.120074; after first update 1.008529; at update 1000 train MSE 0.000182; final held-out test MSE 0.000181. Provisional target met. Test grid was not used for optimization or tuning.
- **Artifacts:** `outputs/e01_1e/task_a_seed42_20261129T172623Z/` contains `config.json`, `model.pt`, TensorBoard event file, and inspected `training_results.png`. Event inspection verified train scalar at steps 0–1000 (102 entries) and final test scalar. TensorBoard HTTP endpoint responded.
- **Validation:** Before full run, 25 tests passed, including five-step GPU integration verifying TensorBoard events, checkpoint, config and plot. Initial integration test caught that `torch.__version__` is a TorchVersion object rejected by safe `weights_only=True` load; storing it as `str` fixed this. `pip check` clean. Full 1,000-step run completed; generated plot visually inspected.
- **Remaining:** E01.1 is not fully closed until user reviews/understands results. No claims beyond single seeded Task A approximation. Next E01.2 requires separate approval.

## E01.1d one update (historical)

- **Approval:** User “Yes. I want to inspect the code myself” after proposal for backpropagation and exactly one optimizer update. No training loop authorized.
- **Implemented:** Marked E01.1d block in experiment `run.py`; Adam learning rate 0.001, clear gradients, tracked forward/MSE/backward, print/check gradient shapes/finiteness, one optimizer step, compare parameter snapshots and training loss. Four focused tests in `tests/test_e01_1d_update.py`.
- **Observed:** Executed on cuda:0. Training MSE 1.120074 → 1.008529. All six parameter tensors had finite correctly shaped gradients and changed (max absolute changes round to 0.001000). No convergence/held-out evaluation claim. Test inputs are not used for the update.
- **Tests:** 23 tests passed in 0.734 s, including existing regressions, hand-calculated MSE prediction gradient, exactly-one-step check, and deliberate missing/nonfinite gradients and no-op update. Existing output preserved; no new dependencies, plots or checkpoints.
- **Next:** User independently inspects code; answer questions and check understanding. Stop before E01.1e (separate approval required).

## E01.1c MSE (historical)

- **Approval:** User “Yes” following proposal for E01.1c only. Scope: calculate/inspect MSE and hand-check; no backward/optimizer/update.
- **Implemented:** Added shape-checked `mean_squared_error` in the experiment script; reports initial training-set MSE and evaluates known `[0,1]` versus `[1,1]` example. Added four focused MSE tests.
- **Observed:** Untrained training MSE 1.120074 on this fixed initialization/data; manual example 0.5. Nineteen total tests passed in 0.250 s (E01.1a/b regression plus four MSE tests). No gradients or updates.
- **Pending:** User explanation/review of MSE. E01.1d requires separate approval.

## E01.1b untrained MLP (historical)

- **Approval:** User: “Okay, then let's do E01.1b only for now.” Scope: model definition/initialization, parameter inspection and forward pass; no loss or training.
- **Implemented:** `src/adapthyr/models/mlp.py` with a plain builder returning nn.Sequential (1 → 32 → 32 → 1; tanh hidden activations). Existing experiment `run.py` prints parameter shapes/trainability, 1153 parameters, and finite untrained predictions under no_grad. Initialization seeded on CPU in a restored RNG context; no global RNG leakage.
- **Validation:** Script executed on RTX 4080 Laptop GPU (cuda:0). Expected and observed batch shape (128, 1); first five predictions approximately [-0.2650, -0.2620, 0.2182, -0.2581, 0.1992]. No sine accuracy expected before training. Fifteen tests passed in 0.286 s: nine existing data regressions and six model tests, including scalar calculation, CPU/CUDA batch checks, seed/RNG checks, no parameter changes/gradients, and invalid-width/shape/nonfinite cases.
- **Reproduction:** `MPLBACKEND=Agg PYTHONPATH=src .venv/bin/python experiments/synthetic/e01_1_single_task_mlp/run.py`; tests: `MPLBACKEND=Agg PYTHONPATH=src .venv/bin/python -m unittest discover -s tests -p 'test_e01_1*.py' -v`. PYTHONPATH replaces inherited ROS paths. Details in experiment README. No dependencies installed or benchmark changes; existing data plot preserved.
- **Pending:** User walkthrough/concept check. E01.1c MSE needs separate approval. No loss, backward, optimizer, training or checkpoints implemented.

## E01.1a refinement (historical; 2026-11-29)

- **Approved request:** Refine the existing E01.1a code using the user's research-code standard: correctness → reproducibility → simplicity → efficiency; no later components.
- **Changes:** Flat script retained; centralized settings, explicit float32, dedicated CPU RNG, CPU targets before GPU transfer, diagnostic assertions, direct input-gap calculation, optional interactive plotting and figure cleanup. Removed redundant sine-against-itself checks. CPU RNG intentionally changes the earlier CUDA-generated sample sequence; prior PNG preserved and refined plot saved separately.
- **Verified:** Script executed on cuda:0 without the previous show warning. Nine tests passed (0.187 s), including all runtime assertions with invalid inputs, exact repeatability, CPU/CUDA dataset equality, and independent scalar math.sin target checks. Refined plot inspected: expected sine curve and samples. No cross-version reproducibility claim.
- **Files:** `experiments/synthetic/e01_1_single_task_mlp/run.py`, its `README.md`, `tests/test_e01_1a_data.py`, `outputs/e01_1a_task_a_data_refined.png`.
- **Coding standard:** User approved placing the concise research-code standard in root `AGENTS.md`; no extra skill directory/file created.
- **Next:** User code walkthrough/review; stop before E01.1b.

## Environment and original E01.1a evidence (historical)

- **User authorization:** Create `.venv` and `requirements.txt`; use the host RTX 4080 12 GB GPU. This does not authorize implementing the complete E01.1.
- **Completed:** Created an isolated Python 3.13.12 venv; verified its Python/pip paths and isolation. Added E01.1 direct dependency pins: CUDA 12.8 PyTorch 2.7.1 and Matplotlib 3.10.3. Tests will use standard-library unittest.
- **Hardware evidence:** `nvidia-smi` detects an NVIDIA RTX 4080-family GPU, 12282 MiB VRAM, driver 580.178.04, reported CUDA capability 13.0. This is not yet a PyTorch CUDA execution test.
- **Completed after separate user approval:** Installed requirements with `PYTHONPATH` unset to prevent ROS Python 3.12 leakage. Verified imports: PyTorch `2.7.1+cu128`, Matplotlib `3.10.3`; `pip check` reports no broken requirements.
- **GPU verification:** PyTorch CUDA available; runtime 12.8; device `NVIDIA GeForce RTX 4080 Laptop GPU`. A tiny CUDA tensor backward test yielded the expected derivative `d(x²)/dx=4` at `x=2`.
- **E01.1a implemented and executed (user approved):** `experiments/synthetic/e01_1_single_task_mlp/run.py` creates 128 seeded uniform training inputs and targets, plus a separate 256-point dense test grid, validates the data contract and analytical sine values, prints sample shapes/values, and saves `outputs/e01_1a_task_a_data.png`.
- **Observed:** Runs on `cuda:0` and repeated invocation produced the same displayed initial sample pairs (seed 42). Shapes `(128, 1)` and `(256, 1)`; all embedded checks passed. PNG inspected: expected sine curve and training samples visible. With `MPLBACKEND=Agg`, Matplotlib warns that `show()` is noninteractive; file saving succeeds. The endpoint-excluded test grid and random training values had no distance below `1e-6` in validation.
- **Debug note:** First run's device assertion compared generic `cuda` against concrete `cuda:0`; corrected to resolve the current CUDA index. This was a validation-check issue, not a data-generation discrepancy.
- **Focused tests:** `tests/test_e01_1a_data.py`: four unittest tests passed in 0.136 s (data contract, exact repeated tensors, ordered/even grid, rejection of injected overlap). Experiment configuration, commands, mathematics, and limits are in `experiments/synthetic/e01_1_single_task_mlp/README.md`. Benchmark revisions and clean trees verified unchanged afterward.
- **Pending:** No neural network, train/test optimization, loss, or training has been introduced. E01.1b requires the user's separate approval; first discuss any conceptual questions about E01.1a.
- **Scope:** Synthetic environment only; no LIBERO dependency setup. Root has no Git repository. Before changes both benchmark trees were clean: LIBERO `8f1084e3132a39270c3a13ebe37270a43ece2a01`; LIBERO-PRO `eafdb809426b13153aa1e4c42d6601844217dfec`.

## Earlier planning state (historical; current checkpoint above supersedes next-action text)

- **Project:** Learning Reusable Movement Representations through Generative Adapter Spaces for Continual Robotic Skill Learning.
- **Proposal:** `High_level_project_proposal_revised.pdf` added and read; primary source of truth.
- **Phase 0, Step 1:** Workspace inspection and provisional plan prepared for user review. No source project, proposal, paper, benchmark, configuration, or experimental artifact has been modified.
- **Implementation/experiments:** None for ADAPTHYR. Existing `LIBERO/` and `LIBERO-PRO/` are benchmark checkouts, not ADAPTHYR implementation.
- **Paper analysis:** Inventory only; no paper has had a complete learning/review pass.
- **Source citation details:** Proposal sections have been read; exact printed-page citation mapping remains to be added during an approved citation pass.

## Observed workspace

Root currently contains `High_level_project_proposal_revised.pdf`, ten PDFs under `closely-connected-papers/`, `LIBERO/` (revision `8f1084e`), `LIBERO-PRO/` (`eafdb80`), and Pi `ROUTER_VALIDATION.md`. No project-local AGENTS instructions, ADAPTHYR source code, demonstrations/checkpoints/results, structured bibliography, or project research notes were found in inspected paths. This does not establish that data is unavailable elsewhere. The root itself does not appear to be a Git repository; benchmark clones are separate repositories.

## Proposed next task (awaiting approval)

**Phase 0, Step 1 review:** Discuss/approve the concise proposal-derived context in `research/PROJECT_CONTEXT.md`, the inventory in `research/PAPER_INDEX.md`, and dependency-aware `ROADMAP.md`. Clarify the questions below. Decide whether to establish the seven lightweight workspace documents. Do not start a paper review, environment setup, data download, implementation, or experiment until approved.

After Phase 0 approval, recommended Phase 1 first read-only subtask: inspect available Python/CUDA/GPU/runtime, installed MuJoCo/robosuite compatibility, disk, and whether LIBERO demos/checkpoints exist; do not install/download yet. Obtain separate approval for any environment or dataset changes.

## Open questions

1. Is the revised PDF the authoritative current proposal? Do the listed team/course/timeline remain accurate?
2. What is the deadline, expected report/demo scope, and per-person ownership?
3. Which LIBERO task suite or small task sequence is favored, and how will task relatedness/shared movements be defined without presupposing semantic adapter meanings?
4. Which pretrained/shared policy checkpoint, observation/action representation, and adapter insertion candidates are allowed/available?
5. Are training demonstrations already available locally or on storage? What are permitted download, disk, GPU-hours, and compute budgets?
6. Must test-time latent selection use task IDs, language, demonstrations, or may it optimize with labeled demonstrations? Which inputs count as leakage?
7. Which single preservation candidate should be tested first after baseline/generator feasibility—old generator-output distillation, replay of adapter targets, or another method?
8. How many seeds/task trials are feasible, and what counts as adaptation efficiency and parameter storage (trainable parameters, bytes/checkpoints, task embeddings, inference cost)?
9. Is LIBERO-PRO optional future validation, or intentionally part of scope? Proposal names LIBERO core, not LIBERO-PRO.
10. Does the desired name `ADAPTHYR` refer to the framework/repository only, and is “Intelligence Beyond Fixed Weights” still the preferred tagline?

## Update protocol

Record only approved work and reproducible observations. Preserve failed/negative runs. Update `ROADMAP.md` when evidence or user decisions change dependencies/scope; update `DECISIONS.md` for approved decisions; update paper notes/index only after reading original sources. Always mark proposal fact, external source, interpretation, hypothesis, and unresolved item separately.
