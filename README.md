# ADAPTHYR

**Intelligence Beyond Fixed Weights.**

ADAPTHYR (*Learning Reusable Movement Representations through Generative Adapter Spaces for Continual Robotic Skill Learning*) investigates whether a learned continuous latent space and generative hypernetwork producing policy adapters ($\Delta\theta = G_\phi(z)$) can enable more efficient continual robotic manipulation than independently trained task-specific adapters or direct latent conditioning, while preserving earlier capabilities.

* **Primary source:** [`High_level_project_proposal_revised.pdf`](High_level_project_proposal_revised.pdf) (CS/DS 552 — Team 10: Rajdeep, Anirudha, Chaitanya; Instructor: Prof. Jacob Whitehill).
* **New teammate?** Follow [`GET_STARTED.md`](GET_STARTED.md) for step-by-step setup.
* **Core framing:** Movement-knowledge reuse, transfer, retention, and latent-space structure are treated as hypotheses to test—not assumptions. Negative results favoring simpler baselines are informative outcomes.

---

## 1. Research Summary & Progress So Far

| Stage | Status | Key Outcome |
|---|---|---|
| **Level 1 (`E01.1`–`E01.6b`)** | Completed | Validated the full gradient path on `a sin(x)` (frozen `1,153`-param MLP backbone + `33`-param residual head + `593`-param hypernetwork + test-time `z` optimization). In `E01.6b` (`K=5` Task D pilot), trained generator (`0.000577` test MSE) outperformed a random generator (`0.192816`) and matched an independent adapter (`0.000590`)—verifying mechanism feasibility, not superiority. |
| **Env & Sim (`E00`, `D-007`)** | Completed | Unified Linux `x86_64` Python `3.10` `uv` environment (`torch==2.5.1+cu124`, `mujoco==2.3.7`, `robosuite==1.4.0`, `numpy==1.23.5`) running both ADAPTHYR and `LIBERO` `OffScreenRenderEnv` headless (`MUJOCO_GL=egl`). |
| **Data (`E03.1`)** | Completed | Downloaded `libero_spatial` (`10` tasks × `50` demos, `5.9 GiB`), cached `(10, 768)` `bert-base-cased` task embeddings, and verified `SequenceDataset` (`seq_len=10`, `128×128` RGB + joint/gripper proprioception, `7`-DOF actions). |
| **Shared Policy (`E03.2`, `D-009`)** | Completed | Trained `BCTransformerPolicy` (`5,383,307` params, `25` epochs, `bf16`, seed `42`) on source tasks `(0, 2, 5, 8)` (`22,709` sequences). Closed-loop MuJoCo rollouts (`10` eps/task) achieved **`90.0%` source mean success** (`0`: `0.9`, `2`: `1.0`, `5`: `0.9`, `8`: `0.8`) vs. **`5.0%` zero-shot** on held-out tasks `(1, 3)` (`1`: `0.1`, `3`: `0.0`). |
| **Next (`E03.3`–`E03.5`, Phase 2)** | Pending approval | Literature review (`closely-connected-papers/`, e.g. `TAIL`, `Continual_learning_with_hypernetworks`) and adapter baselines (`E03.3` independent adapters → `E03.4` direct latent & hypernetwork → `E03.5` continual retention). |

See [`research/PROGRESS.md`](research/PROGRESS.md), [`research/DECISIONS.md`](research/DECISIONS.md), and [`research/E01_6B_PILOT_REVIEW.md`](research/E01_6B_PILOT_REVIEW.md) for full records.

---

## 2. Repository Structure

```text
adapthyr/
├── pyproject.toml                  # Unified Python 3.10 + PyTorch cu124 + LIBERO dependencies
├── uv.lock                         # Exact teammate lockfile (Linux x86_64)
├── AGENTS.md                       # Collaboration, approval gates, and research-code standard
├── ROADMAP.md                      # Phased research roadmap (Phases 0–13)
├── ADAPTHYR_EXPERIMENT_ROADMAP.md  # Incremental experiment guide (Levels 1–3)
├── High_level_project_proposal_revised.pdf
│
├── src/adapthyr/                   # Reusable ADAPTHYR modules (`adapthyr` package)
│   └── models/                     # Level-1 MLP, residual head, and hypernetwork builders
├── experiments/
│   ├── synthetic/                  # Level-1 sine-family experiments (e01_1 .. e01_6b)
│   └── libero/                     # Level-3 robotics experiments
│       └── e03_2_shared_policy/    # Shared BCTransformerPolicy baseline
├── tests/                          # Unit & integration tests (44 tests total)
├── research/                       # Project context, paper index, decisions, progress, figures
├── closely-connected-papers/       # Supplied reference PDFs (read-only)
├── third_party/                    # External benchmark repos (see setup below)
│   ├── LIBERO/                     # Git submodule pinned to 8f1084e3132a39270c3a13ebe37270a43ece2a01
│   └── LIBERO-PRO/                 # Optional OOD benchmark (gitignored, commit eafdb80)
├── datasets/                       # Downloaded LIBERO HDF5 suites + cached embeddings (gitignored)
└── outputs/                        # Timestamped run configs, metrics, checkpoints, TB logs (gitignored)
```

*(Note: [`requirements.txt`](requirements.txt) is a historical artifact from the initial Python 3.13 `E01.1` setup and is superseded by [`pyproject.toml`](pyproject.toml) + [`uv.lock`](uv.lock).)*

---

## 3. Teammate Setup (Linux x86_64 + NVIDIA GPU)

See [`GET_STARTED.md`](GET_STARTED.md) for the full walkthrough. Quick summary:

### 1) Clone with `third_party/LIBERO` submodule
```bash
git clone --recurse-submodules <REPO_URL>
cd adapthyr
# Or, if already cloned: git submodule update --init --recursive
```

### 2) Sync the unified environment with `uv`
```bash
env -u PYTHONPATH uv sync
```
*(Requires [`uv`](https://docs.astral.sh/uv/). On machines with ROS2 sourced in the shell, prefix commands with `env -u PYTHONPATH` so host ROS2 packages do not shadow `.venv`.)*

### 3) Create non-interactive `.libero/config.yaml`
`LIBERO` prompts via `input()` on first import unless `LIBERO_CONFIG_PATH` points to an existing `config.yaml`. Generate `.libero/config.yaml` locally (gitignored):

```bash
mkdir -p .libero datasets
cat > .libero/config.yaml <<EOF
assets: $PWD/third_party/LIBERO/libero/libero/assets
bddl_files: $PWD/third_party/LIBERO/libero/libero/bddl_files
benchmark_root: $PWD/third_party/LIBERO/libero/libero
datasets: $PWD/datasets
init_states: $PWD/third_party/LIBERO/libero/libero/init_files
EOF
```

### 4) Download `libero_spatial` demonstrations & cache BERT embeddings
Only needed if not copying `datasets/libero_spatial/` (~`5.9 GiB`) from a teammate:

```bash
LIBERO_CONFIG_PATH="$PWD/.libero" env -u PYTHONPATH .venv/bin/python -c '
from libero.libero import get_libero_path
from libero.libero.utils.download_utils import libero_dataset_download
libero_dataset_download(datasets="libero_spatial", download_dir=get_libero_path("datasets"), check_overwrite=False, use_huggingface=True)
'
```
Then cache `(10, 768)` `bert-base-cased` task embeddings to `datasets/libero_spatial/task_embs_bert.pt` (one-time ~`416 MB` HuggingFace download; see [`experiments/libero/e03_2_shared_policy/run.py`](experiments/libero/e03_2_shared_policy/run.py)).

---

## 4. Running Tests & Experiments

Always run from the repository root with `LIBERO_CONFIG_PATH="$PWD/.libero"` and `MUJOCO_GL=egl` (use `MUJOCO_GL=osmesa` for CPU-only offscreen rendering):

```bash
# Run E03.2 tests (requires datasets/libero_spatial/ and CUDA for the integration test)
MPLBACKEND=Agg LIBERO_CONFIG_PATH="$PWD/.libero" MUJOCO_GL=egl env -u PYTHONPATH .venv/bin/python -m unittest tests/test_e03_2_shared_policy.py -v

# Run all synthetic E01 tests (note: test_e01_3, test_e01_5, test_e01_6b check prior local outputs/)
MPLBACKEND=Agg env -u PYTHONPATH .venv/bin/python -m unittest discover -s tests -p 'test_e01_*.py' -v

# Run E03.2 shared BCTransformerPolicy (example medium budget)
MPLBACKEND=Agg LIBERO_CONFIG_PATH="$PWD/.libero" MUJOCO_GL=egl env -u PYTHONPATH .venv/bin/python -m experiments.libero.e03_2_shared_policy.run --epochs 25 --n-eval 10 --bf16 --checkpoint-every 5

# Inspect metrics/curves in TensorBoard
env -u PYTHONPATH .venv/bin/tensorboard --logdir outputs
```

---

## 5. Collaboration & Working Agreement

Read [`AGENTS.md`](AGENTS.md) before starting new work:
* Develop one concept/component at a time: **explain → propose minimal experiment & validation → stop for approval → implement → walk through & test → record → stop.**
* Never modify supplied papers, proposal, benchmark repos (`third_party/LIBERO/`, `third_party/LIBERO-PRO/`), datasets, or prior run artifacts without explicit approval.
* Keep [`research/PROGRESS.md`](research/PROGRESS.md) and [`research/DECISIONS.md`](research/DECISIONS.md) synchronized with approved decisions and reproducible findings (including negative results).
