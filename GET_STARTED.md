# Get Started with ADAPTHYR

A quick, step-by-step setup guide for teammates on **Linux (`x86_64`) with an NVIDIA GPU**.

---

## Prerequisites

* **OS / Hardware:** Linux `x86_64`, NVIDIA GPU (`>= 8 GiB` VRAM recommended for `LIBERO` policy training)
* **Tools:** `git` and [`uv`](https://docs.astral.sh/uv/getting-started/installation/) (`curl -LsSf https://astral.sh/uv/install.sh | sh`)
* **Disk space:** ~`15 GiB` free (`~6.6 GiB` `.venv`, `~5.9 GiB` `libero_spatial` demos, `~1.8 GiB` `LIBERO` submodule)

---

## Step 1 — Clone the Repository (with `LIBERO` Submodule)

```bash
git clone --recurse-submodules <REPO_URL>
cd adapthyr
```

If you already cloned without `--recurse-submodules`, run:

```bash
git submodule update --init --recursive
```

This checks out `third_party/LIBERO` at the exact pinned commit (`8f1084e`).

---

## Step 2 — Create the Python `3.10` Environment

`uv` automatically installs Python `3.10`, `torch==2.5.1+cu124`, `mujoco==2.3.7`, `robosuite==1.4.0`, `adapthyr`, and `libero` from [`uv.lock`](uv.lock):

```bash
env -u PYTHONPATH uv sync
```

> **Why `env -u PYTHONPATH`?** If your machine sources ROS2 in `~/.bashrc`, ROS2 puts system Python packages on `PYTHONPATH` that can shadow `.venv`. Prefixing commands with `env -u PYTHONPATH` keeps the environment isolated.

---

## Step 3 — Configure `LIBERO` Paths (Non-Interactive)

`LIBERO` prompts in the terminal on first import unless `LIBERO_CONFIG_PATH` points to an existing `config.yaml`. Create a local `.libero/config.yaml` (gitignored):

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

---

## Step 4 — Get the `libero_spatial` Dataset & Task Embeddings

**Option A (Fastest):** Copy `datasets/libero_spatial/` (`~5.9 GiB`, including `task_embs_bert.pt`) directly from a teammate or shared lab/cluster folder into `./datasets/libero_spatial/`.

**Option B (Download from HuggingFace):**

1. Download the 10 `libero_spatial` `.hdf5` files:
   ```bash
   LIBERO_CONFIG_PATH="$PWD/.libero" env -u PYTHONPATH .venv/bin/python -c '
   from libero.libero import get_libero_path
   from libero.libero.utils.download_utils import libero_dataset_download
   libero_dataset_download(
       datasets="libero_spatial",
       download_dir=get_libero_path("datasets"),
       check_overwrite=False,
       use_huggingface=True,
   )'
   ```

2. Cache the `(10, 768)` `bert-base-cased` task embeddings (`~416 MB` one-time download):
   ```bash
   LIBERO_CONFIG_PATH="$PWD/.libero" env -u PYTHONPATH .venv/bin/python -c '
   import torch
   from pathlib import Path
   from transformers import AutoModel, AutoTokenizer, logging
   from libero.libero import benchmark, get_libero_path

   logging.set_verbosity_error()
   suite = benchmark.get_benchmark_dict()["libero_spatial"]()
   names = [suite.get_task(i).name for i in range(suite.get_num_tasks())]
   langs = [suite.get_task(i).language for i in range(suite.get_num_tasks())]
   tok = AutoTokenizer.from_pretrained("bert-base-cased")
   bert = AutoModel.from_pretrained("bert-base-cased").eval()
   inputs = tok(text=langs, add_special_tokens=True, max_length=25, padding="max_length", return_attention_mask=True, return_tensors="pt")
   with torch.no_grad():
       embs = bert(inputs["input_ids"], inputs["attention_mask"])["pooler_output"].cpu()
   torch.save(
       {"model_name": "bert-base-cased", "max_word_len": 25, "task_names": names, "languages": langs, "embeddings": embs},
       Path(get_libero_path("datasets")) / "libero_spatial" / "task_embs_bert.pt",
   )'
   ```

---

## Step 5 — Verify Your Setup

Run the `E03.2` unit + GPU + MuJoCo rollout integration tests:

```bash
MPLBACKEND=Agg LIBERO_CONFIG_PATH="$PWD/.libero" MUJOCO_GL=egl env -u PYTHONPATH .venv/bin/python -m unittest tests/test_e03_2_shared_policy.py -v
```

You should see `Ran 4 tests ... OK`.

---

## Common Commands

```bash
# Train the E03.2 shared BCTransformerPolicy baseline (medium budget: ~75 min on RTX 4080)
MPLBACKEND=Agg LIBERO_CONFIG_PATH="$PWD/.libero" MUJOCO_GL=egl env -u PYTHONPATH .venv/bin/python -m experiments.libero.e03_2_shared_policy.run --epochs 25 --n-eval 10 --bf16 --checkpoint-every 5

# View training and rollout scalars in TensorBoard
env -u PYTHONPATH .venv/bin/tensorboard --logdir outputs
```

*(Optional: ask a teammate for the trained `E03.2` checkpoint `outputs/e03_2/shared_bc_seed42_20261201T005643_989284Z/policy.pt` so you can skip retraining it.)*

---

## Troubleshooting

| Symptom | Fix |
|---|---|
| `Do you want to specify a custom path for the dataset folder?` | Make sure you run from repo root with `LIBERO_CONFIG_PATH="$PWD/.libero"` (after Step 3). |
| `ImportError: Cannot initialize a EGL device display` | On headless/CPU-only environments without NVIDIA EGL, switch `MUJOCO_GL=egl` to `MUJOCO_GL=osmesa`. |
| `Error 804` / `No CUDA GPUs are available` | Host NVIDIA driver mismatch (often after an `apt` driver update); reboot the machine. |
| GNOME Videos (`xdg-open *.mp4`) says `Could not initialise OpenGL support` | Open videos with `vlc <file>.mp4` or `firefox <file>.mp4`, or render/open a `.gif` with `eog`. |
| `test_e01_3` / `test_e01_5` / `test_e01_6b` fail on a fresh clone | Those Level-1 tests check prior gitignored runs in `outputs/`; run `experiments/synthetic/` scripts first if you want to regenerate them. |

---

## Where to Read Next

* [`README.md`](README.md) — Project overview, progress summary, and directory map
* [`AGENTS.md`](AGENTS.md) — Collaboration protocol, incremental approval rules, and code standards
* [`research/PROGRESS.md`](research/PROGRESS.md) & [`research/DECISIONS.md`](research/DECISIONS.md) — Current experimental state and logged decisions
