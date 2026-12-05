# E03.2 — Shared BCTransformerPolicy baseline (`libero_spatial`)

Trains a single shared `BCTransformerPolicy` across four related `libero_spatial` source tasks (`0, 2, 5, 8`) using `bert-base-cased` task embeddings cached in `datasets/libero_spatial/task_embs_bert.pt`, while holding out tasks `(1, 3)` for zero-shot reference and later adaptation experiments.

## Run (workspace root)

```bash
LIBERO_CONFIG_PATH=.libero MUJOCO_GL=egl env -u PYTHONPATH .venv/bin/python -m experiments.libero.e03_2_shared_policy.run
LIBERO_CONFIG_PATH=.libero MUJOCO_GL=egl env -u PYTHONPATH .venv/bin/python -m unittest tests/test_e03_2_shared_policy.py -v
```

## Substep A check (completed 2026-11-30)
- **Run:** `outputs/e03_2/shared_bc_seed42_20261130T214418_714408Z/`
- **Observed:** `5,383,307` total/trainable parameters; `22,709` source sequences (`710` batches/epoch, `batch_size=32`, `num_workers=4`, `hdf5_cache_mode="low_dim"`).
- **Training/VRAM:** Epoch 1 `bc_nll = -8.1962` (`240.15 s`), Epoch 2 `bc_nll = -13.4323` (`236.09 s`, mean `238.12 s/epoch`); peak CUDA memory `4,679.72 MiB`.
- **2-episode smoke rollouts (`max_steps=600`):** `0.0` success across source `(0, 2, 5, 8)` and held-out `(1, 3)` after 2 epochs (`~31.3–34.9 s` per task).
- **Tests:** `44/44` tests pass (`40` `test_e01_*` + `4` `test_e03_2_shared_policy`).
- **Options added for Substep B:** `--bf16` (`torch.amp.autocast("cuda", dtype=torch.bfloat16)`) and `--checkpoint-every` (default `5`, saves `checkpoints/epoch_XXX.pt`).

## Substep B run (completed 2026-11-30, medium budget)
- **Run:** `outputs/e03_2/shared_bc_seed42_20261201T005643_989284Z/` (`25` epochs `--bf16`, `10` eval episodes/task, `checkpoint_every=5`).
- **Training/VRAM:** `bc_nll` `-8.5649` (epoch 1) → `-18.3146` (epoch 25); mean `163.67 s/epoch`; peak CUDA memory `2,652.83 MiB`.
- **Source task rollouts (`10` eps/task, mean `90.0%`):** Task `0` `0.9` (`167.3` steps), Task `2` `1.0` (`111.1` steps), Task `5` `0.9` (`150.6` steps), Task `8` `0.8` (`208.2` steps).
- **Held-out zero-shot rollouts (`10` eps/task, mean `5.0%`):** Task `1` `0.1` (`577.6` steps), Task `3` `0.0` (`600.0` steps).
- **Verified:** `policy.pt` (`weights_only=True`), `checkpoints/epoch_{005..025}.pt`, `config.json`, `metrics.json`, and TensorBoard scalars (`25` train + `6` eval).
