# Research paper/material index

Inventory only. Titles/versions below were read from filenames, first-page PDF text, or benchmark README pointers; no paper has yet received a full analytical review. Findings and novelty comparisons are therefore **not** asserted here. Page counts are local PDF metadata, not bibliographic validation.

## Supplied papers (`closely-connected-papers/`)

| Local file | First-page title/identity | Local pages | Provisional relevance (S; verify in paper) | Review |
|---|---|---:|---|---|
| `Continual_learning_with_hypernetworks.pdf` | *Continual Learning with Hypernetworks*, arXiv:1906.00695v4 (2020) | 28 | Conditional target-weight generation; continual retention/latent spaces | Not read fully |
| `Continual_model_based_rl_with_hypernetworks.pdf` | *Continual Model-Based Reinforcement Learning with Hypernetworks*, ICRA 2021 | 7 | Robot-learning hypernetwork context; dynamics/model-based rather than necessarily imitation adapters | Not read fully |
| `TAIL_Task_specific_adapters.pdf` | *TAIL: Task-Specific Adapters for Imitation Learning with Large Pretrained Models*, arXiv:2310.05905v2; ICLR 2024 indicated on first page | 24 | Robot imitation PEFT and continual task-adapter baseline context | Not read fully |
| `Hyperformer.pdf` | *Parameter-efficient Multi-task Fine-tuning for Transformers via Shared Hypernetworks*, arXiv:2106.04489v1 | 12 | Shared generation of task-specific adapters; NLP, transferability limits | Not read fully |
| `Learning_to_learn_with_generative_models.pdf` | *Learning to Learn with Generative Models of Neural Network Checkpoints*, arXiv:2209.12892v1 | 18 | Generative parameter-space learning; task/objective differs from proposed adapters | Not read fully |
| `Text-to-LoRA_ Instant Transformer Adaption - 2506.06105v2.pdf` | *Text-to-LoRA: Instant Transformer Adaption*, arXiv:2506.06105v2 | 30 | Task-conditioned LoRA generation; non-robotic overlap to assess | Not read fully |
| `Drag-and-Drop LLMs_ Zero-Shot Prompt-to-Weights - 2506.16406v1.pdf` | *Drag-and-Drop LLMs: Zero-Shot Prompt-to-Weights*, arXiv:2506.16406v1 | 18 | Prompt-conditioned LoRA generation; analogy, not proof of robotics transfer | Not read fully |
| `HyperVLA_ Efficient Inference in Vision-Language-Action Models via Hypernetworks - 2510.04898v1.pdf` | *HyperVLA: Efficient Inference in Vision-Language-Action Models via Hypernetworks*, arXiv:2510.04898v1 | 25 | Robot VLA hypernetwork design; objectives/adapter setting to compare | Not read fully |
| `CLARE_ Continual Learning for Vision-Language-Action Models via Autonomous Adapter Routing and Expansion - 2601.09512v2.pdf` | *CLARE: Continual Learning for Vision-Language-Action Models via Autonomous Adapter Routing and Expansion*, arXiv:2601.09512v2 | 11 | Close continual-VLA adapter reuse/retention overlap; differs by routing/expansion per abstract | Not read fully |
| `Robotic Policy Adaptation via Weight-Space Meta-Learning - 2606.07217v1.pdf` | *Robotic Policy Adaptation via Weight-Space Meta-Learning* / WIZARD, arXiv:2606.07217v1 | 31 | Very close generated-LoRA robotics overlap; novelty implications need careful full review | Not read fully |

**Caution:** arXiv IDs/versions in PDFs reflect their contents and local timestamps; verify dates, publication, exact claims and current versions directly in each original paper before citation. In particular, apparent future-dated IDs/versions must be resolved against the actual course timeline and source. Abstract text is not a substitute for checking methods, evaluation, limitations, and cited results.

## Benchmark/reference material

| Material | Observed contents | Role/status |
|---|---|---|
| `LIBERO/README.md` | LIBERO motivation, suite summaries, setup/dataset/training/evaluation instructions and citation to Liu et al. 2023, arXiv:2306.03310 | Benchmark entry point; actual paper not separately supplied/read |
| `LIBERO/libero/configs/` | BC RNN/transformer/ViLT policies; sequential/base, ER, EWC, PackNet, multitask settings; data/eval/train config | Existing upstream code/config; not an approved experimental protocol |
| `LIBERO-PRO/README.md`, `evaluation_config.yaml`, `libero_ood/*.yaml` | OOD perturbation benchmark overview and configuration | Optional context; not specified by core ADAPTHYR proposal |
| `ROUTER_VALIDATION.md` | Validation of the global Pi adaptive Codex router | Tooling note only, not research evidence |

## Missing materials / follow-up

No revised proposal was present at the time of the initial scan; it has since been added as `High_level_project_proposal_revised.pdf` and is the primary source. No local BibTeX/RIS bibliography, structured paper notes, demonstration datasets, checkpoint files, or ADAPTHYR experiments were found. No downloads or exhaustive searches have been performed. Review papers individually in the approved order, then update citations/versions and assess overlap against original sources.
