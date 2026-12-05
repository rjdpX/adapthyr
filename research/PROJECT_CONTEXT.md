# ADAPTHYR project context

**Source of truth:** `../High_level_project_proposal_revised.pdf` (six pages), *Learning Reusable Movement Representations through Generative Adapter Spaces for Continual Robotic Skill Learning*. This note separates direct proposal statements from unverified workspace facts and unresolved interpretations. Proposal sections below refer to printed section headings; page mapping is to be confirmed in a later source-citation pass.

## Proposal-derived facts

- **Aim and question (§§1, 7, 9):** Test whether a learned continuous space of reusable, movement-related policy adaptations can enable more efficient continual robotic skill acquisition than independently trained/stored task-specific adapters, while retaining earlier capabilities.
- **Motivation (§1):** Sequential robotic manipulation learning risks catastrophic forgetting; separately stored task models/adapters can scale storage with task count. Reuse and adaptation of learned movement-related knowledge are proposed alternatives.
- **Movement component (§2):** A reusable learned element of movement-related knowledge that may contribute to several skills; not necessarily an independent executable skill. Reaching, grasping, lifting, stabilization, positioning and orientation are examples. The proposal explicitly does not assume adapters are individually interpretable movement primitives.
- **Adaptation (§3):** Shared policy; initially freeze it and train/fine-tune selected adapters from new-task demonstrations. Reuse helpful existing representations; adapt selected trainable parameters when needed. Frozen shared weights alone do not guarantee retention.
- **Proposed generative approach (§3.1):** (1) understand task from task information or demonstrations; (2) select/optimize a latent point; (3) generate adapter parameters, potentially with a hypernetwork; (4) integrate adapter into shared policy for action prediction. Reduction in per-task adapter storage and meaningful latent combinations/generalization are possibilities to evaluate, not guarantees.
- **Retention (§3.2):** Updating generator weights may change outputs for prior task representations. Candidate: preserve generator outputs for prior task representations; optionally investigate generative experience replay. Compare benefits; no preservation method is selected.
- **Platform/data (§4):** Simulated Franka Panda in MuJoCo via LIBERO/robosuite; manageable subset of demonstration tasks sharing manipulation behavior. Task subset and observation/action representations are deferred until demonstration and implementation inspection.
- **Proposed stages (§5):** Shared policy + independently trained task adapters baseline; learn generative mapping from compact latent representations to task-relevant adapters (initial latent optimization from demonstrations; learned task-information selector only if feasible); evaluate adaptation and prior-capability preservation.
- **Baselines (§6):** (a) independently trained task-specific adapters, (b) shared policy directly conditioned on learned latents, (c) hypernetwork-generated adapters from latents. Compare under comparable task sequences, training conditions and computational budgets.
- **Metrics (§6):** New-task success; old-task retention; adaptation efficiency (additional training or demos); additional parameter storage; knowledge transfer to related tasks.
- **Central hypothesis (§1):** Structured representation of learned movement knowledge may enable more efficient new-task adaptation while preserving earlier capabilities. This is a hypothesis, not an established result.
- **Expected outcome/scope (§8):** Intended contribution is experimental investigation. Improvement in any of transfer, retention, adaptation efficiency or storage is a possible successful outcome; a negative/comparable result for simpler baselines is informative. Course-timeline core is independent-adapter baseline plus a minimal hypernetwork-generated-adapter architecture on manageable LIBERO tasks.
- **Optional extensions (§§2, 3.1, 8):** Automatic discovery of unlabeled components; sophisticated probabilistic latent sampling; complex skill composition; a learned task-information-to-latent selector is conditional on feasibility.

## Workspace observations (not proposal claims)

- Root contains ten connected-work PDFs in `closely-connected-papers/`, a `LIBERO/` repository at revision `8f1084e`, a `LIBERO-PRO/` repository at `eafdb80`, and `ROUTER_VALIDATION.md` for the Pi router.
- No project-local AGENTS.md, project research notes, source implementation, training checkpoints, demonstration files (`.hdf5`/`.h5`), or recorded experiment outputs were found in the inspected tree. This is an inventory of current workspace, not proof of absence elsewhere or of data being unavailable for download.
- LIBERO README states 130 tasks across Spatial, Object, Goal and 100 suites; it describes imitation learning because the benchmark's reward is sparse. Benchmark configs expose transformer BC and single-task, sequential/base, ER, EWC, PackNet, multitask policies/algorithms. These are available upstream configurations, not yet adopted ADAPTHYR experimental baselines.
- LIBERO README names demonstration-download commands. No download was run. LIBERO-PRO README describes perturbation evaluation and lists a configuration, but it is not part of the revised proposal's core platform/methodology.
- Workspace root had no `.git` metadata in inspection. The two benchmark directories are separate repositories. No files were created or altered during Phase 0, Step 1 planning.

## Initial interpretation and unresolved questions

- **Interpretation, to confirm:** “Reusable movement representations” is operationally about measurable cross-task reuse/transfer in policies; semantic human-readable motion concepts are not assumed. This follows §2 but needs an observable criterion in the protocol.
- **Unspecified:** Exact task IDs, task sequence, task-relatedness definition, seed/repetition count, baseline network/checkpoint, selected adapter insertion point/type/rank, task latent source/dimension/optimization, generator/loss, task-ID availability at test, preservation mechanism, data/compute budget, precise aggregation/uncertainty for each metric, and success threshold.
- **Novelty risk:** Supplied PDFs include close work on continual VLA adapter routing/expansion, hypernetwork-based VLA inference, and generated robotic LoRA from task evidence. Their relationship to this proposal is not yet established by full paper analysis; novelty claims must wait.
- **Feasibility:** The supplied LIBERO repository documents Python 3.8.13 and old PyTorch/CUDA 11.3 dependencies. Actual environment/GPU/demo availability has not been inspected. LIBERO-PRO documents separate OOD evaluation and appears optional relative to this proposal.

No architecture or experiment has yet been chosen. Each interpretation and unspecified item remains open for collaborative resolution and explicit approval.
