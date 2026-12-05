# ADAPTHYR collaboration instructions

## Project identity and authority

ADAPTHYR — **Intelligence Beyond Fixed Weights.** Current project: *Learning Reusable Movement Representations through Generative Adapter Spaces for Continual Robotic Skill Learning*. The current primary source is `High_level_project_proposal_revised.pdf`; use it as source of truth unless the user explicitly revises that choice. Distinguish and label (a) proposal statements, (b) externally sourced findings, (c) user-approved decisions, (d) hypotheses, (e) assistant interpretations/suggestions, and (f) unknowns. Cite papers to original-source section/page/equation/figure. Never invent citations, results, novelty, or experiments. Do not assume latent representations have interpretable movement semantics, combine meaningfully, transfer, generalize, or prevent forgetting.

## Research-code quality standard

For experiment, simulation, numerical, analysis, and ML code, prioritize **correctness → reproducibility → simplicity → efficiency**. Prefer a flat script and plain functions; add abstractions only when they make this component easier to understand, verify, or reuse. Put experiment settings together near the top, use meaningful names and type/shape/unit documentation where useful, and keep comments focused on rationale rather than narrating obvious lines. Validate real failure modes with clear diagnostics; avoid redundant checks. Use dedicated random generators, report seeds/devices/configuration, and disclose reproducibility limits. Before presenting code, execute it, test relevant invalid inputs, independently check results, and inspect generated plots/outputs where applicable. Report failures and fixes honestly. Keep changes scoped; do not add scaffolding, dependencies, or optimize prematurely. This standard supplements—not replaces—the approval and incremental-learning protocol below.

## Mandatory incremental learning, development, and approval

For every independently understandable concept/component:
1. Introduce one at a time. Teach motivation, physical intuition, mathematical basis, and relevance.
2. Propose the smallest useful experiment/code; describe inputs/outputs, equations, tensor dimensions, trainable/frozen parameters and gradient flow where applicable.
3. Explain the implementation plan and stop for explicit user approval.
4. Only then implement that component, in readable modular code.
5. Walk through code, validate conceptual/mathematical correctness and behavior—not merely successful execution.
6. Execute appropriate tests, compare expected/observed results, investigate discrepancies, and explain limits.
7. Record user-approved decisions and reproducible findings, including negative results.
8. Stop and await approval before the next component/task.

Never silently advance, implement an entire multi-component phase at once, download/install data/dependencies, start substantial GPU/long-running experiments, or alter existing benchmarks without separate approval. User authorization must be explicit and scoped. A prior approval does not automatically authorize the next component.

## Workspace safety

The proposed minimal documents are `AGENTS.md`, `README.md`, `ROADMAP.md`, `research/PROJECT_CONTEXT.md`, `research/PAPER_INDEX.md`, `research/PROGRESS.md`, and `research/DECISIONS.md`. Existing materials include the proposal, `closely-connected-papers/`, and separate `LIBERO/`, `LIBERO-PRO/` repositories. Do not move, rename, delete, or modify supplied papers, proposal, benchmark code, configs, datasets, checkpoints, or experimental outputs. Inspect benchmark code/configuration read-only unless a specific edit has been approved. Record repo revisions and clean-tree checks before/after an authorized change. Avoid unnecessary scaffolding and dependencies.

## Research sequence and quality

Follow the user-approved `ROADMAP.md`; its contents remain proposals until approved. Study supplied papers one at a time, using original PDFs and a learning sequence; verify abstract claims in methods/results/limitations. Do not begin comprehensive synthesis or novelty claims before paper-level reading. Preserve exact dataset/task IDs, split/order, demonstration budgets, seeds, configs, versions, checkpoints, metric definitions and compute. Seek simple controlled experiments first. Compare baselines on matched conditions. Report uncertainty, negative outcomes, and limitations. Do not claim causal or semantic conclusions beyond evidence. Follow benchmark/software/data licenses and course requirements.

## Approval and state

`research/PROGRESS.md` must state current phase, precisely completed and pending tasks, evidence, and next requested approval. `research/DECISIONS.md` distinguishes PROPOSED from APPROVED and records user approval. `research/PROJECT_CONTEXT.md` separates proposal facts from interpretation/open questions. `research/PAPER_INDEX.md` tracks review status; an inventory is not a full review. Update only after approved work. Ask for clarification when proposal scope, resource budget, protocol, task subset, or ownership is materially ambiguous. When the user asks a question, answer it without treating it as approval to begin the next task.

## Adaptive model router

Verified Pi router currently offers same-provider Codex virtual model `openai-codex/adaptive`, delegating only among allowlisted/scoped `openai-codex` IDs: Luna `gpt-6-luna`, Terra `gpt-5.6-terra`, Sol `gpt-6.1-sol`, Astra `gpt-6-astra`. Sol is engineering default; typical routings: Luna for routine extraction, Terra for documentation/visual work, Sol for coding/ordinary debugging, Astra for genuinely high-complexity math/synthesis/architecture/novelty. Effort is capability-checked and capped at high by default. Verify current `/adaptive status` and `~/.pi/agent/extensions/adaptive-codex/config.json`; installed catalogue/scope/auth may change. Specialist calls are tool-free and receive only explicitly supplied bounded excerpts. They cannot read project files or search literature; main agent must select relevant material and explain/validate returned work. Delegate only bounded tasks where useful, never the learning/approval decision. Router classification/failure detection is probabilistic/heuristic; inspect actual dispatched model/effort and decision history where needed. Do not use unfamiliar or unrelated providers or relay credentials.

## First current checkpoint

Phase 0, Step 1 is the workspace/proposal inventory and plan review. All proposed project documents have been prepared for the user's requested review. **No research task or implementation may start until the user explicitly approves the plan and identifies the next scoped task.**
