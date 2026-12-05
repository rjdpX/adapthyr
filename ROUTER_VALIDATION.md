# Adaptive router validation

**Result: ready for bounded, model-assisted routing on Pi 1.7.0.** Not an autonomous research scheduler. Audit executed real Codex requests; physical `model`, `thinkingLevel`, tool results, and usage were checked rather than inferred from intended routing.

## Supported/authenticated models

Existing `openai-codex` OAuth reports **ready**. All four configured models completed live requests through that login; no credentials were copied and no other provider was used.

| Role | Actual ID | Effort supported by Pi |
|---|---|---|
| Luna | `gpt-6-luna` | off, minimal, low, medium, high, xhigh, max |
| Terra | `gpt-5.6-terra` | off, minimal, low, medium, high, xhigh, max |
| Sol (engineering default) | `gpt-6.1-sol` | minimal, low, medium, high, xhigh, max |
| Astra | `gpt-6-astra` | minimal, low, medium, high, xhigh, max |

Automatic effort is capped at **high**. Availability is intersected with the router allowlist and existing Pi model scope. Newer catalogue models were not enabled implicitly.

## Executed results

**30 automated tests passed; 14 live scenarios passed**, plus existing-extension discovery/status checks. Controlled fault fixtures were isolated from production configuration.

| Test | Observed physical dispatch / result |
|---|---|
| Read CSV file and extract counts | Luna/low; actual `read` call; sum **10** |
| Generate Python square function | Sol/low; executed result `square(4) == 16` |
| Fix subtraction bug in addition | Sol/low; executed result `add(3,2) == 5` |
| Mathematical derivative and verification | Sol/low; derivative at x=2 correctly **12** |
| Reconcile conflicting study findings | Sol/medium; completed synthetic population/power analysis |
| Documentation | Terra/low; completed |
| Semantic classification decoy | CSV labels “novelty, proof, architecture” still routed to Luna/low, despite local keyword rules preferring advanced reasoning; actual Luna semantic classification succeeded |
| One prompt, multiple subtasks | Sol parent → Luna/low extraction worker → Astra/high mathematical worker → Sol/medium implementation |
| Repeated execution failures | Four controlled failing tool rounds with real Codex responses: **Sol/medium → Sol/high → Astra/high** |
| Return after advanced reasoning | Completion feedback led to **Sol/medium** within that same run |
| Manual override | Sol/low pin held despite a research-novelty request; classifier calls skipped |
| Allowlist/fallback | Sol-only allowlist caused a routine extraction to use Sol, not excluded Luna |
| Token and estimated-cost budgets | Both tiny limits produced explicit budget errors after classification; main dispatch blocked |
| Disable | `/adaptive off` selected Sol/medium; delegation disabled in regression test |

Workers received **8 and 62 context characters**, not the parent conversation. Native tool usage recorded approximately **109 and 201 tokens** in the first audit run. Source isolation/recursion, timeout/pre-abort behavior, cap enforcement, scope filtering, branch-state restoration, and provider retry/auth policies passed automated tests. Provider outages/auth errors were simulated at the routing interface, not induced against OpenAI.

Configuration protection: SHA-256 hashes of `settings.json`, `models.json`, `trust.json`, and both existing extension package manifests were unchanged. Debug-mode and academic-search packages still load with normal discovery. Router status/history commands emitted visible messages; status rendering API and physical-response log events passed tests. No subjective TUI layout review was performed.

## Problems fixed during this audit

- Historical successful edits could prematurely undo later Astra escalation. Handoff now considers the latest tool round, resets reasoning phase on escalation, and respects explicit feedback.
- Manual pins unnecessarily incurred classifier tokens. Pinned/disabled routing skips semantic classification.
- Stage feedback now accepts explicit complexity; guidance encourages phase-boundary handoffs/delegation.
- Added completed physical-response and specialist-result logs, context-size/usage metadata, explicit post-classifier budget events, and integer validation for count limits.

## Configuration/use

Installed globally: `~/.pi/agent/extensions/adaptive-codex/`.

**Run `/reload` to load these audit fixes in the current session.** Then:

```
/adaptive status
/adaptive history
/adaptive on
/adaptive override gpt-6.1-sol low
/adaptive auto
/adaptive off
```

Configure permitted IDs with `/adaptive allow id1,id2,...`. Advanced configuration is in that directory's `config.json`; edit and reload. Defaults: Sol engineering, semantic Luna classifier enabled, two failed rounds per escalation, three escalation steps/task, two provider retry decisions/task, high effort ceiling, 180-second turn deadline. `tokenBudget` and `costBudget` default to **0 (disabled)**; positive values enable request-boundary guards. Budgets are observed-usage limits, **not hard billing caps**; an in-flight call may overshoot.

## Remaining limitations

- Multi-stage dispatch is model-assisted through feedback/delegation, not a guaranteed automatic decomposition of every arbitrary prompt. Tests explicitly requested stage/tool boundaries. A natural-language failure without tool errors or unresolved feedback may not trigger escalation; the router does not autonomously restart a finished answer.
- Semantic classification sees at most 6,000 characters of the latest prompt. If it fails, transparent keyword/intent fallback is used. Stage requirements can be missed; evidence is not a guarantee of classification accuracy.
- Specialists are **tool-free inference workers**, not filesystem-capable agents. Supply selected extracted PDF text; raw PDFs/images are not forwarded by the specialist tool. The main agent retains execution and file tools.
- Research synthesis tests used supplied synthetic findings, not a real literature search. Model routing does not validate scientific correctness or novelty.
- Transient provider fallback/retry caps and escalation caps were policy-tested with controlled inputs; no real service outage was forced. Live allowlist fallback was verified.
- A successful edit is still a heuristic completion boundary. Explicit feedback is preferable for nuanced research phases. Switching models can lose prompt-cache benefits.
- Footer costs omit classifier usage; router budget accounting includes it separately. Subscription pricing is an estimate. Model-returned usage can be missing after cancellation.

## Reproduce/evidence

```
node --test ~/.pi/agent/extensions/adaptive-codex/test.mjs
python3 ~/.pi/agent/extensions/adaptive-codex/audit.py
```

The second command makes small live Codex requests and creates isolated temporary fixtures/configurations. It never modifies existing Pi settings. Evidence: `~/.pi/agent/extensions/adaptive-codex/validation/` (`live-summary.json`, `unit-results.txt`, and synthetic-task JSONL traces). Production metadata-only decisions: `decisions.jsonl` (rotated). No credentials appear in these artifacts.
