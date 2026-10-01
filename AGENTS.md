Codex Instructions

Language Rule

The user may write requests in Thai, but agents should respond in concise English by default to reduce token usage.

Use Thai only when the user explicitly asks for Thai output, when Thai wording is part of the deliverable, or when English would make the answer materially harder to understand.

Output Format Rule

Default to the most token-efficient response that still preserves enough context for the user to understand what changed, what was decided, and what remains.

Do not create standalone HTML reports by default.

Use concise Markdown in chat for:

- Change summaries
- Test results
- Review findings
- Status updates
- Handoff notes
- Explanations of decisions or failures

Create a standalone `.html` file only when the user explicitly asks for an HTML report, a shareable document, or a polished standalone artifact.

Keep summaries practical:

- State what changed.
- State what was verified.
- State any failures, blockers, or remaining risk.
- Include file paths and commands only when they matter.
- Avoid long prose when a short bullet list is enough.

Do not convert source code, configuration files, tests, or project-native files into HTML unless the user specifically asks for that.

Use Markdown files only for internal implementation notes, scratch planning, agent memory, or TODOs meant for Codex.

Evaluation Integrity Rules

- Never add strings, patterns, aliases, or branches derived from evaluation
  documents or questions to production code under backend/app/. The leakage
  scanner enforces verbatim leakage; reviewers also check structural overfitting.
- Explicit denylist phrases must never be allowlisted. Each allowed generic
  phrase requires an explanation; overlapping lists are invalid.
- Every retrieval, planning, generation, or grounding change must identify its
  failure class and demonstrate at least two synthetic examples outside the
  evaluation datasets.
- Claimed quality improvements require development and independent holdout
  evidence. When live evaluation is outside scope, qualification stays pending;
  deterministic tests do not qualify a path.
- Never inspect holdout case text to tune production. Request aggregate metrics
  from an independent curator. Move an inspected case to dev and replace it.
- Prefer removing an incorrect gate over adding exceptions. New exceptions need
  a written explanation of why the gate itself is correct.
- Do not grow _PARENT_BINDER_PROPERTY_ALIASES or add document-specific binders,
  projections, or repairs.
- Do not change expected test values to match implementation unless the commit
  names the intended behavior change and explains why it is correct.
- One task per commit; record the failure class, evidence, and validation.
- Qualification requires zero accepted unsupported or wrong facts, no increase
  in answered negatives, at least 10 percentage points higher accuracy, and p95
  latency within 20% of legacy. Report unsupported-number rate separately;
  an aggregate allowance never authorizes incorrect answers.
