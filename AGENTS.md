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
