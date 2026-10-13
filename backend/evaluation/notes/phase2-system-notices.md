# Phase 2: source-quality notices

Failure class: a generic extraction warning is mixed into factual answer content;
moving it without transport/rendering support loses the warning for users.

Only Lean's system-injected source-quality warning is moved. Finalized results
and turn results carry immutable notices. Existing source-quality, outcome,
grounding, refusal and citation policies are unchanged. Legacy keeps its inline
warning. The public notice has only code and localized message.

Messages store canonical content plus metadata.notices. Modern clients opt in
with supports_notices; older clients receive inline notices on response and
history paths. LINE formats outbound text separately from stored content.
Widget history projects notices explicitly without exposing internal metadata.

Synthetic tests exercise a printer setup instruction and an invoice with an
unreadable final digit across regular chat, both stream routes, widget and LINE.
The invoice caveat remains in content. Offline browser testing covers token and
replace updates followed by reload against the real widget script.

Replay uses frozen cache and evidence, shared notice serialization/inline
formatting, fixed rounds and alternating variant order. Original cache is never
modified. New run paths are required; incremental metric results are retained.
Group sizes are derived: 8 affected answerable, 20 unchanged answerable, 5
negative in the existing development cache. No p-value-only acceptance gate or
production-quality claim. Repeated judge rounds are not independent new cases.
Live delivery and independently curated holdout qualification remain pending.

Validation: 233 offline Python tests passed across channel, outcome, grounding,
acceptance, evaluator integrity and replay suites before the final retry test.
Frontend production build and offline Edge widget integration passed. AST
leakage scanner was clean. Three external DeepEval tests failed with HTTP 429
daily quota exhaustion. Approved paired replay was stopped at 45/198 attempted
evaluations with 24 Faithfulness and 15 Relevancy errors; its report explicitly
records incomplete status. This evidence does not qualify a score improvement.
