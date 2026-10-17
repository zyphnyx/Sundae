# REVIEWER_CONTEXT_COREFERENCE_ENTITY_REJECTION

The reviewer must enumerate literal proper names in the claim, not resolve an
anaphoric noun to the query subject. The deterministic audit now distinguishes
an extra reviewer name anchored in cited quotes/parents or authorized request,
subject and document-name context from an invented audit name. Context echoes
are logged as context_coreferences. They do not assert a name in the claim and
therefore cannot independently invalidate it.

Actual names asserted in claims still require linked evidence support; request
context cannot authorize an unsupported assertion. Invented/corrupted extra
audit mentions still fail closed. Numeric, negative, subject, relation and
collection-completeness checks are unchanged. This removes an incorrect audit
veto, not a factual evidence gate or a document-name exception.

Thirteen independent mutual/cooperative tests cover four context channels,
unsupported actual names, invented audit mentions and the literal-name prompt.
The eight positive context variants reproduced rejection before correction.
Validation: 1,357 relevant offline tests plus 39 separate web-parity/selection
tests pass; leakage CLEAN; diff check clean. Live qualification pending.
