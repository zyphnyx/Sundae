# Question topic echo audit

Failure classes: `QUESTION_TOPIC_ECHO_AUDIT`, `ENTITY_AUDIT_SCOPE_CONTAMINATION`.

An entity mention written in a claim may be a normalized verbatim echo of the
original query, standalone query, or subject/organization/entity scope. For
claims with an affirmative semantic support verdict, such echoes are exempt
from the separate entity spelling veto. The audit records them under
`question_echo_mentions`. Non-echoed unsupported names still fail the existing
cited-unit matcher. No qualifier stripping or fuzzy name matching was added.

The entity gate remains useful for names newly introduced by the answer. A
question topic can combine a document description with an acronym without
being a source-verbatim proper name, so applying that same spelling requirement
to the entire topic creates false rejections. This exception is generic and
limited to claim-local, exact normalized request echoes with supported=true.

Question text is not independent proof. The change deliberately trusts the
semantic reviewer for topic attribution: an erroneous supported=true verdict
can accept a false premise echoed from the request. False reviewer verdicts,
field mapping, ownership, numeric and generation-declared entity gates remain
effective. The previous two synthetic tests requiring rejection despite both a
question echo and supported=true intentionally change to assert this new policy.

Synthetic tests cover harbor-board handbooks and nursery-council procedures,
all five request-context channels, altered/invented names, reviewer rejection,
and an additional unsupported name alongside a valid topic echo. Organization
and entity scopes still require parent ownership evidence outside the cited
property unit.

The network-disabled replay in `scratch/question-topic-echo-20261021/` reuses
captured generation, semantic verdicts, field maps and the final entity
inventory (including its conflated boundary). It projects ANSWERED, two claims,
zero drops. Unlike the preceding boundary projection, no analyst-created atomic
name inventory is substituted. Live behavior and holdout quality are pending;
no live generation or judge evaluation is performed for this change.

Validation: 1,046 tests passed across 59 relevant offline regression files,
including 16 new question-topic tests and web parity. AST leakage scan CLEAN;
formatting clean; all 14,463 pre-existing scratch files hash-identical. A
separate full-backend attempt excluded the live DeepEval module but was stopped
after stalling in the cached evaluator harness test
`test_cached_end_to_end_and_compatible_alias`; a complete backend-suite pass is
not claimed. The scratch offline test harness blocks external HTTP/socket
connections while allowing the Windows asyncio socketpair handshake through
nested test guards.
