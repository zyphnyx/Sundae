# Exact unit citation alignment with negative clause stripping and spacing normalization

Failure class: EXACT_UNIT_CITATION_GOVERNING_PREFIX_MISALIGNMENT.

When generated claims enumerate statutory exceptions under a negative governing heading,
the claim text frequently prepends a standardized negative clause (`กฎหมายไม่ใช้บังคับแก่`,
`does not apply to`) that originates in a preamble or heading rather than in the
numbered list item body. Additionally, Thai text representations may exhibit varying
inter-character presentation spacing between OCR extractions and model generations.
Because `_literal_list_item_key` did not strip governing negative prefixes or collapse
inter-Thai presentation spacing, exact list-item matching failed to realign offset unit
citations to their unique sibling items. Furthermore, when spurious non-list furniture
or preamble spans were cited alongside an item within the same source parent, or when
negative header binding occurred prior to citation alignment, claims were precluded from
unique sibling unit realignment.

The fix introduces:
1. `_GOVERNING_NEGATIVE_PREFIX` and `_THAI_SPACE_RE` stripping in `_literal_list_item_key`.
2. Multi-evidence realignment in `align_unique_literal_unit_citations` when all cited quotes
   belong to the same source parent and none of them is an enumerated list item, preserving
   intentional multi-item citations (`test_multi_span_claim_is_not_realigned`).
3. Calling `align_unique_literal_unit_citations` before `_pair_boundary_spans` in `resolve_evidence_spans`
   when `parents` are present, ensuring negative headers are bound to the correctly-aligned unit items.

Synthetic examples cover:
- English negative governing prefix stripping (`This regulation does not apply to:`).
- Thai negative governing prefix stripping and presentation space normalization (`กฎหมายไม่ใช้บังคับแก่`).
- Realigning multi-span non-ordinal furniture citations to unique list items in the same parent.
- Preserved refusal to realign intentional multi-item citations.

Validation:
- 115 offline verification and locator tests passed with zero regressions.
- AST leakage scan: CLEAN.
- Git diff --check: clean.
