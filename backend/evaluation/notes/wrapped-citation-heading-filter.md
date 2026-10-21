# Wrapped citation heading filter

- Failure class: `IN_SENTENCE_WRAPPED_CITATION_HEADING_FALSE_POSITIVE`
- Locator-looking lines that end in a comma, semicolon, or dangling conjunction
  are treated as continuations of running prose rather than structure anchors.
- Synthetic validation covers semicolon-plus-conjunction, comma, and
  comma-plus-conjunction continuations while retaining a real heading whose
  title contains an internal conjunction.
