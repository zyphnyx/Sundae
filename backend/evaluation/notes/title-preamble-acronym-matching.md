# Locator title ownership

- Failure class: `TITLE_PREAMBLE_FILTER_AND_ACRONYM_MATCHING`
- Persisted titles are filtered again at the retrieval boundary so dates,
  copyright lines, and page furniture cannot suppress opening-page recovery.
- Parenthesized opening titles are surfaced when they have title-shaped
  capitalized words.
- Uppercase acronyms of two to eight letters are computed from capitalized,
  non-stop-word title tokens. No acronym aliases are stored in production.
- Synthetic validation covers two independent title acronyms, ambiguity and
  lowercase false-positive protection, plus two parenthesized opening titles.
