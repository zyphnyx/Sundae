# Interrogative locator document context

- Failure class: `INTERROGATIVE_LOCATOR_DOCUMENT_CONTEXT_DISCARD`
- Explicit locator extraction now recognizes leading English and Thai interrogative
  verb prefixes (`does`, `is`, `can`, `could`, `did`, `what does`, etc.) introducing
  article and section queries.
- English post-locator document titles ending before common predicate verbs
  (`state`, `require`, `say`, `provide`, `prohibit`, `allow`, etc.) or punctuation
  are extracted and validated against distinctive title or uppercase acronym criteria.
- Non-distinctive bare prefixes or single abbreviations are discarded to avoid
  vetoing unambiguous candidates against incomplete document names.
- Document ownership check falls back to opening parent title recovery whenever
  existing titles do not match the distinctive query document context.
- Synthetic validation covers interrogative GDPR article questions, distinctive
  equipment manuals, statutory Thai regulations, and preserved ambiguous locator guards.
