# Statutory locator document context guard

Failure class: LOCATOR_DOCUMENT_CONTEXT_MARKER_CONFLATION.

Explicit statutory and structural locator markers (`มาตรา`, `ข้อ`, `กฎ`, `บท`, `ส่วน`,
`หมวด`, `article`, `section`, `chapter`, `part`) directly following an opening
reference preposition (`ตาม`, `ใน`, `จาก`, `under`, `according to`, `in`, `from`)
are recognized as locator references rather than document titles. The extraction
helper `_locator_document_context` returns an empty string when the reference
preposition introduces an explicit locator, preventing the locator keyword from being
promoted into an unproven document constraint (`references = ("มาตรา",)`). Legitimate
prepositional document titles (`Under Cedar Laboratory Regulation, ...`, `ตามระเบียบ...`)
and explicit query specifications (`scope={"document": ...}`) remain intact.

Synthetic examples cover Thai statutory section mentions (`มาตรา ๔`, `มาตรา ๑๗`),
numbered rules (`ข้อ ๑๕`, `ข้อ ๒๐`), English articles (`article 5`, `section 12`),
contrast document titles, unambiguous statutory locator resolution without conflated
vetoes, and preserved multi-candidate ambiguity refusals. No existing expected test
values were changed.

Validation: All locator, disambiguation, and context-guard offline tests passed.
The AST leakage scanner is CLEAN; git diff --check is clean.
