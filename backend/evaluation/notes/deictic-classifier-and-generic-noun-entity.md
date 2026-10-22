# Deictic Document Classifier and Generic Common Noun Entity Isolation

- Failure classes:
  - `DEICTIC_DOCUMENT_CLASSIFIER_REVISION_CONFLATION`
  - `GENERIC_COMMON_NOUN_ENTITY_CONFLATION`
- Root causes:
  - In `answer_spec.py`, the Thai alias `ฉบับ` was mapped directly to `revision`. In Thai, `ฉบับ` is a ubiquitous document classifier; deictic phrases such as `ในรายงานฉบับนี้` (in this report) or `ตามเอกสารฉบับนี้` were parsed as requesting a `revision` attribute, demanding an unanswerable revision field on person/committee queries (`lean_required_scope_incomplete`).
  - In `lean_verification.py` and `lean_answer.py`, generator LLMs occasionally include ordinary event/document common nouns (e.g. `การประชุม` / `meeting`, `รายงาน` / `report`, `นโยบาย` / `policy`) in `claim.entities`. The deterministic verification gate in `check_claim` treated these ordinary common nouns as strict named entities, rejecting answerable claims with `unsupported_entity` when absent from the cited text fragment.
- Changes:
  - In `answer_spec.py`:
    - Updated `_FIELD_FAMILIES` revision aliases from bare `ฉบับ` to explicit `ฉบับที่` and `ฉบับปรับปรุง`.
    - Masked deictic document classifier phrases (`(?:รายงาน|เอกสาร|หนังสือ|ประกาศ|ระเบียบ|ข้อบังคับ|สัญญา)?\s*ฉบับ(?:นี้|ดังกล่าว|นั้น)`) during field family extraction.
  - In `lean_verification.py` and `lean_answer.py`:
    - Added `_GENERIC_NOUN_ENTITY_RE` and `is_generic_noun_entity()` to identify generic common nouns and categories.
    - Excluded generic common nouns from strict proper-entity rejection in `check_claim()` and ignored them during reviewer entity sanitation in `_sanitize_entity_mentions()`.
- Synthetic validation:
  - Added unit tests in `backend/tests/test_answer_spec.py` covering deictic document classifiers (`รายงานฉบับนี้`, `เอกสารฉบับนี้`, `หนังสือฉบับดังกล่าว`) and explicit revision markers.
  - Added unit tests in `backend/tests/test_generic_noun_entity.py` covering generic common nouns vs proper entity names and claim verification preservation.
