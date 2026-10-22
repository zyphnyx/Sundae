# Scope Bleed and Thai Attribute Entity Overview

- Failure classes:
  - `THAI_ATTRIBUTE_PREAMBLE_ENTITY_OVERVIEW_FALSE_POSITIVE`
  - `DEFINITIONAL_QUESTION_GENERIC_RECORD_FALSE_POSITIVE`
  - `SEMANTIC_SCOPE_BLEED_ORGANIZATION_FALSE_POSITIVE`
- Root causes:
  - Questions asking for properties or attributes (e.g. `วัตถุประสงค์ของ...`, `เป้าหมายของ...`) were matched by `_THAI_ENTITY_OVERVIEW_RE` as whole entity subjects, triggering entity-overview contract and injecting property phrases into strict surface-ownership verification.
  - Quoted term mentions in queries (e.g. `'หัวหน้าหน่วยงานของรัฐ'`) had internal prepositions (`ของ`, `แห่ง`) matched by `_SEMANTIC_SCOPE_RE`, bleeding trailing question text into `scopes["organization"]`.
  - Definitional questions asking for meanings/coverage (`หมายความถึง`, `refers to`) were incorrectly classified as tabular generic record questions projecting multi-column schemas.
- Changes:
  - Added `_THAI_ATTRIBUTE_PREAMBLE_RE` in `query_intent.py` to preserve `AnswerContract.DIRECT` and `QueryIntent.FACT_QA` for Thai attribute/property questions.
  - Excluded definitional phrases from `_is_entity_list()` in `query_intent.py` and `_is_generic_record_question()` in `answer_spec.py`.
  - Masked quoted terms prior to semantic scope extraction in `_extract_scope()` and rejected scope candidates containing interrogative markers or verbs.
- Synthetic validation:
  - Added test cases in `backend/tests/test_query_intent.py` covering Thai attribute questions (`วัตถุประสงค์ของ...`, `เป้าหมายหลักของ...`, `หน้าที่ของ...`).
  - Added test cases in `backend/tests/test_answer_spec.py` verifying definitional queries stay scalar QA without bogus record projection or quoted scope bleed.
