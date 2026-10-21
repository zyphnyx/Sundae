# Standard Mathematical Formula Recognition in Entity Mention Audit

## Failure Class
`MATHEMATICAL_FORMULA_ENTITY_CONFLATION`

## Root Cause
In commit `fd7ea20`, `_is_formula_mention` was introduced to separate symbolic equations from named entity verification. However, formulas containing standard mathematical function identifiers (such as `softmax`, `sqrt`, `exp`, `log`, etc.) or trailing operators were rejected because `_is_formula_mention` enforced an arbitrary maximum word length (`len(word) <= 3`) on non-backslash words. For formulas such as `softmax(QK^T / sqrt(dk)) * V` in `REAL-06`, the word `softmax` (7 letters) caused the formula to fail formula recognition, resulting in it being audited as a named entity. Because mathematical formatting in the quote differed slightly, the entity check rejected the valid claim with `lean_support_review_failed` or `unsupported_entity`.

## Fix
In `backend/app/services/lean_answer.py::_is_formula_mention`, recognize and strip standard mathematical function and operator tokens (`softmax`, `sqrt`, `exp`, `log`, `ln`, `sin`, `cos`, `tan`, `tanh`, `max`, `min`, `argmax`, `argmin`, `det`, `dim`, `sigmoid`, `relu`) before evaluating variable identifier lengths. Formulas containing these standard operations and symbolic operators (`^`, `/`, `*`, `+`, `=`) are correctly categorized as mathematical expressions and excluded from named entity inventories.

## Verification
- Synthetic tests in `backend/tests/test_formula_entity_inventory.py` covering `softmax(A^T / sqrt(d)) * B` and `exp(W * x) / C` alongside negative controls (`Iris Valex`, `Named Method`).
- Live verification on `REAL-06`: Scaled Dot-Product Attention equation answered with `outcome: ANSWERED`, `strategy: lean_validated`, 0 errors.
