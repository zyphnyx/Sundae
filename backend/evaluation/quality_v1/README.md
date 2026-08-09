# Sundae Quality Gate v1.0.1 (frozen)

This versioned, synthetic Thai corpus contains five redacted documents and 60
questions. It covers native, scanned, and mixed PDFs without customer data.
The corpus, OCR labels, and manifest are frozen by `SUITE.lock.json`; changing
any pinned asset requires a new suite version.

## Prepare the evaluation bot

1. Create an isolated evaluation organization and bot.
2. Upload every PDF in `corpus/` without renaming it.
3. Link all five documents to the evaluation bot and wait until each document
   has status `ready`.

The runner refuses to start if a filename, page count, SHA-256 hash, ready
status, organization scope, or bot link does not match `manifest.json`.
It also verifies the suite lock before touching the database.

## Run

From `backend/`:

```powershell
python -m scripts.evaluate_quality `
  --manifest evaluation/quality_v1/manifest.json `
  --org-id <EVALUATION_ORG_UUID> `
  --bot-id <EVALUATION_BOT_UUID> `
  --mode smoke `
  --output artifacts/quality-v1-smoke.json
```

Use `--mode full` for all 60 RAG cases plus the offline OCR corpus. The runner
writes JSON and Markdown reports; full mode also writes `*.ocr.json`.

Exit codes:

- `0`: all configured thresholds passed
- `1`: quality threshold failed
- `2`: manifest or corpus binding is invalid
- `3`: database, model, storage, or execution failure

`ocr_baseline.json` records the PP-OCRv5 Thai baseline used by the 1 percentage
point regression gate. Regenerate source assets with:

```powershell
python scripts/build_quality_v1_assets.py
```

Set `SUNDAE_THAI_FONT` when rebuilding outside Windows.
