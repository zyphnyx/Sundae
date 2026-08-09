# Sundae P0.1 Hidden Holdout

This suite is intentionally separate from `evaluation/quality_v1` and is not
selected by the normal smoke/full quality commands. It contains paraphrased,
near-miss, prompt-injection, privacy, and ambiguous Thai questions. The
questions were authored independently from the v1 answer list; do not tune the
pipeline against individual holdout failures before recording a baseline.

P0.1 currently measures query/generalization against the frozen v1 corpus. It
does not claim to be an unseen-customer-document benchmark. Add redacted real
documents as a new holdout corpus when they are available, keeping this suite
versioned and separate from the public regression fixture.

## Run

From `backend/`, use the explicit holdout switch:

```powershell
python -m scripts.evaluate_holdout `
  --org-id <EVALUATION_ORG_UUID> `
  --bot-id <EVALUATION_BOT_UUID> `
  --output artifacts/quality-p0.1-holdout.json
```

The normal evaluator refuses to run a manifest marked `holdout` unless
`--allow-holdout` is present. The normal v1 runner also verifies
`evaluation/quality_v1/SUITE.lock.json` before touching the database; this
holdout workflow verifies its own `SUITE.lock.json` as well.
