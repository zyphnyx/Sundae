# Retrieval evaluation v1

This suite exercises the production `plan_and_retrieve` path without changing
the database. It is separate from the frozen answer-quality suites because its
purpose is to measure evidence acquisition and rollout behavior:

- relevant child and parent recall;
- parent-slot diversity;
- locator resolution and structural coverage;
- final evidence coverage;
- candidate count and latency;
- legacy/candidate overlap during shadow rollout.

The manifest is bound to an isolated evaluation organization/bot by the caller.
The bot should contain only the documents named by the suite owner; the runner
does not upload, re-ingest, or mutate those documents.

Run from `backend`:

```powershell
python -m scripts.evaluate_retrieval `
  --manifest evaluation/retrieval_v1/manifest.example.json `
  --org-id <EVALUATION_ORG_UUID> `
  --bot-id <EVALUATION_BOT_UUID> `
  --mode smoke `
  --rollout-mode shadow `
  --output artifacts/retrieval-v1-report.json
```

`candidate` is the current PR4 path, `legacy` is the rollback path, and
`shadow` evaluates the candidate while returning legacy evidence. Assignment is
stable per organization and bot, never per query or document text.

Expected parent/child IDs are optional because re-ingestion may create new IDs.
For durable cases, prefer expected pages, text fragments, and structural
locators. Those expectations live only in the evaluation manifest and are not
used by production routing.
