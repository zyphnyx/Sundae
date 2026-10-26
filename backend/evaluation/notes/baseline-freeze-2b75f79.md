# Baseline Freeze Record: Commit `2b75f79`

**Date:** 2026-10-27T00:47:00+07:00  
**Git Commit:** `2b75f79f0b42dd9a640dc1238054e5559c9800a6`  
**Branch:** `checkpoint/v1.0.0-qualified`  
**Runtime Environment:**
- Python: 3.13.3
- DeepEval: 4.2.8
- Generator Model: Ollama `qwen3.5:9b` (local)
- Evaluator Judge: Rotated Gemini 3.5 Flash Lite (4 accounts)
- Corpus: 10 enterprise documents (`real-corpus-v1`, 610 pages)

## Preserved Results
1. **Holdout 50 v3 Full Run (2026-10-26):**
   - Total Passed: **36 / 50 (72.0%)**
   - Answerable Passed: **26 / 40 (65.0%)**
   - Negative Guardrails Passed: **10 / 10 (100.0%)**
   - Average Faithfulness: **0.8477**
   - Average Relevancy: **0.8129**
   - Report Path: `scratch/deepeval-real-holdout-50-v3-run/report-deepeval-real-holdout-50-v3.json`
   - Data Policy: **Holdout 50 v3 is now permanently treated as development / regression data**, not an independent holdout.

2. **Fast Check (8 Selected Development Cases on `2b75f79`):**
   - Observed Live Result: **4 / 8 passed (50.0%)**
   - Gained (Recovered):
     - `REAL-HOLD3-11`: `PARTIAL` (F=1.0, R=0.67) -> `ANSWERED` (F=1.0, R=1.0)
     - `REAL-HOLD3-08`: `INSUFFICIENT_EVIDENCE` (F=1.0, R=0.0) -> `ANSWERED` (F=1.0, R=1.0)
   - Controls Preserved:
     - `REAL-HOLD3-13`: `ANSWERED` (F=1.0, R=1.0) -> `ANSWERED` (F=1.0, R=1.0)
     - `REAL-HOLD3-05`: `REFUSED` (Correct Abstention) -> `REFUSED` (Correct Abstention)
   - Unrecovered (Pipeline defects / Review needed):
     - `REAL-HOLD3-34`: `REFUSED` (TOC fallback ownership exclusion)
     - `REAL-HOLD3-22`: `REFUSED` (Premise / clause adjudication required)
     - `REAL-HOLD3-36`: `PARTIAL` (Category dimension confusion: data categories vs confidentiality levels)
     - `REAL-HOLD3-48`: `ANSWERED` (Evaluator mismatch on GDPR Article 41(2) criteria)
   - Report Path: `scratch/fast-check-holdout-v3/report-fast-check-8.json`
   - Raw Traces: `scratch/fast-check-holdout-v3/raw-fast-check-8.json`

## Audit Finding
- The claim of "38/50 overall" and "no regressions" based on 8 cases was unsupported and overstated.
- Benchmark rerun is **BLOCKED** until all prerequisites are fulfilled.
