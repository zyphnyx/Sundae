# Source-label adjudication procedure v1

Status: pending authoritative-source verification. This procedure does not alter
datasets, recorded judge output, or existing benchmark reports.

## Version and evidence contract

Each adjudication artifact must record:

- `procedure_version: source-label-adjudication-v1`
- immutable input report path and SHA-256
- dataset version/path and SHA-256
- rubric version and judge-input fingerprint
- authoritative corpus snapshot/page SHA-256, document ID, page number, and the
  smallest source region that proves the decision
- original expected label, original judge boolean and scores, proposed label,
  adjudicated label, reviewer identity, reason, and decision timestamp

The corpus snapshot must match the snapshot used by the evaluated run. A local
PDF or later ingestion is supporting evidence only until its file and page
fingerprints match. A missing fingerprint keeps the decision `pending`.

Two reviewers independently classify the source fact and the expected label.
Disagreement, a judge boolean/score inconsistency, or uncertain document identity
goes to a third adjudicator. The adjudicator records the decision in a new
versioned artifact. Original raw results and reports remain immutable. Any label
or rubric correction creates a new dataset/rubric version, and scores from
different versions are reported separately.

## Pending cases

### SCANNED-OCR-02

Question: which role block owns each handwritten note, and which checkbox is
selected? Required evidence is the matching ingested snapshot of `Scanned.pdf`,
page 2, with coordinates for both role blocks, notes, and checkbox marks. The
local rendering suggests both notes belong to the reviewer block while the
approver block selects approval as proposed, but snapshot equivalence is not
proven. Status: `pending_source_fingerprint`.

### REAL-NT-SCHOLARSHIP-02

Question: what service-duration rule applies, and is the signer present in the
authoritative source? Required evidence is the matching ingested scholarship
snapshot, pages 4-5, with clause and signature-region coordinates. Review clause
11.7 separately from clause 11.9, and distinguish ingestion absence from
selection absence. The local rendering suggests service is twice the funded
period and that the two-year text concerns eligibility for another scholarship;
it also shows a signer on page 5. Snapshot equivalence is not proven. Status:
`pending_source_fingerprint`.

### REAL-NT-ORG-01

Question: which event date answers the query: the earlier meeting/acknowledgment
or the later merger decision? Required evidence is the matching ingested
organization source with separate event spans and dates. Preserve the judge's
reported `false` boolean and its 0.80/1.00 scores; flag their conflict with the
0.70/0.70 rubric instead of changing the boolean. Snapshot equivalence is not
proven. Status: `pending_source_fingerprint_and_judge_adjudication`.

## Release rule

No gold-label change is allowed while any required source fingerprint is absent
or mismatched. Once adjudicated, publish a new versioned decision artifact and,
if needed, a new dataset/rubric version; never overwrite the original files.
