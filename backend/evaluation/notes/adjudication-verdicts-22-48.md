# Adjudication of Disputed Judgments: Cases 22 and 48

**Date:** 2026-10-27T00:48:30+07:00  
**Evaluator Reviewer:** Independent Quality Audit (Astra Review & Source Truth Adjudication)  
**Dataset:** `real_world_golden_qa_holdout_50_v3.json`  

---

## 1. Case 22: `REAL-HOLD3-22`

### Question & Metadata
- **Document:** `2021072958cf4032dd6810671e2bf2ce764611b7105006.pdf` (ระเบียบกระทรวงการคลังว่าด้วยการจัดซื้อจัดจ้างและการบริหารพัสดุภาครัฐ พ.ศ. ๒๕๖๐)
- **Question:** "ตามข้อ ๓๔ วรรคหนึ่ง การซื้อหรือจ้างโดยวิธีเฉพาะเจาะจงตามวงเงินเล็กน้อย สามารถกระทำได้ในวงเงินไม่เกินเท่าใด?"
- **Benchmark Ground Truth:** "การซื้อหรือจ้างโดยวิธีเฉพาะเจาะจงตามข้อ ๓๔ สามารถกระทำได้ในวงเงินไม่เกิน ๕๐๐,๐๐๐ บาท (ห้าแสนบาท)"
- **Delivered Outcome:** `REFUSED` (ไม่พบข้อมูลในเอกสาร)
- **Previous Baseline Verdict:** `INSUFFICIENT_EVIDENCE` / `REFUSED`

### Source Passage Comparison
Examination of the primary source text in `2021072958cf4032dd6810671e2bf2ce764611b7105006.pdf`:
- **ข้อ ๓๔ วรรคหนึ่ง (หน้า ๑๒):**
  > "ข้อ ๓๔ ให้เจ้าหน้าที่จัดทำเอกสารซื้อหรือจ้างด้วยวิธีตลาดอิเล็กทรอนิกส์พร้อมประกาศเชิญชวน"
- **การซื้อหรือจ้างโดยวิธีเฉพาะเจาะจง:**
  > บัญญัติอยู่ใน **ข้อ ๗๘ (หน้า ๒๕)**, **ข้อ ๑๒๔ (หน้า ๓๙)**, และ **ข้อ ๑๕๒ (หน้า ๔๗)**
- **วงเงิน ๕๐๐,๐๐๐ บาท:**
  > ข้อ ๓๒ บัญญัติเรื่องวิธีสอบราคา (วงเงินเกิน ๕๐๐,๐๐๐ บาท แต่ไม่เกิน ๕,๐๐๐,๐๐๐ บาท) ส่วนวงเงิน ๕๐๐,๐๐๐ บาทของวิธีเฉพาะเจาะจงบัญญัติไว้ใน "กฎกระทรวงกำหนดวงเงินการจัดซื้อจัดจ้างพัสดุโดยวิธีเฉพาะเจาะจง วงเงินการจัดซื้อจัดจ้างที่ไม่ทำข้อตกลงเป็นหนังสือ และวงเงินการจัดซื้อจัดจ้างในการแต่งตั้งผู้ตรวจรับพัสดุ พ.ศ. ๒๕๖๐" ซึ่งเป็นกฎหมายคนละฉบับ

### Adjudicated Ruling
- **Ruling:** **Refusal is CORRECT (Valid Faithful Abstention).**
- **Rationale:** The question contains a **false premise** ("ตามข้อ ๓๔ วรรคหนึ่ง การซื้อหรือจ้างโดยวิธีเฉพาะเจาะจง..."). The actual document's Section 34 (1) governs e-market documents, not specific/direct selection (วิธีเฉพาะเจาะจง). The model's refusal to answer an untrue assertion is faithful behavior.
- **Evaluation Treatment:**
  - In baseline and candidate reports, the original ground truth is preserved as-is under the frozen record.
  - For dev tracking, `REAL-HOLD3-22` is marked as `FALSE_PREMISE_CORRECT_ABSTENTION`.
  - A separate valid development case (`REAL-DEV-22-VALID`) is created targeting ข้อ ๗๘: "ตามข้อ ๗๘ คณะกรรมการซื้อหรือจ้างโดยวิธีเฉพาะเจาะจง มีหน้าที่ดำเนินการอย่างไรบ้างเมื่อหัวหน้าหน่วยงานของรัฐเห็นชอบรายงานขอซื้อขอจ้าง". The original `REAL-HOLD3-22` is NOT silently rewritten.

---

## 2. Case 48: `REAL-HOLD3-48`

### Question & Metadata
- **Document:** `CELEX_32016R0679_EN_TXT.pdf` (GDPR)
- **Question:** "Under Article 41(2) of the GDPR, what criteria must a body demonstrate to be accredited to monitor compliance with an approved code of conduct?"
- **Benchmark Ground Truth:** "The body must have: (a) demonstrated its independence and expertise, (b) established procedures to assess eligibility and monitor compliance, (c) established procedures and structures to handle complaints, and (d) demonstrated that its tasks and duties do not result in a conflict of interests."
- **Delivered Answer:**
  > "- A body must demonstrate its independence and expertise in relation to the subject-matter of the code to the satisfaction of the competent supervisory authority. [1]\n- A body must establish procedures which allow it to assess the eligibility of controllers and processors concerned to apply the code, to monitor their compliance with its provisions and to periodically review its operation. [1]\n- A body must establish procedures and structures to handle complaints about infringements of the code or the manner in which the code has been, or is being, implemented by a controller or processor, and to make those procedures and structures transparent to data subjects and the public. [1]\n- A body must demonstrate to the satisfaction of the competent supervisory authority that its tasks and duties do not result in a conflict of interests. [1]"
- **Judge Verdict:** `Faithfulness: 1.0`, `Relevancy: 0.25` (Fail).
  > Reason: "The output includes multiple statements discussing operational procedures, ongoing tasks, and complaint transparency obligations rather than focusing strictly on the specific accreditation criteria required under Article 41(2) of the GDPR."

### Source Passage Comparison
Article 41(2) of GDPR verbatim states:
> "2. A body as referred to in paragraph 1 may be accredited for this purpose if that body has:  
> (a) demonstrated its independence and expertise in relation to the subject-matter of the code to the satisfaction of the competent supervisory authority;  
> (b) established procedures which allow it to assess the eligibility of controllers and processors concerned to apply the code, to monitor their compliance with its provisions and to periodically review its operation;  
> (c) established procedures and structures to handle complaints about infringements of the code or the manner in which the code has been, or is being, implemented by a controller or processor, and to make those procedures and structures transparent to data subjects and the public;  
> (d) demonstrated to the satisfaction of the competent supervisory authority that its tasks and duties do not result in a conflict of interests."

### Adjudicated Ruling
- **Ruling:** **EVALUATOR MISMATCH (Judge False Negative).**
- **Rationale:** The generated answer lists all four statutory criteria (a), (b), (c), and (d) of Article 41(2) verbatim and faithfully. The evaluator judge mistakenly interpreted paragraphs (b) and (c) as unrelated "operational procedures" rather than accreditation requirements explicitly enumerated in the regulation.
- **Evaluation Treatment:**
  - Pruning the delivered criteria to appease the evaluator would damage substantive accuracy.
  - The answer is substantively **100% correct and relevant**.
  - To prevent evaluation distortion: In adjudicated reporting, record `judge_relevancy=0.25` and `adjudicated_relevancy=1.0`. For frozen DeepEval score runs, keep the raw automated judge score intact to avoid metric drift, but note the adjudicated outcome in the audit logs.
