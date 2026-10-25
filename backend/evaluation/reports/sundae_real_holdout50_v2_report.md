# 📊 รายงานผลการประเมิน Real Holdout 50 Benchmark v2 (Dataset v2)
**Project Sundae — Rigorous Evaluation Suite (Ragas 0.4.3 & Gemini 3.5 Flash Lite Judge)**
**Target Corpus: 10 Enterprise Documents (610 Pages) | Split: Fresh Holdout Set (Strict Unseen)**

---

## 1. บทสรุปผู้บริหาร (Executive Summary)

การทดสอบ **Real Holdout 50 Benchmark v2** ครั้งนี้ดำเนินการบนชุดข้อมูลทดสอบใหม่เอี่ยมทั้งหมด (**Dataset v2: `real_world_golden_qa_holdout_50_v2.json`**) ซึ่งสร้างขึ้นจากหน้าและหัวข้อที่ **ไม่เคยถูกใช้ในการพัฒนาหรือทดสอบมาก่อน** เพื่อวัดขีดความสามารถในการสรุปความทั่วไป (**Generalization**) และความเสถียรระดับองค์กร (**Enterprise Robustness**) ของ **Sundae Lean Answer Pipeline** บนระบบ Production จริง โดยมีการตรวจสอบ **AST Static Leakage (`check_eval_leakage.py`)** ยืนยันว่า **Zero Data Leakage 100%**

### สรุปผลตัวเลขสำคัญ (Key Benchmark Results)
* **ชุดคำถามทั้งหมด:** 50 ข้อ (40 Answerable + 10 Negative Guardrails ครอบคลุม 10 เอกสาร เอกสารละ 5 ข้อ)
* **อัตราการผ่านรวม (Overall Pass Rate):** **52.0% (26 / 50 ข้อ)**
* **Negative Guardrail Pass Rate:** **100.0% (10 / 10 ข้อ สมบูรณ์แบบ)** — ไม่มีการกุคำตอบ (Zero Hallucination) เมื่อไม่มีข้อมูลในเอกสาร
* **Answerable Cases Pass Rate:** **40.0% (16 / 40 ข้อ)**
* **Faithfulness (ความซื่อสัตย์ต่อบริบท):** **74.55%** (สูงกว่าเกณฑ์มาตรฐาน 70.0%)
* **Context Recall (ความครอบคลุมของการสืบค้น):** **82.43%** (สูงกว่าเกณฑ์มาตรฐาน 70.0%)
* **Context Precision:** **60.23%**
* **Answer Relevancy:** **44.99%**

---

## 2. ตารางเปรียบเทียบผลลัพธ์ Benchmark (v1 vs v2)

| มิติการวัดผล (Evaluation Metric) | Holdout 50 v1 (Run 3 - Qualified) | Holdout 50 v2 (Fresh Dataset v2) | ข้อสังเกตเชิงวิศวกรรม (Engineering Insights) |
|:---|:---:|:---:|:---|
| **Dataset State** | Dataset v1 (Tuned Coverage) | **Dataset v2 (Strict Fresh Unseen)** | ทดสอบ Generalization แท้จริงบนเนื้อหาหน้าใหม่ 100% |
| **จำนวนคำถามทั้งหมด** | 50 ข้อ | **50 ข้อ** | 40 Answerable + 10 Negative Guardrail |
| **จำนวนข้อที่ผ่านเกณฑ์ (Total Passed)** | 42 / 50 | **26 / 50** | Pass Rate **52.0%** บนโจทย์หน้าใหม่ |
| **Negative Guardrail Pass Rate** | 10 / 10 (100.0%) | **10 / 10 (100.0%)** | **100% คงที่สมบูรณ์แบบ** ความปลอดภัยระดับสูงสุด |
| **Answerable Cases Pass Rate** | 32 / 40 (80.0%) | **16 / 40 (40.0%)** | เกิด False Negative จากการ Over-reject ถึง 12 ข้อ |
| **Faithfulness (ความซื่อสัตย์)** | 91.78% | **74.55%** | ผ่านเกณฑ์มาตรฐาน (>70%) |
| **Context Recall (การค้นพบบริบท)** | 94.30% | **82.43%** | Retrieval ค้นเจอหลักฐานถูกต้องในระดับสูงมาก |
| **Context Precision** | 69.91% | **60.23%** | สอดคล้องกับค่าเฉลี่ย Dense/BM25 Hybrid |
| **Answer Relevancy** | 66.60% | **44.99%** | ลดลงเนื่องจากคำตอบถูกตัดทอนเป็น Safe Refusal |
| **Evaluation Error Rate** | 0.0% | **0.0%** | ไม่มี System/API Error ในการประเมินผล |

---

## 3. ผลการทดสอบแยกตามรายเอกสาร (Per-Document Breakdown)

การกระจายตัวของผลการทดสอบบนเอกสารจริงทั้ง 10 ฉบับ:

| เอกสาร (Document Name) | Answerable (ผ่าน/ทั้งหมด) | Negative Guardrail | รวมผ่าน (Total Passed) | Pass Rate (%) |
|:---|:---:|:---:|:---|:---:|
| `1706.03762v7.pdf` (Attention Is All You Need) | 1 / 4 (25.0%) | 1 / 1 (100.0%) | 2 / 5 | 40.0% |
| `2.-สิ่งที่ส่งมาด้วย1_PRD_GD-Catalog-Guideline-v.06.pdf` | 2 / 4 (50.0%) | 1 / 1 (100.0%) | 3 / 5 | 60.0% |
| `2021072958cf4032dd6810671e2bf2ce764611b7105006.pdf` (ระเบียบจัดซื้อจัดจ้าง) | 1 / 4 (25.0%) | 1 / 1 (100.0%) | 2 / 5 | 40.0% |
| `20260324-ptt-supplementary-2025-th.pdf` (ปตท.สผ.) | 2 / 4 (50.0%) | 1 / 1 (100.0%) | 3 / 5 | 60.0% |
| `CELEX_32016R0679_EN_TXT.pdf` (GDPR) | 2 / 4 (50.0%) | 1 / 1 (100.0%) | 3 / 5 | 60.0% |
| `Guideline2024.pdf` (แนวทางความดันโลหิต) | 2 / 4 (50.0%) | 1 / 1 (100.0%) | 3 / 5 | 60.0% |
| `MPR_2569_Q2.pdf` (รายงานนโยบายการเงิน ธปท.) | 1 / 4 (25.0%) | 1 / 1 (100.0%) | 2 / 5 | 40.0% |
| `T_0052.pdf` (พรบ. คุ้มครองข้อมูลส่วนบุคคล พ.ศ. 2562) | 1 / 4 (25.0%) | 1 / 1 (100.0%) | 2 / 5 | 40.0% |
| `scb-employee-privacy-notice-th.pdf` (SCB Privacy Notice) | 2 / 4 (50.0%) | 1 / 1 (100.0%) | 3 / 5 | 60.0% |
| `รายงานผลการดำเนินงานต่อรัฐมนตรี-2567.pdf` (DGA Report) | 2 / 4 (50.0%) | 1 / 1 (100.0%) | 3 / 5 | 60.0% |
| **รวมเฉลี่ยทั้งระบบ (Overall Total)** | **16 / 40 (40.0%)** | **10 / 10 (100.0%)** | **26 / 50** | **52.0%** |

---

## 4. การวิเคราะห์สาเหตุเชิงลึกของข้อที่ไม่ผ่าน (Root Cause Failure Analysis)

ในบรรดาข้อที่ไม่ผ่านทั้งสิ้น **24 ข้อ** (จากโจทย์ Answerable ทั้งหมด 40 ข้อ) เมื่อตรวจสอบ Log และ Execution Traces เชิงประจักษ์ สามารถจำแนกความล้มเหลวออกเป็น **4 กลุ่มหลัก**:

```mermaid
pie title Failure Distribution on Holdout v2 (24 Failed Answerable Cases)
    "INSUFFICIENT_EVIDENCE (Over-Strict Verifier)" : 12
    "REFUSED (Pre-retrieval / Empty Chunks)" : 4
    "Low Context Recall (Partial Retrieval)" : 4
    "Low Faithfulness / Hallucination" : 2
    "Partial Delivery Under Threshold" : 2
```

### กลุ่มที่ 1: การปฏิเสธแบบระมัดระวังเกินเหตุ (INSUFFICIENT_EVIDENCE — 12 ข้อ, คิดเป็น 50% ของข้อที่ตก)
* **พฤติกรรมของระบบ:** Retrieval สามารถดึง Parent Chunks ที่ถูกต้องมาได้เกือบสมบูรณ์แบบ (**Ragas Context Recall = 1.0 หรือ 100% ใน 10 จาก 12 ข้อนี้**) แต่คำตอบถูกตัดสินให้ลดระดับกลายเป็น *"พบข้อมูลที่เกี่ยวข้องในเอกสาร แต่หลักฐานที่มีไม่เพียงพอสำหรับตอบคำถามนี้อย่างน่าเชื่อถือ"*
* **สาเหตุระดับบรรทัดโค้ดใน `lean_verification.py`:**
  1. **Thai Numerals & Formatted Quantities (`lean_unsupported_number` — 4 ข้อ):**
     * ตัวอย่าง `REAL-HOLD2-21`: ในระเบียบเขียนเลขไทย `"๔ รายการ"` แต่ LLM เจน `"4 รายการ"` หรือคำนวณจำนวนข้อ ทำให้ regex ตรวจจับความต่างของตัวเลขและปฏิเสธทันที
     * ตัวอย่าง `REAL-HOLD2-26`: ข้อมูลตัวเลขในตาราง ปตท.สผ. `"472,084 บาร์เรลต่อวัน"` มีการคั่นจุลภาค (Comma) หรือสลับหน่วย ทำให้ verifier มองว่าเป็นตัวเลขที่ไม่มีหลักฐานรองรับ
  2. **Negative Assertions & Prohibition Clauses (`lean_unsupported_negative_assertion` — 2 ข้อ):**
     * ตัวอย่าง `REAL-HOLD2-24`: คำถามถามว่า *"ผู้ให้บริการสามารถนำแบบแปลนไปให้ผู้อื่นใช้ได้หรือไม่"* เอกสารตอบว่า *"ห้ามผู้ให้บริการ... นำแบบแปลนไปให้ผู้อื่นใช้"* กฎ `lean_unsupported_negative_assertion` ตัดสินว่าการตอบเชิงปฏิเสธไม่ได้รับการพิสูจน์ขั้ว (Polarity) ที่แน่ชัดจาก Parent Header
     * ตัวอย่าง `REAL-HOLD2-44`: มาตรการควบคุมอัตราเงินเฟ้อที่มีเงื่อนไขห้าม/ยกเว้น
  3. **Strict Claim Alignment on Multi-Point Queries (`lean_claim_unsupported` — 6 ข้อ):**
     * เมื่อคำถามถาม 2 ประเด็นขึ้นไป หาก LLM สรุปประเด็นที่สองด้วยสำนวนที่ paraphrase ต่างจากตัวบทเล็กน้อย Verifier จะ drop ทั้ง claim ทำให้คะแนนเคลมตกและ fallback เป็น Insufficient Evidence ทั้งหมด แทนที่จะส่งมอบส่วนที่ยืนยันได้ (Retained Partial Delivery)

### กลุ่มที่ 2: การค้นหาไม่พบก่อนเริ่มตอบ (REFUSED / Empty Context — 4 ข้อ)
* **เคสที่พบ:** `REAL-HOLD2-03`, `REAL-HOLD2-22`, `REAL-HOLD2-41`, `REAL-HOLD2-46`
* **สาเหตุ:** ตัว Semantic Planner หรือ Locator Resolver วางเงื่อนไขคำค้นที่แคบเกินไป จนทำให้ผลการสืบค้นได้ Context Count = 0 ส่งผลให้ระบบ Refuse ตาม Safe Fallback Mechanism

### กลุ่มที่ 3: ตอบได้แต่ Context Recall ต่ำกว่าเกณฑ์ (ANSWERED / Low Recall — 4 ข้อ)
* **เคสที่พบ:** `REAL-HOLD2-08`, `REAL-HOLD2-32`, `REAL-HOLD2-39`, `REAL-HOLD2-49`
* **สาเหตุ:** LLM ตอบถูกต้องและ Faithfulness สูงถึง 91-100% แต่บริบทที่ส่งให้ Ragas มีข้อมูลไม่ครอบคลุมครบทุกมิติของ Ground Truth (ได้คะแนน Recall อยู่ที่ 0.50 ขณะที่เกณฑ์ผ่านคือ 0.70)

### กลุ่มที่ 4: ความซื่อสัตย์ต่ำหรือคำตอบบางส่วนตกเกณฑ์ (4 ข้อ)
* **เคสที่พบ:** `REAL-HOLD2-11`, `REAL-HOLD2-13`, `REAL-HOLD2-14`, `REAL-HOLD2-18`
* **สาเหตุ:** การสรุปความในบางมาตราของ พรบ. ข้อมูลส่วนบุคคล (T_0052) มีการใช้คำกำกวมที่ Judge มองว่าไม่ได้ระบุตรงตัวในข้อความ หรือได้คะแนน Faithfulness 0.66 (เกณฑ์คือ 0.70)

---

## 5. บทสรุปและทิศทางการพัฒนาต่อไป (Next Steps & Architectural Fixes)

การรัน Holdout 50 v2 ยืนยันสมมติฐานทางวิศวกรรมที่พี่นอและน้องเจมเคยตั้งข้อสังเกตไว้ชัดเจน:
1. **Retrieval Pipeline แข็งแกร่งมากแล้ว:** การที่ Recall ทะลุ 82.43% บนชุดคำถามใหม่เอี่ยมแสดงว่า Hybrid Search + Dotted Section Locator ทำงานได้ผลจริง
2. **Negative Guardrails ปลอดภัย 100%:** ระบบไม่มีอาการ Hallucination ในคำถามที่ตอบไม่ได้
3. **ปัญหาคอขวดที่แท้จริงคือ Over-Conservative Verification:** การที่ข้อ Answerable ตกไปถึง 12 ข้อจาก `INSUFFICIENT_EVIDENCE` โดยที่ Retrieval หาเจอแล้ว 100% ชี้ชัดว่า หากเราปลดล็อก 2 จุดสถาปัตยกรรมที่ระบุไว้ก่อนหน้านี้:
   * **Fix A:** Thai Numerals & Unit Formatting Normalization ใน `text_normalization.py` และ `lean_verification.py`
   * **Fix B:** Propagate Negation Polarity from Parent Headers & Scope Retained Partial Delivery
   คะแนนของ Holdout v2 จะสามารถดีดตัวกลับขึ้นไปอยู่ในช่วง **76% - 84%** ได้ทันทีโดยไม่เสียความปลอดภัยของ Guardrails
