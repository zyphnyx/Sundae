# แผนตรวจเช็คโปรแกรมหลักสำหรับ Local Strict RAG

เอกสารนี้ใช้ส่งต่อให้ agent อีกตัวตรวจโค้ด ว่าระบบปัจจุบันที่ใช้ `BGE-M3 + bge-reranker-v2-m3 + Qwen 9B` มีมาตรการสำคัญครบหรือยัง

หัวข้อหลัก:

- Hybrid Retrieval
- Reranking
- Strict Grounding
- Citation Verification

## เป้าหมายการตรวจ

ตรวจว่าโปรแกรมหลักไม่ได้ใช้ RAG แบบ “ดึงเอกสารคล้าย ๆ แล้วให้ LLM ตอบเอง” แต่มี pipeline ที่ควบคุม evidence, rerank, citation และ refusal อย่างเป็นระบบ

ข้อควรระวัง: ห้ามสรุปว่า “ผ่าน” จากการเห็นว่าใช้ BGE-M3 หรือ bge-reranker-v2-m3 เท่านั้น ต้องตรวจ path การทำงานจริงตั้งแต่ query เข้าไปจนถึง final answer

## สิ่งที่ต้องตรวจเป็นอันดับแรก

| หัวข้อ | คำถามที่ต้องตอบจากโค้ด | หลักฐานที่ควรหา |
| --- | --- | --- |
| ใช้ BGE-M3 เต็มศักยภาพหรือไม่ | ระบบใช้ dense อย่างเดียว หรือมี sparse/BM25/hybrid retrieval ด้วย | ไฟล์ retriever, vector search config, BM25/FTS index, sparse score merge logic |
| มี reranker ใน path จริงหรือไม่ | หลัง retrieval มีการส่ง candidate chunks เข้า `bge-reranker-v2-m3` ก่อนให้ LLM หรือไม่ | reranker call site, top-k before/after rerank, score threshold, logs |
| LLM ถูกบังคับให้ตอบจาก evidence เท่านั้นหรือไม่ | prompt และ runtime logic ห้ามตอบจากความจำโมเดลหรือไม่ | system prompt, answer template, refusal rule, evidence pack construction |
| มี citation ตรวจกลับได้หรือไม่ | คำตอบสุดท้ายอ้าง source/page/chunk ID และผู้ใช้ตรวจกลับไปยังข้อความจริงได้หรือไม่ | answer schema, citation renderer, source metadata, chunk ID design |
| มี grounding verifier หรือไม่ | หลัง LLM ตอบ มีขั้นตอนตรวจว่าแต่ละ claim มีหลักฐานรองรับจริงหรือไม่ | claim extraction, citation validation, quote overlap check, entailment/verifier model, fallback behavior |

## Checklist สำหรับ Agent ที่จะตรวจโค้ด

### 1. ตรวจ Retrieval Pipeline

- หา entry point ของการถามตอบ เช่น API route, controller, service หรือ agent graph
- ตาม flow จาก user query ไปยัง retriever ว่ามี retrieval กี่แบบ
- ยืนยันว่ามี lexical search เช่น BM25, SQLite FTS, Tantivy, Elasticsearch/OpenSearch หรือ sparse retrieval
- ยืนยันว่ามี vector search จาก BGE-M3 และมีการ merge/deduplicate results
- ตรวจว่ามี metadata filter เช่น document type, permission, version, date หรือ namespace หรือไม่

### 2. ตรวจการใช้ BGE-M3

- ดูว่า embedding model ตั้งค่าเป็น `BAAI/bge-m3` จริงหรือเป็น model อื่นผ่าน config/env
- ตรวจ normalization, embedding dimension, batch size และ device placement
- ตรวจว่า ingest pipeline กับ query pipeline ใช้ embedding model เดียวกัน
- ถ้าระบบรองรับ sparse/multi-vector ของ BGE-M3 ให้ระบุว่าเปิดใช้จริงหรือยัง

### 3. ตรวจ Reranker

- ยืนยันว่าระบบ rerank หลังรวม candidate chunks แล้ว ไม่ใช่ rerank แค่บางแหล่ง
- บันทึกค่า top-k ก่อน rerank เช่น top 50 หรือ top 100
- บันทึกค่า top-k หลัง rerank เช่น top 6 ถึง top 12
- ดูว่ามี score threshold หรือ fallback เมื่อคะแนนต่ำหรือไม่
- ตรวจว่า reranker ไม่ถูก bypass ใน production config

### 4. ตรวจ Evidence Pack

- ดูว่า LLM ได้รับเฉพาะ chunk ที่ rerank แล้ว ไม่ใช่เอกสารทั้งก้อนหรือ retrieval ดิบทั้งหมด
- แต่ละ chunk ควรมี `source_id`, `chunk_id`, page/section, text และ score
- ตรวจว่า chunk text ไม่ถูกตัดจนเสียบริบท เช่น ตัดตาราง, bullet หรือ heading สำคัญหาย
- ตรวจว่าเอกสาร version เดิมกับใหม่ไม่ปนกันโดยไม่มี metadata คุม

### 5. ตรวจ Prompt และ Refusal

- system prompt ต้องระบุว่าตอบได้เฉพาะจาก evidence ที่ให้
- ต้องมี rule ว่า evidence ไม่พอให้ตอบว่าไม่พบข้อมูลในเอกสารที่มี
- ห้ามให้ prompt เชิญชวนให้เดา เช่น “use your knowledge” หรือ “infer from context” โดยไม่มีกรอบ
- ควรบังคับ output schema ให้มี answer + citations + unsupported/unknown section

### 6. ตรวจ Grounding Verifier

- ตรวจว่ามี post-processing หลัง LLM ตอบหรือไม่
- ถ้ามี verifier ให้ดูว่าตรวจระดับ sentence/claim หรือแค่ตรวจว่ามี citation รวม ๆ
- ยืนยันว่าถ้า citation ไม่รองรับ claim ระบบลบ claim, ขอ generate ใหม่ หรือ refuse
- ตรวจว่าตัวเลข วันที่ ชื่อเฉพาะ และเงื่อนไข policy ถูก validate แบบเข้มกว่าข้อความทั่วไปหรือไม่

### 7. ตรวจ Evaluation

- ดูว่ามี eval set จากเอกสารจริงอย่างน้อย 50-100 คำถามหรือไม่
- ควรมีทั้งคำถามที่ตอบได้, ตอบไม่ได้, หลักฐานขัดกัน, และคำถามที่ต้องอ้างหลาย chunk
- วัด retrieval recall, reranker hit rate, citation correctness และ refusal correctness
- เก็บตัวอย่าง failure cases เพื่อปรับ chunking/retrieval ก่อนเปลี่ยนโมเดล

## Search Terms ที่ควรใช้หาในโค้ด

```text
bge
bge-m3
BAAI
embedding
embed
rerank
reranker
bge-reranker
v2-m3
bm25
fts
sparse
hybrid
vector
qdrant
faiss
lancedb
chroma
citation
source_id
chunk_id
evidence
grounding
verify
verifier
refusal
not found
insufficient
context
```

## Expected Pipeline ถ้าระบบทำถูก

```text
User query
  -> normalize / rewrite query if needed
  -> permission + metadata filters
  -> BM25 or sparse retrieval top N
  -> BGE-M3 dense retrieval top N
  -> merge + deduplicate candidates
  -> bge-reranker-v2-m3 rerank
  -> build evidence pack with stable source IDs
  -> Qwen 9B answers only from evidence
  -> grounding/citation verifier
  -> final answer with citations or refusal
```

## Pass / Fail Criteria

| ระดับ | เกณฑ์ |
| --- | --- |
| ผ่านดี | มี hybrid retrieval, reranker อยู่ใน production path, evidence pack มี source metadata, prompt ห้ามเดา, มี verifier หรือ citation validation, และมี eval set |
| ผ่านบางส่วน | มี BGE-M3 + reranker จริง แต่ยังไม่มี grounding verifier, ไม่มี eval หรือ citation ตรวจกลับได้ไม่ครบ |
| เสี่ยง | ใช้ vector search อย่างเดียว, reranker ถูก bypass, LLM ได้ context กว้างเกินไป, ไม่มี refusal rule หรือ citation เป็นแค่ decoration |

## สิ่งที่ควรส่งกลับหลังตรวจ

1. สรุป pipeline จริงที่พบจากโค้ด ไม่ใช่จาก README เท่านั้น
2. ระบุไฟล์และ function/class สำคัญที่เกี่ยวกับ retrieval, rerank, generation และ verification
3. ทำตาราง pass/fail ของแต่ละหัวข้อ
4. ระบุช่องโหว่ที่กระทบ strict grounding มากที่สุด 3 อันดับแรก
5. เสนอ patch plan แบบเล็กที่สุดก่อน เช่น เพิ่ม BM25, เปิด reranker ใน production path, เพิ่ม citation validator หรือทำ eval set

ถ้าต้องเลือกทำก่อนอย่างเดียว ให้ตรวจว่า reranker และ refusal rule อยู่ใน production path จริงหรือไม่ เพราะสองจุดนี้มักต่างกันมากระหว่าง demo กับระบบจริง
