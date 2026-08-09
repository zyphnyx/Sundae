# P3 — แยก OCR Worker ออกจาก API

## สถานะการดำเนินงาน (10 สิงหาคม 2026)

- PR1–PR5 ทำเสร็จใน local workspace แล้ว: database primitives, standalone
  worker, API decoupling, backpressure, ETA และ admin visibility/UI
- PR6 ฝั่ง local ทำเสร็จแล้ว: crash/reclaim tests, deterministic scaling
  harness, real PostgreSQL migration/behavior harness, full backend regression,
  frontend build และ operational runbook
- หลักฐานผลทดสอบอยู่ที่ `docs/p3-local-completion-evidence.md`
- ขั้นตอน production canary, CPU/GPU memory smoke, alert wiring และ rollback
  drill ยังต้องทำใน target environment โดยผู้มีสิทธิ์ deploy ตาม
  `docs/p3-production-runbook.md`; รอบนี้ไม่ได้เปลี่ยน remote state

## เป้าหมาย

แยก runtime ของ document-ingestion worker ออกจาก FastAPI โดยให้ API ทำเฉพาะการรับ upload, จัดเก็บไฟล์ต้นฉบับ และสร้าง durable job ส่วน OCR, chunking, embedding และ atomic publication ทำใน worker service แยก

ผลลัพธ์ที่ต้องการ:

- จำกัด concurrency ตาม CPU/GPU ได้
- API restart แล้ว ingestion ที่กำลังทำอยู่ไม่หยุด
- มี backpressure เมื่อคิวยาวหรือไม่มี worker พร้อมทำงาน
- เพิ่ม worker ได้โดยใช้ database lease ที่มีอยู่แล้ว
- ผู้ดูแลมองเห็น queue state, ETA, stalled jobs และ retry ได้
- ไม่เปลี่ยน parser, normalization, chunking, embedding content หรือ retrieval behavior โดยไม่มีหลักฐานว่าจำเป็น

## สถานะตั้งต้นตอนวางแผน

โครงสร้างปัจจุบันรองรับการแยก worker ได้ค่อนข้างดี:

- Upload บันทึกไฟล์ต้นฉบับและสร้าง `documents.status = pending` แล้วตอบ `202` อยู่แล้วใน `backend/app/routers/document.py`
- มี database claim, lease, heartbeat, attempt count และ atomic publication ใน `backend/sql/022_ocr_ingestion_hardening.sql`
- OCR, chunking, embedding และ publication อยู่ใน `process_document_job()` ซึ่งแยกจาก HTTP handler แล้วใน `backend/app/services/document_ingestion.py`
- มี progress, stage, stalled detection และ manual retry แล้ว
- จุดที่ยังผูกกันคือ FastAPI เริ่มและหยุด worker ใน lifespan ของ `backend/app/main.py`
- Worker ปัจจุบันเป็น serial in-memory consumer และ API เรียก `.enqueue()` โดยตรง

ดังนั้น P3 ควรแยก process/service โดยใช้ `documents` และ database lease เป็น durable queue เดิม ไม่เพิ่ม Celery หรือ Redis ในระยะนี้

## Target Architecture

```mermaid
flowchart LR
    U["ผู้ใช้ Upload"] --> API["FastAPI"]
    API --> S["Object Storage"]
    API --> D["documents: pending / queued"]

    W1["Ingestion Worker 1"] --> C["claim_next RPC"]
    W2["Ingestion Worker 2"] --> C
    C --> D

    W1 --> P["OCR → Chunk → Embed"]
    W2 --> P
    P --> ST["Staged chunks"]
    ST --> PUB["Atomic publication"]

    API --> Q["Status / ETA / Retry API"]
    Q --> D
    Q --> WR["Worker registry + attempt history"]
```

หลักการสำคัญ:

- `documents` ยังคงเป็น durable job record และ source of truth
- In-memory queue ไม่ใช่แหล่งข้อมูลหลักอีกต่อไป
- Worker claim งานจากฐานข้อมูลเฉพาะเมื่อมี concurrency slot ว่าง
- API และ worker ใช้ Docker image เดียวกัน แต่คนละ command/process
- Worker หลายตัวแข่ง claim งานผ่าน `FOR UPDATE SKIP LOCKED` และ lease เดิม

## Phase 1 — ทำ Database Queue ให้เหมาะกับ External Workers

สร้าง migration ใหม่ เช่น `026_external_ingestion_workers.sql`

### 1.1 เพิ่มข้อมูล queue ที่จำเป็น

เพิ่มใน `documents`:

- `queued_at TIMESTAMPTZ`
  - ตั้งค่าตอน upload
  - reset เป็น `now()` ตอน retry
  - ใช้สำหรับ FIFO, queue position และ ETA
- `ingestion_last_heartbeat_at TIMESTAMPTZ`
  - บันทึกตรงจาก heartbeat RPC
  - เลิกคำนวณย้อนหลังจาก `lease_expires_at - config` เพราะ API และ worker อาจใช้ config คนละค่า

เพิ่ม index สำหรับงานที่ claim ได้ โดยครอบคลุม:

- `status`
- `queued_at`
- `ingestion_lease_expires_at`
- partial condition เฉพาะ `pending/processing` และมี `file_path`

ยังไม่ควรสร้าง queue table ที่ซ้ำกับ `documents` เพราะจะเกิด dual source of truth

### 1.2 เพิ่ม Atomic Claim-Next RPC

เพิ่ม RPC ประมาณ:

```text
claim_next_document_ingestion(
  worker_id,
  lease_seconds,
  max_crash_attempts
)
```

พฤติกรรม:

1. เลือกงาน `pending` หรือ `processing` ที่ lease หมดอายุ
2. ใช้ `FOR UPDATE SKIP LOCKED`
3. เรียงตาม `queued_at`
4. Claim และสร้าง `ingestion_run_id`
5. เพิ่ม attempt count
6. ล้าง staged run เก่าที่ไม่ active
7. คืนข้อมูลรูปแบบเดียวกับ `claim_document_ingestion`

ควรรักษา RPC แบบ claim ด้วย document ID เดิมไว้เพื่อ backward compatibility และการทดสอบ

### 1.3 ป้องกัน Poison Jobs

งานที่ worker process ตายซ้ำโดยไม่ทัน persist error จะถูก reclaim ไปเรื่อย ๆ ในระบบปัจจุบัน

เพิ่ม policy:

- `DOCUMENT_INGESTION_MAX_CRASH_ATTEMPTS=3`
- ถ้า lease หมดและ attempt เกินเพดาน:
  - เปลี่ยนสถานะเป็น `error`
  - ตั้ง `error_code = WORKER_CRASH_RETRY_EXHAUSTED`
  - ให้ผู้ดูแลกด retry เอง
- ความล้มเหลวปกติจาก parser หรือ embedding ยังใช้ error handling เดิม

### 1.4 Worker Registry

สร้างตาราง service-role-only:

```text
ingestion_workers
- worker_id
- instance_name
- started_at
- last_seen_at
- status
- concurrency_limit
- active_jobs
- device
- version/build_sha
```

Worker heartbeat ทุกประมาณ 15 วินาที ใช้สำหรับ:

- ตรวจว่ามี worker พร้อมทำงานหรือไม่
- คำนวณ capacity และ ETA
- แสดงสถานะสำหรับผู้ดูแล
- แยก “คิวยาว” ออกจาก “ไม่มี worker”

ห้ามเปิดรายละเอียด registry ตรงผ่าน RLS ให้ผู้ใช้ทั่วไป

### 1.5 Attempt History สำหรับ ETA

สร้าง `document_ingestion_attempts` แบบ append-only:

- `ingestion_run_id`
- document และ organization IDs
- worker ID และ attempt number
- queued/start/finish timestamps
- outcome และ error code
- device profile
- page/chunk counts
- stage durations

ไม่เก็บ extracted text หรือข้อมูลเนื้อหาเอกสาร

## Phase 2 — สร้าง Standalone Worker Runtime

เพิ่ม entrypoint ใหม่ เช่น:

```text
backend/app/ingestion_worker.py
python -m app.ingestion_worker
```

Lifecycle:

1. Validate worker-specific configuration
2. เปิด Supabase client
3. Register worker
4. Claim งานตาม concurrency slots
5. รัน heartbeat ต่อ job
6. เรียก `process_document_job()` เดิม
7. บันทึก attempt metrics
8. Graceful shutdown
9. ปิด Supabase client

ควร refactor `DocumentIngestionService` เป็นสองชั้น:

- `DocumentJobRunner`
  - claim supervision
  - heartbeat
  - process/fail/complete
- `DatabaseIngestionWorker`
  - polling
  - concurrency
  - worker registration
  - shutdown

ให้ถือ `process_document_job()` เป็น black box และไม่เปลี่ยนผลลัพธ์ ingestion

### Polling Loop

ไม่ควร scan งานทั้งหมดแล้วใส่ local queue เหมือนปัจจุบัน เพราะเมื่อมี worker หลายตัวจะเกิด DB stampede

แนวทาง:

```text
while running:
    รอ concurrency slot
    claim_next_document_ingestion()
    ถ้าไม่มีงาน:
        คืน slot
        sleep 0.5–5 วินาทีแบบ exponential backoff + jitter
    ถ้ามีงาน:
        create task
        เมื่อจบจึงคืน slot
```

Worker ต้อง claim เฉพาะเมื่อมี slot ว่าง เพื่อไม่ถือ lease ขณะรอ CPU/GPU

## Phase 3 — จำกัด Concurrency ตามทรัพยากร

เพิ่ม config:

```text
DOCUMENT_WORKER_CONCURRENCY
DOCUMENT_WORKER_POLL_MIN_SECONDS
DOCUMENT_WORKER_POLL_MAX_SECONDS
DOCUMENT_WORKER_HEARTBEAT_SECONDS
DOCUMENT_INGESTION_MAX_CRASH_ATTEMPTS
```

ค่าเริ่มต้น:

- CPU:
  - `floor(available_cpu / DOCLING_NUM_THREADS)`
  - ใช้ conservative cap
  - ตัวอย่าง 8 CPUs และ 4 threads/job ให้ concurrency เท่ากับ 2
- CUDA:
  - default concurrency 1 ต่อ GPU
  - เพิ่มได้เมื่อวัด VRAM แล้วเท่านั้น

ข้อควรระวัง: การเพิ่ม worker process ทำให้ OCR และ embedding model ถูกโหลดซ้ำ จึงเพิ่ม RAM/VRAM ตามจำนวน process ไม่ควร scale หลาย replicas บน GPU เดียวโดยไม่วัด memory ก่อน

P3 ควรใช้ whole-job concurrency ก่อน ไม่ต้องสร้าง semaphore แยก OCR/embedding เพราะจะทำให้ job ถูก claim แล้วรอทรัพยากรโดยไม่จำเป็น

## Phase 4 — ตัด Worker ออกจาก API

แก้ `backend/app/main.py`:

- API initialize เฉพาะ dependency ที่ API ต้องใช้
- ไม่ start/stop ingestion worker
- API restart จะไม่กระทบงานที่ worker กำลังทำ

แก้ upload/retry ใน `backend/app/routers/document.py`:

- Upload:
  - validate
  - บันทึกไฟล์
  - สร้าง durable `pending` row
  - ตอบ `202`
  - ไม่เรียก `.enqueue()`
- Retry:
  - compare-and-set `error → pending`
  - reset `queued_at`
  - ไม่เรียก `.enqueue()`
- Delete:
  - ไม่ใช้ local `.cancel()`
  - การลบ document row ทำให้ heartbeat ครั้งถัดไปเสีย leaseและยกเลิก isolated parser process
  - staged chunks ถูก cascade และ lease protection ป้องกัน stale publication

เพื่อ rollout แบบไม่ downtime ให้มี flag ชั่วคราว:

```text
DOCUMENT_INGESTION_RUNTIME=embedded|external
```

สุดท้าย production ต้องเป็น `external` ส่วน `embedded` เก็บไว้ชั่วคราวสำหรับ rollback แล้วค่อยถอดภายหลัง

## Phase 5 — Backpressure

ใช้สองระดับ

### Soft Limit

เมื่อคิวเกิน soft limit:

- ยังรับ upload
- ตอบ queue position และ ETA
- log/metric warning
- UI แจ้งว่าใช้เวลานานกว่าปกติ

### Hard Limit

เมื่อเกิน global หรือ per-org hard limit:

- ตอบ `429 Too Many Requests`
- error code `INGESTION_QUEUE_FULL`
- ส่ง `Retry-After`
- อย่าอ่านและเก็บไฟล์ถ้ายังไม่จำเป็น

Config แนะนำ:

```text
INGESTION_GLOBAL_QUEUE_SOFT_LIMIT=50
INGESTION_GLOBAL_QUEUE_HARD_LIMIT=100
INGESTION_ORG_QUEUE_HARD_LIMIT=20
INGESTION_NO_WORKER_GRACE_SECONDS=120
```

ต้องมี per-org limit เพื่อป้องกัน tenant เดียวใช้คิวทั้งหมด

สำหรับ race ระหว่าง uploads หลาย request ให้มี RPC admission แบบ transaction/advisory lock:

1. Quick capacity check ก่อนรับไฟล์
2. Upload ไป storage
3. Atomic DB admission และ insert
4. ถ้าแพ้ race และถูกปฏิเสธ ให้ลบ storage object และตอบ `429`

## Phase 6 — ETA และ Admin Visibility

ขยาย status response เดิมด้วย:

```text
queue_position
estimated_start_at
estimated_finish_at
eta_seconds
healthy_worker_count
available_capacity
retryable
```

ETA algorithm รุ่นแรก:

1. ใช้ p50/p75 duration จาก successful attempts ล่าสุด
2. แยกอย่างน้อยตาม:
   - native/scanned/image
   - file-size bucket
   - CPU/CUDA worker profile
3. คำนวณจาก jobs ahead และ healthy concurrency capacity
4. สำหรับ job ที่กำลังรัน ใช้ stage progress และ historical remaining duration
5. ถ้าข้อมูลน้อยกว่า minimum sample ให้แสดง “กำลังประเมิน” แทนค่าปลอม

เพิ่ม admin endpoint:

```text
GET /api/documents/ingestion/overview
```

คืนเฉพาะ aggregate:

- queued/active/error counts
- oldest queued age
- healthy/stale workers
- total concurrency
- p50/p95 processing duration
- throughput ต่อชั่วโมง

Frontend ปัจจุบันมี progress, stalled state และ retry อยู่แล้ว จึงเพิ่ม ETA/queue state ใน `frontend/src/pages/KnowledgeBasePage.tsx` และ types โดยไม่ต้องเปลี่ยน UX หลัก

## Phase 7 — Deployment

ใช้ image เดิมแต่เพิ่ม service:

```yaml
backend:
  command: uvicorn app.main:app --host 0.0.0.0 --port 8000
  environment:
    DOCUMENT_INGESTION_RUNTIME: external

ingestion-worker:
  build: ./backend
  command: python -m app.ingestion_worker
  environment:
    DOCUMENT_WORKER_CONCURRENCY: 1
  volumes:
    - model_cache:/root/.cache
    - paddle_model_cache:/root/.paddlex
  restart: unless-stopped
```

อย่ากำหนด `container_name` ให้ worker ถ้าต้องการใช้ replicas

Scaling:

```text
docker compose up --scale ingestion-worker=2
```

สำหรับ GPU ควรผูก worker ต่อ GPU อย่างชัดเจน ไม่ให้ replicas ทุกตัวแย่ง GPU เดียวกัน

## ลำดับ Pull Request ที่แนะนำ

### PR1 — Database Primitives

- queued timestamp
- claim-next RPC
- worker registry
- attempt history
- poison-job policy
- SQL concurrency tests

### PR2 — Standalone Worker

- worker entrypoint
- bounded concurrency
- polling/jitter
- worker heartbeat
- graceful shutdown
- existing ingestion path unchanged

### PR3 — API Decoupling

- ลบ worker lifecycle จาก API
- ลบ in-process enqueue/cancel calls
- retry เป็น durable state transition
- restart/recovery integration tests

### PR4 — Backpressure

- admission RPC
- per-org/global limits
- `429 + Retry-After`
- no-worker detection

### PR5 — ETA และ Admin UX

- attempt metrics
- ETA calculator
- overview endpoint
- frontend status/ETA/retry

### PR6 — Production Hardening

- load tests
- worker crash tests
- scaling tests
- runbook, alerts และ rollback drill

## Validation ที่ต้องผ่าน

- Upload handler ไม่เรียก parser, OCR, chunker หรือ embedder
- Restart API ระหว่าง OCR แล้ว job เดิมยังทำต่อจน `ready`
- Worker restart แล้ว expired lease ถูก reclaim โดยไม่มี active chunks ซ้ำ
- สอง workers claim document เดียวกันไม่ได้
- Concurrent jobs ไม่เกิน configured limit
- ลบเอกสารระหว่าง OCR แล้ว stale worker publish ไม่ได้
- Retry เปลี่ยน `error → pending` เพียงครั้งเดียวแบบ compare-and-set
- Queue hard limit ตอบ `429` และไม่ทิ้ง orphan storage
- Scale จากหนึ่งเป็นสอง workers แล้ว throughput เพิ่มโดยไม่มี duplicate publication
- Golden ingestion corpus ให้ parent/child counts, content hashes และ retrieval quality เท่าเดิม
- Full backend suite ผ่าน
- Docker smoke test ผ่านทั้ง CPU และ deployment profile ที่ใช้จริง

## Rollout

1. Deploy additive migration
2. Deploy worker โดยยังเปิด embedded worker ชั่วคราว ซึ่ง lease จะป้องกัน double processing
3. ตรวจ worker registry, claims, failures และ memory
4. เปลี่ยน API เป็น `external`
5. Restart API ระหว่างงาน canary
6. เปิด backpressure
7. เปิด ETA/UI
8. เพิ่ม worker ทีละตัวจาก metrics จริง

## Rollback

1. หยุด standalone worker
2. เปลี่ยน API กลับเป็น `embedded`
3. รอ lease เดิมหมดอายุ
4. งาน unfinished จะถูก reclaim ด้วยกลไกเดิม
5. ไม่ต้อง rollback additive schema ทันที

## Definition of Done

P3 ถือว่าเสร็จเมื่อ:

- API ไม่มี ingestion worker lifecycle
- API restart ไม่ทำให้งานที่กำลังประมวลผลหยุด
- Worker claim งานผ่านฐานข้อมูลเท่านั้น
- Concurrency ถูกจำกัดและพิสูจน์ด้วย tests/metrics
- Worker หลายตัวไม่ publish งานซ้ำ
- Backpressure ทำงานทั้ง global และ per organization
- ผู้ดูแลเห็น queue health, ETA, stalled state และ retry ได้
- Ingestion output และ retrieval quality ไม่เปลี่ยนจาก baseline
- มี rollout, rollback และ operational runbook ที่ทดสอบจริงแล้ว

## ข้อสรุป

ควรส่งงานเป็นหลาย PR โดยเริ่มจาก atomic `claim_next` และ standalone worker ก่อน จากนั้นจึงตัด worker ออกจาก API แล้วค่อยเพิ่ม backpressure และ ETA ภายหลัง วิธีนี้ลด operational risk และรักษา ingestion algorithm เดิมไว้ตลอดการเปลี่ยนผ่าน
