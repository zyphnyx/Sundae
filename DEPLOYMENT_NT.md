# คู่มือการติดตั้งและบริหารจัดการระบบ Sundae สำหรับทีมวิศวกร NT (National Telecom)

เอกสารฉบับนี้จัดทำขึ้นเพื่อให้ทีมวิศวกรและผู้ดูแลระบบของ **NT (National Telecom)** สามารถนำโค้ดไปติดตั้ง กำหนดค่า และเปิดให้บริการระบบ Sundae บนโครงสร้างพื้นฐานของ NT ได้อย่างราบรื่นและเป็นอิสระ

---

## 1. ข้อกำหนดของระบบ (System Requirements)

### ฮาร์ดแวร์ที่แนะนำ
* **CPU:** 8 vCPU ขึ้นไป (แนะนำ 16 vCPU)
* **RAM:** 32 GB ขึ้นไป (ขั้นต่ำ 16 GB)
* **GPU:** NVIDIA GPU พร้อม VRAM อย่างน้อย 16 GB (เช่น RTX 4090, A10, หรือ L4) เพื่อรองรับ Local LLM (`qwen3.5:9b-q4_K_M`)  
  *หากไม่มี GPU ระบบสามารถรันด้วย CPU ได้ แต่ความเร็วการสร้างคำตอบจะช้าลง 5-10 เท่า*
* **Storage:** SSD NVMe พื้นที่ว่างอย่างน้อย 100 GB

### ซอฟต์แวร์ที่จำเป็น
1. **Docker Engine:** เวอร์ชัน 24.0 ขึ้นไป
2. **Docker Compose:** เวอร์ชัน 2.20 ขึ้นไป
3. **NVIDIA Container Toolkit:** (กรณีใช้ GPU บน Linux)
4. **Python:** 3.10 ขึ้นไป (แนะนำ 3.11 หรือ 3.12 สำหรับรัน migration และ verification script)
5. **Ollama:** ติดตั้งบนเครื่อง Host เพื่อจัดการโมเดลภาษา

---

## 2. ขั้นตอนการติดตั้งแบบทีละสเต็ป (Step-by-Step Installation)

### สเต็ปที่ 1: ตรวจสอบและดึงโค้ดล่าสุด
```bash
git clone https://github.com/zyphnyx/Sundae.git
cd Sundae
git checkout main
```

### สเต็ปที่ 2: เตรียม Environment Files (.env)
ทำการคัดลอกไฟล์เทมเพลต 3 จุด:
```bash
# 1. Root Docker Compose
cp .env.example .env

# 2. Backend API
cp backend/.env.example backend/.env

# 3. Frontend Web App
cp frontend/.env.example frontend/.env
```

#### การตั้งค่าสำคัญใน `backend/.env`:
* **`SUPABASE_DB_URL`:** ใส่ Connection String ของ PostgreSQL เช่น:  
  `postgresql://postgres:MySecurePassword@localhost:5432/postgres`
* **`SUPABASE_URL`:** URL ของ Supabase API (เช่น `http://localhost:54321`)
* **`SUPABASE_SERVICE_ROLE_KEY`:** Service Role Key สำหรับสิทธิ์หลังบ้าน
* **`LINE_ENCRYPTION_KEY`:** สุ่มคีย์ความยาว 64 ตัวอักษร (Hex) สำหรับเข้ารหัส:
  ```bash
  python -c "import secrets; print(secrets.token_hex(32))"
  ```
* **`DOCUMENT_PARSER_MODE`:** ค่าเริ่มต้นคือ `docling` (ระบบสกัดเอกสารความแม่นยำสูง)

---

### สเต็ปที่ 3: เริ่มต้นฐานข้อมูล (Database Bootstrap)
Sundae มีระบบจัดการ Schema พร้อมตรวจสอบ Checksum เพื่อป้องกัน Schema Drift

1. ให้แน่ใจว่า PostgreSQL ติดตั้งส่วนขยาย `pgvector` แล้ว:
   ```sql
   CREATE EXTENSION IF NOT EXISTS vector;
   ```
2. รันคำสั่ง Bootstrap Schema ทั้งหมดอัตโนมัติ:
   ```bash
   cd backend
   python -m scripts.migrate bootstrap-fresh
   cd ..
   ```
3. *(ทางเลือก)* หากต้องการรันผ่าน SQL Editor ของฐานข้อมูลโดยตรง สามารถใช้ไฟล์:  
   `backend/sql/schema_snapshot_latest.sql`

---

### สเต็ปที่ 4: ดาวน์โหลดโมเดล LLM ผ่าน Ollama
รันคำสั่งดึงโมเดลที่ผ่านการประเมินความแม่นยำและการปฏิเสธอย่างปลอดภัย:
```bash
ollama pull qwen3.5:9b-q4_K_M
```
*ตรวจสอบว่า Ollama รันอยู่:* `curl http://localhost:11434/api/tags`

---

### สเต็ปที่ 5: เริ่มต้นระบบผ่าน Docker Compose
```bash
docker compose up -d --build
```

ตรวจสอบสถานะของคอนเทนเนอร์:
```bash
docker compose ps
```

คอนเทนเนอร์ที่ต้องขึ้นสถานะ **Up (healthy)**:
* `sundae-frontend` (Port 5173 -> 80)
* `sundae-backend` (Port 8001 -> 8000)
* `sundae-ingestion-worker` (Background document ingestion consumer)

---

## 3. การทดสอบความพร้อมของระบบ (Self-Verification)

รันสคริปต์ตรวจสอบความพร้อมแบบอัตโนมัติ:
```bash
python scripts/verify-nt-setup.py
```

หากการติดตั้งถูกต้อง สคริปต์จะแสดงผล:
* `[PASS] Python Runtime Version`
* `[PASS] Environment Configuration Files (.env)`
* `[PASS] Database Connectivity & Schema`
* `[PASS] Ollama Service & LLM Model`
* `[PASS] Backend FastAPI Health Endpoint`
* `ALL CHECKS PASSED! Sundae RAG system is ready for NT operations.`

---

## 4. บัญชีผู้ใช้เริ่มต้น (Seed Accounts)

หลังเปิดระบบครั้งแรก:
1. สร้างผู้ใช้ผ่าน Supabase Authentication หรือรันสคริปต์: `backend/sql/seed_accounts.sql`
2. ระบบจะสร้างองค์กรหลัก `SUNDAE` พร้อมกำหนดบทบาทผู้ดูแลระบบ (Admin)
3. เข้าใช้งานผ่านเบราว์เซอร์ได้ที่: `http://<IP_OR_DOMAIN>:5173`

---

## 5. การดูแลรักษาและการแก้ปัญหา (Maintenance & Troubleshooting)

### กรณีเครือข่ายภายในไม่มีอินเทอร์เน็ต (Air-Gapped / Intranet)
โมเดล Embedding `BAAI/bge-m3` จะดาวน์โหลดจาก HuggingFace ในการรันครั้งแรก หากเซิร์ฟเวอร์ NT ไม่สามารถออกอินเทอร์เน็ตได้:
1. ดาวน์โหลดโมเดลจากเครื่องภายนอกที่มีเน็ต
2. นำไฟล์แคชไปวางที่โฟลเดอร์ `model_cache` บนเซิร์ฟเวอร์ NT
3. ใน `docker-compose.yml` จะมี volume mount `./model_cache:/root/.cache` อยู่แล้ว ระบบจะโหลดจากโฟลเดอร์นี้ทันทีโดยไม่ต้องต่อเน็ต

### การตรวจสอบ Log แบบ Real-time
```bash
# ดู Log รวมทั้งหมด
docker compose logs -f

# ดูเฉพาะ Backend API
docker compose logs -f backend

# ดูเฉพาะ Worker ประมวลผลเอกสาร
docker compose logs -f ingestion-worker
```

### การขยายกำลังประมวลผลเอกสาร (Scale Ingestion Workers)
หากมีเอกสาร PDF จำนวนมากที่ต้อง Ingest พร้อมกัน สามารถเพิ่มจำนวน Worker ได้:
```bash
docker compose up -d --scale ingestion-worker=3
```
