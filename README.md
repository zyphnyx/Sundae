# SUNDAE Enterprise RAG System
> **Production-Grade Grounded Retrieval-Augmented Generation for Enterprise Knowledge Management**  
> Tailored for National Telecom (NT) Infrastructure Deployment

---

## 📌 Architecture Overview

Sundae is an enterprise-grade Retrieval-Augmented Generation (RAG) platform optimized for complex Thai and English documents, tables, and organizational regulations.

```mermaid
flowchart LR
    A["Web Client / Frontend<br/>(React + Vite)"] -->|HTTP / 5173| B["Reverse Proxy / API Gateway"]
    B -->|HTTP / 8001| C["Sundae Core API<br/>(FastAPI)"]
    C -->|Async Queue| D["Document Worker<br/>(Docling Parser)"]
    C -->|Dense Vector Search| E["PostgreSQL + pgvector<br/>(or Self-Hosted Supabase)"]
    C -->|LLM Inference| F["Ollama Engine<br/>(qwen3.5:9b-q4_K_M)"]
    C -->|Dense Embedding| G["BGE-M3 (1024-dim)"]
    C -->|Re-ranking| H["BGE-Reranker-v2-m3"]
```

---

## 💻 Hardware & System Requirements

| Component | Minimum Specification | Recommended Specification |
|---|---|---|
| **OS** | Ubuntu 22.04 LTS / Windows Server 2022 | Ubuntu 22.04+ LTS (Linux 64-bit) |
| **CPU** | 8 Cores (x86_64) | 16 Cores |
| **System RAM** | 16 GB | 32 GB+ |
| **GPU (Inference)** | CPU-only (Ollama CPU fallback) | 1x NVIDIA GPU (VRAM >= 16 GB, e.g., RTX 4090 / A10 / T4) |
| **Storage** | 100 GB NVMe SSD | 250 GB+ NVMe SSD |
| **Software** | Docker 24+, Docker Compose v2, Python 3.10+ | Docker 26+, NVIDIA Container Toolkit |

---

## 🚀 Quickstart Deployment Guide

### Step 1: Clone Repository
```bash
git clone https://github.com/zyphnyx/Sundae.git
cd Sundae
```

### Step 2: Configure Environment Variables
Copy the template files for Root, Backend, and Frontend:
```bash
cp .env.example .env
cp backend/.env.example backend/.env
cp frontend/.env.example frontend/.env
```

Edit `backend/.env` with your organization's database connection and security parameters:
* `SUPABASE_DB_URL`: Connection string to your PostgreSQL with `pgvector` (e.g., `postgresql://postgres:password@localhost:5432/postgres`)
* `SUPABASE_URL`: Supabase API URL (or local `http://localhost:54321`)
* `SUPABASE_SERVICE_ROLE_KEY`: Service role key for backend authentication
* `LINE_ENCRYPTION_KEY`: Generate a 64-character hex key:
  ```bash
  python -c "import secrets; print(secrets.token_hex(32))"
  ```

---

### Step 3: Database Bootstrap (PostgreSQL + pgvector)

Ensure your PostgreSQL instance has `pgvector` installed (`CREATE EXTENSION IF NOT EXISTS vector;`).  
Then run Sundae's automated, checksum-enforced migration bootstrap:

```bash
cd backend
python -m scripts.migrate bootstrap-fresh --database-url <YOUR_SUPABASE_DB_URL>
cd ..
```
*Tip: If you prefer raw SQL, apply `backend/sql/schema_snapshot_latest.sql` directly using `psql`.*

---

### Step 4: Pull LLM Inference Model

Sundae utilizes release-pinned quantization (`qwen3.5:9b-q4_K_M`) for deterministic grounding and refusal evaluation:

```bash
ollama pull qwen3.5:9b-q4_K_M
```

---

### Step 5: Start All Application Containers

Run the full stack via Docker Compose:

```bash
docker compose up -d
```

Check the status of running services:
```bash
docker compose ps
```

* **Frontend UI:** [http://localhost:5173](http://localhost:5173)
* **Backend API Documentation:** [http://localhost:8001/docs](http://localhost:8001/docs)
* **Health Check Endpoint:** [http://localhost:8001/health](http://localhost:8001/health)

---

## 🔍 Verification & Self-Diagnosis

To verify that the complete stack (Database, pgvector, Ollama, and API) is properly operating, execute the NT verification script:

```bash
python scripts/verify-nt-setup.py
```

Expected output:
```text
====================================================
   SUNDAE RAG SYSTEM — NT DEPLOYMENT VERIFICATION    
====================================================

 [PASS] Python Runtime Version
 [PASS] Environment Configuration Files (.env)
 [PASS] Database Connectivity & Schema
 [PASS] Ollama Service & LLM Model
 [PASS] Backend FastAPI Health Endpoint

----------------------------------------------------
 ALL CHECKS PASSED! Sundae RAG system is ready for NT operations.
```

---

## 🛠️ Operational FAQ & Troubleshooting

### 1. Air-Gapped / Intranet Network Installation (No Internet Access)
Sundae automatically caches `BAAI/bge-m3` embedding models and PaddleOCR models upon initial startup. In closed intranet environments:
* Pre-download models on an internet-connected staging machine.
* Mount the cached volumes into the Docker containers via `docker-compose.yml`:
  ```yaml
  volumes:
    - ./model_cache:/root/.cache
    - ./paddle_model_cache:/root/.paddlex
  ```

### 2. High-Load Document Ingestion
The document processing pipeline is separated into an isolated consumer (`ingestion-worker`). You can safely scale worker processes according to CPU/GPU cores:
```bash
docker compose up -d --scale ingestion-worker=2
```

---

## 📞 Support & Handoff Inquiries
For questions regarding configuration, schema extensions, or enterprise integrations, please open an issue in this repository or contact the core engineering team.
