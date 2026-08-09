# SQL Walkthrough (backend/sql)

โฟลเดอร์นี้เป็นชุด **migration/patch SQL** สำหรับฐานข้อมูล Supabase (PostgreSQL) ของระบบ SUNDAE โดยตั้งชื่อเรียงลำดับ `001_...` → `012_...` เพื่อบอกลำดับการรัน

## ภาพรวมโครงสร้างและการเชื่อมกัน

### โซนข้อมูลหลัก (Tables)
- **organizations**: องค์กร/เทนเนนท์ (tenant) หลัก
- **user_profiles**: โปรไฟล์ผู้ใช้ที่ผูกกับ `auth.users` (Supabase Auth) และเก็บ role/สถานะการ approve/การผูก org
- **bots**: บอทของแต่ละองค์กร
- **documents**: เอกสารความรู้ (ผูก `organization_id` และ `bot_ids UUID[]` สำหรับเชื่อมหลาย bot)
- **document_parent_chunks / document_child_chunks**: ชิ้นข้อความสำหรับ RAG
  - parent = chunk ใหญ่สำหรับ context
  - child = chunk เล็ก + vector embedding สำหรับ similarity search
- **chat_sessions / chat_messages**: บันทึกบทสนทนา (inbox)
- **org_members**: ความสัมพันธ์ many-to-many ระหว่าง user กับ org (org_role: admin/member)
- **org_invitations**: คำเชิญเข้าร่วมองค์กร (invited_email, status: pending/accepted/revoked)

### จุดเชื่อมสำคัญ (Functions/Trigger)
- **`match_child_chunks(...)`** (RPC): ค้นหา chunk ด้วย vector similarity
  - นิยามครั้งแรกใน `001_schema.sql`
  - ถูกอัปเดตให้กรองตาม bot ได้ใน `006_match_chunks_bot_filter.sql`
  - ถูกอัปเดตอีกครั้งใน `018_match_child_chunks_with_metadata.sql` (เพิ่ม document_name, page_start, page_end)
  - ถูกอัปเดตล่าสุดใน `019_documents_bot_ids_array.sql` (เปลี่ยน `bot_id =` เป็น `= ANY(bot_ids)`)
- **`get_my_role()`**: helper สำหรับ RLS policy ของ `user_profiles` (อยู่ใน `003_user_profiles_rls.sql`)
- **Trigger `on_auth_user_created` บน `auth.users`**
  - function `handle_new_auth_user()` สร้างแถวใน `public.user_profiles` อัตโนมัติเมื่อมีผู้ใช้สมัครใหม่
  - เริ่มใน `004_auth_trigger.sql` และถูก simplify ใน `012_simplify_auth_trigger.sql` (ไม่ assign org ตอน signup)

### เรื่องสิทธิ์ (Row Level Security - RLS)
- `001_schema.sql` เปิด RLS หลายตารางและตั้ง policy แบบ “อ่านตาม `organization_id` ใน JWT”
- ต่อมามีการแก้ RLS ที่ใช้งานจริงกับ Supabase JWT:
  - `008_fix_organizations_rls.sql` เปลี่ยน policy ของ `organizations` ให้ lookup ผ่าน `user_profiles` แทน
  - `009_fix_user_profiles_rls_update.sql` ปรับ UPDATE policy ของ `user_profiles` ให้มี `WITH CHECK`

> หมายเหตุ: backend มักใช้ Service Role Key ซึ่ง **bypass RLS** แต่ frontend ที่ใช้ Supabase JS client จะโดน RLS ตาม policy

## ลำดับไฟล์และหน้าที่ (ทีละไฟล์)

### 001_schema.sql
- **สร้าง schema แรกเริ่ม** ของระบบ
- **Extensions**: `vector` (pgvector), `uuid-ossp`
- **Tables**:
  - identity: `organizations`, `users`
  - bot: `bots`
  - knowledge base: `documents`, `document_parent_chunks`, `document_child_chunks`
  - inbox: `chat_sessions`, `chat_messages`
- **Index** สำคัญ:
  - `idx_child_chunks_embedding` เป็น `hnsw` บน `embedding` เพื่อเร่ง similarity search
- **RPC**: สร้าง `match_child_chunks(query_embedding, target_org_id, match_count)`
- **RLS**: enable RLS และตั้ง policy `org_isolation` หลายตาราง โดยอิง claim `organization_id` ใน JWT (ซึ่งภายหลังพบว่าไม่อยู่ใน JWT มาตรฐานของ Supabase)

### 002_add_missing_columns.sql
- เติมคอลัมน์ให้ตรงกับ frontend types
- `bots`: `line_access_token`, `is_web_enabled`
- `chat_sessions`: `status`, `platform_source`, `platform_user_id`
- ในหัวไฟล์ระบุว่าเคย apply แล้ว (เก็บไว้เพื่ออ้างอิง/ติดตั้งใหม่)

### 003_user_profiles_rls.sql
- สร้างตาราง **`user_profiles`** (ผูก `auth.users(id)`)
  - เก็บ `organization_id` (nullable), `role` (user/support/admin), `is_approved`
- สร้าง function **`get_my_role()`** แบบ `SECURITY DEFINER` เพื่อใช้ใน policy
- เปิด RLS ให้ `user_profiles` และตั้ง policy:
  - SELECT: ตัวเอง หรือ support/admin ดูได้ทั้งหมด
  - UPDATE: เฉพาะ support/admin
  - INSERT: user ใส่ได้เฉพาะ record ของตัวเองตอนสมัคร
- มี **seed admin** (ต้องตรง UUID ใน `auth.users` ของ instance นั้น)

### 004_auth_trigger.sql
- แก้ปัญหา signup ติด RLS/ไม่มี session (อธิบายในไฟล์)
- สร้าง trigger function **`handle_new_auth_user()`** (`SECURITY DEFINER`) และ trigger บน `auth.users`
- พฤติกรรมเดิม (ก่อน 012):
  - สร้าง `user_profiles` ให้ผู้ใช้ใหม่
  - auto-assign `organization_id` เป็น org แรกในระบบ (`organizations LIMIT 1`)

### 005_create_support_account.sql
- ขั้นตอน “สร้างบัญชี support”
  - ย้ำว่า **ห้าม INSERT ลง `auth.users` ตรงๆ** ต้องสร้างผ่าน Supabase Admin API
  - หลังสร้าง auth user แล้ว ให้รัน SQL เพื่อ update `user_profiles` → `role='support'`, approve และผูก org

### 006_match_chunks_bot_filter.sql
- อัปเดต RPC **`match_child_chunks`** ให้รับพารามิเตอร์ `target_bot_id UUID DEFAULT NULL`
- ถ้า `target_bot_id` ไม่เป็น `NULL` จะคืน chunk เฉพาะ `documents` ที่ `bot_id` ตรงกัน
- ความเชื่อม:
  - `document_child_chunks` → `documents` (ใช้ `dcc.document_id IN (SELECT ... FROM documents WHERE bot_id = ...)`)

### 007_admin_role.sql
- ปรับ CHECK constraint ของ `chat_messages.role`
- เพิ่ม role `admin` เพื่อให้ human agent (admin/support) ส่งข้อความใน session ได้

### 008_fix_organizations_rls.sql
- แก้ RLS ของ `organizations`
- ลบ policy เดิม `org_isolation` แล้วเพิ่ม:
  - `org_read_own`: ผู้ใช้ select org ของตัวเองโดยดูจาก `user_profiles.organization_id`
  - `org_service_role`: service_role ทำได้ทุกอย่าง

### 009_fix_user_profiles_rls_update.sql
- แก้ policy UPDATE ของ `user_profiles`:
  - เดิมมี `USING` อย่างเดียว → เพิ่ม `WITH CHECK` ด้วย เพื่อให้ update ผ่านได้อย่างถูกต้อง/ชัดเจน
- มี SQL ตัวอย่าง approve ผู้ใช้เฉพาะราย และ query ตรวจสอบ

### 010_add_helped_status.sql
- ปรับ CHECK constraint ของ `chat_sessions.status`
- เพิ่มค่า `helped` ในสถานะของ session
- ใช้ block `DO $$ ... $$` เพื่อหา constraint name แบบ dynamic แล้ว drop ก่อนค่อย add ใหม่ (กันชื่อ constraint ไม่ตรง)

### 011_multi_tenant_migration.sql
- **ย้ายจาก 1:1 org เป็น many-to-many ผ่าน `org_members`**
- สร้างตาราง **`org_members`** (user_id, organization_id, org_role: owner/member, joined_at) + เปิด RLS
- เพิ่มคอลัมน์ใน `organizations`: `status` (active/pending_deletion), `deletion_requested_by`
- สร้าง indexes: `idx_org_members_user_id`, `idx_org_members_org_id`, `idx_org_members_user_org` (unique)
- RLS policy: "Users read own memberships" (SELECT where user_id = auth.uid())
- **Migrate data**: คัดลอก user_profiles (organization_id + org_role) → org_members (ใช้ DO block เช็คว่า org_role column มีอยู่ไหม)
- **ปรับ `org_invitations`**:
  - Rename `email` → `invited_email` (ใช้ DO block เช็คก่อน rename)
  - เปลี่ยน status constraint: `expired` → `revoked`
  - สร้าง unique index ใหม่บน `(organization_id, invited_email)`
- **ลบคอลัมน์เก่า** จาก `user_profiles`: `org_role`, `desired_org_name`, `invite_org_id`

### 012_simplify_auth_trigger.sql
- อัปเดต function **`handle_new_auth_user()`** ให้เรียบง่าย
- พฤติกรรมใหม่:
  - สร้าง `user_profiles` row: role='user', is_approved=false, organization_id=NULL
  - **ไม่ assign org, ไม่เช็ค invitation, ไม่เก็บ desired_org_name** — user สร้าง org เองหลัง approve ผ่าน `/create-org`
  - ใช้ `ON CONFLICT (id) DO NOTHING` กัน duplicate

### 013_add_page_columns.sql
- เพิ่มคอลัมน์ `page_start`, `page_end` ใน `document_parent_chunks` และ `document_child_chunks` สำหรับ RAG page tracking
- อัปเดต RPC `match_child_chunks` ให้ JOIN กับ `documents` table เพื่อ return `document_name`
- แก้ CHECK constraint ของ `organizations.status` ให้รับค่า `'deleted'`

### 014_split_fullname.sql
- **แยก `full_name` → `first_name` + `last_name`** ใน `user_profiles`
- เพิ่มคอลัมน์ `first_name TEXT`, `last_name TEXT`
- Migrate ข้อมูล: `full_name` → `split_part` เป็น first/last
- อัปเดต trigger `handle_new_auth_user()` ให้อ่าน `first_name` + `last_name` จาก signup metadata แทน `full_name`

### 015_add_profile_pictures.sql
- เพิ่มคอลัมน์ `avatar_url TEXT` ใน `user_profiles`
- เพิ่มคอลัมน์ `logo_url TEXT` ใน `organizations`
- สร้าง Supabase Storage Buckets: `avatars` (public), `org_logos` (public)
- เขียน Storage RLS Policies สำหรับ upload/read

### 015_doc_storage_sizes.sql
- สร้าง function **`get_doc_storage_sizes(p_org_id)`**
- คำนวณขนาด storage จริงต่อเอกสาร (parent text + child text + embeddings)
- ใช้แสดง storage_bytes ใน Knowledge Base UI

### 016_org_single_owner.sql
- สร้าง partial unique index `idx_org_single_owner` บน `org_members`
- บังคับ owner ได้ max 1 คนต่อ org (กัน race condition)
- **ถูก drop ใน 017** เมื่อเปลี่ยนเป็น multi-admin

### 017_multi_admin_and_access_control.sql
- **เปลี่ยนจาก single-owner เป็น multi-admin**
- Drop `idx_org_single_owner` (จาก 016)
- Rename `org_role = 'owner'` → `'admin'` ทุกแถวใน `org_members`
- เปลี่ยน CHECK constraint: `('owner','member')` → `('admin','member')`
- สร้าง RPC **`get_org_overview(target_org_id)`** สำหรับ platform support/admin ดูสถิติ org

### 018_match_child_chunks_with_metadata.sql
- อัปเดต RPC `match_child_chunks` ให้ JOIN กับ `documents` table
- เพิ่ม `document_name`, `page_start`, `page_end` ใน RETURNS TABLE + SELECT
- แก้ปัญหา vector_search.py ได้รับค่า None เสมอ

### 019_documents_bot_ids_array.sql
- **เปลี่ยน `documents.bot_id` (single FK) → `bot_ids` (UUID[] array)**
- เพิ่ม `bot_ids UUID[] NOT NULL DEFAULT '{}'`
- Migrate: `bot_ids = ARRAY[bot_id]` สำหรับ rows ที่มี bot_id อยู่
- สร้าง GIN index `idx_documents_bot_ids` บน `bot_ids`
- Drop คอลัมน์ `bot_id` เดิม + index เดิม
- อัปเดต RPC `match_child_chunks`: เปลี่ยน `WHERE d.bot_id = target_bot_id` → `WHERE target_bot_id = ANY(d.bot_ids)`
- ผลลัพธ์: 1 เอกสาร → หลาย bot, 1 bot → หลายเอกสาร (many-to-many ผ่าน array)

### 020_comment_feedback_migrations.sql
- เพิ่ม comment feedback, document uploader/tags และ invitation trigger changes

### 020_hybrid_retrieval.sql
- เพิ่ม RPC `match_child_chunks_hybrid` สำหรับ dense + lexical retrieval
- ทั้ง dense และ hybrid RPC คืน chunk เฉพาะ document ที่ `status='ready'`
- หมายเหตุ: เลข migration 020 ซ้ำกับ comment feedback; ฐานข้อมูลเดิมต้อง apply ทั้งสองไฟล์ตามลำดับด้านล่าง และ migration ใหม่หลังจากนี้ใช้เลขไม่ซ้ำ

### 021_async_document_ingestion.sql
- เพิ่มสถานะย่อย, progress, error และ processing timestamps สำหรับ durable ingestion
- เพิ่ม index สำหรับค้นหา job ที่ `pending`/`processing`

### 022_ocr_ingestion_hardening.sql
- เพิ่ม atomic claim แบบ owner + lease + attempt ผ่าน `claim_document_ingestion`
- เพิ่ม `ingestion_run_id` ให้ parent/child chunks และ publish ผ่าน `active_ingestion_run_id`
- เพิ่ม compare-and-set RPC สำหรับ heartbeat, complete และ fail เพื่อกัน stale worker เขียนทับ
- เพิ่ม parser/OCR result metadata: `parser_name`, `parser_version`, `page_count`, `failed_pages`, `text_char_count`
- เพิ่ม unique/composite constraints เพื่อให้ batch retry idempotent และกัน chunk ข้าม document/org/run
- dense/hybrid retrieval เห็นเฉพาะ active run ของ document ที่ `status='ready'`

### seed_accounts.sql
- สร้าง admin (`admin@sundae.local`) + support (`support@sundae.local`) accounts
- สร้าง org "SUNDAE" (slug: `sundae`)
- Assign admin → admin (org_role), support → member ใน `org_members`
- ใช้ `ON CONFLICT DO NOTHING` / `DO UPDATE` กัน duplicate

## Dependency / ลำดับการรันที่แนะนำ

### Fresh install (ทำใหม่ทั้งระบบ)
1. `001_schema.sql`
2. `002_add_missing_columns.sql`
3. `003_user_profiles_rls.sql`
4. `004_auth_trigger.sql`
5. `006_match_chunks_bot_filter.sql`
6. `007_admin_role.sql`
7. `008_fix_organizations_rls.sql`
8. `009_fix_user_profiles_rls_update.sql`
9. `010_add_helped_status.sql`
10. `011_multi_tenant_migration.sql`
11. `012_simplify_auth_trigger.sql`
12. `013_add_page_columns.sql`
13. `014_split_fullname.sql`
14. `015_add_profile_pictures.sql`
15. `015_doc_storage_sizes.sql`
16. `016_org_single_owner.sql`
17. `017_multi_admin_and_access_control.sql`
18. `018_match_child_chunks_with_metadata.sql`
19. `019_documents_bot_ids_array.sql`
20. `020_comment_feedback_migrations.sql`
21. `020_hybrid_retrieval.sql`
22. `021_async_document_ingestion.sql`
23. `022_ocr_ingestion_hardening.sql`
24. `seed_accounts.sql`

### จุดที่ต้องระวัง
- `003_user_profiles_rls.sql` มี seed admin UUID ที่ต้องตรงกับ `auth.users` ของโปรเจกต์จริง
- `011_multi_tenant_migration.sql` สร้าง `org_members` table และ migrate data จาก `user_profiles` → ต้องรันก่อน 012
  - ⚠️ **RLS**: มีแค่ policy `"Users read own memberships"` เท่านั้น — policy `members_see_org_peers` ถูกลบออกเพราะทำให้เกิด infinite recursion
- `012_simplify_auth_trigger.sql` ต้องรันหลัง 011 — trigger ใหม่ไม่อ้างถึง `org_invitations` หรือคอลัมน์เก่าแล้ว
- `014_split_fullname.sql` ต้องรันหลัง 012 — อัปเดต trigger ให้อ่าน `first_name`/`last_name` แทน `full_name`
- `015_add_profile_pictures.sql` ต้องทำ Supabase Storage buckets ให้เป็น **public** ด้วยมือถ้า script ไม่ได้สร้างอัตโนมัติ
- `016_org_single_owner.sql` → `017_multi_admin_and_access_control.sql` ต้องรันตามลำดับ — 017 drop index ที่ 016 สร้าง
- `019_documents_bot_ids_array.sql` ต้องรันหลัง 018 — อัปเดต `match_child_chunks` RPC ให้ใช้ `bot_ids` array แทน `bot_id`
  - ⚠️ หลังรัน: คอลัมน์ `bot_id` จะถูก **drop** — backend/frontend ต้องใช้ `bot_ids` (array) แทน
- ต้อง apply `020_comment_feedback_migrations.sql` และ `020_hybrid_retrieval.sql` ทั้งคู่ก่อน 021/022 แม้ชื่อเลข 020 จะซ้ำกัน
- `022_ocr_ingestion_hardening.sql` ต้องรันหลัง 021 และ worker ทุกตัวต้องใช้ claim/heartbeat/complete/fail RPC; ห้าม set `ready` โดย update `documents` ตรง ๆ
- `006_match_chunks_bot_filter.sql` เปลี่ยน signature ของ `match_child_chunks` → ฝั่ง backend/frontend ที่เรียก RPC ต้องส่งพารามิเตอร์ให้ตรง (หรือปล่อย `target_bot_id` เป็น `NULL`)
- หลังรัน 011 คอลัมน์ `org_role`, `desired_org_name`, `invite_org_id` จะถูกลบจาก `user_profiles` — backend code ต้องอ่าน org_role จาก `org_members` แทน
