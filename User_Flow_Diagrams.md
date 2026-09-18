# SUNDAE — User Flow Diagrams

> **สร้างเมื่อ**: 28 มีนาคม 2569
> **วัตถุประสงค์**: Flowchart สำหรับนำเสนอระบบ SUNDAE

---

## Flow 1: สมัครสมาชิก (Registration)

```mermaid
flowchart TD
    Start([Start]) --> A[เข้าหน้า Login]
    A --> B[กดแท็บ 'สมัครสมาชิก']
    B --> C[กรอก Email / Password / ชื่อ / นามสกุล]
    C --> D{ข้อมูลครบถ้วน?}
    D -- ไม่ใช่ --> E[แสดงข้อความแจ้งเตือน]
    E --> C
    D -- ใช่ --> F[เรียก Supabase signUp]
    F --> G{สมัครสำเร็จ?}
    G -- ไม่ใช่ --> H[แสดง Error เช่น Email ซ้ำ หรือรหัสผ่านไม่ผ่านเงื่อนไข]
    H --> C
    G -- ใช่ --> I["DB Trigger (handle_new_auth_user) ทำงาน"]
    I --> J{มีคำเชิญ Pending อยู่?}
    
    J -- ใช่ --> K[สร้าง Profile: is_approved = true]
    K --> L[ดึงข้อมูลการเชิญทั้งหมดจาก org_invitations]
    L --> M[เพิ่มผู้ใช้เข้า org_members อัตโนมัติ]
    M --> N[อัปเดตสถานะคำเชิญเป็น accepted]
    N --> O[เซ็ต organization_id แรกในโปรไฟล์]
    O --> P[เข้าสู่ระบบและนำไปหน้า Dashboard ได้ทันที]
    P --> End1([End])
    
    J -- ไม่ใช่ --> Q[สร้าง Profile: is_approved = false]
    Q --> R["แสดงข้อความ 'สมัครสำเร็จ รอการอนุมัติ'"]
    R --> S[กลับไปหน้า Login]
    S --> End2([End])
```

---

## Flow 2: เข้าสู่ระบบ (Login)

```mermaid
flowchart TD
    Start([Start]) --> A[เข้าหน้า Login]
    A --> B[กรอก Email / Password]
    B --> C[กดปุ่ม 'เข้าสู่ระบบ']
    C --> D{Email + Password ถูกต้อง?}
    D -- ไม่ใช่ --> E[แสดง Error 'อีเมลหรือรหัสผ่านไม่ถูกต้อง']
    E --> B
    D -- ใช่ --> F[รับ JWT Token จาก Supabase]
    F --> G[ดึง user_profiles จาก Database]
    G --> H{is_approved = true?}
    H -- ไม่ใช่ --> I["แสดงหน้าจอ 'รอการอนุมัติ'"]
    I --> End1([End])
    H -- ใช่ --> J{มีองค์กรหรือยัง?}
    J -- ไม่ใช่ --> K[นำไปหน้า 'สร้างองค์กร / รับคำเชิญ']
    K --> End2([End])
    J -- ใช่ --> L[นำไปหน้า Dashboard]
    L --> End3([End])
```

---

## Flow 3: ลืมรหัสผ่าน (Forgot / Reset Password)

```mermaid
flowchart TD
    Start([Start]) --> A[เข้าหน้า Login]
    A --> B[กดลิงก์ 'ลืมรหัสผ่าน']
    B --> C[กรอก Email]
    C --> D[กดปุ่ม 'ส่งลิงก์รีเซ็ต']
    D --> E{Email มีอยู่ในระบบ?}
    E -- ไม่ใช่ --> F["แสดงข้อความ 'ส่งลิงก์แล้ว' เพื่อความปลอดภัย"]
    F --> End1([End])
    E -- ใช่ --> G[Supabase ส่ง Email พร้อมลิงก์รีเซ็ต]
    G --> H[ผู้ใช้คลิกลิงก์ในอีเมล]
    H --> I[เปิดหน้า Reset Password]
    I --> J[กรอกรหัสผ่านใหม่ + ยืนยัน]
    J --> K{รหัสผ่านตรงกัน + ผ่านเงื่อนไข?}
    K -- ไม่ใช่ --> L[แสดง Error]
    L --> J
    K -- ใช่ --> M[อัปเดตรหัสผ่านใน Supabase]
    M --> N["แสดงข้อความ 'เปลี่ยนรหัสผ่านสำเร็จ'"]
    N --> O[นำไปหน้า Login]
    O --> End2([End])
```

---

## Flow 4: อนุมัติผู้ใช้ (User Approval)

> **หมายเหตุ**: ระบบการอนุมัติผู้ใช้แบ่งออกเป็น 3 รูปแบบ (3 Flows):
> 1. **สมัครโดยมีคำเชิญล่วงหน้า (Pre-invite / Invitation First)**: อนุมัติและนำเข้าองค์กรโดยอัตโนมัติผ่าน Database Trigger
> 2. **สมัครก่อนแล้วเชิญทีหลัง (User First, Invitation Later)**: Org Admin ส่งคำเชิญแล้วกดอนุมัติผ่าน Confirm Modal
> 3. **สมัครโดยไม่มีคำเชิญ (Manual Platform Admin Approval)**: Platform Admin (Support/Admin) ตรวจสอบและอนุมัติด้วยตนเอง

```mermaid
flowchart TD
    Start([Start]) --> Mode{กรณีผู้ใช้สมัครเข้ามา}
    
    %% Flow 4.1: Auto-approve
    Mode -- "1) สมัครโดยมีคำเชิญอยู่แล้ว" --> Auto[DB Trigger อนุมัติอัตโนมัติ]
    Auto --> Auto1[is_approved = true]
    Auto --> Auto2[Auto-accept invitations & join orgs]
    Auto --> End1([End - ผู้ใช้ Login เข้าใช้งานได้ทันที])
    
    %% Flow 4.2: Org Admin Invite & Approve
    Mode -- "2) สมัครแล้ว (Pending) + Org Admin เชิญทีหลัง" --> OrgInvite[Org Admin ส่งคำเชิญอีเมล]
    OrgInvite --> OrgCheck{ผู้ใช้จดทะเบียนแล้วแต่ยังไม่อนุมัติ?}
    OrgCheck -- ใช่ --> OrgConfirm{แสดงป๊อปอัปยืนยัน 'อนุมัติผู้ใช้และเพิ่มเข้าองค์กรทันที'}
    OrgConfirm -- ยืนยัน --> OrgApprove[อัปเดตโปรไฟล์: is_approved = true\nบันทึก approved_by = Org Admin + approved_at]
    OrgApprove --> OrgJoin[เพิ่มเข้า org_members + อัปเดตคำเชิญเป็น accepted]
    OrgJoin --> End2([End - ผู้ใช้ถูกอนุมัติและเข้าร่วมองค์กร])
    OrgConfirm -- ยกเลิก --> EndCancel([End - ยกเลิกคำขอ])
    OrgCheck -- ไม่ใช่ --> NormalInvite[ส่งคำเชิญแบบปกติ - ดู Flow 6]
    
    %% Flow 4.3: Platform Admin manual approval
    Mode -- "3) สมัครโดยไม่มีคำเชิญ" --> PlatPending[สถานะโปรไฟล์: is_approved = false]
    PlatPending --> PlatLogin[Platform Admin เข้าสู่ระบบ]
    PlatLogin --> PlatPage[ไปหน้า 'อนุมัติผู้ใช้']
    PlatPage --> PlatList[แสดงรายชื่อผู้ใช้ที่รออนุมัติ]
    PlatList --> PlatChoose[เลือกผู้ใช้ที่ต้องการดำเนินการ]
    PlatChoose --> PlatAction{กดดำเนินการอย่างไร?}
    
    PlatAction -- "อนุมัติ (Approve)" --> PlatApprove[อัปเดตโปรไฟล์: is_approved = true\nบันทึก approved_by = Platform Admin + approved_at]
    PlatApprove --> PlatAutoAccept[ค้นหาและยอมรับคำเชิญที่ค้างอยู่ทั้งหมด]
    PlatAutoAccept --> End3([End - ผู้ใช้ได้รับการอนุมัติ])
    
    PlatAction -- "ปฏิเสธ (Reject)" --> PlatRejectConfirm{ยืนยันปฏิเสธ?}
    PlatRejectConfirm -- ยืนยัน --> PlatDelete[ลบ Profile ออกจาก Database]
    PlatDelete --> End4([End - ลบผู้ใช้ที่ถูกปฏิเสธ])
    PlatRejectConfirm -- ยกเลิก --> PlatChoose
```

---

## Flow 5: สร้างองค์กร (Create Organization)

> **หมายเหตุ**: เฉพาะ Support / Admin เท่านั้นที่สามารถสร้างองค์กรได้
> User ทั่วไปไม่สามารถสร้าง Org ได้เอง — ต้องรอให้ Support/Admin สร้างให้แล้วเชิญเข้า

```mermaid
flowchart TD
    Start([Start]) --> A[Support/Admin เข้าสู่ระบบ]
    A --> B["ไปหน้า 'สร้างองค์กร'"]
    B --> C[กรอกชื่อองค์กร]
    C --> D{ชื่อองค์กรไม่ว่างเปล่า?}
    D -- ไม่ใช่ --> E["แสดง Error 'กรุณาระบุชื่อองค์กร'"]
    E --> C
    D -- ใช่ --> F[สร้าง Slug จากชื่อองค์กร]
    F --> G{Slug ซ้ำในระบบ?}
    G -- ใช่ --> H[เพิ่ม Timestamp ต่อท้าย Slug]
    H --> I[สร้าง Organization ใน Database]
    G -- ไม่ใช่ --> I
    I --> J{สร้างสำเร็จ?}
    J -- ไม่ใช่ --> K[แสดง Error]
    K --> End1([End])
    J -- ใช่ --> L[แสดงข้อมูลองค์กรที่สร้างแล้ว]
    L --> M["ขั้นตอนถัดไป: เชิญสมาชิกเข้าองค์กร"]
    M --> End2([End])
```

---

## Flow 6: เชิญสมาชิกเข้าองค์กร (Invite Member)

> **หมายเหตุ**: Org Admin ขององค์กร หรือ Platform Support/Admin สามารถเชิญสมาชิกใหม่ได้
> (Platform Support/Admin เชิญได้โดยไม่ต้องเป็นสมาชิกขององค์กร)

```mermaid
flowchart TD
    Start([Start]) --> A[Org Admin เข้าหน้า Organization Settings]
    A --> B["กดปุ่ม 'เชิญสมาชิก'"]
    B --> C[กรอก Email ของผู้ที่ต้องการเชิญ]
    C --> D{รูปแบบ Email ถูกต้อง?}
    D -- ไม่ใช่ --> E["แสดง Error 'รูปแบบอีเมลไม่ถูกต้อง'"]
    E --> C
    D -- ใช่ --> F[เรียก API /api/orgs/{org_id}/invite]
    F --> G{ตรวจพบสถานะผู้ใช้ในระบบ?}
    
    %% Case 1: ไม่พบในระบบ (Unregistered)
    G -- "1) ยังไม่ได้ลงทะเบียน" --> H{confirm_approve = true?}
    H -- ไม่ใช่ --> I[API ตอบกลับ 409: USER_NOT_REGISTERED]
    I --> J[แสดงป๊อปอัปให้กดยืนยัน 'ส่งคำเชิญล่วงหน้า']
    J -- ตกลง --> K[ส่งคำขออีกครั้งพร้อมเซ็ต confirm_approve = true]
    K --> F
    J -- ยกเลิก --> End1([End])
    H -- ใช่ --> L[สร้างคำเชิญใน org_invitations: status = pending]
    L --> M[ส่งอีเมลแจ้งคำเชิญไปยังผู้รับ]
    M --> End2([End])

    %% Case 2: ลงทะเบียนแล้วแต่ยังไม่อนุมัติ (Pending User)
    G -- "2) ลงทะเบียนแล้ว แต่ยังไม่อนุมัติ" --> N{confirm_approve = true?}
    N -- ไม่ใช่ --> O[API ตอบกลับ 409: USER_PENDING_APPROVAL]
    O --> P[แสดงป๊อปอัปให้กดยืนยัน 'อนุมัติผู้ใช้และเพิ่มเข้าองค์กรทันที']
    P -- ตกลง --> Q[ส่งคำขออีกครั้งพร้อมเซ็ต confirm_approve = true]
    Q --> F
    P -- ยกเลิก --> End3([End])
    N -- ใช่ --> R[อัปเดตโปรไฟล์: is_approved = true\nบันทึก approved_by = Org Admin + approved_at]
    R --> S[เพิ่มเข้า org_members + สร้างคำเชิญสถานะ accepted]
    S --> T[เคลียร์แคชโปรไฟล์ผู้ใช้]
    T --> End4([End - อนุมัติและดึงเข้าองค์กรสำเร็จ])

    %% Case 3: ลงทะเบียนแล้วและอนุมัติแล้ว (Approved User)
    G -- "3) ลงทะเบียนแล้ว และอนุมัติแล้ว" --> U{เป็นสมาชิกองค์กรนี้อยู่แล้ว?}
    U -- ใช่ --> V["แสดง Error 'ผู้ใช้นี้เป็นสมาชิกอยู่แล้ว'"]
    V --> End5([End])
    U -- ไม่ใช่ --> W{มีคำเชิญ Pending อยู่แล้ว?}
    W -- ใช่ --> X["แสดง Error 'มีคำเชิญรออยู่แล้ว'"]
    X --> End6([End])
    W -- ไม่ใช่ --> L
```

---

## Flow 7: ตอบรับ / ปฏิเสธคำเชิญ (Invitation Response)

```mermaid
flowchart TD
    Start([Start]) --> A[User เข้าสู่ระบบ]
    A --> B[ไปหน้า Profile]
    B --> C{มีคำเชิญรอดำเนินการ?}
    C -- ไม่ใช่ --> D["แสดงข้อความ 'ไม่มีคำเชิญ'"]
    D --> End1([End])
    C -- ใช่ --> E[แสดงรายการคำเชิญจากองค์กรต่าง ๆ]
    E --> F[เลือกคำเชิญที่ต้องการดำเนินการ]
    F --> G{กดเข้าร่วม?}
    G -- ไม่ใช่ --> H[กดปฏิเสธ]
    H --> I["อัปเดต status = revoked"]
    I --> J["แสดงข้อความ 'ปฏิเสธคำเชิญแล้ว'"]
    J --> End2([End])
    G -- ใช่ --> K{คำเชิญหมดอายุ? มากกว่า 30 วัน}
    K -- ใช่ --> L["แสดง Error 'คำเชิญหมดอายุ กรุณาขอใหม่'"]
    L --> End3([End])
    K -- ไม่ใช่ --> M{เป็นสมาชิกองค์กรนี้อยู่แล้ว?}
    M -- ใช่ --> N["แจ้ง 'คุณเป็นสมาชิกอยู่แล้ว'"]
    N --> End4([End])
    M -- ไม่ใช่ --> O{องค์กรนี้มี Org Admin แล้ว?}
    O -- ไม่ใช่ --> P[เพิ่มเป็น Org Admin คนแรกขององค์กร]
    P --> Q
    O -- ใช่ --> R[เพิ่มเป็น Member]
    R --> Q["อัปเดต status = accepted"]
    Q --> S["แสดงข้อความ 'เข้าร่วมองค์กรสำเร็จ'"]
    S --> End5([End])
```

---

## Flow 7.1: เลื่อน / ลดตำแหน่งสมาชิก (Promote / Demote)

> **หมายเหตุ**: เฉพาะ Org Admin เท่านั้นที่สามารถ Promote หรือ Demote สมาชิกได้
> ระบบบังคับให้ต้องมี Org Admin อย่างน้อย 1 คนเสมอ — จะ Demote คนสุดท้ายไม่ได้

```mermaid
flowchart TD
    Start([Start]) --> A[Org Admin เข้าหน้า Organization Settings]
    A --> B[ดูรายชื่อสมาชิกในองค์กร]
    B --> C{ต้องการ Promote หรือ Demote?}
    C -- Promote --> D[เลือก Member ที่ต้องการเลื่อนตำแหน่ง]
    D --> E{คนนี้เป็น Org Admin อยู่แล้ว?}
    E -- ใช่ --> F["แสดง Error 'เป็น Org Admin อยู่แล้ว'"]
    F --> End1([End])
    E -- ไม่ใช่ --> G["อัปเดต org_role = admin"]
    G --> H["แสดงข้อความ 'เลื่อนตำแหน่งสำเร็จ'"]
    H --> End2([End])
    C -- Demote --> I[เลือก Org Admin ที่ต้องการลดตำแหน่ง]
    I --> J{คนนี้เป็น Org Admin คนสุดท้าย?}
    J -- ใช่ --> K["แสดง Error 'ต้องมี Org Admin อย่างน้อย 1 คน'"]
    K --> End3([End])
    J -- ไม่ใช่ --> L["อัปเดต org_role = member"]
    L --> M["แสดงข้อความ 'ลดตำแหน่งสำเร็จ'"]
    M --> End4([End])
```

---

## Flow 8: อัปโหลดเอกสาร (Upload Document / Knowledge Base)

> **หมายเหตุ**: เฉพาะ Org Admin เท่านั้นที่สามารถอัปโหลด/ลบเอกสารได้
> สมาชิกทั่วไป (Member) สามารถดูรายการเอกสารได้ แต่อัปโหลด/ลบไม่ได้

```mermaid
flowchart TD
    Start([Start]) --> A[Org Admin เข้าหน้า Knowledge Base]
    A --> B[กดปุ่ม อัปโหลดเอกสาร]
    B --> C[เลือกไฟล์ PDF]
    C --> D{ไฟล์เป็น PDF?}
    D -- ไม่ใช่ --> E["แสดง Error 'รองรับเฉพาะไฟล์ PDF'"]
    E --> C
    D -- ใช่ --> F{ขนาดไฟล์ไม่เกิน 50MB?}
    F -- ไม่ใช่ --> G["แสดง Error 'ไฟล์ใหญ่เกินไป'"]
    G --> C
    F -- ใช่ --> H[ดึงข้อความออกจาก PDF ด้วย PyMuPDF]
    H --> I{มีข้อความให้ดึงได้?}
    I -- ไม่ใช่ --> J["แสดง Error 'ไฟล์ไม่มีข้อความ'"]
    J --> End1([End])
    I -- ใช่ --> K[ตัดข้อความเป็น Parent-Child Chunks]
    K --> L["สร้าง Embedding ด้วย BAAI/bge-m3"]
    L --> M[บันทึก Document + Chunks + Embeddings ลง Database]
    M --> N{บันทึกสำเร็จ?}
    N -- ไม่ใช่ --> O[แสดง Error]
    O --> End2([End])
    N -- ใช่ --> P["แสดงข้อความ 'อัปโหลดสำเร็จ' + จำนวน Chunks"]
    P --> End3([End])
```

---

## Flow 9: สร้าง / แก้ไข Bot (Bot Management)

> **หมายเหตุ**: เฉพาะ Org Admin เท่านั้นที่สามารถสร้าง/แก้ไข/ลบ Bot ได้
> Bot 1 ตัวสามารถให้บริการได้ 3 ช่องทาง:
> 1. 🖥️ **Web Chat** — หน้าแชทใน Dashboard (ตั้งค่าที่ Bot)
> 2. 🌐 **Web Widget** — ฝังในเว็บไซต์ลูกค้า (ใช้ค่าเดียวกับ Web Chat)
> 3. 💬 **LINE OA** — เชื่อมกับ LINE Official Account (ตั้งค่าที่หน้า Integration ระดับ Org)

```mermaid
flowchart TD
    Start([Start]) --> A[Org Admin เข้าหน้า Bots]
    A --> B[กดปุ่ม สร้าง Bot ใหม่]
    B --> C[กรอกชื่อ Bot]
    C --> D{ชื่อ Bot ไม่ว่างเปล่า?}
    D -- ไม่ใช่ --> E["แสดง Error 'กรุณาระบุชื่อ Bot'"]
    E --> C
    D -- ใช่ --> F[กรอก System Prompt หรือใช้ค่า Default]
    F --> G[ตั้งค่าช่องทาง: เปิด/ปิด Web Chat + Widget]
    G --> H[กดปุ่ม บันทึก]
    H --> I{สร้างสำเร็จ?}
    I -- ไม่ใช่ --> J[แสดง Error]
    J --> End1([End])
    I -- ใช่ --> K[แสดง Bot ใหม่ในรายการ]
    K --> L{ต้องการเชื่อม LINE OA?}
    L -- ใช่ --> M["ไปหน้า Integration ตั้งค่า LINE credentials ระดับ Org"]
    M --> N[ระบบจะ route ข้อความจาก LINE มายัง Bot ตัวนี้]
    N --> O
    L -- ไม่ใช่ --> O["ขั้นตอนถัดไป: ผูกเอกสารกับ Bot"]
    O --> P[ไปหน้า Knowledge Base เลือก Bot ที่จะผูก]
    P --> End2([End])
```

---

## Flow 10: สนทนากับ Bot (Web Chat)

> **หมายเหตุ**: ทุก Role สามารถใช้ Web Chat ได้ (ต้องเป็นสมาชิกขององค์กร)
> Bot ต้องเปิด Web Chat (is_web_enabled = true) ถึงจะใช้งานผ่านเว็บได้

```mermaid
flowchart TD
    Start([Start]) --> A[User เข้าหน้า Web Chat]
    A --> B{มี Bot ที่เปิด Web Chat อยู่?}
    B -- ไม่ใช่ --> C["แสดงข้อความ 'ไม่มี Bot ที่พร้อมใช้งาน'"]
    C --> End1([End])
    B -- ใช่ --> D[เลือก Bot ที่ต้องการสนทนา]
    D --> E[พิมพ์คำถาม]
    E --> F[กดส่ง หรือกด Enter]
    F --> G[ระบบสร้าง Embedding จากคำถาม]
    G --> H[ค้นหาเอกสารที่เกี่ยวข้อง ด้วย Vector Search]
    H --> I{พบเอกสารที่เกี่ยวข้อง?}
    I -- ไม่ใช่ --> J["Bot ตอบว่า 'ไม่พบข้อมูลที่เกี่ยวข้อง'"]
    J --> K
    I -- ใช่ --> L[Rerank ผลลัพธ์เพื่อจัดลำดับความเกี่ยวข้อง]
    L --> M[สร้างคำตอบด้วย LLM พร้อมอ้างอิงเอกสาร]
    M --> N["Stream คำตอบแบบ Real-time (SSE)"]
    N --> K[แสดงคำตอบ + แหล่งอ้างอิง ในหน้าแชท]
    K --> O[บันทึกข้อความลง chat_sessions / chat_messages]
    O --> P{ต้องการถามเพิ่ม?}
    P -- ใช่ --> E
    P -- ไม่ใช่ --> End2([End])
```

---

## Flow 11: ขอพูดคุยกับเจ้าหน้าที่ (Human Handoff Request)

> **หมายเหตุ**: ผู้ใช้สามารถกดขอพูดคุยกับเจ้าหน้าที่ (Org Admin) ได้ระหว่างแชทกับ Bot
> เมื่อขอแล้ว Bot จะหยุดตอบทันที — รอจนกว่า Org Admin จะเข้ามาดูแลใน Inbox
> ผู้ใช้สามารถยกเลิกคำขอได้เอง ถ้ายังไม่มีเจ้าหน้าที่ตอบกลับ

```mermaid
flowchart TD
    Start([Start]) --> A["User กำลังแชทกับ Bot (status = active)"]
    A --> B["กดปุ่ม 'ขอพูดคุยกับเจ้าหน้าที่'"]
    B --> C["อัปเดต session status = human_takeover"]
    C --> D["บันทึกข้อความระบบ: 'ผู้ใช้ขอพูดคุยกับเจ้าหน้าที่'"]
    D --> E["แสดงข้อความ 'กำลังรอเจ้าหน้าที่...'"]
    E --> F{ต้องการยกเลิกคำขอ?}
    F -- ไม่ใช่ --> G[รอ Org Admin ตอบกลับใน Inbox]
    G --> H["Org Admin ตอบกลับ → ดู Flow 12"]
    H --> End1([End])
    F -- ใช่ --> I{session ยังเป็น human_takeover อยู่?}
    I -- ไม่ใช่ --> J["แสดง Error 'ยกเลิกไม่ได้ เจ้าหน้าที่ตอบแล้ว'"]
    J --> End2([End])
    I -- ใช่ --> K["อัปเดต session status = active"]
    K --> L["บันทึกข้อความระบบ: 'ผู้ใช้ยกเลิกคำขอ'"]
    L --> M["Bot กลับมาตอบตามปกติ"]
    M --> End3([End])
```

**วงจรสถานะ Session:**

```mermaid
stateDiagram-v2
    [*] --> active : สร้าง Session ใหม่
    active --> human_takeover : User กดขอเจ้าหน้าที่
    active --> human_takeover : Admin ตอบข้อความเข้ามา
    human_takeover --> active : User กดยกเลิกคำขอ
    human_takeover --> active : Admin กด Resume Bot
    human_takeover --> helped : Admin กด Mark as Helped
    helped --> resolved : Admin กด Resolve
    active --> resolved : Admin กด Resolve
    resolved --> [*]
```

---

## Flow 12: จัดการ Inbox (Admin Inbox Management)

> **หมายเหตุ**: เฉพาะ Org Admin เท่านั้นที่ดูแล Inbox ได้
> Platform Support/Admin ไม่มีสิทธิ์ bypass — ต้องเป็นสมาชิกที่มี role = admin ขององค์กรนั้น
> Inbox แสดง Session จากทุกช่องทาง (Web Chat, Web Widget, LINE OA)

```mermaid
flowchart TD
    Start([Start]) --> A[Org Admin เข้าหน้า Inbox]
    A --> B[ดูรายการ Chat Sessions ทั้งหมดขององค์กร]
    B --> C[เลือก Session ที่ต้องการดูแล]
    C --> D[อ่านประวัติข้อความทั้งหมดใน Session]
    D --> E{ต้องการตอบกลับ?}
    E -- ใช่ --> F[พิมพ์ข้อความตอบกลับ]
    F --> G[กดส่ง]
    G --> H{Session มาจากช่องทางไหน?}
    H -- Web Chat / Widget --> I[บันทึกข้อความลง DB]
    I --> J[ผู้ใช้เห็นข้อความในหน้าแชท]
    H -- LINE --> K[บันทึกข้อความลง DB]
    K --> L["Push ข้อความไปยัง LINE ผ่าน LINE Push API"]
    L --> M[ผู้ใช้เห็นข้อความใน LINE App]
    J --> N
    M --> N{ต้องการเปลี่ยนสถานะ Session?}
    E -- ไม่ใช่ --> N
    N -- ไม่ใช่ --> End1([End])
    N -- ใช่ --> O{เปลี่ยนเป็นสถานะอะไร?}
    O -- active --> P["คืน Bot กลับมาตอบ (Resume Bot)"]
    P --> End2([End])
    O -- helped --> Q["ทำเครื่องหมาย 'ช่วยเหลือแล้ว'"]
    Q --> End3([End])
    O -- resolved --> R["ปิด Session (จบการสนทนา)"]
    R --> End4([End])
```

---

## Flow 13: จัดการโปรไฟล์ + ออกจากองค์กร (Profile & Leave Org)

> **หมายเหตุ**: หน้า Profile ประกอบด้วย 3 ส่วน:
> - **A.** แก้ไขข้อมูลส่วนตัว (ชื่อ-สกุล, รูปโปรไฟล์)
> - **B.** รายการองค์กรที่เป็นสมาชิก + ปุ่มออกจากองค์กร
> - **C.** คำเชิญที่รอดำเนินการ (ซ้ำกับ Flow 7 — ไม่วาดซ้ำ)

### Flow 13A: แก้ไขโปรไฟล์ + อัปโหลดรูป

```mermaid
flowchart TD
    Start([Start]) --> A[User เข้าหน้า Profile]
    A --> B{ต้องการแก้ไขอะไร?}
    B -- แก้ชื่อ-สกุล --> C[กดปุ่ม แก้ไข]
    C --> D[กรอกชื่อ-สกุลใหม่]
    D --> E{ชื่อไม่ว่างเปล่า?}
    E -- ไม่ใช่ --> F["แสดง Error 'กรุณาระบุชื่อ'"]
    F --> D
    E -- ใช่ --> G[กดบันทึก]
    G --> H{บันทึกสำเร็จ?}
    H -- ไม่ใช่ --> I[แสดง Error]
    I --> End1([End])
    H -- ใช่ --> J["แสดงข้อความ 'บันทึกสำเร็จ'"]
    J --> End2([End])
    B -- เปลี่ยนรูปโปรไฟล์ --> K[กดที่รูป Avatar]
    K --> L[เลือกไฟล์รูปภาพ]
    L --> M{ไฟล์เป็นรูปภาพ?}
    M -- ไม่ใช่ --> N["แสดง Error 'รองรับเฉพาะไฟล์รูปภาพ'"]
    N --> L
    M -- ใช่ --> O{ขนาดไม่เกิน 2MB?}
    O -- ไม่ใช่ --> P["แสดง Error 'ไฟล์ใหญ่เกินไป'"]
    P --> L
    O -- ใช่ --> Q[อัปโหลดไปยัง Supabase Storage]
    Q --> R[บันทึก URL ลงฐานข้อมูล]
    R --> S["แสดงรูปใหม่ทันที"]
    S --> End3([End])
```

### Flow 13B: ออกจากองค์กร (Leave Organization)

```mermaid
flowchart TD
    Start([Start]) --> A[User เข้าหน้า Profile]
    A --> B[ดูรายการองค์กรที่เป็นสมาชิก]
    B --> C["กดปุ่ม 'ออกจากองค์กร' ของ Org ที่ต้องการ"]
    C --> D["ยืนยันการออก? (Confirm Dialog)"]
    D -- ยกเลิก --> End1([End])
    D -- ยืนยัน --> E{User เป็น Org Admin คนสุดท้าย?}
    E -- ใช่ --> F["แสดง Error: LAST_ORG_ADMIN"]
    F --> G["แสดง Modal แนะนำ: 'ไปหน้า Danger Zone เพื่อ Promote คนอื่นก่อน'"]
    G --> H{กด 'ไปหน้า Danger Zone'?}
    H -- ใช่ --> I["นำทางไปหน้า Danger Zone ขององค์กรนั้น"]
    I --> End2([End])
    H -- ไม่ใช่ --> End3([End])
    E -- ไม่ใช่ --> J[ลบ User ออกจาก org_members]
    J --> K{Org นี้เป็น Active Org อยู่?}
    K -- ใช่ --> L["เคลียร์ organization_id ออกจาก user_profiles"]
    L --> M
    K -- ไม่ใช่ --> M["แสดงข้อความ 'ออกจากองค์กรสำเร็จ'"]
    M --> N[รีเฟรชรายการองค์กร]
    N --> End4([End])
```

---

## Flow 14: ลบองค์กร — Danger Zone (Organization Deletion)

> **หมายเหตุ**: การลบองค์กรใช้ระบบ **2 ขั้นตอน (Two-Step Approval)**:
> 1. **Org Admin** กดขอลบ → สถานะเปลี่ยนเป็น `pending_deletion`
> 2. **Platform Support/Admin** ยืนยันการลบ → ลบถาวร
>
> ข้อยกเว้น: องค์กรหลักของระบบ (slug = "sundae") ไม่สามารถลบได้

```mermaid
flowchart TD
    Start([Start]) --> A[Org Admin เข้าหน้า Danger Zone]
    A --> B{เป็นองค์กรหลัก sundae?}
    B -- ใช่ --> C["แสดงข้อความ 'องค์กรหลักไม่สามารถลบได้'"]
    C --> End1([End])
    B -- ไม่ใช่ --> D{สถานะปัจจุบันขององค์กร?}
    D -- active --> E["Org Admin กดปุ่ม 'ขอลบองค์กร'"]
    E --> F["ยืนยัน? (Confirm Dialog)"]
    F -- ยกเลิก --> End2([End])
    F -- ยืนยัน --> G["อัปเดต status = pending_deletion"]
    G --> H["แสดงข้อความ 'ส่งคำขอลบแล้ว รอ Support/Admin ยืนยัน'"]
    H --> End3([End])
    D -- pending_deletion --> I{ผู้ใช้เป็น Role อะไร?}
    I -- Org Admin --> J["กดปุ่ม 'ยกเลิกคำขอลบ'"]
    J --> K["อัปเดต status = active"]
    K --> L["แสดงข้อความ 'ยกเลิกคำขอลบสำเร็จ'"]
    L --> End4([End])
    I -- Platform Support/Admin --> M{ต้องการทำอะไร?}
    M -- ยืนยันลบ --> N["กดปุ่ม 'ยืนยันการลบถาวร'"]
    N --> O["ยืนยัน? (Confirm Dialog)"]
    O -- ยกเลิก --> End5([End])
    O -- ยืนยัน --> P["ลบองค์กร + ข้อมูลทั้งหมดถาวร"]
    P --> Q["นำทางไปหน้าสร้างองค์กรใหม่"]
    Q --> End6([End])
    M -- ยกเลิกคำขอ --> J
```

**วงจรสถานะองค์กร:**

```mermaid
stateDiagram-v2
    [*] --> active : สร้างองค์กรใหม่
    active --> pending_deletion : Org Admin ขอลบ
    pending_deletion --> active : Org Admin / Support ยกเลิกคำขอ
    pending_deletion --> deleted : Support/Admin ยืนยันลบ
    deleted --> [*]
```

---

## Flow 15: Web Widget (ฝัง Bot บนเว็บไซต์ภายนอก)

> **หมายเหตุ**: Web Widget เป็น API สาธารณะ ไม่ต้อง Login
> ลูกค้าขององค์กรสามารถแชทกับ Bot ได้เลยโดยผ่าน Widget ที่ฝังบนเว็บไซต์
> Bot ต้องเปิด `is_web_enabled = true` ถึงจะใช้ Widget ได้
>
> วิธีฝัง: ก๊อปโค้ด `<script>` ไปแปะในเว็บไซต์ แก้ `data-bot-id` และ `data-server`

```mermaid
flowchart TD
    Start([Start]) --> A[ผู้เยี่ยมชมเปิดเว็บไซต์ที่ฝัง Widget]
    A --> B["เห็นปุ่มแชท (FAB) มุมขวาล่าง"]
    B --> C[กดเปิดหน้าต่างแชท]
    C --> D{มี Session เก่าใน localStorage?}
    D -- ไม่ใช่ --> E["สร้าง Session ใหม่ (Anonymous)"]
    E --> F
    D -- ใช่ --> F[โหลดประวัติแชทเก่า]
    
    F --> Interaction{ผู้ใช้ทำอะไร?}
    
    %% Path A: ส่งคำถาม
    Interaction -- "พิมพ์คำถาม + กดส่ง" --> G{Session อยู่ในสถานะ human_takeover?}
    G -- ใช่ --> H["แสดงข้อความ 'กำลังรอเจ้าหน้าที่ตอบกลับ' (ไม่ยิง AI)"]
    H --> PollState[เริ่ม Polling ข้อความใหม่จากแอดมิน]
    PollState --> Interaction
    
    G -- ไม่ใช่ --> I[ระบบสร้าง Embedding + Vector Search]
    I --> J{พบเอกสารที่เกี่ยวข้อง?}
    J -- ไม่ใช่ --> K["Bot ตอบว่า 'ไม่พบข้อมูลที่เกี่ยวข้อง'"]
    K --> L
    J -- ใช่ --> M[Rerank + สร้างคำตอบด้วย LLM]
    M --> N["Stream คำตอบแบบ Real-time (SSE)"]
    N --> L[แสดงคำตอบในหน้าต่าง Widget]
    L --> O[บันทึกข้อความลง Database]
    O --> Interaction
    
    %% Path B: ขอคุยกับเจ้าหน้าที่ (Handoff)
    Interaction -- "กดปุ่ม 'ขอพูดคุยกับเจ้าหน้าที่'" --> P[เรียก API /api/widget/request-human]
    P --> Q[อัปเดต session status = human_takeover\nบันทึกข้อความระบบ]
    Q --> R["แสดงข้อความ 'กำลังเชื่อมต่อ Admin...' ใน Widget"]
    R --> PollState
```

**ความแตกต่างระหว่าง Web Chat vs Web Widget:**

| | Web Chat (Flow 10) | Web Widget (Flow 15) |
|---|---|---|
| **ใช้ที่ไหน** | หน้า Dashboard ของ SUNDAE | ฝังบนเว็บไซต์ภายนอกของลูกค้า |
| **ต้อง Login** | ✅ ต้องเป็นสมาชิก Org | ❌ ไม่ต้อง (สาธารณะ) |
| **ระบุผู้ใช้** | User ID จาก JWT | Anonymous (widget_xxxxx) |
| **แสดงผล** | หน้าเต็ม | ป๊อปอัพมุมขวาล่าง |
| **Streaming** | ✅ SSE Real-time | ✅ SSE Real-time |
| **Session** | เก็บใน localStorage + ผูกกับ User | เก็บใน localStorage (Anonymous) |
