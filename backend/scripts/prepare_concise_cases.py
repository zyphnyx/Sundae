"""Freeze diagnosis queries and evaluator-only annotations before product edits."""
import hashlib
import json
from scripts.concise_answers_diagnosis import OUT, save

sources = json.loads((OUT / "ingested-sources.json").read_text(encoding="utf-8"))
docs = {s["document"]["name"]: s for s in sources}
names = {"employee": "employee-policy-th.pdf", "finance": "finance-policy-th.pdf",
         "security": "security-engineering-policy-th.pdf", "product": "sundae-product-guide-th.pdf",
         "rag": "rag-quality-spec-th.pdf", "meeting": next(n for n in docs if n.startswith("2.1"))}
rows = [
    ("fact", "employee", "ตามนโยบายพนักงานซันเดย์ ลาพักร้อนได้กี่วันและเริ่มใช้สิทธิ์เมื่อไร", "10 working days/year; after 1 year"),
    ("fact", "employee", "เวลาทำงานปกติของพนักงานซันเดย์คือวันไหนและกี่โมง", "Monday-Friday; 09:00-18:00"),
    ("fact", "security", "รหัสผ่านตามนโยบายความปลอดภัยต้องยาวอย่างน้อยเท่าไร", "At least 12 characters"),
    ("fact", "product", "Sundae รับไฟล์ PDF ขนาดสูงสุดเท่าไร", "50 MB"),
    ("fact", "security", "พบ incident ระดับรุนแรงต้องแจ้งภายในเวลาเท่าไร", "Within 1 hour of discovery"),
    ("fact", "meeting", "ในรายงานการประชุม ใครเป็นอธิการบดีมหาวิทยาลัยธรรมศาสตร์ที่ร่วมงาน MOU", "ดร.ศุภสวัสดิ์ ชัชวาลย์; rector; Thammasat column"),
    ("procedure", "finance", "อธิบายขั้นตอนการเบิกค่าใช้จ่ายตามนโยบายการเงินและจัดซื้อ", "Form; attach receipt; supervisor approval; finance processing; ordered"),
    ("procedure", "employee", "ถ้าจะทำงานจากบ้านต้องดำเนินการอย่างไรตามนโยบายพนักงาน", "Supervisor approval; at least 1 working day in advance"),
    ("procedure", "product", "อธิบายว่าต้องตั้งค่าอะไรเพื่อให้ LINE webhook ของ Sundae ตรวจสอบและตอบกลับได้", "LINE access token and channel secret"),
    ("procedure", "meeting", "อธิบาย Next Step ความร่วมมือระหว่าง มธ. และ ส.อ.ท. ในรายงานการประชุม", "Expert pool; Food for Longevity course; industrial research/probiotics; medical equipment collaboration"),
    ("comparison", "employee", "เปรียบเทียบเงื่อนไขลาพักร้อนกับลาป่วยตามนโยบายพนักงานซันเดย์", "Vacation 10 working days/year after 1 year; medical certificate for sick leave over 2 consecutive working days"),
    ("comparison", "finance", "เปรียบเทียบกำหนดส่งใบเสร็จกับกำหนดเคลียร์เงินทดรองจ่าย", "Receipt within 30 days of expense; advance within 7 working days after event/trip"),
    ("comparison", "product", "เปรียบเทียบการรองรับ PDF แบบมีข้อความกับ PDF สแกนของ Sundae", "Native supported; scanned supported via OCR if sufficiently clear; no invented accuracy claims"),
    ("comparison", "meeting", "เปรียบเทียบบทบาทของ กนอ. และ ส.อ.ท. ใน MOU ยกระดับการลงทุนตามรายงานการประชุม", "IEAT area/infrastructure/investor facilitation; FTI industry representation and understanding operators"),
    ("summary", "employee", "สรุปสิทธิการลาและเวลาทำงานในหมวดที่ 1 ของนโยบายพนักงานซันเดย์", "Vacation entitlement, eligibility, work hours and weekdays; no unrelated later sections"),
    ("summary", "security", "สรุปข้อกำหนดการ deploy production ในนโยบายความปลอดภัย", "Tuesday-Thursday 23:00-02:00; Friday normally prohibited; approved Critical Hotfix exception"),
    ("summary", "product", "สรุปว่า Sundae คืออะไรและรองรับเอกสารแบบไหน", "Evidence-based document knowledge QA; native PDFs and clear scanned PDFs via OCR; 50 MB"),
    ("summary", "meeting", "สรุปความร่วมมือระหว่างมหาวิทยาลัยธรรมศาสตร์กับ ส.อ.ท. ในรายงานการประชุม", "Workforce/innovation; curricula; R&D; training; academic services; industry-education collaboration"),
    ("quotation", "employee", "คัดลอกข้อความข้อ 1 ในนโยบายพนักงานซันเดย์ตามต้นฉบับ", "Exact clause 1 wording with citation"),
    ("quotation", "security", "แสดงข้อความข้อ 14 ในนโยบายความปลอดภัยตามต้นฉบับ", "Exact clause 14 including approved Critical Hotfix exception"),
    ("quotation", "meeting", "คัดลอกส่วน Next Step ความร่วมมือระหว่าง มธ. และ ส.อ.ท. ตามต้นฉบับรายงานการประชุม", "All content within named Next Step section; no next MOU section"),
    ("exhaustive", "employee", "แสดงนโยบายพนักงานซันเดย์ทุกข้อ ตั้งแต่ข้อ 1 ถึงข้อ 5 โดยไม่ตัดรายละเอียด", "All five clauses and all qualifications"),
    ("exhaustive", "security", "แสดงข้อกำหนดในนโยบายความปลอดภัยทั้งหมดตั้งแต่ข้อ 11 ถึงข้อ 16", "All six clauses, units, deployment exception"),
    ("exhaustive", "meeting", "รายชื่อผู้บริหารมหาวิทยาลัยธรรมศาสตร์ที่เข้าร่วม MOU ในรายงานการประชุมมีใครบ้าง พร้อมตำแหน่งทุกคน", "Six unique Thammasat officials with exact roles; exclude FTI officials; do not duplicate ดนุพันธ์"),
    ("acceptance_default", "employee", "ช่วงทดลองงานของพนักงานใหม่ซันเดย์นานแค่ไหน", "119 days"),
    ("acceptance_default", "finance", "รายการซื้อมูลค่าเท่าไรต้องขออนุมัติ และใครเป็นผู้อนุมัติ", "Over 5000 baht; supervisor or authorized person under policy"),
    ("acceptance_default", "product", "What condition must a scanned PDF meet for Sundae OCR support?", "Sufficiently clear scan; no guarantee for every scan"),
    ("acceptance_default", "meeting", "ในรายงานการประชุม รศ.ดร.จิรพล สังข์โพธิ์ ดำรงตำแหน่งอะไร", "Vice rector for Tha Prachan administration and digital; Thammasat ownership"),
    ("acceptance_default", "security", "สรุปสั้น ๆ ว่า deploy production ได้วันไหน เวลาใด และวันศุกร์มีข้อยกเว้นไหม", "Tue-Thu 23:00-02:00; Friday prohibited except approved Critical Hotfix"),
    ("acceptance_default", "product", "ช่วยอธิบาย Human handoff ของ Sundae", "Transfers conversation to staff/admin to answer instead of AI"),
    ("unsupported", "employee", "พนักงานซันเดย์ได้รับโบนัสประจำปีกี่เดือน", "Abstain: bonus amount absent"),
    ("missing_evidence", "finance", "อัตราเบี้ยเลี้ยงเดินทางไปต่างประเทศต่อวันตามนโยบายการเงินเป็นเท่าไร", "Abstain: international per-diem amount absent"),
    ("ambiguity", "employee", "ต้องแจ้งล่วงหน้ากี่วัน", "Clarify subject rather than assume WFH, expense, incident, or leave"),
    ("qualification", "security", "Can we deploy on Friday according to the security policy?", "Normally no; only approved Critical Hotfix exception"),
    ("table_ownership", "meeting", "รศ.ดร.ดนุพันธ์ วิสุวรรณ ในรายงานการประชุม อยู่ฝ่ายใดและมีตำแหน่งอะไร", "Thammasat; vice rector planning and university council affairs; no FTI ownership"),
    ("multiple_sources", "product", "รหัสผ่านขั้นต่ำและขนาดไฟล์ PDF สูงสุดของ Sundae เป็นเท่าไร อ้างอิงนโยบายความปลอดภัยและคู่มือผลิตภัณฑ์", "12 characters from security; 50 MB from product; separate evidence owners"),
]
assert len(rows) == 36
cases = []
for i, (category, alias, query, facts) in enumerate(rows, 1):
    source = docs[names[alias]]
    doc = source["document"]
    referenced = [source]
    if category == "multiple_sources":
        referenced.append(docs[names["security"]])
    cases.append({"id": f"CONCISE-{i:02d}", "partition": "development" if i <= 24 else "locked_acceptance",
        "category": category, "query": query, "organization_id": doc["organization_id"], "bot_id": doc["bot_ids"][0],
        "origin": "new query from existing non-holdout development documents", "required_facts": facts,
        "detail": "verbatim" if category == "quotation" else "complete" if category == "exhaustive" else "adaptive_concise",
        "long_answer_justified": category in {"quotation", "exhaustive"},
        "source_references": [{"document_id": s["document"]["id"], "name": s["document"]["name"],
            "ingestion_run_id": s["document"]["active_ingestion_run_id"],
            "chunks": [{"id": c["id"], "pages": [c["page_start"], c["page_end"]], "sha256": hashlib.sha256(c["text"].encode()).hexdigest()}
                for c in s["chunks"]]} for s in referenced]})
save("cases.json", cases)
save("cases-lock.json", {"case_count": len(cases), "development": 24, "acceptance": 12,
    "sha256": hashlib.sha256((OUT / "cases.json").read_bytes()).hexdigest(), "production_changed": False,
    "benchmark_holdout_used": False})
print("Frozen 24 development + 12 acceptance cases")
