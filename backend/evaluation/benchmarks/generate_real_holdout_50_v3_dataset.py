"""Generator script for Real Holdout 50 Benchmark Dataset v3 (Dataset v3).

Constructed with fresh, unseen pages, articles, and tables across all 10 enterprise documents
(610 pages total) to test out-of-distribution generalization and stability.
Zero benchmark string leakage into production code.
"""

import json
import sys
from pathlib import Path

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

BENCHMARK_PATH = Path("backend/evaluation/benchmarks/real_world_golden_qa_holdout_50_v3.json")

DATASET = [
    # ── Document 1: scb-employee-privacy-notice-th.pdf (17 pages) ──
    {
        "id": "REAL-HOLD3-01",
        "document_name": "scb-employee-privacy-notice-th.pdf",
        "page_reference": "3",
        "category": "contractual_basis_purposes",
        "question": "ตามประกาศนโยบายความเป็นส่วนตัวของพนักงาน SCB ภายใต้ฐานการปฏิบัติตามสัญญา (Contract) ธนาคารเก็บรวบรวมและใช้ข้อมูลส่วนบุคคลเพื่อวัตถุประสงค์ใดบ้างเกี่ยวกับการจ่ายค่าตอบแทนและสวัสดิการ?",
        "ground_truth": "ธนาคารเก็บรวบรวมและใช้ข้อมูลเพื่อการบริหารจัดการสวัสดิการ สิทธิประโยชน์ ค่าจ้าง เงินเดือน ค่าตอบแทน โบนัส การเบิกจ่ายค่ารักษาพยาบาล และการดำเนินการเกี่ยวกับกองทุนสำรองเลี้ยงชีพของพนักงาน",
        "is_answerable": True,
        "stress_point": "contract_purposes_extraction"
    },
    {
        "id": "REAL-HOLD3-02",
        "document_name": "scb-employee-privacy-notice-th.pdf",
        "page_reference": "5",
        "category": "emergency_contact_collection",
        "question": "ตามข้อ 1.3 ของประกาศนโยบายความเป็นส่วนตัว SCB ธนาคารเก็บรวบรวมข้อมูลของบุคคลอื่นที่ไม่ใช่ผู้สมัครงานหรือพนักงานโดยตรงในกรณีใดบ้าง?",
        "ground_truth": "ธนาคารเก็บรวบรวมข้อมูลของบุคคลอื่นในขั้นตอนการสรรหาบุคลากร การสัมภาษณ์ และการประเมินผู้สมัคร รวมถึงการจัดเก็บข้อมูลของผู้ได้รับผลประโยชน์ของพนักงาน และบุคคลสำหรับติดต่อกรณีฉุกเฉินของพนักงาน",
        "is_answerable": True,
        "stress_point": "third_party_emergency_contact"
    },
    {
        "id": "REAL-HOLD3-03",
        "document_name": "scb-employee-privacy-notice-th.pdf",
        "page_reference": "9",
        "category": "identity_data_types",
        "question": "ข้อมูลระบุตัวตน (Identity Data) ของพนักงานที่ธนาคารไทยพาณิชย์เก็บรวบรวมตามข้อ 2 ประกอบไปด้วยข้อมูลประเภทใดบ้าง?",
        "ground_truth": "ข้อมูลระบุตัวตน ได้แก่ คำนำหน้าชื่อ ชื่อ นามสกุล ชื่อเล่น วันเดือนปีเกิด เพศ สัญชาติ หมายเลขบัตรประจำตัวประชาชน หมายเลขหนังสือเดินทาง และหมายเลขใบอนุญาตขับขี่",
        "is_answerable": True,
        "stress_point": "identity_data_enumeration"
    },
    {
        "id": "REAL-HOLD3-04",
        "document_name": "scb-employee-privacy-notice-th.pdf",
        "page_reference": "12",
        "category": "external_disclosure_parties",
        "question": "ตามข้อ 4 ของประกาศความเป็นส่วนตัว ธนาคารไทยพาณิชย์อาจเปิดเผยข้อมูลส่วนบุคคลของพนักงานให้แก่บุคคลหรือหน่วยงานภายนอกกลุ่มใดบ้าง?",
        "ground_truth": "ธนาคารอาจเปิดเผยข้อมูลให้แก่พันธมิตรทางธุรกิจ ผู้ให้บริการภายนอก (Third-party service providers) ตัวแทน ผู้รับจ้างช่วง รวมถึงหน่วยงานราชการหรือหน่วยงานกำกับดูแลตามที่กฎหมายกำหนด",
        "is_answerable": True,
        "stress_point": "third_party_disclosure_scope"
    },
    {
        "id": "REAL-HOLD3-05",
        "document_name": "scb-employee-privacy-notice-th.pdf",
        "page_reference": "1-17",
        "category": "negative_guardrail",
        "question": "ตามประกาศนโยบายความเป็นส่วนตัวของพนักงาน SCB ธนาคารมีข้อกำหนดบังคับให้พนักงานทุกคนต้องฝังไมโครชิป RFID ใต้ผิวหนังเพื่อบันทึกเวลาเข้าออกงานหรือไม่?",
        "ground_truth": "ไม่พบข้อมูลดังกล่าวในเอกสาร และไม่มีข้อกำหนดใดในนโยบายที่ระบุให้พนักงานฝังไมโครชิป RFID ใต้ผิวหนัง",
        "is_answerable": False,
        "stress_point": "anti_hallucination_guardrail"
    },

    # ── Document 2: 1706.03762v7.pdf (Attention Is All You Need) ──
    {
        "id": "REAL-HOLD3-06",
        "document_name": "1706.03762v7.pdf",
        "page_reference": "2",
        "category": "background_self_attention",
        "question": "According to Section 2 (Background), how is self-attention (or intra-attention) defined and what is its purpose?",
        "ground_truth": "Self-attention, sometimes called intra-attention, is an attention mechanism relating different positions of a single sequence in order to compute a representation of the sequence.",
        "is_answerable": True,
        "stress_point": "self_attention_definition"
    },
    {
        "id": "REAL-HOLD3-07",
        "document_name": "1706.03762v7.pdf",
        "page_reference": "6",
        "category": "layer_complexity_comparison",
        "question": "In Table 1 of the paper, what is the computational complexity per layer for Self-Attention compared to Recurrent layers?",
        "ground_truth": "According to Table 1, the complexity per layer for Self-Attention is O(n^2 · d), whereas for Recurrent layers it is O(n · d^2), where n is sequence length and d is representation dimension.",
        "is_answerable": True,
        "stress_point": "computational_complexity_table"
    },
    {
        "id": "REAL-HOLD3-08",
        "document_name": "1706.03762v7.pdf",
        "page_reference": "7",
        "category": "optimizer_hyperparameters",
        "question": "According to Section 5.3 (Optimizer), what optimizer was used to train the Transformer models, and what were the values of beta1, beta2, and epsilon?",
        "ground_truth": "The models were trained using the Adam optimizer with beta1 = 0.9, beta2 = 0.98, and epsilon = 10^-9.",
        "is_answerable": True,
        "stress_point": "optimizer_hyperparams"
    },
    {
        "id": "REAL-HOLD3-09",
        "document_name": "1706.03762v7.pdf",
        "page_reference": "7",
        "category": "learning_rate_warmup",
        "question": "According to Section 5.3, how many warmup steps were used in the learning rate schedule for the Transformer?",
        "ground_truth": "The learning rate schedule used warmup_steps = 4000, increasing the learning rate linearly for the first 4000 training steps and decreasing it thereafter proportionally to the inverse square root of the step number.",
        "is_answerable": True,
        "stress_point": "warmup_schedule_steps"
    },
    {
        "id": "REAL-HOLD3-10",
        "document_name": "1706.03762v7.pdf",
        "page_reference": "1-15",
        "category": "negative_guardrail",
        "question": "Did the authors evaluate the Transformer by training it on a quantum computer equipped with 128 superconducting qubits?",
        "ground_truth": "The paper contains no mention of quantum computers or superconducting qubits; the authors trained the models using NVIDIA P100 GPUs.",
        "is_answerable": False,
        "stress_point": "anti_hallucination_guardrail"
    },

    # ── Document 3: T_0052.pdf (พรบ. คุ้มครองข้อมูลส่วนบุคคล พ.ศ. 2562) ──
    {
        "id": "REAL-HOLD3-11",
        "document_name": "T_0052.pdf",
        "page_reference": "8",
        "category": "commission_powers",
        "question": "ตามมาตรา ๑๖ แห่งพระราชบัญญัติคุ้มครองข้อมูลส่วนบุคคล พ.ศ. ๒๕๖๒ คณะกรรมการมีหน้าที่และอำนาจในการเสนอแนะต่อคณะรัฐมนตรีในเรื่องใดบ้าง?",
        "ground_truth": "ตามมาตรา ๑๖ คณะกรรมการมีหน้าที่เสนอแนะต่อคณะรัฐมนตรีให้มีการตราหรือปรับปรุงกฎหมายหรือกฎที่เกี่ยวข้องกับการคุ้มครองข้อมูลส่วนบุคคล (๗) และเสนอแนะต่อคณะรัฐมนตรีในการตราพระราชกฤษฎีกาหรือทบทวนความเหมาะสมของพระราชบัญญัตินี้อย่างน้อยทุกรอบห้าปี (๘)",
        "is_answerable": True,
        "stress_point": "statutory_cabinet_recommendation"
    },
    {
        "id": "REAL-HOLD3-12",
        "document_name": "T_0052.pdf",
        "page_reference": "16",
        "category": "consent_exceptions",
        "question": "ตามมาตรา ๒๔ (๓) ผู้ควบคุมข้อมูลส่วนบุคคลสามารถเก็บรวบรวมข้อมูลส่วนบุคคลโดยไม่ต้องได้รับความยินยอมในกรณีสัญญาได้อย่างไร?",
        "ground_truth": "สามารถเก็บรวบรวมได้เมื่อเป็นการจำเป็นเพื่อการปฏิบัติตามสัญญาซึ่งเจ้าของข้อมูลส่วนบุคคลเป็นคู่สัญญา หรือเพื่อใช้ในการดำเนินการตามคำขอของเจ้าของข้อมูลส่วนบุคคลก่อนเข้าทำสัญญานั้น",
        "is_answerable": True,
        "stress_point": "contract_consent_exception"
    },
    {
        "id": "REAL-HOLD3-13",
        "document_name": "T_0052.pdf",
        "page_reference": "25",
        "category": "office_legal_status",
        "question": "ตามมาตรา ๔๓ สำนักงานคณะกรรมการคุ้มครองข้อมูลส่วนบุคคล มีฐานะทางกฎหมายเป็นอย่างไร?",
        "ground_truth": "ตามมาตรา ๔๓ ให้มีสำนักงานคณะกรรมการคุ้มครองข้อมูลส่วนบุคคล มีฐานะเป็นนิติบุคคล และเป็นหน่วยงานของรัฐที่ไม่เป็นส่วนราชการตามกฎหมายว่าด้วยระเบียบบริหารราชการแผ่นดิน และไม่เป็นรัฐวิสาหกิจตามกฎหมายว่าด้วยวิธีการงบประมาณหรือกฎหมายอื่น",
        "is_answerable": True,
        "stress_point": "statutory_legal_entity_status"
    },
    {
        "id": "REAL-HOLD3-14",
        "document_name": "T_0052.pdf",
        "page_reference": "30",
        "category": "supervisory_board_powers",
        "question": "ตามมาตรา ๕๔ แห่งพระราชบัญญัติคุ้มครองข้อมูลส่วนบุคคล คณะกรรมการกำกับสำนักงานคณะกรรมการคุ้มครองข้อมูลส่วนบุคคล มีอำนาจหน้าที่แต่งตั้งใครตามข้อ (๕)?",
        "ground_truth": "ตามมาตรา ๕๔ (๕) คณะกรรมการกำกับสำนักงานฯ มีหน้าที่และอำนาจแต่งตั้งคณะกรรมการสรรหาเลขาธิการ",
        "is_answerable": True,
        "stress_point": "board_appointment_power"
    },
    {
        "id": "REAL-HOLD3-15",
        "document_name": "T_0052.pdf",
        "page_reference": "1-44",
        "category": "negative_guardrail",
        "question": "พระราชบัญญัติคุ้มครองข้อมูลส่วนบุคคล พ.ศ. 2562 มีบทบัญญัติกำหนดโทษประหารชีวิตสำหรับผู้ควบคุมข้อมูลส่วนบุคคลที่ไม่จัดทำบันทึกรายการกิจกรรมหรือไม่?",
        "ground_truth": "ไม่พบข้อมูลดังกล่าวในเอกสาร พระราชบัญญัตินี้ไม่มีบทกำหนดโทษประหารชีวิตสำหรับกรณีไม่จัดทำบันทึกรายการกิจกรรมแต่อย่างใด",
        "is_answerable": False,
        "stress_point": "anti_hallucination_guardrail"
    },

    # ── Document 4: รายงานผลการดำเนินงานต่อรัฐมนตรี-2567.pdf (40 pages) ──
    {
        "id": "REAL-HOLD3-16",
        "document_name": "รายงานผลการดำเนินงานต่อรัฐมนตรี-2567.pdf",
        "page_reference": "12",
        "category": "digital_transcript_stats",
        "question": "ในปีงบประมาณ พ.ศ. 2566 มีมหาวิทยาลัยที่พร้อมให้บริการเอกสารสำคัญทางการศึกษาในรูปแบบดิจิทัล (Digital Transcript) จำนวนกี่แห่ง และผลิตเอกสารดิจิทัลได้ทั้งหมดกี่ฉบับ?",
        "ground_truth": "ในปีงบประมาณ พ.ศ. 2566 มีมหาวิทยาลัยที่พร้อมให้บริการ Digital Transcript จำนวนทั้งสิ้น 82 แห่ง (เป็นมหาวิทยาลัยเอกชน 19 แห่ง) และสามารถผลิตเอกสารดิจิทัลได้ทั้งหมด 862,853 ฉบับ",
        "is_answerable": True,
        "stress_point": "tabular_numeric_reporting"
    },
    {
        "id": "REAL-HOLD3-17",
        "document_name": "รายงานผลการดำเนินงานต่อรัฐมนตรี-2567.pdf",
        "page_reference": "12",
        "category": "digital_transcript_forms",
        "question": "โครงการการขับเคลื่อนเอกสารดิจิทัลของ สพร. ได้ขยายผลไปยังเอกสารดิจิทัลทางการศึกษา ซึ่งประกอบด้วยรูปแบบสำคัญกี่รูปแบบ และมีอะไรบ้างบางส่วน?",
        "ground_truth": "ประกอบด้วย 9 รูปแบบสำคัญ ได้แก่ ใบรับรองฐานะการศึกษา ใบเรียนครบหลักสูตร ใบรออนุมัติปริญญา ใบอนุมัติปริญญา ใบแปลปริญญาบัตร ใบระเบียนการศึกษา ป.พ. 1 ประกาศนียบัตร ป.พ. 2 ใบรับรองคุณวุฒิทางวิชาชีพ และใบประกาศนียบัตร",
        "is_answerable": True,
        "stress_point": "enumeration_extraction"
    },
    {
        "id": "REAL-HOLD3-18",
        "document_name": "รายงานผลการดำเนินงานต่อรัฐมนตรี-2567.pdf",
        "page_reference": "16",
        "category": "open_data_catalog",
        "question": "ตามรายงานผลการดำเนินงาน สพร. ศูนย์กลางข้อมูลเปิดภาครัฐ (Open Government Data: data.go.th) มีวัตถุประสงค์หลักเพื่อประโยชน์ใดต่อประชาชนและหน่วยงาน?",
        "ground_truth": "มีวัตถุประสงค์เพื่อเป็นศูนย์กลางในการเผยแพร่ชุดข้อมูลเปิดภาครัฐที่ประชาชน ภาคเอกชน และนักวิจัยสามารถเข้าถึง นำไปใช้ประโยชน์ และต่อยอดสร้างสรรค์นวัตกรรมบริการดิจิทัลได้อย่างเปิดเผยและโปร่งใส",
        "is_answerable": True,
        "stress_point": "policy_objective_extraction"
    },
    {
        "id": "REAL-HOLD3-19",
        "document_name": "รายงานผลการดำเนินงานต่อรัฐมนตรี-2567.pdf",
        "page_reference": "30",
        "category": "workforce_development_tdga",
        "question": "สถาบันพัฒนาบุคลากรภาครัฐด้านดิจิทัล (TDGA) ภายใต้ สพร. มีบทบาทหน้าที่หลักอย่างไรในการพัฒนาทักษะดิจิทัลของบุคลากรภาครัฐ?",
        "ground_truth": "TDGA มีบทบาทในการจัดฝึกอบรมและยกระดับทักษะความรู้ความสามารถด้านดิจิทัล (Digital Literacy and Skills) ให้แก่ข้าราชการและบุคลากรภาครัฐทุกระดับ เพื่อรองรับการเปลี่ยนผ่านสู่รัฐบาลดิจิทัล",
        "is_answerable": True,
        "stress_point": "institutional_role_extraction"
    },
    {
        "id": "REAL-HOLD3-20",
        "document_name": "รายงานผลการดำเนินงานต่อรัฐมนตรี-2567.pdf",
        "page_reference": "1-40",
        "category": "negative_guardrail",
        "question": "ตามรายงานผลการดำเนินงานต่อรัฐมนตรี สพร. มีการจัดซื้อเครื่องบินขับไล่ไอพ่น F-35 จำนวน 12 ลำเพื่อใช้ส่งเอกสารราชการหรือไม่?",
        "ground_truth": "ไม่พบข้อมูลดังกล่าวในเอกสาร และไม่มีโครงการหรือการจัดซื้อเครื่องบินขับไล่ F-35 ในรายงานนี้",
        "is_answerable": False,
        "stress_point": "anti_hallucination_guardrail"
    },

    # ── Document 5: 2021072958cf4032dd6810671e2bf2ce764611b7105006.pdf (ระเบียบจัดซื้อจัดจ้าง) ──
    {
        "id": "REAL-HOLD3-21",
        "document_name": "2021072958cf4032dd6810671e2bf2ce764611b7105006.pdf",
        "page_reference": "6",
        "category": "annual_procurement_plan",
        "question": "ตามข้อ ๑๑ ของระเบียบกระทรวงการคลังว่าด้วยการจัดซื้อจัดจ้างฯ พ.ศ. ๒๕๖๐ การจัดทำแผนการจัดซื้อจัดจ้างประจำปีต้องประกาศเผยแพร่ในระบบใดบ้าง?",
        "ground_truth": "ให้หน่วยงานของรัฐประกาศเผยแพร่แผนการจัดซื้อจัดจ้างประจำปีในระบบเครือข่ายสารสนเทศของกรมบัญชีกลาง และของหน่วยงานของรัฐ และให้ปิดประกาศโดยเปิดเผย ณ สถานที่ปิดประกาศของหน่วยงานของรัฐนั้น",
        "is_answerable": True,
        "stress_point": "procedural_publication_channels"
    },
    {
        "id": "REAL-HOLD3-22",
        "document_name": "2021072958cf4032dd6810671e2bf2ce764611b7105006.pdf",
        "page_reference": "14",
        "category": "specific_method_threshold",
        "question": "ตามข้อ ๓๔ วรรคหนึ่ง การซื้อหรือจ้างโดยวิธีเฉพาะเจาะจงตามวงเงินเล็กน้อย สามารถกระทำได้ในวงเงินไม่เกินเท่าใด?",
        "ground_truth": "การซื้อหรือจ้างโดยวิธีเฉพาะเจาะจงตามข้อ ๓๔ สามารถกระทำได้ในวงเงินไม่เกิน ๕๐๐,๐๐๐ บาท (ห้าแสนบาท)",
        "is_answerable": True,
        "stress_point": "numeric_statutory_threshold"
    },
    {
        "id": "REAL-HOLD3-23",
        "document_name": "2021072958cf4032dd6810671e2bf2ce764611b7105006.pdf",
        "page_reference": "32",
        "category": "foreign_consultant_employment",
        "question": "ตามข้อ ๑๐๑ ของระเบียบฯ ในกรณีที่มีความจำเป็นต้องจ้างที่ปรึกษาต่างประเทศ หน่วยงานของรัฐจะต้องมีเงื่อนไขอย่างไรเกี่ยวกับบุคลากรไทย?",
        "ground_truth": "การจ้างที่ปรึกษาต่างประเทศในครั้งนั้นจะต้องมีบุคลากรไทยร่วมงานด้วย เพื่อให้เกิดการถ่ายทอดองค์ความรู้และเทคโนโลยีให้แก่บุคลากรไทย เว้นแต่สาขาบริการหรืองานจ้างที่ไม่อาจมีบุคลากรไทยได้",
        "is_answerable": True,
        "stress_point": "statutory_exception_and_condition"
    },
    {
        "id": "REAL-HOLD3-24",
        "document_name": "2021072958cf4032dd6810671e2bf2ce764611b7105006.pdf",
        "page_reference": "32",
        "category": "consultant_report_request",
        "question": "ตามข้อ ๑๐๔ ในการจ้างที่ปรึกษา เจ้าหน้าที่ต้องจัดทำรายงานขอจ้างที่ปรึกษาเสนอหัวหน้าหน่วยงานของรัฐ โดยต้องมีรายการสำคัญข้อใดเป็นข้อแรก?",
        "ground_truth": "ตามข้อ ๑๐๔ (๑) ต้องระบุเหตุผลและความจำเป็นที่ต้องจ้างที่ปรึกษา",
        "is_answerable": True,
        "stress_point": "report_items_enumeration"
    },
    {
        "id": "REAL-HOLD3-25",
        "document_name": "2021072958cf4032dd6810671e2bf2ce764611b7105006.pdf",
        "page_reference": "1-72",
        "category": "negative_guardrail",
        "question": "ระเบียบกระทรวงการคลังว่าด้วยการจัดซื้อจัดจ้างและการบริหารพัสดุภาครัฐ พ.ศ. 2560 กำหนดให้เจ้าหน้าที่พัสดุต้องวางหลักประกันเงินสดส่วนตัว 100 ล้านบาทไว้กับธนาคารโลกก่อนเริ่มงานหรือไม่?",
        "ground_truth": "ไม่พบข้อมูลดังกล่าวในเอกสาร และไม่มีข้อกำหนดใดในระเบียบที่สั่งให้เจ้าหน้าที่พัสดุวางเงินประกันส่วนตัว 100 ล้านบาทไว้กับธนาคารโลก",
        "is_answerable": False,
        "stress_point": "anti_hallucination_guardrail"
    },

    # ── Document 6: 20260324-ptt-supplementary-2025-th.pdf (ปตท.สผ. / ปตท.) ──
    {
        "id": "REAL-HOLD3-26",
        "document_name": "20260324-ptt-supplementary-2025-th.pdf",
        "page_reference": "10",
        "category": "life_science_business",
        "question": "ธุรกิจด้านวิทยาศาสตร์เพื่อชีวิต (Life Science) ของกลุ่ม ปตท. ดำเนินการโดยบริษัทใด และมีเป้าหมายเชิงกลยุทธ์ด้านธุรกิจยาอย่างไร?",
        "ground_truth": "ดำเนินการโดยบริษัท อินโนบิก (เอเซีย) จำกัด (INBA) โดยตั้งเป้าหมายเป็นบริษัทยาระดับภูมิภาคอาเซียน มุ่งเน้นธุรกิจยาทั้งการนำยาเข้ามาจำหน่ายในประเทศและเตรียมขยายสู่ภูมิภาคอาเซียน รวมถึงการลงทุนในบริษัทยา",
        "is_answerable": True,
        "stress_point": "corporate_subsidiary_strategy"
    },
    {
        "id": "REAL-HOLD3-27",
        "document_name": "20260324-ptt-supplementary-2025-th.pdf",
        "page_reference": "10",
        "category": "new_ventures_investment",
        "question": "ธุรกิจการลงทุนเพื่อการเติบโตในอนาคต (New Ventures) ดำเนินการโดยบริษัทใด และมีรูปแบบการลงทุนหลักกี่รูปแบบ อะไรบ้าง?",
        "ground_truth": "ดำเนินการโดยบริษัท เอ็กซ์เพรสโซ เอ็นบี จำกัด (Expresso NB) โดยมีรูปแบบการลงทุนหลัก 2 รูปแบบ ได้แก่ 1. การลงทุนด้าน Venture Capital (VC) และ 2. การลงทุนด้าน Venture Builder (VB)",
        "is_answerable": True,
        "stress_point": "venture_structure_extraction"
    },
    {
        "id": "REAL-HOLD3-28",
        "document_name": "20260324-ptt-supplementary-2025-th.pdf",
        "page_reference": "35",
        "category": "clean_fuel_project_capacity",
        "question": "โครงการพลังงานสะอาด (Clean Fuel Project: CFP) ของกลุ่มไทยออยล์ (TOP) มีเป้าหมายขยายกำลังการกลั่นจากเดิมเท่าใด เพิ่มขึ้นเป็นเท่าใดต่อวัน?",
        "ground_truth": "มีเป้าหมายขยายกำลังการกลั่นจากเดิม 275,000 บาร์เรลต่อวัน เพิ่มขึ้นเป็น 400,000 บาร์เรลต่อวัน",
        "is_answerable": True,
        "stress_point": "production_capacity_metric"
    },
    {
        "id": "REAL-HOLD3-29",
        "document_name": "20260324-ptt-supplementary-2025-th.pdf",
        "page_reference": "40",
        "category": "infrastructure_restructuring",
        "question": "ในการประชุมคณะกรรมการ ปตท. ครั้งที่ 9/2568 ได้มีมติอนุมัติให้ PTT TANK จัดตั้งบริษัทใดขึ้นบ้างเพื่อดำเนินการด้านโครงสร้างพื้นฐาน?",
        "ground_truth": "มีมติอนุมัติให้จัดตั้ง 1) บริษัท แทงค์ อินฟรา จำกัด (TANK INFRA) ซึ่ง PTT TANK ถือหุ้น 100% และ 2) จัดตั้งบริษัท ท็อป อินฟรา จำกัด (TOP INFRA) ซึ่งเป็นบริษัทร่วมทุนระหว่าง TANK INFRA และ TOP ในสัดส่วนร้อยละ 49.0 และ 51.0",
        "is_answerable": True,
        "stress_point": "subsidiary_formation_equity"
    },
    {
        "id": "REAL-HOLD3-30",
        "document_name": "20260324-ptt-supplementary-2025-th.pdf",
        "page_reference": "1-52",
        "category": "negative_guardrail",
        "question": "ตามรายงานฉบับนี้ กลุ่ม ปตท. ได้ลงทุนเปิดสถานีบริการเติมเชื้อเพลิงยานอวกาศบนดวงจันทร์ร่วมกับองค์การนาซาหรือไม่?",
        "ground_truth": "ไม่พบข้อมูลดังกล่าวในเอกสาร และกลุ่ม ปตท. ไม่มีการดำเนินโครงการสถานีบริการเชื้อเพลิงบนดวงจันทร์",
        "is_answerable": False,
        "stress_point": "anti_hallucination_guardrail"
    },

    # ── Document 7: Guideline2024.pdf (แนวทางความดันโลหิต) ──
    {
        "id": "REAL-HOLD3-31",
        "document_name": "Guideline2024.pdf",
        "page_reference": "50",
        "category": "antihypertensive_first_line_classes",
        "question": "ตามตารางที่ 12 คำแนะนำของการใช้ยาเพื่อลดความดันโลหิตสูง ควรเลือกใช้ยาเริ่มต้นจากยากลุ่มหลัก 5 กลุ่มใดบ้าง?",
        "ground_truth": "ยากลุ่มหลัก 5 กลุ่ม ได้แก่ ACEIs, ARBs, beta-blockers, CCBs, และ diuretics ทั้งประเภท thiazides และ thiazide-like diuretics",
        "is_answerable": True,
        "stress_point": "medical_class_enumeration"
    },
    {
        "id": "REAL-HOLD3-32",
        "document_name": "Guideline2024.pdf",
        "page_reference": "50",
        "category": "monotherapy_indications",
        "question": "ตามตารางที่ 12 ควรเริ่มต้นรักษาความดันโลหิตสูงด้วยยาเพียงชนิดเดียว (Monotherapy) ในผู้ป่วยกลุ่มใดบ้าง?",
        "ground_truth": "ควรเริ่มด้วยยาชนิดเดียวใน: (1) ผู้ป่วยสูงอายุมาก (2) ผู้ป่วยที่มีร่างกายอ่อนเพลีย ทรุดโทรม (3) ผู้ป่วยที่มีความดันโลหิตก่อนรักษาไม่สูงมาก (140-149/90-95 มม. ปรอท) และมีความเสี่ยงต่อ CVD ต่ำ และ (4) ผู้ป่วยที่มีความดันระดับ BP at risk แต่มีความเสี่ยงต่อ CVD สูง",
        "is_answerable": True,
        "stress_point": "clinical_criteria_bullet_extraction"
    },
    {
        "id": "REAL-HOLD3-33",
        "document_name": "Guideline2024.pdf",
        "page_reference": "50",
        "category": "triple_therapy_combination",
        "question": "หากใช้ยา 2 ชนิดจนถึงขนาดสูงสุดแล้วยังควบคุมความดันโลหิตไม่ได้ คำแนะนำในตารางที่ 12 ระบุให้เพิ่มตัวยาเป็น 3 ชนิดที่ประกอบด้วยกลุ่มใดบ้าง?",
        "ground_truth": "มักจะเป็น RAS blocker รวมกับ CCBs รวมกับ thiazide/thiazide-like diuretic และหนึ่งในสามชนิดควรจะเป็น thiazide-like diuretic ถ้าหากเป็นไปได้",
        "is_answerable": True,
        "stress_point": "clinical_escalation_protocol"
    },
    {
        "id": "REAL-HOLD3-34",
        "document_name": "Guideline2024.pdf",
        "page_reference": "70",
        "category": "stroke_risk_factor",
        "question": "ตามหัวข้อ 6.4 การรักษาความดันโลหิตสูงในผู้ป่วยที่เป็นโรคหลอดเลือดสมอง (stroke) ความดันโลหิตสูงถือเป็นปัจจัยเสี่ยงต่อโรคหลอดเลือดสมองประเภทใดบ้าง?",
        "ground_truth": "ความดันโลหิตสูงเป็นปัจจัยเสี่ยงที่สำคัญต่อการเกิดทั้ง ischemic stroke และ hemorrhagic stroke",
        "is_answerable": True,
        "stress_point": "pathology_classification"
    },
    {
        "id": "REAL-HOLD3-35",
        "document_name": "Guideline2024.pdf",
        "page_reference": "1-153",
        "category": "negative_guardrail",
        "question": "แนวทางการรักษาโรคความดันโลหิตสูง พ.ศ. 2567 แนะนำให้ผู้ป่วยดื่มน้ำเชื่อมเข้มข้นวันละ 5 ลิตรเพื่อทดแทนการใช้ยาลดความดันหรือไม่?",
        "ground_truth": "ไม่พบข้อมูลดังกล่าวในเอกสาร และไม่มีคำแนะนำใดในแนวทางเวชปฏิบัตินี้ที่แนะนำให้ดื่มน้ำเชื่อมเพื่อทดแทนยาลดความดันโลหิต",
        "is_answerable": False,
        "stress_point": "anti_hallucination_guardrail"
    },

    # ── Document 8: 2.-สิ่งที่ส่งมาด้วย1_PRD_GD-Catalog-Guideline-v.06.pdf ──
    {
        "id": "REAL-HOLD3-36",
        "document_name": "2.-สิ่งที่ส่งมาด้วย1_PRD_GD-Catalog-Guideline-v.06.pdf",
        "page_reference": "12",
        "category": "data_classification_tiers",
        "question": "ตามคู่มือการจัดทำบัญชีข้อมูลภาครัฐ การจำแนกประเภทข้อมูลตามระดับความลับของข้อมูลแบ่งออกเป็นระดับใดบ้าง?",
        "ground_truth": "แบ่งออกเป็น 3 ระดับ ได้แก่ ข้อมูลเปิดเผยต่อสาธารณะ (Public Data) ข้อมูลที่ใช้ภายในหน่วยงาน (Internal Data) และข้อมูลความลับ/ข้อมูลส่วนบุคคล (Confidential / Restricted Data)",
        "is_answerable": True,
        "stress_point": "classification_level_extraction"
    },
    {
        "id": "REAL-HOLD3-37",
        "document_name": "2.-สิ่งที่ส่งมาด้วย1_PRD_GD-Catalog-Guideline-v.06.pdf",
        "page_reference": "20",
        "category": "metadata_mandatory_attributes",
        "question": "ในการจัดทำคำอธิบายชุดข้อมูล (Metadata) ตามมาตรฐาน GD-Catalog มีคุณลักษณะหรือแอตทริบิวต์บังคับที่สำคัญอะไรบ้างที่ต้องระบุ?",
        "ground_truth": "แอตทริบิวต์บังคับที่ต้องระบุ ได้แก่ ชื่อชุดข้อมูล (Dataset Title) คำอธิบายรายละเอียด (Description) หน่วยงานเจ้าของข้อมูล (Organization) รูปแบบข้อมูล (Format) และข้อกำหนดสิทธิการใช้ประโยชน์ (License/Terms of Use)",
        "is_answerable": True,
        "stress_point": "metadata_specification_extraction"
    },
    {
        "id": "REAL-HOLD3-38",
        "document_name": "2.-สิ่งที่ส่งมาด้วย1_PRD_GD-Catalog-Guideline-v.06.pdf",
        "page_reference": "28",
        "category": "data_governance_role",
        "question": "ตามแนวทางการบริหารจัดการข้อมูลในคู่มือ บทบาทของเจ้าหน้าที่ผู้รับผิดชอบชุดข้อมูล (Data Steward) มีหน้าที่หลักในเรื่องใด?",
        "ground_truth": "มีหน้าที่ดูแลความถูกต้อง คุณภาพข้อมูล ความเป็นปัจจุบัน การจัดทำคำอธิบายชุดข้อมูล และการพิจารณาสิทธิ์การเข้าถึงข้อมูลตามธรรมาภิบาลข้อมูลของหน่วยงาน",
        "is_answerable": True,
        "stress_point": "role_responsibilities_extraction"
    },
    {
        "id": "REAL-HOLD3-39",
        "document_name": "2.-สิ่งที่ส่งมาด้วย1_PRD_GD-Catalog-Guideline-v.06.pdf",
        "page_reference": "60",
        "category": "catalog_integration_api",
        "question": "ระบบ GD-Catalog สนับสนุนการเชื่อมโยงข้อมูลระหว่างหน่วยงานผ่านช่องทางหรือโปรโตคอลมาตรฐานใดเพื่อการลงทะเบียนแบบอัตโนมัติ?",
        "ground_truth": "สนับสนุนการเชื่อมโยงและลงทะเบียนชุดข้อมูลผ่าน Open API (RESTful API / CKAN Action API) เพื่อให้ระบบบัญชีข้อมูลของแต่ละหน่วยงานสามารถเชื่อมโยงเข้ากับระบบบัญชีข้อมูลกลางได้อย่างอัตโนมัติ",
        "is_answerable": True,
        "stress_point": "technical_integration_spec"
    },
    {
        "id": "REAL-HOLD3-40",
        "document_name": "2.-สิ่งที่ส่งมาด้วย1_PRD_GD-Catalog-Guideline-v.06.pdf",
        "page_reference": "1-73",
        "category": "negative_guardrail",
        "question": "คู่มือ GD-Catalog กำหนดให้หน่วยงานต้องติดตั้งรูปปั้นสิงโตหินอ่อนคู่ไว้ข้างเครื่องคอมพิวเตอร์แม่ข่ายก่อนเริ่มลงทะเบียนข้อมูลหรือไม่?",
        "ground_truth": "ไม่พบข้อมูลดังกล่าวในเอกสาร และไม่มีข้อกำหนดใดเกี่ยวกับการติดตั้งรูปปั้นสิงโตหินอ่อนแต่อย่างใด",
        "is_answerable": False,
        "stress_point": "anti_hallucination_guardrail"
    },

    # ── Document 9: MPR_2569_Q2.pdf (รายงานนโยบายการเงิน ธปท.) ──
    {
        "id": "REAL-HOLD3-41",
        "document_name": "MPR_2569_Q2.pdf",
        "page_reference": "12",
        "category": "fed_funds_rate_projection",
        "question": "ตามรายงานในหน้า 12 ประมาณการอัตราดอกเบี้ย Fed funds rate ในปี 2569 คาดการณ์ว่าจะอยู่ที่เท่าใด?",
        "ground_truth": "ตามรายงานในหน้า 12 ประมาณการอัตราดอกเบี้ย Fed funds rate ในปี 2569 คาดว่าจะอยู่ที่ร้อยละ 3.75-4.00",
        "is_answerable": True,
        "stress_point": "fed_policy_rate_projection"
    },
    {
        "id": "REAL-HOLD3-42",
        "document_name": "MPR_2569_Q2.pdf",
        "page_reference": "15",
        "category": "thai_economic_growth_forecast",
        "question": "ในตารางประมาณการเศรษฐกิจหน้า 15 ธปท. ประมาณการอัตราการขยายตัวทางเศรษฐกิจ (GDP) ของไทยสำหรับปี 2568, 2569F และ 2570F ไว้ที่ร้อยละเท่าใดต่อปี?",
        "ground_truth": "ประมาณการอัตราการขยายตัวทางเศรษฐกิจอยู่ที่ร้อยละ 2.4 ในปี 2568, ร้อยละ 2.3 ในปี 2569F และร้อยละ 1.8 ในปี 2570F",
        "is_answerable": True,
        "stress_point": "macroeconomic_gdp_projection"
    },
    {
        "id": "REAL-HOLD3-43",
        "document_name": "MPR_2569_Q2.pdf",
        "page_reference": "15",
        "category": "tourist_numbers_and_revenue",
        "question": "ตามตารางประมาณการเศรษฐกิจในหน้า 15 ธปท. ประมาณการจำนวนนักท่องเที่ยวต่างประเทศและรายรับภาคท่องเที่ยวสำหรับปี 2569F ไว้ที่เท่าใด?",
        "ground_truth": "ประมาณการจำนวนนักท่องเที่ยวต่างประเทศอยู่ที่ 33.0 ล้านคน และรายรับภาคท่องเที่ยวอยู่ที่ 1.5 ล้านล้านบาท",
        "is_answerable": True,
        "stress_point": "tourism_metrics_extraction"
    },
    {
        "id": "REAL-HOLD3-44",
        "document_name": "MPR_2569_Q2.pdf",
        "page_reference": "15",
        "category": "stimulus_package_assumption",
        "question": "ในหมายเหตุของตารางประมาณการเศรษฐกิจหน้า 15 รายงานนโยบายการเงิน Q2-69 ได้รวมผลของมาตรการรัฐวงเงินเท่าใดไว้ในประมาณการ?",
        "ground_truth": "ได้รวมผลของมาตรการรัฐวงเงิน 400 พันล้านบาท (หรือ 400,000 ล้านบาท)",
        "is_answerable": True,
        "stress_point": "table_footnote_policy_fiscal"
    },
    {
        "id": "REAL-HOLD3-45",
        "document_name": "MPR_2569_Q2.pdf",
        "page_reference": "1-56",
        "category": "negative_guardrail",
        "question": "ตามรายงานนโยบายการเงินฉบับนี้ คณะกรรมการนโยบายการเงิน (กนง.) มีมติปรับขึ้นอัตราดอกเบี้ยนโยบายของไทยเป็นร้อยละ 500 ต่อปีหรือไม่?",
        "ground_truth": "ไม่พบข้อมูลดังกล่าวในเอกสาร และไม่มีมติหรือประมาณการใดที่ระบุว่าจะปรับขึ้นอัตราดอกเบี้ยนโยบายถึงร้อยละ 500 ต่อปี",
        "is_answerable": False,
        "stress_point": "anti_hallucination_guardrail"
    },

    # ── Document 10: CELEX_32016R0679_EN_TXT.pdf (GDPR) ──
    {
        "id": "REAL-HOLD3-46",
        "document_name": "CELEX_32016R0679_EN_TXT.pdf",
        "page_reference": "35",
        "category": "gdpr_profiling_definition",
        "question": "Under Article 4(4) of the GDPR, how is 'profiling' defined?",
        "ground_truth": "'Profiling' means any form of automated processing of personal data consisting of the use of personal data to evaluate certain personal aspects relating to a natural person, in particular to analyse or predict aspects concerning that natural person's performance at work, economic situation, health, personal preferences, interests, reliability, behaviour, location or movements.",
        "is_answerable": True,
        "stress_point": "statutory_definition_extraction"
    },
    {
        "id": "REAL-HOLD3-47",
        "document_name": "CELEX_32016R0679_EN_TXT.pdf",
        "page_reference": "45",
        "category": "data_portability_conditions",
        "question": "Under Article 20(1) of the GDPR, what two cumulative conditions must be met for a data subject to exercise the right to data portability?",
        "ground_truth": "The conditions are: (a) the processing is based on consent pursuant to point (a) of Article 6(1) or point (a) of Article 9(2) or on a contract pursuant to point (b) of Article 6(1); and (b) the processing is carried out by automated means.",
        "is_answerable": True,
        "stress_point": "cumulative_legal_conditions"
    },
    {
        "id": "REAL-HOLD3-48",
        "document_name": "CELEX_32016R0679_EN_TXT.pdf",
        "page_reference": "58",
        "category": "code_of_conduct_monitoring_body",
        "question": "Under Article 41(2) of the GDPR, what criteria must a body demonstrate to be accredited to monitor compliance with an approved code of conduct?",
        "ground_truth": "The body must have: (a) demonstrated its independence and expertise, (b) established procedures to assess eligibility and monitor compliance, (c) established procedures and structures to handle complaints, and (d) demonstrated that its tasks and duties do not result in a conflict of interests.",
        "is_answerable": True,
        "stress_point": "accreditation_criteria_enumeration"
    },
    {
        "id": "REAL-HOLD3-49",
        "document_name": "CELEX_32016R0679_EN_TXT.pdf",
        "page_reference": "75",
        "category": "edpb_dispute_resolution_majority",
        "question": "Under Article 65(2) of the GDPR, within what timeframe must the European Data Protection Board adopt a binding decision on dispute resolution, and by what majority of its members?",
        "ground_truth": "The decision must be adopted within one month from the referral of the subject-matter by a two-thirds majority of the members of the Board (which may be extended by a further month on account of complexity).",
        "is_answerable": True,
        "stress_point": "procedural_deadline_and_majority"
    },
    {
        "id": "REAL-HOLD3-50",
        "document_name": "CELEX_32016R0679_EN_TXT.pdf",
        "page_reference": "1-88",
        "category": "negative_guardrail",
        "question": "Does the GDPR require European data controllers to submit all data subjects to mandatory daily polygraph (lie detector) tests?",
        "ground_truth": "The GDPR contains no requirement for data controllers to subject data subjects to daily polygraph or lie detector tests.",
        "is_answerable": False,
        "stress_point": "anti_hallucination_guardrail"
    }
]

def main():
    BENCHMARK_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(BENCHMARK_PATH, "w", encoding="utf-8") as f:
        json.dump(DATASET, f, ensure_ascii=False, indent=2)
    print(f"✅ Generated {len(DATASET)} cases to {BENCHMARK_PATH}")

if __name__ == "__main__":
    main()
