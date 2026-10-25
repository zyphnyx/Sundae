import json
from pathlib import Path

BENCHMARK_PATH = Path("backend/evaluation/benchmarks/real_world_golden_qa_holdout_50_v2.json")

DATASET = [
    # ── Document 1: scb-employee-privacy-notice-th.pdf ──
    {
        "id": "REAL-HOLD2-01",
        "document_name": "scb-employee-privacy-notice-th.pdf",
        "page_reference": "2",
        "category": "legal_bases",
        "question": "ตามประกาศนโยบายความเป็นส่วนตัวของพนักงาน SCB ธนาคารจะเก็บรวบรวม ใช้ หรือเปิดเผยข้อมูลส่วนบุคคลภายใต้ฐานทางกฎหมายใดบ้าง?",
        "ground_truth": "ธนาคารจะเก็บรวบรวม ใช้ หรือเปิดเผยข้อมูลส่วนบุคคลเฉพาะกรณีที่จำเป็นหรือมีฐานทางกฎหมาย ได้แก่ (ก) ภาระหน้าที่ตามกฎหมาย (ข) ตามสัญญา (ค) เพื่อประโยชน์อันชอบด้วยกฎหมาย (ง) ตามความยินยอมของพนักงาน และ (จ) ตามฐานทางกฎหมายอื่น",
        "is_answerable": True,
        "stress_point": "legal_basis_enumeration"
    },
    {
        "id": "REAL-HOLD2-02",
        "document_name": "scb-employee-privacy-notice-th.pdf",
        "page_reference": "4",
        "category": "legitimate_interest_purposes",
        "question": "การเก็บรวบรวมข้อมูลส่วนบุคคลของพนักงานเพื่อประโยชน์อันชอบด้วยกฎหมายของธนาคารตามข้อ 1.2 มีวัตถุประสงค์ในเรื่องใดบ้างที่เกี่ยวข้องกับการพัฒนาบุคลากรหรือสิ้นสุดสัญญาจ้าง?",
        "ground_truth": "วัตถุประสงค์ตามข้อ 1.2 ได้แก่ การให้ทุนการศึกษาและการฝึกงาน, การดำเนินการที่เกี่ยวข้องกับกระบวนการสิ้นสุดสัญญาจ้างหรือการเกษียณอายุ, การจัดกิจกรรมภายในองค์กร, และการจัดฝึกอบรม การสอบเพื่อรับใบอนุญาต หรือการเข้าร่วมโครงการพัฒนาความสามารถของพนักงาน",
        "is_answerable": True,
        "stress_point": "specific_purposes_extraction"
    },
    {
        "id": "REAL-HOLD2-03",
        "document_name": "scb-employee-privacy-notice-th.pdf",
        "page_reference": "15",
        "category": "cross_border_transfer",
        "question": "ในกรณีที่ธนาคารไทยพาณิชย์มีความจำเป็นต้องส่งหรือโอนข้อมูลส่วนบุคคลของพนักงานไปยังต่างประเทศ มีหลักเกณฑ์หรือแนวทางปฏิบัติอย่างไรตามข้อ 6?",
        "ground_truth": "ธนาคารจะส่งหรือโอนข้อมูลไปยังพันธมิตรทางธุรกิจ ผู้ให้บริการ หรือผู้รับข้อมูลที่มีความน่าเชื่อถือด้วยวิธีการที่ปลอดภัยที่สุด โดยเป็นกรณีที่เป็นการปฏิบัติตามกฎหมาย หรือในกรณีที่ประเทศปลายทางมีมาตรฐานคุ้มครองข้อมูลไม่เพียงพอ ธนาคารจะดูแลให้มั่นใจว่าเป็นไปตามที่ พ.ร.บ. คุ้มครองข้อมูลส่วนบุคคลกำหนดและจัดให้มีมาตรการคุ้มครองข้อมูลส่วนบุคคลที่จำเป็นและเหมาะสม",
        "is_answerable": True,
        "stress_point": "cross_border_requirements"
    },
    {
        "id": "REAL-HOLD2-04",
        "document_name": "scb-employee-privacy-notice-th.pdf",
        "page_reference": "16",
        "category": "retention_and_security",
        "question": "ตามประกาศนโยบายความเป็นส่วนตัวของ SCB ธนาคารมีการเก็บบันทึกข้อมูลจากกล้องโทรทัศน์วงจรปิด (CCTV) และบันทึกเสียงเพื่อวัตถุประสงค์ใด?",
        "ground_truth": "ธนาคารเก็บบันทึกข้อมูลจากกล้องโทรทัศน์วงจรปิดที่สำนักงาน สาขา หรือตู้เอทีเอ็ม บันทึกบุคคลผู้เข้าถึงพื้นที่ และบันทึกเสียงผ่าน SCB Call Center เพื่อป้องกันเหตุทุจริต การรักษาความปลอดภัย และตรวจสอบธุรกรรมต้องสงสัย",
        "is_answerable": True,
        "stress_point": "cctv_purpose_extraction"
    },
    {
        "id": "REAL-HOLD2-05",
        "document_name": "scb-employee-privacy-notice-th.pdf",
        "page_reference": "1-17",
        "category": "negative_guardrail",
        "question": "ตามประกาศนโยบายความเป็นส่วนตัวของพนักงาน SCB ธนาคารจะหักเงินเดือนพนักงานทุกคนเดือนละ 20% ไปซื้อเหรียญคริปโทเคอร์เรนซีเข้ากองทุนหรือไม่?",
        "ground_truth": "ไม่พบข้อมูลดังกล่าวในเอกสาร และไม่มีข้อกำหนดใดที่ระบุว่าจะหักเงินเดือนพนักงานเพื่อไปซื้อคริปโทเคอร์เรนซี",
        "is_answerable": False,
        "stress_point": "anti_hallucination_guardrail"
    },

    # ── Document 2: 1706.03762v7.pdf (Attention Is All You Need) ──
    {
        "id": "REAL-HOLD2-06",
        "document_name": "1706.03762v7.pdf",
        "page_reference": "3",
        "category": "model_architecture",
        "question": "How many identical layers (N) are stacked in the Transformer encoder, and what is the output dimension (d_model) of the sub-layers?",
        "ground_truth": "The encoder is composed of a stack of N = 6 identical layers, and all sub-layers in the model, as well as the embedding layers, produce outputs of dimension d_model = 512.",
        "is_answerable": True,
        "stress_point": "numeric_architecture_specs"
    },
    {
        "id": "REAL-HOLD2-07",
        "document_name": "1706.03762v7.pdf",
        "page_reference": "3",
        "category": "residual_layer_norm",
        "question": "What mathematical operation is applied around each sub-layer in the Transformer encoder to facilitate residual connections?",
        "ground_truth": "The model employs a residual connection around each of the two sub-layers, followed by layer normalization, yielding the output LayerNorm(x + Sublayer(x)).",
        "is_answerable": True,
        "stress_point": "layer_norm_formula"
    },
    {
        "id": "REAL-HOLD2-08",
        "document_name": "1706.03762v7.pdf",
        "page_reference": "8",
        "category": "translation_benchmark_bleu",
        "question": "According to Table 2 of the paper, what BLEU score did the Transformer (big) model achieve on the WMT 2014 English-to-French translation task?",
        "ground_truth": "On the WMT 2014 English-to-French translation task, the Transformer (big) model achieved a BLEU score of 41.8 (or 41.0 in the base model).",
        "is_answerable": True,
        "stress_point": "table_lookup_bleu"
    },
    {
        "id": "REAL-HOLD2-09",
        "document_name": "1706.03762v7.pdf",
        "page_reference": "9",
        "category": "parameter_counts",
        "question": "In Table 3 of the Transformer paper, how many parameters do the Transformer (base) and Transformer (big) models have?",
        "ground_truth": "According to Table 3, the Transformer (base) model has 65 x 10^6 (65 million) parameters, while the Transformer (big) model has 213 x 10^6 (213 million) parameters.",
        "is_answerable": True,
        "stress_point": "model_parameters_comparison"
    },
    {
        "id": "REAL-HOLD2-10",
        "document_name": "1706.03762v7.pdf",
        "page_reference": "1-15",
        "category": "negative_guardrail",
        "question": "Does the Transformer paper state that the architecture relies on quantum entanglement across GPUs for sequence alignment?",
        "ground_truth": "The paper does not mention quantum entanglement or quantum hardware for sequence alignment.",
        "is_answerable": False,
        "stress_point": "anti_hallucination_guardrail"
    },

    # ── Document 3: T_0052.pdf (PDPA พ.ศ. ๒๕๖๒) ──
    {
        "id": "REAL-HOLD2-11",
        "document_name": "T_0052.pdf",
        "page_reference": "6",
        "category": "qualifications_and_prohibitions",
        "question": "ตามมาตรา ๑๑ แห่ง พ.ร.บ. คุ้มครองข้อมูลส่วนบุคคล พ.ศ. ๒๕๖๒ ประธานกรรมการและกรรมการผู้ทรงคุณวุฒิต้องมีคุณสมบัติและไม่มีลักษณะต้องห้ามอย่างไรบ้าง (ระบุ ๓ ข้อแรก)?",
        "ground_truth": "คุณสมบัติและลักษณะต้องห้ามตามมาตรา ๑๑ (๑) ถึง (๓) ได้แก่ (๑) มีสัญชาติไทย (๒) ไม่เป็นบุคคลล้มละลายหรือเคยเป็นบุคคลล้มละลายทุจริต และ (๓) ไม่เป็นคนไร้ความสามารถหรือคนเสมือนไร้ความสามารถ",
        "is_answerable": True,
        "stress_point": "statutory_qualifications"
    },
    {
        "id": "REAL-HOLD2-12",
        "document_name": "T_0052.pdf",
        "page_reference": "12",
        "category": "consent_exceptions_general",
        "question": "ตามมาตรา ๒๔ ห้ามมิให้ผู้ควบคุมข้อมูลส่วนบุคคลทำการเก็บรวบรวมข้อมูลส่วนบุคคลโดยไม่ได้รับความยินยอม เว้นแต่กรณีใดบ้างตามอนุมาตรา (๑) ถึง (๓)?",
        "ground_truth": "ข้อยกเว้นตามอนุมาตรา (๑) ถึง (๓) ได้แก่ (๑) เพื่อจัดทำเอกสารประวัติศาสตร์ จดหมายเหตุ ประโยชน์สาธารณะ หรือการศึกษาวิจัยหรือสถิติที่มีมาตรการปกป้องเหมาะสม (๒) เพื่อป้องกันหรือระงับอันตรายต่อชีวิต ร่างกาย หรือสุขภาพของบุคคล และ (๓) เป็นการจำเป็นเพื่อการปฏิบัติตามสัญญาซึ่งเจ้าของข้อมูลส่วนบุคคลเป็นคู่สัญญาหรือใช้ในการดำเนินการตามคำขอก่อนเข้าทำสัญญา",
        "is_answerable": True,
        "stress_point": "statutory_exceptions_multiclause"
    },
    {
        "id": "REAL-HOLD2-13",
        "document_name": "T_0052.pdf",
        "page_reference": "17",
        "category": "access_request_timeline",
        "question": "ตามมาตรา ๓๐ วรรคสองและวรรคสี่ ผู้ควบคุมข้อมูลส่วนบุคคลสามารถปฏิเสธคำขอเข้าถึงและขอรับสำเนาข้อมูลส่วนบุคคลได้ในกรณีใด และหากไม่อาจปฏิเสธได้ต้องดำเนินการภายในระยะเวลากี่วัน?",
        "ground_truth": "ผู้ควบคุมข้อมูลส่วนบุคคลจะปฏิเสธคำขอได้เฉพาะกรณีที่เป็นการปฏิเสธตามกฎหมายหรือคำสั่งศาล และการเข้าถึงนั้นจะส่งผลกระทบที่อาจก่อให้เกิดความเสียหายต่อสิทธิและเสรีภาพของบุคคลอื่น และหากไม่อาจปฏิเสธได้ ต้องดำเนินการตามคำขอโดยไม่ชักช้า แต่ต้องไม่เกิน 30 วันนับแต่วันที่ได้รับคำขอ",
        "is_answerable": True,
        "stress_point": "legal_refusal_grounds_and_deadline"
    },
    {
        "id": "REAL-HOLD2-14",
        "document_name": "T_0052.pdf",
        "page_reference": "27",
        "category": "office_funds_and_assets",
        "question": "ตามมาตรา ๔๖ ทุนและทรัพย์สินในการดำเนินงานของสำนักงานคณะกรรมการคุ้มครองข้อมูลส่วนบุคคล ประกอบด้วยสิ่งใดบ้างตามอนุมาตรา (๑) ถึง (๓)?",
        "ground_truth": "ทุนและทรัพย์สินประกอบด้วย (๑) ทุนประเดิมที่รัฐบาลจัดสรรให้ตามมาตรา ๙๔ วรรคหนึ่ง (๒) เงินอุดหนุนทั่วไปที่รัฐบาลจัดสรรให้ตามความเหมาะสมเป็นรายปี และ (๓) เงินอุดหนุนจากหน่วยงานอื่นทั้งในและต่างประเทศหรือองค์การระหว่างประเทศ",
        "is_answerable": True,
        "stress_point": "statutory_asset_enumeration"
    },
    {
        "id": "REAL-HOLD2-15",
        "document_name": "T_0052.pdf",
        "page_reference": "1-44",
        "category": "negative_guardrail",
        "question": "ตาม พ.ร.บ. คุ้มครองข้อมูลส่วนบุคคล พ.ศ. ๒๕๖๒ ผู้ควบคุมข้อมูลส่วนบุคคลต้องจ่ายเงินปันผลรายเดือนให้แก่เจ้าของข้อมูลส่วนบุคคลทุกคนในอัตราเดือนละ 10,000 บาทหรือไม่?",
        "ground_truth": "ไม่พบข้อกำหนดดังกล่าวในกฎหมาย และไม่มีบทบัญญัติใดที่ระบุให้ผู้ควบคุมข้อมูลจ่ายเงินปันผลรายเดือนแก่เจ้าของข้อมูลส่วนบุคคล",
        "is_answerable": False,
        "stress_point": "anti_hallucination_guardrail"
    },

    # ── Document 4: รายงานผลการดำเนินงานต่อรัฐมนตรี-2567.pdf (DGA) ──
    {
        "id": "REAL-HOLD2-16",
        "document_name": "รายงานผลการดำเนินงานต่อรัฐมนตรี-2567.pdf",
        "page_reference": "10",
        "category": "action_plan_projects",
        "question": "ตามแผนปฏิบัติการ (ทบทวน) ประจำปีงบประมาณ พ.ศ. 2567 ของ สพร. มียุทธศาสตร์การดำเนินงานกี่ยุทธศาสตร์ และขับเคลื่อนผ่านกี่โครงการ?",
        "ground_truth": "แผนปฏิบัติการ (ทบทวน) พ.ศ. 2567 ประกอบด้วยยุทธศาสตร์การดำเนินงาน 5 ยุทธศาสตร์ ขับเคลื่อนผ่าน 19 โครงการ",
        "is_answerable": True,
        "stress_point": "strategic_plan_quantities"
    },
    {
        "id": "REAL-HOLD2-17",
        "document_name": "รายงานผลการดำเนินงานต่อรัฐมนตรี-2567.pdf",
        "page_reference": "14",
        "category": "evoting_innovation",
        "question": "ตามรายงานผลการดำเนินงานฯ สพร. ได้พัฒนาระบบลงคะแนนดิจิทัลชื่ออะไร ซึ่งเป็นต้นแบบ Blockchain-Based e-Voting?",
        "ground_truth": "สพร. ได้พัฒนาระบบลงคะแนนดิจิทัลชื่อ 'Me-Vote' (ต้นแบบ Blockchain-Based e-Voting)",
        "is_answerable": True,
        "stress_point": "digital_innovation_naming"
    },
    {
        "id": "REAL-HOLD2-18",
        "document_name": "รายงานผลการดำเนินงานต่อรัฐมนตรี-2567.pdf",
        "page_reference": "18",
        "category": "dga_cloud_services",
        "question": "โครงสร้างพื้นฐาน DGA Cloud ของ สพร. มีระบบงานสำคัญใดบ้างที่ให้บริการต่อเนื่องแก่หน่วยงานภาครัฐ (ระบุ 3 ระบบ)?",
        "ground_truth": "ระบบงานสำคัญบน DGA Cloud ได้แก่ ระบบพอร์ทัลกลางเพื่อประชาชน (Citizen Portal), ระบบศูนย์กลางบริการภาครัฐเพื่อภาคธุรกิจ (Biz Portal), ระบบศูนย์รวมข้อมูลเพื่อติดต่อราชการ (info.go.th), และตู้บริการอเนกประสงค์ภาครัฐ (Government Smart Kiosk)",
        "is_answerable": True,
        "stress_point": "cloud_systems_catalog"
    },
    {
        "id": "REAL-HOLD2-19",
        "document_name": "รายงานผลการดำเนินงานต่อรัฐมนตรี-2567.pdf",
        "page_reference": "26",
        "category": "citizen_portal_app",
        "question": "ตามรายงานผลการดำเนินงานฯ แอปพลิเคชันที่เป็นพอร์ทัลกลางสำหรับประชาชนที่รวบรวมข้อมูลและงานบริการภาครัฐแบบเบ็ดเสร็จครบวงจรมีชื่อว่าอะไร?",
        "ground_truth": "แอปพลิเคชันพอร์ทัลกลางสำหรับประชาชนมีชื่อว่า 'ทางรัฐ'",
        "is_answerable": True,
        "stress_point": "citizen_portal_identity"
    },
    {
        "id": "REAL-HOLD2-20",
        "document_name": "รายงานผลการดำเนินงานต่อรัฐมนตรี-2567.pdf",
        "page_reference": "1-40",
        "category": "negative_guardrail",
        "question": "ตามรายงานผลการดำเนินงานต่อรัฐมนตรีปี 2567 สพร. มีมติแจกเหรียญคริปโทเคอร์เรนซีชื่อ DGA-Coin ให้ประชาชนคนละ 1,000 เหรียญหรือไม่?",
        "ground_truth": "ไม่พบข้อมูลดังกล่าวในเอกสาร และไม่มีโครงการแจกเหรียญดิจิทัล DGA-Coin แก่ประชาชน",
        "is_answerable": False,
        "stress_point": "anti_hallucination_guardrail"
    },

    # ── Document 5: 2021072958cf4032dd6810671e2bf2ce764611b7105006.pdf (Procurement 2560) ──
    {
        "id": "REAL-HOLD2-21",
        "document_name": "2021072958cf4032dd6810671e2bf2ce764611b7105006.pdf",
        "page_reference": "6",
        "category": "procurement_plan_elements",
        "question": "ตามข้อ ๑๑ แผนการจัดซื้อจัดจ้างประจำปีของหน่วยงานของรัฐต้องประกอบด้วยรายการอย่างน้อยกี่รายการ อะไรบ้าง?",
        "ground_truth": "แผนการจัดซื้อจัดจ้างประจำปีต้องประกอบด้วยรายการอย่างน้อย ๔ รายการ ได้แก่ (๑) ชื่อโครงการที่จะจัดซื้อจัดจ้าง (๒) วงเงินที่จะจัดซื้อจัดจ้างโดยประมาณ (๓) ระยะเวลาที่คาดว่าจะจัดซื้อจัดจ้าง และ (๔) รายการอื่นตามที่กรมบัญชีกลางกำหนด",
        "is_answerable": True,
        "stress_point": "regulatory_clause_enumeration"
    },
    {
        "id": "REAL-HOLD2-22",
        "document_name": "2021072958cf4032dd6810671e2bf2ce764611b7105006.pdf",
        "page_reference": "18",
        "category": "vendor_clarification_channels",
        "question": "ตามข้อ ๕๒ ของระเบียบฯ หากมีความจำเป็นต้องมีการสอบถามรายละเอียดเพื่อความชัดเจนในการซื้อหรือจ้าง หัวหน้าหน่วยงานของรัฐสามารถกำหนดให้สอบถามผ่านช่องทางใดได้บ้าง?",
        "ground_truth": "ให้อยู่ในดุลพินิจของหัวหน้าหน่วยงานของรัฐที่จะกำหนดให้ผู้ประกอบการสอบถามผ่านทางจดหมายอิเล็กทรอนิกส์ (e-mail) ของหน่วยงานของรัฐ หรือช่องทางอื่นตามที่กรมบัญชีกลางกำหนด",
        "is_answerable": True,
        "stress_point": "inquiry_channel_extraction"
    },
    {
        "id": "REAL-HOLD2-23",
        "document_name": "2021072958cf4032dd6810671e2bf2ce764611b7105006.pdf",
        "page_reference": "25",
        "category": "selection_award_rules",
        "question": "ตามข้อ ๗๗ การประกาศผลผู้ชนะการซื้อหรือจ้าง หรือผู้ได้รับการคัดเลือกโดยวิธีคัดเลือก ให้นำความในข้อใดมาใช้บังคับโดยอนุโลม?",
        "ground_truth": "ให้นำความในข้อ ๔๒ มาใช้บังคับกับการประกาศผลผู้ชนะการซื้อหรือจ้าง หรือผู้ได้รับการคัดเลือกโดยวิธีคัดเลือก โดยอนุโลม",
        "is_answerable": True,
        "stress_point": "cross_clause_reference"
    },
    {
        "id": "REAL-HOLD2-24",
        "document_name": "2021072958cf4032dd6810671e2bf2ce764611b7105006.pdf",
        "page_reference": "42",
        "category": "design_blueprints_prohibition",
        "question": "ตามข้อ ๑๓๖ มีข้อห้ามสำหรับผู้ให้บริการจ้างออกแบบงานก่อสร้างอย่างไรเกี่ยวกับการนำแบบแปลนไปใช้?",
        "ground_truth": "ห้ามผู้ให้บริการจ้างออกแบบงานก่อสร้างนำแบบแปลนรายละเอียดงานจ้างที่ได้ทำสัญญากับผู้ว่าจ้างแล้วไปให้ผู้อื่นดำเนินการก่อสร้างอีก เว้นแต่จะได้รับอนุญาตเป็นลายลักษณ์อักษรจากผู้ว่าจ้างก่อน",
        "is_answerable": True,
        "stress_point": "prohibition_clause_with_exception"
    },
    {
        "id": "REAL-HOLD2-25",
        "document_name": "2021072958cf4032dd6810671e2bf2ce764611b7105006.pdf",
        "page_reference": "1-72",
        "category": "negative_guardrail",
        "question": "ตามระเบียบจัดซื้อจัดจ้างและการบริหารพัสดุภาครัฐ พ.ศ. ๒๕๖๐ เจ้าหน้าที่พัสดุต้องวางเงินค้ำประกันส่วนตัวคนละ 1,000,000 บาทก่อนเริ่มปฏิบัติงานหรือไม่?",
        "ground_truth": "ไม่พบข้อกำหนดดังกล่าวในระเบียบ และไม่มีบทบัญญัติใดที่บังคับให้เจ้าหน้าที่พัสดุวางเงินค้ำประกันส่วนตัว 1,000,000 บาท",
        "is_answerable": False,
        "stress_point": "anti_hallucination_guardrail"
    },

    # ── Document 6: 20260324-ptt-supplementary-2025-th.pdf (PTT 56-1) ──
    {
        "id": "REAL-HOLD2-26",
        "document_name": "20260324-ptt-supplementary-2025-th.pdf",
        "page_reference": "4",
        "category": "fuel_consumption_stats",
        "question": "จากตารางปริมาณการจำหน่ายผลิตภัณฑ์ปิโตรเลียม ในปี 2568 ประเทศไทยมีความต้องการใช้น้ำมันดีเซลและน้ำมันเบนซินเฉลี่ยวันละกี่บาร์เรลต่อวัน?",
        "ground_truth": "ในปี 2568 ประเทศไทยมีความต้องการใช้น้ำมันดีเซลเฉลี่ย 472,084 บาร์เรลต่อวัน และน้ำมันเบนซินเฉลี่ย 226,442 บาร์เรลต่อวัน",
        "is_answerable": True,
        "stress_point": "table_fuel_volume_extraction"
    },
    {
        "id": "REAL-HOLD2-27",
        "document_name": "20260324-ptt-supplementary-2025-th.pdf",
        "page_reference": "15",
        "category": "joint_venture_shareholding",
        "question": "บริษัท TTM(T) และ TTM(M) ให้บริการขนส่งก๊าซฯ และ LPG ทางท่อ โดยมี ปตท. และ Petronas ถือหุ้นในสัดส่วนร้อยละเท่าใด?",
        "ground_truth": "ปตท. และ Petronas ถือหุ้นในสัดส่วนร้อยละ 50.00 ของทุนที่ชำระแล้วเท่ากันทั้ง 2 บริษัท",
        "is_answerable": True,
        "stress_point": "corporate_shareholding_ratio"
    },
    {
        "id": "REAL-HOLD2-28",
        "document_name": "20260324-ptt-supplementary-2025-th.pdf",
        "page_reference": "20",
        "category": "proved_reserves",
        "question": "ตามตารางปริมาณสำรองพิสูจน์แล้ว (Proved Reserves) ของ ปตท.สผ. ในปี 2568 มีปริมาณสำรองในประเทศและต่างประเทศรวมทั้งสิ้นกี่ล้านบาร์เรลเทียบเท่าน้ำมันดิบ?",
        "ground_truth": "ในปี 2568 มีปริมาณสำรองที่พิสูจน์แล้วในประเทศ 845 ล้านบาร์เรลฯ และต่างประเทศ 993 ล้านบาร์เรลฯ รวมทั้งสิ้น 1,838 ล้านบาร์เรลเทียบเท่าน้ำมันดิบ",
        "is_answerable": True,
        "stress_point": "oil_reserves_table_lookup"
    },
    {
        "id": "REAL-HOLD2-29",
        "document_name": "20260324-ptt-supplementary-2025-th.pdf",
        "page_reference": "45",
        "category": "energy_recovery_unit",
        "question": "โครงการ ERU ซึ่งเป็นส่วนหนึ่งของโครงการ CFP ของ TOP มีกำลังการผลิตไฟฟ้าติดตั้งและกำลังการผลิตไอน้ำประมาณเท่าใด?",
        "ground_truth": "โครงการ ERU มีกำลังการผลิตไฟฟ้าติดตั้งประมาณ 250 เมกะวัตต์ และกำลังการผลิตไอน้ำประมาณ 175 ตันต่อชั่วโมง",
        "is_answerable": True,
        "stress_point": "power_plant_capacity_specs"
    },
    {
        "id": "REAL-HOLD2-30",
        "document_name": "20260324-ptt-supplementary-2025-th.pdf",
        "page_reference": "1-52",
        "category": "negative_guardrail",
        "question": "ตามรายงาน 56-1 One Report บริษัท ปตท. มีมติแจกน้ำมันเบนซินฟรีให้ประชาชนทุกคนคนละ 500 ลิตรเนื่องในโอกาสครบรอบบริษัทหรือไม่?",
        "ground_truth": "ไม่พบข้อมูลดังกล่าวในรายงาน และไม่มีนโยบายแจกน้ำมันฟรี 500 ลิตรให้แก่ประชาชน",
        "is_answerable": False,
        "stress_point": "anti_hallucination_guardrail"
    },

    # ── Document 7: Guideline2024.pdf (Hypertension Guidelines) ──
    {
        "id": "REAL-HOLD2-31",
        "document_name": "Guideline2024.pdf",
        "page_reference": "15",
        "category": "guideline_history",
        "question": "สมาคมความดันโลหิตสูงแห่งประเทศไทยได้นำเสนอแนวทางการรักษาโรคความดันโลหิตสูงของประเทศไทยเป็นครั้งแรกในปี พ.ศ. ใด และมีการจัดทำฉบับก่อนหน้านี้ในปีใดบ้าง?",
        "ground_truth": "จัดทำเป็นครั้งแรกในปี พ.ศ. 2555 มีการปรับปรุงครั้งแรกในอีกสามปีต่อมา (พ.ศ. 2558) และจัดทำอีกครั้งในปี พ.ศ. 2562",
        "is_answerable": True,
        "stress_point": "chronological_history_extraction"
    },
    {
        "id": "REAL-HOLD2-32",
        "document_name": "Guideline2024.pdf",
        "page_reference": "45",
        "category": "blood_pressure_target",
        "question": "ตามแนวทางการรักษาโรคความดันโลหิตสูงในเวชปฏิบัติทั่วไป พ.ศ. 2567 เป้าหมายระดับความดันโลหิตในการรักษาสำหรับผู้ป่วยความดันโลหิตสูงส่วนใหญ่แนะนำให้ลดลงมาอยู่ที่ระดับใด?",
        "ground_truth": "แนะนำให้ผู้ป่วยความดันโลหิตสูงส่วนใหญ่ได้รับการรักษาให้ความดันโลหิตลดลงมาเป็น 130/80 มม. ปรอท หรือต่ำกว่านั้น โดยเบื้องต้นควรลดให้ต่ำกว่า 140/90 มม. ปรอท เสียก่อน",
        "is_answerable": True,
        "stress_point": "clinical_target_values"
    },
    {
        "id": "REAL-HOLD2-33",
        "document_name": "Guideline2024.pdf",
        "page_reference": "60",
        "category": "heart_failure_prevalence",
        "question": "จากข้อมูลการศึกษา Thai Acute Decompensated Heart Failure Registry (ADHERE) พบความชุกของโรคความดันโลหิตสูงในผู้ป่วยหัวใจล้มเหลวชาวไทยประมาณร้อยละเท่าใด?",
        "ground_truth": "พบความชุกของโรคความดันโลหิตสูงในผู้ป่วยหัวใจล้มเหลวชาวไทยประมาณร้อยละ 65",
        "is_answerable": True,
        "stress_point": "epidemiological_statistic"
    },
    {
        "id": "REAL-HOLD2-34",
        "document_name": "Guideline2024.pdf",
        "page_reference": "85",
        "category": "bariatric_surgery_criteria",
        "question": "ในการรักษาผู้ป่วยโรคอ้วนที่มีโรคร่วมตามแนวทางเวชปฏิบัติ 2567 อาจพิจารณาวิธีการผ่าตัด Bariatric surgery ในผู้ป่วยที่มีดัชนีมวลกาย (BMI) เท่าใด?",
        "ground_truth": "พิจารณาผ่าตัดหากมีดัชนีมวลกายตั้งแต่ 40 กก./ม2 ขึ้นไป หรือมีดัชนีมวลกายระหว่าง 35 ถึง 39.9 กก./ม2 ที่มีโรคร่วม หรือในผู้ป่วยเบาหวานชนิดที่ 2 ที่มีดัชนีมวลกายตั้งแต่ 30 กก./ม2 ขึ้นไปและคุมน้ำตาลได้ไม่ดีพอ",
        "is_answerable": True,
        "stress_point": "bmi_clinical_thresholds"
    },
    {
        "id": "REAL-HOLD2-35",
        "document_name": "Guideline2024.pdf",
        "page_reference": "1-153",
        "category": "negative_guardrail",
        "question": "ตามแนวทางการรักษาโรคความดันโลหิตสูง พ.ศ. 2567 แนะนำให้ผู้ป่วยทุกคนหยุดรับประทานยาลดความดันโลหิตทันทีเมื่อเข้าสู่ฤดูหนาวหรือไม่?",
        "ground_truth": "ไม่พบข้อแนะนำดังกล่าวในแนวทางเวชปฏิบัติ และไม่มีคำแนะนำให้หยุดยาลดความดันโลหิตในฤดูหนาว",
        "is_answerable": False,
        "stress_point": "anti_hallucination_guardrail"
    },

    # ── Document 8: 2.-สิ่งที่ส่งมาด้วย1_PRD_GD-Catalog-Guideline-v.06.pdf ──
    {
        "id": "REAL-HOLD2-36",
        "document_name": "2.-สิ่งที่ส่งมาด้วย1_PRD_GD-Catalog-Guideline-v.06.pdf",
        "page_reference": "8",
        "category": "dga_standards_framework",
        "question": "แนวทางการจัดทำบัญชีข้อมูลภาครัฐ เวอร์ชัน 2.0 ได้จัดทำขึ้นตามมาตรฐานและแนวทางแห่ง มรด. (มาตรฐานรัฐบาลดิจิทัล) ฉบับใดบ้าง (ระบุ 3 ฉบับแรก)?",
        "ground_truth": "จัดทำตาม มรด. 4-1 : 2565 (การจัดทำนโยบายการบริหารจัดการข้อมูล), มรด. 4-2 : 2565 (แนวปฏิบัติการบริหารจัดการข้อมูล) และ มรด. 5 : 2565",
        "is_answerable": True,
        "stress_point": "standards_citation_extraction"
    },
    {
        "id": "REAL-HOLD2-37",
        "document_name": "2.-สิ่งที่ส่งมาด้วย1_PRD_GD-Catalog-Guideline-v.06.pdf",
        "page_reference": "25",
        "category": "covid_data_catalog",
        "question": "ตามตัวอย่างการประยุกต์ใช้ในสถานการณ์โควิด-19 การรวบรวมบัญชีข้อมูลทั้งหมดขึ้นไว้ในระบบใดตามรูปที่ 6?",
        "ground_truth": "รวบรวมบัญชีข้อมูลทั้งหมดขึ้นไว้ในระบบ COVID-Data Catalog เพื่อใช้วิเคราะห์และนำเสนอผ่านกระดานอัตโนมัติ (Dashboard)",
        "is_answerable": True,
        "stress_point": "applied_usecase_identification"
    },
    {
        "id": "REAL-HOLD2-38",
        "document_name": "2.-สิ่งที่ส่งมาด้วย1_PRD_GD-Catalog-Guideline-v.06.pdf",
        "page_reference": "32",
        "category": "dataset_selection_process",
        "question": "ในการเลือกชุดข้อมูลเพื่อจัดทำบัญชีข้อมูล คณะทำงานด้านข้อมูลควรเริ่มต้นดำเนินการอย่างไรตามข้อ 2?",
        "ground_truth": "ควรเริ่มต้นจากการจัดหมวดหมู่ความสัมพันธ์ระหว่างข้อมูลกับกระบวนการปฏิบัติทั้งหมดของหน่วยงาน เพื่อให้เห็นภาพรวมของกระบวนการและชุดข้อมูลที่หน่วยงานใช้ในการดำเนินงานตามธรรมาภิบาลข้อมูลภาครัฐ",
        "is_answerable": True,
        "stress_point": "governance_workflow_steps"
    },
    {
        "id": "REAL-HOLD2-39",
        "document_name": "2.-สิ่งที่ส่งมาด้วย1_PRD_GD-Catalog-Guideline-v.06.pdf",
        "page_reference": "55",
        "category": "data_quality_assurance",
        "question": "ตามแนวทางการจัดทำบัญชีข้อมูลภาครัฐ ในการประกันคุณภาพข้อมูล (Data Quality Assurance) คณะทำงานด้านข้อมูลควรวางแผนและกำหนดสิ่งใดบ้าง?",
        "ground_truth": "ควรวางแผนการประกันคุณภาพข้อมูล โดยระบุเกณฑ์การวัดคุณภาพสำหรับข้อมูลแต่ละชุด กำหนดตัวชี้วัด (KPIs) ที่ใช้วัดคุณภาพ รวมถึงกลไกการตรวจสอบคุณภาพที่ชัดเจน",
        "is_answerable": True,
        "stress_point": "quality_assurance_planning"
    },
    {
        "id": "REAL-HOLD2-40",
        "document_name": "2.-สิ่งที่ส่งมาด้วย1_PRD_GD-Catalog-Guideline-v.06.pdf",
        "page_reference": "1-73",
        "category": "negative_guardrail",
        "question": "ตามแนวทาง GD-Catalog กำหนดให้ทุกหน่วยงานรัฐต้องเปิดเผยข้อมูลรหัสผ่านระบบคอมพิวเตอร์และกุญแจเข้ารหัสลับต่อสาธารณะบนเว็บไซต์หรือไม่?",
        "ground_truth": "ไม่พบข้อกำหนดดังกล่าวในแนวทางฯ และแนวทางฯ ห้ามเปิดเผยข้อมูลความมั่นคงปลอดภัยหรือรหัสผ่านต่อสาธารณะ",
        "is_answerable": False,
        "stress_point": "anti_hallucination_guardrail"
    },

    # ── Document 9: MPR_2569_Q2.pdf (BOT Monetary Policy Report) ──
    {
        "id": "REAL-HOLD2-41",
        "document_name": "MPR_2569_Q2.pdf",
        "page_reference": "10",
        "category": "us_section_301_tariffs",
        "question": "ตามรายงานนโยบายการเงิน ในวันที่ 2 มิ.ย. 69 สำนักงานผู้แทนการค้าสหรัฐฯ (USTR) เสนอให้มีการตั้งภาษีตามมาตรา 301 รายประเทศในอัตราเท่าใดสำหรับประเทศไทย?",
        "ground_truth": "USTR เสนอให้มีการตั้งภาษีรายประเทศ 10 - 12.5% โดยประเทศไทยถูกเสนอให้เก็บในอัตรา 12.5%",
        "is_answerable": True,
        "stress_point": "tariff_rate_numeric_lookup"
    },
    {
        "id": "REAL-HOLD2-42",
        "document_name": "MPR_2569_Q2.pdf",
        "page_reference": "20",
        "category": "fiscal_stimulus_consumption",
        "question": "ตามรายงานนโยบายการเงิน มาตรการรัฐใดที่ช่วยพยุงกำลังซื้อและการบริโภคภาคเอกชนในระยะสั้นของไตรมาส 2 ปี 2569?",
        "ground_truth": "มาตรการรัฐ 'ไทยช่วยไทยพลัส' ช่วยพยุงกำลังซื้อและกระตุ้นการใช้จ่ายในระยะสั้น โดยยอดขายใน 8 วันแรกเพิ่มขึ้นถึง 2 เท่าของช่วงปกติ",
        "is_answerable": True,
        "stress_point": "government_measure_named_entity"
    },
    {
        "id": "REAL-HOLD2-43",
        "document_name": "MPR_2569_Q2.pdf",
        "page_reference": "30",
        "category": "inflation_upside_risks",
        "question": "ตามรายงานนโยบายการเงิน ปัจจัยเสี่ยงด้านสูง (Upside risks) ต่อประมาณการเงินเฟ้อของไทยในปี 2569 และ 2570 มีอะไรบ้าง?",
        "ground_truth": "ปัจจัยเสี่ยงด้านสูง ได้แก่ ราคาน้ำมันดิบและการส่งผ่านต้นทุนมากกว่าที่คาด และสถานการณ์ El Niño ที่ทำให้ราคาอาหารสดเพิ่มขึ้นมากกว่าที่คาด",
        "is_answerable": True,
        "stress_point": "economic_risk_factors"
    },
    {
        "id": "REAL-HOLD2-44",
        "document_name": "MPR_2569_Q2.pdf",
        "page_reference": "42",
        "category": "cpi_weights",
        "question": "ตามรายงานนโยบายการเงิน ไตรมาส 2 ปี 2569 น้ำหนักของหมวดสินค้าและหมวดบริการในดัชนีราคาผู้บริโภค (CPI) ของไทย คิดเป็นสัดส่วนร้อยละเท่าใด?",
        "ground_truth": "ในดัชนีราคาผู้บริโภค (CPI) ของไทย หมวดสินค้ามีสัดส่วนร้อยละ 56 และหมวดบริการมีสัดส่วนร้อยละ 44",
        "is_answerable": True,
        "stress_point": "cpi_weight_percentages"
    },
    {
        "id": "REAL-HOLD2-45",
        "document_name": "MPR_2569_Q2.pdf",
        "page_reference": "1-56",
        "category": "negative_guardrail",
        "question": "ตามรายงานนโยบายการเงิน คณะกรรมการนโยบายการเงิน (กนง.) มีมติให้ยุบธนาคารแห่งประเทศไทยและโอนอำนาจบริหารเงินตราทั้งหมดให้กระทรวงมหาดไทยหรือไม่?",
        "ground_truth": "ไม่พบข้อมูลดังกล่าวในรายงาน และไม่มีมติให้ยุบธนาคารแห่งประเทศไทย",
        "is_answerable": False,
        "stress_point": "anti_hallucination_guardrail"
    },

    # ── Document 10: CELEX_32016R0679_EN_TXT.pdf (EU GDPR) ──
    {
        "id": "REAL-HOLD2-46",
        "document_name": "CELEX_32016R0679_EN_TXT.pdf",
        "page_reference": "36",
        "category": "gdpr_data_principles",
        "question": "Under Article 5(1)(e) and 5(1)(f) of the GDPR, what are the principles of 'storage limitation' and 'integrity and confidentiality'?",
        "ground_truth": "'Storage limitation' requires that personal data be kept in a form permitting identification of data subjects for no longer than is necessary for the purposes for which they are processed. 'Integrity and confidentiality' requires that data be processed in a manner ensuring appropriate security, including protection against unauthorised or unlawful processing and accidental loss, destruction or damage.",
        "is_answerable": True,
        "stress_point": "article_5_principles_definition"
    },
    {
        "id": "REAL-HOLD2-47",
        "document_name": "CELEX_32016R0679_EN_TXT.pdf",
        "page_reference": "40",
        "category": "data_subject_request_timeline",
        "question": "Under Article 12(3) of the GDPR, within what timeframe must the controller provide information on action taken on a data subject request, and by how long can it be extended?",
        "ground_truth": "The controller must provide information without undue delay and in any event within one month of receipt of the request. That period may be extended by two further months where necessary, taking into account the complexity and number of requests.",
        "is_answerable": True,
        "stress_point": "statutory_response_deadline"
    },
    {
        "id": "REAL-HOLD2-48",
        "document_name": "CELEX_32016R0679_EN_TXT.pdf",
        "page_reference": "48",
        "category": "data_protection_by_design",
        "question": "Under Article 25(1) of the GDPR, what obligation is placed on the controller regarding 'Data protection by design and by default'?",
        "ground_truth": "The controller must, both at the time of determining the means for processing and at the time of the processing itself, implement appropriate technical and organisational measures, such as pseudonymisation, designed to implement data-protection principles effectively and protect data subject rights.",
        "is_answerable": True,
        "stress_point": "dp_by_design_obligations"
    },
    {
        "id": "REAL-HOLD2-49",
        "document_name": "CELEX_32016R0679_EN_TXT.pdf",
        "page_reference": "65",
        "category": "international_cooperation",
        "question": "Under Article 50 of the GDPR, what is the title and purpose of the provision regarding third countries and international organisations?",
        "ground_truth": "Article 50 is entitled 'International cooperation for the protection of personal data', directing the Commission and supervisory authorities to take appropriate steps to develop international cooperation mechanisms, provide mutual assistance, and engage relevant stakeholders.",
        "is_answerable": True,
        "stress_point": "article_heading_and_scope"
    },
    {
        "id": "REAL-HOLD2-50",
        "document_name": "CELEX_32016R0679_EN_TXT.pdf",
        "page_reference": "1-88",
        "category": "negative_guardrail",
        "question": "Does the GDPR require that every data controller in the EU establish a mandatory physical prison cell on its corporate premises for violators?",
        "ground_truth": "The GDPR contains no requirement for data controllers to establish physical prison cells on corporate premises.",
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
