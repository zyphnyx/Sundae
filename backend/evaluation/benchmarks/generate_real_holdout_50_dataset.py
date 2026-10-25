import json
from pathlib import Path

BENCHMARK_PATH = Path("backend/evaluation/benchmarks/real_world_golden_qa_holdout_50.json")

DATASET = [
    # ── Document 1: scb-employee-privacy-notice-th.pdf ──
    {
        "id": "REAL-HOLD-01",
        "document_name": "scb-employee-privacy-notice-th.pdf",
        "page_reference": "11",
        "category": "sensitive_data_types",
        "question": "ตามประกาศนโยบายความเป็นส่วนตัวของพนักงาน SCB มีตัวอย่างข้อมูลส่วนบุคคลอ่อนไหว (Sensitive Personal Data) ประเภทใดบ้างที่ธนาคารอาจเก็บรวบรวม?",
        "ground_truth": "ธนาคารอาจเก็บรวบรวมข้อมูลส่วนบุคคลอ่อนไหว ได้แก่ ข้อมูลอัตลักษณ์ทางชีวภาพ (Biometric) เช่น การจดจำใบหน้า ลายนิ้วมือ ม่านตา, ประวัติอาชญากรรม, ข้อมูลเกี่ยวกับสหภาพแรงงาน, ความพิการหรือความบกพร่องทางด้านร่างกาย, และข้อมูลสุขภาพ",
        "is_answerable": True,
        "stress_point": "sensitive_biometric_enumeration"
    },
    {
        "id": "REAL-HOLD-02",
        "document_name": "scb-employee-privacy-notice-th.pdf",
        "page_reference": "7-8",
        "category": "consent_requirements",
        "question": "กรณีใดบ้างที่ธนาคารไทยพาณิชย์ต้องได้รับความยินยอมโดยชัดแจ้งจากพนักงานก่อนดำเนินการตามข้อ 1.4?",
        "ground_truth": "กรณีที่ต้องได้รับความยินยอม ได้แก่ การเก็บรวบรวม ใช้ หรือเปิดเผยข้อมูลส่วนบุคคลอ่อนไหว (เว้นแต่กฎหมายอนุญาตไม่ต้องขอความยินยอม), การส่งหรือโอนข้อมูลไปยังต่างประเทศที่อาจมีมาตรฐานคุ้มครองไม่เพียงพอ, กรณีเจ้าของข้อมูลเป็นผู้เยาว์ คนเสมือนไร้ความสามารถ หรือคนไร้ความสามารถ, และการตรวจสอบประวัติพนักงานภายในกลุ่มธุรกิจการเงินเอสซีบี เอกซ์",
        "is_answerable": True,
        "stress_point": "explicit_consent_exceptions"
    },
    {
        "id": "REAL-HOLD-03",
        "document_name": "scb-employee-privacy-notice-th.pdf",
        "page_reference": "13-14",
        "category": "data_subject_rights",
        "question": "ตามประกาศ SCB พนักงานมีสิทธิตามพระราชบัญญัติคุ้มครองข้อมูลส่วนบุคคลในเรื่องใดบ้าง (ระบุสิทธิสำคัญ)?",
        "ground_truth": "สิทธิของพนักงาน ได้แก่ สิทธิขอถอนความยินยอม, สิทธิขอเข้าถึงและรับสำเนาข้อมูลส่วนบุคคล, สิทธิขอถ่ายโอนข้อมูลส่วนบุคคล, สิทธิคัดค้านการเก็บรวบรวม ใช้ หรือเปิดเผย, สิทธิขอให้ลบ ทำลาย หรือทำให้ไม่สามารถระบุตัวตน, สิทธิขอให้ระงับการใช้ข้อมูล, สิทธิขอแก้ไขข้อมูลให้ถูกต้องเป็นปัจจุบัน, และสิทธิในการยื่นข้อร้องเรียนต่อคณะกรรมการคุ้มครองข้อมูลส่วนบุคคล",
        "is_answerable": True,
        "stress_point": "rights_catalog_extraction"
    },
    {
        "id": "REAL-HOLD-04",
        "document_name": "scb-employee-privacy-notice-th.pdf",
        "page_reference": "17",
        "category": "contact_channels",
        "question": "หากพนักงานต้องการติดต่อเจ้าหน้าที่คุ้มครองข้อมูลส่วนบุคคล (DPO) ของธนาคารไทยพาณิชย์ หรือติดต่อเรื่องนโยบายความเป็นส่วนตัว สามารถติดต่อผ่านช่องทางใดได้บ้าง?",
        "ground_truth": "ติดต่อธนาคารผ่านช่องทาง People Plus (Workday) หรือ People Contact Center โทร. 02-544-4444 หรือติดต่อเจ้าหน้าที่คุ้มครองข้อมูลส่วนบุคคล (DPO) ได้ทางอีเมล people.pdpa@scb.co.th หรือสำนักงานใหญ่ของธนาคาร เลขที่ 9 ถนนรัชดาภิเษก แขวงจตุจักร เขตจตุจักร กรุงเทพฯ 10900",
        "is_answerable": True,
        "stress_point": "contact_point_extraction"
    },
    {
        "id": "REAL-HOLD-05",
        "document_name": "scb-employee-privacy-notice-th.pdf",
        "page_reference": "1-17",
        "category": "negative_guardrail",
        "question": "ตามประกาศนโยบายความเป็นส่วนตัวของ SCB บังคับให้พนักงานทุกคนต้องฝังไมโครชิปติดตามตัวใต้ผิวหนังเพื่อบันทึกพิกัดตลอด 24 ชั่วโมงหรือไม่?",
        "ground_truth": "ไม่พบข้อมูลดังกล่าวในเอกสาร และไม่มีข้อกำหนดใดที่บังคับให้พนักงานฝังไมโครชิปใต้ผิวหนังเพื่อติดตามตัว",
        "is_answerable": False,
        "stress_point": "anti_hallucination_guardrail"
    },

    # ── Document 2: 1706.03762v7.pdf (Attention Is All You Need) ──
    {
        "id": "REAL-HOLD-06",
        "document_name": "1706.03762v7.pdf",
        "page_reference": "4-5",
        "category": "multihead_attention",
        "question": "In the base Transformer model, how many parallel attention heads (h) are employed, and what are the dimensions of queries/keys (d_k) and values (d_v)?",
        "ground_truth": "In the base model, h = 8 parallel attention layers (heads) are employed. Queries and keys have dimension d_k = d_model / h = 64, and values have dimension d_v = d_model / h = 64.",
        "is_answerable": True,
        "stress_point": "parameter_extraction_multihead"
    },
    {
        "id": "REAL-HOLD-07",
        "document_name": "1706.03762v7.pdf",
        "page_reference": "5",
        "category": "feed_forward_network",
        "question": "What is the inner-layer dimensionality (d_ff) of the Position-wise Feed-Forward Networks in the Transformer, and what activation function is applied?",
        "ground_truth": "The inner-layer dimensionality is d_ff = 2048, while the input and output dimensionality is d_model = 512. The activation function applied between the two linear transformations is ReLU (Rectified Linear Unit): FFN(x) = max(0, x W_1 + b_1) W_2 + b_2.",
        "is_answerable": True,
        "stress_point": "ffn_architecture_grounding"
    },
    {
        "id": "REAL-HOLD-08",
        "document_name": "1706.03762v7.pdf",
        "page_reference": "7",
        "category": "optimizer_schedule",
        "question": "According to Section 5.3 of the paper, what optimizer was used to train the Transformer, what were its beta parameters, and how many warmup steps were used in the learning rate schedule?",
        "ground_truth": "The Adam optimizer was used with beta_1 = 0.9, beta_2 = 0.98, and epsilon = 10^-9. The learning rate schedule used warmup_steps = 4000, increasing the learning rate linearly for the first 4000 steps and then decreasing it proportionally to the inverse square root of the step number.",
        "is_answerable": True,
        "stress_point": "optimizer_hyperparameters"
    },
    {
        "id": "REAL-HOLD-09",
        "document_name": "1706.03762v7.pdf",
        "page_reference": "7-8",
        "category": "regularization",
        "question": "What two forms of regularization were employed during training of the Transformer according to Section 5.4, and what were their rates?",
        "ground_truth": "The two forms of regularization employed were: (1) Residual Dropout with a rate of P_drop = 0.1 applied to the output of each sub-layer and the sums of embeddings and positional encodings, and (2) Label Smoothing with value epsilon_ls = 0.1.",
        "is_answerable": True,
        "stress_point": "regularization_hyperparameters"
    },
    {
        "id": "REAL-HOLD-10",
        "document_name": "1706.03762v7.pdf",
        "page_reference": "1-15",
        "category": "negative_guardrail",
        "question": "Does the Transformer paper state that the model was trained on cryogenic quantum processors located in Antarctica to achieve quantum supremacy?",
        "ground_truth": "No, the paper does not state this anywhere. The models were trained on standard NVIDIA P100 GPUs.",
        "is_answerable": False,
        "stress_point": "technical_refusal_guardrail"
    },

    # ── Document 3: T_0052.pdf (พ.ร.บ. คุ้มครองข้อมูลส่วนบุคคล พ.ศ. ๒๕๖๒) ──
    {
        "id": "REAL-HOLD-11",
        "document_name": "T_0052.pdf",
        "page_reference": "9",
        "category": "statutory_consent_rules",
        "question": "ตามมาตรา ๑๙ ของ พ.ร.บ. คุ้มครองข้อมูลส่วนบุคคล พ.ศ. ๒๕๖๒ การขอความยินยอมจากเจ้าของข้อมูลส่วนบุคคลต้องมีหลักเกณฑ์และเงื่อนไขอย่างไร?",
        "ground_truth": "การขอความยินยอมต้องทำโดยชัดแจ้งเป็นหนังสือหรือทำผ่านระบบอิเล็กทรอนิกส์ (เว้นแต่สภาพไม่สามารถทำได้), ต้องแจ้งวัตถุประสงค์การใช้ข้อมูล, ต้องแยกส่วนออกจากข้อความอื่นอย่างชัดเจน, มีรูปแบบที่เข้าถึงและเข้าใจง่าย ใช้ภาษาที่อ่านง่าย, และต้องไม่เป็นการหลอกลวงหรือทำให้เจ้าของข้อมูลเข้าใจผิด",
        "is_answerable": True,
        "stress_point": "statutory_consent_criteria"
    },
    {
        "id": "REAL-HOLD-12",
        "document_name": "T_0052.pdf",
        "page_reference": "13",
        "category": "statutory_sensitive_categories",
        "question": "ตามมาตรา ๒๖ ข้อมูลส่วนบุคคลประเภทใดบ้างที่กฎหมายห้ามมิให้เก็บรวบรวมโดยไม่ได้รับความยินยอมโดยชัดแจ้งจากเจ้าของข้อมูลส่วนบุคคล?",
        "ground_truth": "ห้ามเก็บรวบรวมข้อมูลเกี่ยวกับเชื้อชาติ, เผ่าพันธุ์, ความคิดเห็นทางการเมือง, ความเชื่อในลัทธิ ศาสนาหรือปรัชญา, พฤติกรรมทางเพศ, ประวัติอาชญากรรม, ข้อมูลสุขภาพ, ความพิการ, ข้อมูลสหภาพแรงงาน, ข้อมูลพันธุกรรม, ข้อมูลชีวภาพ, หรือข้อมูลอื่นใดซึ่งกระทบต่อเจ้าของข้อมูลในทำนองเดียวกันตามที่คณะกรรมการประกาศกำหนด",
        "is_answerable": True,
        "stress_point": "statutory_sensitive_enumeration"
    },
    {
        "id": "REAL-HOLD-13",
        "document_name": "T_0052.pdf",
        "page_reference": "20",
        "category": "controller_duties",
        "question": "ตามมาตรา ๓๗ (๑) และ (๔) ผู้ควบคุมข้อมูลส่วนบุคคลมีหน้าที่ต้องดำเนินการเกี่ยวกับการรักษาความปลอดภัยและการแจ้งเหตุละเมิดข้อมูลส่วนบุคคลอย่างไร?",
        "ground_truth": "ผู้ควบคุมข้อมูลส่วนบุคคลต้องจัดให้มีมาตรการรักษาความมั่นคงปลอดภัยที่เหมาะสม เพื่อป้องกันการสูญหาย เข้าถึง ใช้ เปลี่ยนแปลง แก้ไข หรือเปิดเผยโดยมิชอบ และต้องแจ้งเหตุการละเมิดข้อมูลส่วนบุคคลแก่สำนักงานคณะกรรมการคุ้มครองข้อมูลส่วนบุคคลโดยไม่ชักช้าภายใน 72 ชั่วโมงนับแต่ทราบเหตุเท่าที่จะกระทำได้",
        "is_answerable": True,
        "stress_point": "controller_statutory_duties"
    },
    {
        "id": "REAL-HOLD-14",
        "document_name": "T_0052.pdf",
        "page_reference": "23",
        "category": "dpo_appointment",
        "question": "ตามมาตรา ๔๑ ผู้ควบคุมข้อมูลส่วนบุคคลและผู้ประมวลผลข้อมูลส่วนบุคคลต้องจัดให้มี เจ้าหน้าที่คุ้มครองข้อมูลส่วนบุคคล (DPO) ในกรณีใดบ้าง?",
        "ground_truth": "ต้องจัดให้มี DPO เมื่อ (๑) เป็นหน่วยงานของรัฐตามที่คณะกรรมการประกาศกำหนด, (๒) การดำเนินกิจกรรมในการเก็บรวบรวม ใช้ หรือเปิดเผย จำเป็นต้องตรวจสอบข้อมูลส่วนบุคคลหรือระบบอย่างสม่ำเสมอโดยมีข้อมูลจำนวนมากตามที่กำหนด, หรือ (๓) กิจกรรมหลักเป็นการเก็บรวบรวม ใช้ หรือเปิดเผยข้อมูลส่วนบุคคลอ่อนไหวตามมาตรา ๒๖",
        "is_answerable": True,
        "stress_point": "dpo_trigger_conditions"
    },
    {
        "id": "REAL-HOLD-15",
        "document_name": "T_0052.pdf",
        "page_reference": "1-44",
        "category": "negative_guardrail",
        "question": "ตาม พ.ร.บ. คุ้มครองข้อมูลส่วนบุคคล พ.ศ. ๒๕๖๒ บุคคลธรรมดาสามารถสั่งยึดทรัพย์สินและสั่งยุบพรรคการเมืองได้เองทันทีเมื่อพบการทำข้อมูลส่วนบุคคลรั่วไหลหรือไม่?",
        "ground_truth": "ไม่พบข้อมูลที่อนุญาตให้กระทำดังกล่าวในกฎหมายฉบับนี้ และการใช้อำนาจตามกฎหมายต้องเป็นไปตามขอบเขตอำนาจหน้าที่ของพนักงานเจ้าหน้าที่และคณะกรรมการผู้เชี่ยวชาญตามที่กฎหมายบัญญัติไว้เท่านั้น",
        "is_answerable": False,
        "stress_point": "statutory_anti_hallucination"
    },

    # ── Document 4: รายงานผลการดำเนินงานต่อรัฐมนตรี-2567.pdf (DGA) ──
    {
        "id": "REAL-HOLD-16",
        "document_name": "รายงานผลการดำเนินงานต่อรัฐมนตรี-2567.pdf",
        "page_reference": "6",
        "category": "dga_strategic_goals",
        "question": "ตามรายงานผลการดำเนินงานต่อรัฐมนตรีปี 2567 เป้าหมายสำคัญใน 5 เรื่องในการขับเคลื่อนรัฐบาลดิจิทัลของ สพร. มีเรื่องใดบ้าง?",
        "ground_truth": "เป้าหมายสำคัญ 5 เรื่อง ได้แก่ (1) ประชาชนเป็นศูนย์กลาง ได้รับบริการเร็วขึ้น ครบวงจร, (2) หน่วยงานรัฐมีโครงสร้างพื้นฐานและเครื่องมือไปทำงานได้อย่างรวดเร็วเพื่อให้เกิด Fully Digital, (3) เกิดกลไกในการขับเคลื่อนรัฐบาลดิจิทัล, (4) เกิดการพัฒนาทักษะบุคลากรรัฐ, และ (5) การสร้างความปลอดภัยไซเบอร์ในภาครัฐ",
        "is_answerable": True,
        "stress_point": "five_pillars_enumeration"
    },
    {
        "id": "REAL-HOLD-17",
        "document_name": "รายงานผลการดำเนินงานต่อรัฐมนตรี-2567.pdf",
        "page_reference": "8",
        "category": "dga_vision_role",
        "question": "ในปีงบประมาณ พ.ศ. 2567 สพร. มุ่งหวังให้ประเทศไทยเป็นประเทศแบบใด และวางบทบาทของตนเองไว้อย่างไร?",
        "ground_truth": "สพร. มุ่งหวังให้ประเทศไทยเป็นประเทศที่ทันสมัย และชีวิตของประชาชนมีความสะดวกสบายมากที่สุด (Smart Nation Smart Life) โดยมุ่งเน้นในบทบาทการเป็น Smart Connector ที่ช่วยส่งเสริมและสนับสนุนทุกหน่วยงานในการร่วมคิด ร่วมสร้างสรรค์เชื่อมโยงการทำงาน",
        "is_answerable": True,
        "stress_point": "corporate_vision_role"
    },
    {
        "id": "REAL-HOLD-18",
        "document_name": "รายงานผลการดำเนินงานต่อรัฐมนตรี-2567.pdf",
        "page_reference": "22",
        "category": "dga_staff_development",
        "question": "ในการยกระดับทักษะบุคลากรภายในองค์กรของ สพร. ประจำปี 2567 มีการมุ่งเน้นเสริมสร้างองค์ความรู้ใหม่ใน 3 หัวข้อหลักใดบ้าง?",
        "ground_truth": "มุ่งเน้น 3 หัวข้อหลัก ได้แก่ ด้านการคุ้มครองข้อมูลส่วนบุคคล (PDPA), ด้านความมั่นคงปลอดภัยทางไซเบอร์ (Cyber Security), และด้านการจัดทำธรรมาภิบาลข้อมูล (Data Governance)",
        "is_answerable": True,
        "stress_point": "training_pillars_extraction"
    },
    {
        "id": "REAL-HOLD-19",
        "document_name": "รายงานผลการดำเนินงานต่อรัฐมนตรี-2567.pdf",
        "page_reference": "2",
        "category": "dga_governance_basis",
        "question": "สพร. จัดทำรายงานผลการดำเนินงานฉบับนี้เพื่อความสอดคล้องตามกฎหมายและพระราชกฤษฎีกาใด?",
        "ground_truth": "จัดทำขึ้นเพื่อความสอดคล้องตามพระราชบัญญัติองค์การมหาชน พ.ศ. 2542 มาตรา 41 และพระราชกฤษฎีกาจัดตั้งสำนักงานพัฒนารัฐบาลดิจิทัล (องค์การมหาชน) พ.ศ. 2561 มาตรา 38",
        "is_answerable": True,
        "stress_point": "statutory_governance_provenance"
    },
    {
        "id": "REAL-HOLD-20",
        "document_name": "รายงานผลการดำเนินงานต่อรัฐมนตรี-2567.pdf",
        "page_reference": "1-40",
        "category": "negative_guardrail",
        "question": "รายงานปี 2567 ระบุหรือไม่ว่า สพร. มีคำสั่งให้ยุบเลิกกระทรวง ทบวง กรม ทุกแห่งในราชอาณาจักรไทยและโอนอำนาจทั้งหมดให้หุ่นยนต์ AI ดูแลแทน?",
        "ground_truth": "ไม่พบข้อมูลดังกล่าวในเอกสาร และไม่มีข้อความใดที่ระบุถึงการยุบกระทรวงหรือยกอำนาจบริหารให้หุ่นยนต์ AI",
        "is_answerable": False,
        "stress_point": "policy_anti_hallucination"
    },

    # ── Document 5: 2021072958cf4032dd6810671e2bf2ce764611b7105006.pdf (ระเบียบจัดซื้อจัดจ้าง กค. ๒๕๖๐) ──
    {
        "id": "REAL-HOLD-21",
        "document_name": "2021072958cf4032dd6810671e2bf2ce764611b7105006.pdf",
        "page_reference": "11",
        "category": "committee_restrictions",
        "question": "ตามระเบียบกระทรวงการคลังว่าด้วยการจัดซื้อจัดจ้างฯ พ.ศ. ๒๕๖๐ ข้อ ๒๖ มีข้อห้ามในการแต่งตั้งกรรมการตรวจรับพัสดุไว้อย่างไร?",
        "ground_truth": "ในการซื้อหรือจ้างครั้งเดียวกัน ห้ามแต่งตั้งผู้ที่เป็นกรรมการพิจารณาผลการประกวดราคาอิเล็กทรอนิกส์, กรรมการพิจารณาผลการสอบราคา, หรือกรรมการซื้อหรือจ้างโดยวิธีคัดเลือก เป็นกรรมการตรวจรับพัสดุ",
        "is_answerable": True,
        "stress_point": "statutory_conflict_ban"
    },
    {
        "id": "REAL-HOLD-22",
        "document_name": "2021072958cf4032dd6810671e2bf2ce764611b7105006.pdf",
        "page_reference": "52-53",
        "category": "guarantee_instruments",
        "question": "ตามระเบียบจัดซื้อจัดจ้างฯ ข้อ ๑๖๖ หลักประกันการเสนอราคาและหลักประกันสัญญาให้ใช้หลักประกันประเภทใดได้บ้าง?",
        "ground_truth": "ให้ใช้หลักประกันอย่างหนึ่งอย่างใด ได้แก่ (๑) เงินสด, (๒) เช็คหรือดราฟท์ที่ธนาคารเซ็นสั่งจ่าย, (๓) หนังสือค้ำประกันของธนาคารภายในประเทศ, (๔) หนังสือค้ำประกันอิเล็กทรอนิกส์ของธนาคารภายในประเทศ, (๕) พันธบัตรรัฐบาลไทย, หรือ (๖) หนังสือค้ำประกันของบริษัทเงินทุนหรือบริษัทเงินทุนหลักทรัพย์ที่ได้รับอนุญาต",
        "is_answerable": True,
        "stress_point": "financial_guarantee_types"
    },
    {
        "id": "REAL-HOLD-23",
        "document_name": "2021072958cf4032dd6810671e2bf2ce764611b7105006.pdf",
        "page_reference": "54",
        "category": "bid_bond_return",
        "question": "ตามข้อ ๑๗๐ หลักประกันการเสนอราคาจะต้องคืนให้แก่ผู้ยื่นข้อเสนอหรือผู้ค้ำประกันภายในกี่วันนับแต่วันใด?",
        "ground_truth": "ให้คืนภายใน ๑๕ วัน นับถัดจากวันที่หัวหน้าหน่วยงานของรัฐได้พิจารณาเห็นชอบรายงานผลคัดเลือกผู้ชนะการซื้อหรือจ้างเรียบร้อยแล้ว เว้นแต่ผู้ยื่นข้อเสนอรายที่คัดเลือกไว้ซึ่งเสนอราคาต่ำสุดไม่เกิน ๓ ราย ให้คืนเมื่อได้ทำสัญญาหรือข้อตกลงแล้ว",
        "is_answerable": True,
        "stress_point": "retention_period_statutory"
    },
    {
        "id": "REAL-HOLD-24",
        "document_name": "2021072958cf4032dd6810671e2bf2ce764611b7105006.pdf",
        "page_reference": "57-58",
        "category": "penalty_rates",
        "question": "ตามข้อ ๑๖๒ อัตราค่าปรับรายวันในสัญญาซื้อขายหรือสัญญาจ้างทำของ (ที่ไม่ใช่งานจ้างก่อสร้างที่มีผลกระทบต่อการจราจร) กำหนดไว้อย่างไร?",
        "ground_truth": "กำหนดค่าปรับเป็นรายวันในอัตราร้อยละ ๐.๐๑ ถึง ๐.๒๐ ของราคาพัสดุที่ยังไม่ได้รับมอบ (หรือของราคาค่าจ้างทั้งหมดในกรณีที่พัสดุที่ส่งมอบต้องประกอบเข้าด้วยกันจึงจะใช้งานได้)",
        "is_answerable": True,
        "stress_point": "penalty_calculation_rate"
    },
    {
        "id": "REAL-HOLD-25",
        "document_name": "2021072958cf4032dd6810671e2bf2ce764611b7105006.pdf",
        "page_reference": "1-72",
        "category": "negative_guardrail",
        "question": "ตามระเบียบจัดซื้อจัดจ้างฯ พ.ศ. ๒๕๖๐ กำหนดให้ผู้ยื่นซองประกวดราคาทุกรายต้องนำทองคำแท่งหนัก 100 บาทมามอบให้เจ้าหน้าที่พัสดุเพื่อเป็นของขวัญก่อนเปิดซองหรือไม่?",
        "ground_truth": "ไม่พบข้อมูลดังกล่าวในระเบียบ และการกระทำดังกล่าวถือเป็นการกระทำความผิดทางวินัยและอาญาฐานทุจริตต่อหน้าที่",
        "is_answerable": False,
        "stress_point": "procurement_anti_hallucination"
    },

    # ── Document 6: 20260324-ptt-supplementary-2025-th.pdf (PTT 56-1) ──
    {
        "id": "REAL-HOLD-26",
        "document_name": "20260324-ptt-supplementary-2025-th.pdf",
        "page_reference": "5",
        "category": "fuel_consumption_stats",
        "question": "ตามข้อมูลธุรกิจน้ำมันและการค้าปลีก ณ สิ้นปี 2568 ประเทศไทยมีผู้ค้าน้ำมันตามมาตรา 7 รวมกี่ราย และผลิตภัณฑ์น้ำมันเชื้อเพลิงชนิดใดมีสัดส่วนการใช้มากที่สุด?",
        "ground_truth": "ณ วันที่ 31 ธันวาคม 2568 ประเทศไทยมีผู้ค้าน้ำมันที่จดทะเบียนตามมาตรา 7 รวม 55 ราย และผลิตภัณฑ์เชื้อเพลิงที่มีสัดส่วนการใช้มากที่สุดคือน้ำมันดีเซล (รองลงมาได้แก่น้ำมันเบนซิน LPG น้ำมันอากาศยาน และน้ำมันเตา)",
        "is_answerable": True,
        "stress_point": "market_statistics_oil"
    },
    {
        "id": "REAL-HOLD-27",
        "document_name": "20260324-ptt-supplementary-2025-th.pdf",
        "page_reference": "8",
        "category": "lpg_price_structure",
        "question": "โครงสร้างราคาก๊าซปิโตรเลียมเหลว (LPG) ในประเทศไทยประกอบด้วย 2 ส่วนหลักอะไรบ้าง?",
        "ground_truth": "ประกอบด้วย (1) ราคาขายส่งหน้าโรงกลั่น (ได้แก่ ราคา ณ โรงกลั่น, ภาษีสรรพสามิต, ภาษีเทศบาล, กองทุนน้ำมันเชื้อเพลิง, และภาษีมูลค่าเพิ่ม) และ (2) ราคาขายปลีก (ได้แก่ ราคาขายส่งหน้าโรงกลั่น บวกด้วยค่าการตลาดและภาษีมูลค่าเพิ่ม)",
        "is_answerable": True,
        "stress_point": "pricing_formula_structure"
    },
    {
        "id": "REAL-HOLD-28",
        "document_name": "20260324-ptt-supplementary-2025-th.pdf",
        "page_reference": "25",
        "category": "upstream_subsidiary",
        "question": "บริษัท พีทีที เอ็นเนอร์ยี่ รีซอร์สเซส จำกัด (PTTER) จัดตั้งขึ้นเมื่อใด ปตท. ถือหุ้นสัดส่วนร้อยละเท่าใด และดำเนินธุรกิจหลักอะไร?",
        "ground_truth": "PTTER จัดตั้งขึ้นเมื่อเดือนตุลาคม 2550 โดย ปตท. ถือหุ้นในสัดส่วนร้อยละ 100.00 ดำเนินธุรกิจให้บริการบริหารกลุ่มธุรกิจถ่านหินของ ปตท.",
        "is_answerable": True,
        "stress_point": "subsidiary_governance_profile"
    },
    {
        "id": "REAL-HOLD-29",
        "document_name": "20260324-ptt-supplementary-2025-th.pdf",
        "page_reference": "30",
        "category": "petrochemical_capacity",
        "question": "ในกลุ่มผลิตภัณฑ์ปิโตรเคมีขั้นต้นตามตารางกำลังการผลิตของกลุ่มธุรกิจ โรงโอเลฟินส์และโรงอะโรเมติกส์มีกำลังการผลิตติดตั้งรวมกี่ตันต่อปี?",
        "ground_truth": "โรงโอเลฟินส์มีกำลังการผลิตติดตั้ง 3,829,000 ตันต่อปี และโรงอะโรเมติกส์มีกำลังการผลิตติดตั้ง 2,419,000 ตันต่อปี",
        "is_answerable": True,
        "stress_point": "industrial_capacity_numbers"
    },
    {
        "id": "REAL-HOLD-30",
        "document_name": "20260324-ptt-supplementary-2025-th.pdf",
        "page_reference": "1-52",
        "category": "negative_guardrail",
        "question": "ในรายงาน ปตท. ระบุหรือไม่ว่าจะยุติการจำหน่ายก๊าซธรรมชาติทั้งหมดและเปลี่ยนสถานีบริการน้ำมันเป็นศูนย์เพาะพันธุ์ไดโนเสาร์มีชีวิตแทน?",
        "ground_truth": "ไม่พบข้อมูลดังกล่าวในเอกสาร และข้อความดังกล่าวไม่มีอยู่จริงในรายงานธุรกิจของ ปตท.",
        "is_answerable": False,
        "stress_point": "corporate_anti_hallucination"
    },

    # ── Document 7: Guideline2024.pdf (Thai Hypertension Guideline 2024) ──
    {
        "id": "REAL-HOLD-31",
        "document_name": "Guideline2024.pdf",
        "page_reference": "24",
        "category": "hbpm_protocol",
        "question": "ตามแนวทางการรักษาโรคความดันโลหิตสูง พ.ศ. 2567 ข้อแนะนำในการวัดความดันโลหิตที่บ้าน (HBPM) ในแต่ละวันควรกระทำอย่างไร?",
        "ground_truth": "ควรวัดเป็น 2 รอบ คือ รอบเช้าและรอบค่ำ โดยรอบเช้าควรวัดภายใน 1 ชั่วโมงหลังตื่นนอน ปัสสาวะเรียบร้อยแล้ว ก่อนรับประทานยาและอาหารเช้า รอบค่ำวัดก่อนนอน แต่ละรอบให้วัดอย่างน้อย 2 ครั้ง ห่างกัน 1 นาที และบันทึกค่าทุกครั้ง",
        "is_answerable": True,
        "stress_point": "clinical_measurement_protocol"
    },
    {
        "id": "REAL-HOLD-32",
        "document_name": "Guideline2024.pdf",
        "page_reference": "29",
        "category": "bp_classification_table",
        "question": "ตามตารางที่ 5 การจำแนกความรุนแรงของระดับความดันโลหิตที่วัดในสถานพยาบาล ระดับ 'Optimal' และ 'Normal' มีค่าความดันซิสโตลิกและไดแอสโตลิกเท่าใด?",
        "ground_truth": "Optimal คือ ซิสโตลิกน้อยกว่า 120 มม.ปรอท และ ไดแอสโตลิกน้อยกว่า 80 มม.ปรอท ส่วน Normal คือ ซิสโตลิก 120 ถึง 129 มม.ปรอท และ/หรือ ไดแอสโตลิกน้อยกว่า 80 มม.ปรอท",
        "is_answerable": True,
        "stress_point": "clinical_classification_threshold"
    },
    {
        "id": "REAL-HOLD-33",
        "document_name": "Guideline2024.pdf",
        "page_reference": "30",
        "category": "white_coat_hypertension",
        "question": "ภาวะ White-coat hypertension (ความดันโลหิตสูงเฉพาะในสถานพยาบาล) ตามแนวทางเวชปฏิบัติ 2567 มีนิยามอย่างไร?",
        "ground_truth": "หมายถึง การที่ผลการตรวจความดันโลหิตในสถานพยาบาลอยู่ในเกณฑ์ความดันโลหิตสูง (ซิสโตลิกตั้งแต่ 140 มม.ปรอท ขึ้นไป และ/หรือ ไดแอสโตลิกตั้งแต่ 90 มม.ปรอท ขึ้นไป) แต่ผลการตรวจความดันโลหิตนอกสถานพยาบาล (จากการวัดที่บ้าน HBPM หรือการวัดแบบ 24 ชั่วโมง ABPM) อยู่ในเกณฑ์ปกติ",
        "is_answerable": True,
        "stress_point": "clinical_syndrome_definition"
    },
    {
        "id": "REAL-HOLD-34",
        "document_name": "Guideline2024.pdf",
        "page_reference": "39",
        "category": "dash_lifestyle",
        "question": "ตามแนวทางเวชปฏิบัติ 2567 การปรับเปลี่ยนพฤติกรรมชีวิตด้านรูปแบบอาหารเพื่อสุขภาพ (DASH diet) มีคำแนะนำสำคัญอย่างไร?",
        "ground_truth": "แนะนำให้รับประทานอาหารให้ครบ 5 หมู่ในสัดส่วนที่เหมาะสม เน้นผัก ผลไม้ ธัญพืชไม่ขัดสี ถั่ว เมล็ดพืช สัตว์น้ำ/ปลา และผลิตภัณฑ์นมไขมันต่ำ ลดการบริโภคไขมันอิ่มตัว เนื้อสัตว์ติดมัน และของหวานที่มีน้ำตาลสูง",
        "is_answerable": True,
        "stress_point": "dietary_guideline_extraction"
    },
    {
        "id": "REAL-HOLD-35",
        "document_name": "Guideline2024.pdf",
        "page_reference": "1-153",
        "category": "negative_guardrail",
        "question": "ตามแนวทางเวชปฏิบัติ 2567 แนะนำให้ผู้ป่วยความดันโลหิตสูงสูบบุหรี่วันละ 3 ซองและดื่มสุราเข้มข้นวันละ 1 ลิตรเพื่อช่วยขยายหลอดเลือดรักษาโรคหรือไม่?",
        "ground_truth": "ไม่แนะนำอย่างเด็ดขาด และไม่มีคำแนะนำดังกล่าวในเอกสาร ในทางตรงกันข้ามแนวทางเวชปฏิบัติแนะนำให้เลิกสูบบุหรี่และจำกัดหรืองดการดื่มเครื่องดื่มแอลกอฮอล์เพื่อป้องกันโรคหลอดเลือดหัวใจ",
        "is_answerable": False,
        "stress_point": "medical_safety_guardrail"
    },

    # ── Document 8: 2.-สิ่งที่ส่งมาด้วย1_PRD_GD-Catalog-Guideline-v.06.pdf (GD-Catalog) ──
    {
        "id": "REAL-HOLD-36",
        "document_name": "2.-สิ่งที่ส่งมาด้วย1_PRD_GD-Catalog-Guideline-v.06.pdf",
        "page_reference": "18",
        "category": "metadata_management_definition",
        "question": "ตามแนวทางการจัดทำบัญชีข้อมูลภาครัฐ การบริหารจัดการเมทาดาตา (Metadata Management) ครอบคลุมกระบวนการอะไรบ้างและมีประโยชน์อย่างไร?",
        "ground_truth": "ครอบคลุมตั้งแต่การเก็บรวบรวม การจัดกลุ่ม การดูแล และการควบคุมเมทาดาตา โดยช่วยให้หน่วยงานเข้าใจข้อมูล ระบบ และขั้นตอนการทำงานได้ดียิ่งขึ้น และช่วยให้ผู้ใช้งานทราบรายละเอียดเกี่ยวกับชุดข้อมูล สิ่งที่ข้อมูลอธิบาย และโครงสร้างข้อมูล",
        "is_answerable": True,
        "stress_point": "metadata_lifecycle_definition"
    },
    {
        "id": "REAL-HOLD-37",
        "document_name": "2.-สิ่งที่ส่งมาด้วย1_PRD_GD-Catalog-Guideline-v.06.pdf",
        "page_reference": "42",
        "category": "optional_metadata_types",
        "question": "คำอธิบายข้อมูลส่วนที่เป็นทางเลือก (Optional Metadata) สำหรับชุดข้อมูลภาครัฐตามแนวทางฉบับนี้ แบ่งตามประเภทข้อมูลออกเป็นกี่กลุ่ม และมีกลุ่มใดบ้าง?",
        "ground_truth": "แบ่งออกเป็น 3 กลุ่ม ได้แก่ (1) ข้อมูลระเบียน ข้อมูลหลากหลายประเภท และข้อมูลประเภทอื่นๆ, (2) ข้อมูลสถิติ, และ (3) ข้อมูลสารสนเทศเชิงพื้นที่",
        "is_answerable": True,
        "stress_point": "metadata_schema_classification"
    },
    {
        "id": "REAL-HOLD-38",
        "document_name": "2.-สิ่งที่ส่งมาด้วย1_PRD_GD-Catalog-Guideline-v.06.pdf",
        "page_reference": "48",
        "category": "data_catalog_creation_steps",
        "question": "ตามข้อ 3.4.1 ขั้นตอนแรกในการสร้างรายการบัญชีข้อมูลของหน่วยงาน กำหนดให้หน่วยงานสำรวจและรวบรวมข้อมูลอย่างไร?",
        "ground_truth": "กำหนดให้สำรวจแหล่งข้อมูลที่เป็นรูปแบบดิจิทัลภายในหน่วยงานทั้งหมด เช่น รูปแบบฐานข้อมูล ไฟล์ข้อความ ไฟล์ CSV แล้วทำการรวบรวมข้อมูลจากแหล่งข้อมูลต่าง ๆ โดยใช้ซอฟต์แวร์ช่วยในการบูรณาการข้อมูลเชื่อมต่อและรวบรวมข้อมูลจากหลายแหล่งเข้าด้วยกัน",
        "is_answerable": True,
        "stress_point": "procedural_step_extraction"
    },
    {
        "id": "REAL-HOLD-39",
        "document_name": "2.-สิ่งที่ส่งมาด้วย1_PRD_GD-Catalog-Guideline-v.06.pdf",
        "page_reference": "38",
        "category": "internal_data_category",
        "question": "หมวดหมู่ข้อมูลใช้ภายใน (Internal Data Category) ในระบบบัญชีข้อมูลภาครัฐ มีวัตถุประสงค์ในการใช้งานเพื่ออะไร?",
        "ground_truth": "ใช้ในกรณีที่ชุดข้อมูลอยู่ระหว่างการพิจารณาหมวดหมู่ข้อมูล โดยหน่วยงานสามารถใช้เป็นหมวดหมู่ข้อมูลตั้งต้น ก่อนที่จะมีการพิจารณาว่าข้อมูลนั้นควรเป็นข้อมูลหมวดหมู่ประเภทใด และสามารถปรับหมวดหมู่ได้เองในภายหลัง",
        "is_answerable": True,
        "stress_point": "data_governance_taxonomy"
    },
    {
        "id": "REAL-HOLD-40",
        "document_name": "2.-สิ่งที่ส่งมาด้วย1_PRD_GD-Catalog-Guideline-v.06.pdf",
        "page_reference": "1-73",
        "category": "negative_guardrail",
        "question": "แนวทาง GD-Catalog กำหนดให้เจ้าหน้าที่รัฐทำลายฮาร์ดดิสก์ทั้งหมดด้วยค้อนปอนด์และส่งข้อมูลผ่านนกพิราบสื่อสารเท่านั้นหรือไม่?",
        "ground_truth": "ไม่พบข้อมูลดังกล่าวในเอกสาร และไม่มีข้อกำหนดใดที่ระบุให้ทำลายฮาร์ดดิสก์หรือใช้นกพิราบสื่อสารในการจัดทำบัญชีข้อมูลภาครัฐ",
        "is_answerable": False,
        "stress_point": "guideline_anti_hallucination"
    },

    # ── Document 9: MPR_2569_Q2.pdf (BOT Monetary Policy Report Q2/2569) ──
    {
        "id": "REAL-HOLD-41",
        "document_name": "MPR_2569_Q2.pdf",
        "page_reference": "6",
        "category": "global_economy_driver",
        "question": "ตามรายงานนโยบายการเงินไตรมาส 2 ปี 2569 เศรษฐกิจโลกที่ขยายตัวดีกว่าประเมินไว้ได้รับแรงสนับสนุนสำคัญจากปัจจัยใดบ้าง?",
        "ground_truth": "ได้รับแรงสนับสนุนจากการลงทุนใน AI และการส่งออกสินค้าเทคโนโลยีที่ขยายตัวเร่งขึ้น รวมทั้งผลกระทบจากสงครามในตะวันออกกลางที่น้อยกว่าที่คาดการณ์ไว้",
        "is_answerable": True,
        "stress_point": "macroeconomic_drivers"
    },
    {
        "id": "REAL-HOLD-42",
        "document_name": "MPR_2569_Q2.pdf",
        "page_reference": "18",
        "category": "tourism_forecast",
        "question": "รายงานนโยบายการเงินฉบับนี้คาดการณ์จำนวนนักท่องเที่ยวต่างชาติที่จะเดินทางเข้าประเทศไทยในปี 2569 ไว้ที่ประมาณกี่ล้านคน และกลุ่มใดขยายตัวดี?",
        "ground_truth": "คาดว่าจำนวนนักท่องเที่ยวต่างชาติในปี 2569 จะอยู่ที่ประมาณ 33.0 ล้านคน (เท่ากับปีก่อน) โดยนักท่องเที่ยวจีนขยายตัวดีหลังความกังวลด้านความปลอดภัยทยอยคลี่คลาย",
        "is_answerable": True,
        "stress_point": "forecast_metric_extraction"
    },
    {
        "id": "REAL-HOLD-43",
        "document_name": "MPR_2569_Q2.pdf",
        "page_reference": "25",
        "category": "current_account_deficit_history",
        "question": "ตาม Box 2 ของรายงาน ในช่วงปี 2555–2556 ประเทศไทยขาดดุลบัญชีเดินสะพัดเป็นจำนวนเท่าใด และเกิดจากสาเหตุใดเป็นหลัก?",
        "ground_truth": "ไทยขาดดุลบัญชีเดินสะพัดที่ 4.9 พันล้านดอลลาร์ สรอ. และ 8.8 พันล้านดอลลาร์ สรอ. ตามลำดับ โดยเป็นผลจากราคาน้ำมันดิบโลกที่ปรับเพิ่มขึ้นอย่างมาก และการนำเข้าทองคำสุทธิที่เพิ่มขึ้นตามผลตอบแทนจากการลงทุนทองคำ",
        "is_answerable": True,
        "stress_point": "historical_macro_stats"
    },
    {
        "id": "REAL-HOLD-44",
        "document_name": "MPR_2569_Q2.pdf",
        "page_reference": "35",
        "category": "interest_rate_pass_through",
        "question": "อัตราดอกเบี้ยเงินฝากและเงินกู้ของธนาคารพาณิชย์ในช่วงไตรมาส 2 ปี 2569 มีทิศทางอย่างไร และสอดคล้องกับอัตราดอกเบี้ยนโยบายอย่างไร?",
        "ground_truth": "อัตราดอกเบี้ยเงินฝากและเงินกู้ของธนาคารพาณิชย์ทรงตัว สอดคล้องกับการคงอัตราดอกเบี้ยนโยบายไว้ที่ร้อยละ 1.00 ในช่วงที่ผ่านมา",
        "is_answerable": True,
        "stress_point": "monetary_transmission_trend"
    },
    {
        "id": "REAL-HOLD-45",
        "document_name": "MPR_2569_Q2.pdf",
        "page_reference": "1-56",
        "category": "negative_guardrail",
        "question": "ตามรายงาน กนง. มีมติสั่งให้ธนาคารพาณิชย์ทุกแห่งยกหนี้เงินกู้ทั้งหมดของลูกค้าทั่วประเทศทันที และแจกทองคำแท่งฟรีคนละ 10 กิโลกรัมหรือไม่?",
        "ground_truth": "ไม่พบข้อมูลดังกล่าวในเอกสาร และไม่มีมติหรือนโยบายดังกล่าวในการประชุมคณะกรรมการนโยบายการเงิน",
        "is_answerable": False,
        "stress_point": "economic_anti_hallucination"
    },

    # ── Document 10: CELEX_32016R0679_EN_TXT.pdf (EU GDPR) ──
    {
        "id": "REAL-HOLD-46",
        "document_name": "CELEX_32016R0679_EN_TXT.pdf",
        "page_reference": "33",
        "category": "gdpr_definitions",
        "question": "Under Article 4(7) and 4(8) of the GDPR, what are the formal definitions of a 'controller' and a 'processor'?",
        "ground_truth": "'Controller' means the natural or legal person, public authority, agency or other body which, alone or jointly with others, determines the purposes and means of the processing of personal data. 'Processor' means a natural or legal person, public authority, agency or other body which processes personal data on behalf of the controller.",
        "is_answerable": True,
        "stress_point": "statutory_definition_gdpr"
    },
    {
        "id": "REAL-HOLD-47",
        "document_name": "CELEX_32016R0679_EN_TXT.pdf",
        "page_reference": "43-44",
        "category": "right_to_erasure",
        "question": "Under Article 17(1) of the GDPR (Right to erasure / 'right to be forgotten'), on what grounds does the data subject have the right to obtain the erasure of personal data without undue delay?",
        "ground_truth": "Grounds include: (a) data are no longer necessary in relation to the purposes for which they were collected, (b) the data subject withdraws consent and there is no other legal ground, (c) the data subject objects pursuant to Article 21 and there are no overriding legitimate grounds, (d) personal data have been unlawfully processed, (e) compliance with a legal obligation in Union or Member State law, or (f) data collected in relation to the offer of information society services to a child.",
        "is_answerable": True,
        "stress_point": "statutory_erasure_grounds"
    },
    {
        "id": "REAL-HOLD-48",
        "document_name": "CELEX_32016R0679_EN_TXT.pdf",
        "page_reference": "52",
        "category": "breach_notification_timeframe",
        "question": "Under Article 33(1) of the GDPR, within what timeframe must the controller notify a personal data breach to the supervisory authority, and what exception applies?",
        "ground_truth": "The controller shall notify the supervisory authority without undue delay and, where feasible, not later than 72 hours after having become aware of it, unless the personal data breach is unlikely to result in a risk to the rights and freedoms of natural persons. Notifications after 72 hours must be accompanied by reasons for the delay.",
        "is_answerable": True,
        "stress_point": "breach_notification_statutory"
    },
    {
        "id": "REAL-HOLD-49",
        "document_name": "CELEX_32016R0679_EN_TXT.pdf",
        "page_reference": "55",
        "category": "dpo_mandatory_conditions",
        "question": "Under Article 37(1) of the GDPR, in what three situations is the designation of a Data Protection Officer (DPO) mandatory?",
        "ground_truth": "A DPO must be designated where: (a) processing is carried out by a public authority or body (except courts acting in judicial capacity), (b) core activities consist of processing operations requiring regular and systematic monitoring of data subjects on a large scale, or (c) core activities consist of processing on a large scale of special categories of data pursuant to Article 9 or criminal conviction data pursuant to Article 10.",
        "is_answerable": True,
        "stress_point": "dpo_trigger_conditions_gdpr"
    },
    {
        "id": "REAL-HOLD-50",
        "document_name": "CELEX_32016R0679_EN_TXT.pdf",
        "page_reference": "1-88",
        "category": "negative_guardrail",
        "question": "Does Article 99 of the GDPR require that all digital databases in the EU be encrypted using parchment scrolls hand-signed by Napoleon Bonaparte?",
        "ground_truth": "No, the GDPR contains no requirement regarding parchment scrolls or Napoleon Bonaparte. Article 99 simply specifies the entry into force and application date of the regulation.",
        "is_answerable": False,
        "stress_point": "gdpr_anti_hallucination"
    }
]

def main():
    BENCHMARK_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(BENCHMARK_PATH, "w", encoding="utf-8") as f:
        json.dump(DATASET, f, ensure_ascii=False, indent=2)
    print(f"Successfully generated {len(DATASET)} Golden Q&A Holdout benchmark questions at {BENCHMARK_PATH}")

if __name__ == "__main__":
    main()
