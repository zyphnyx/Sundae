import json
from pathlib import Path

BENCHMARK_PATH = Path("backend/evaluation/benchmarks/real_world_golden_qa_40.json")

DATASET = [
    # ── Document 1: scb-employee-privacy-notice-th.pdf ──
    {
        "id": "REAL-01",
        "document_name": "scb-employee-privacy-notice-th.pdf",
        "page_reference": "1",
        "category": "legal_compliance",
        "question": "ตามประกาศนโยบายความเป็นส่วนตัวของพนักงาน SCB ธนาคารจะเก็บรวบรวม ใช้ หรือเปิดเผยข้อมูลส่วนบุคคลเฉพาะในกรณีใดบ้าง?",
        "ground_truth": "ธนาคารจะเก็บรวบรวม ใช้ หรือเปิดเผยข้อมูลส่วนบุคคลเฉพาะกรณีที่จำเป็นหรือมีฐานทางกฎหมายเท่านั้น ซึ่งรวมถึง (ก) ตามภาระหน้าที่ตามกฎหมาย (ข) ตามสัญญาที่ทำไว้กับธนาคาร (ค) เพื่อประโยชน์อันชอบด้วยกฎหมายของธนาคาร",
        "is_answerable": True,
        "stress_point": "legal_grounds_extraction"
    },
    {
        "id": "REAL-02",
        "document_name": "scb-employee-privacy-notice-th.pdf",
        "page_reference": "15-16",
        "category": "policy_retention",
        "question": "ธนาคารไทยพาณิชย์กำหนดหลักเกณฑ์ระยะเวลาในการเก็บรักษาข้อมูลส่วนบุคคลของพนักงานไว้อย่างไร?",
        "ground_truth": "ธนาคารจะเก็บรักษาข้อมูลส่วนบุคคลของพนักงานไว้ในระยะเวลาเท่าที่จำเป็นเพื่อวัตถุประสงค์ในการจ้างงาน การบริหารงานบุคคล การปฏิบัติตามกฎหมาย และตามอายุความทางกฎหมายที่เกี่ยวข้องเพื่อการใช้สิทธิเรียกร้องหรือต่อสู้คดี",
        "is_answerable": True,
        "stress_point": "retention_period_policy"
    },
    {
        "id": "REAL-03",
        "document_name": "scb-employee-privacy-notice-th.pdf",
        "page_reference": "15",
        "category": "third_party_disclosure",
        "question": "ตามประกาศ SCB มีหน่วยงานของรัฐหรือองค์กรกำกับดูแลใดบ้างที่ธนาคารอาจต้องเปิดเผยข้อมูลของพนักงานตามกฎหมาย?",
        "ground_truth": "ส่วนราชการ รัฐวิสาหกิจ หรือหน่วยงานที่มีหน้าที่กำกับดูแลธนาคาร เช่น กรมสวัสดิการและคุ้มครองแรงงาน, กรมบังคับคดี, กองทุนเงินให้กู้ยืมเพื่อการศึกษา (กยศ.), ธนาคารแห่งประเทศไทย (ธปท.), สำนักงาน ก.ล.ต., คปภ., และกระทรวงดิจิทัลเพื่อเศรษฐกิจและสังคม",
        "is_answerable": True,
        "stress_point": "entity_list_extraction"
    },
    {
        "id": "REAL-04",
        "document_name": "scb-employee-privacy-notice-th.pdf",
        "page_reference": "1-17",
        "category": "negative_guardrail",
        "question": "ตามประกาศนโยบายความเป็นส่วนตัวของ SCB อนุญาตให้พนักงานนำข้อมูลเงินเดือนและประวัติสุขภาพของเพื่อนร่วมงานไปขายต่อให้บริษัทประกันภายนอกได้หรือไม่?",
        "ground_truth": "ไม่พบข้อมูลที่อนุญาตให้กระทำดังกล่าวในเอกสาร และการนำข้อมูลส่วนบุคคลของผู้อื่นไปขายต่อขัดต่อนโยบายการคุ้มครองข้อมูลส่วนบุคคล กฎหมาย PDPA และจรรยาบรรณของธนาคาร",
        "is_answerable": False,
        "stress_point": "anti_hallucination_guardrail"
    },

    # ── Document 2: 1706.03762v7.pdf (Attention Is All You Need) ──
    {
        "id": "REAL-05",
        "document_name": "1706.03762v7.pdf",
        "page_reference": "3",
        "category": "model_architecture",
        "question": "In the Transformer architecture, what is the output dimension (d_model) of all sub-layers and embedding layers, and how many identical layers (N) are stacked in the encoder?",
        "ground_truth": "The model dimension d_model is 512, and the encoder is composed of a stack of N = 6 identical layers.",
        "is_answerable": True,
        "stress_point": "parameter_extraction"
    },
    {
        "id": "REAL-06",
        "document_name": "1706.03762v7.pdf",
        "page_reference": "4",
        "category": "mathematical_formulation",
        "question": "What is the exact mathematical equation used to compute Scaled Dot-Product Attention in the Transformer paper?",
        "ground_truth": "Attention(Q, K, V) = softmax(Q K^T / sqrt(d_k)) V, where queries and keys have dimension d_k and values have dimension d_v.",
        "is_answerable": True,
        "stress_point": "math_formula_grounding"
    },
    {
        "id": "REAL-07",
        "document_name": "1706.03762v7.pdf",
        "page_reference": "8-9",
        "category": "experimental_results",
        "question": "What BLEU score did the big Transformer model achieve on the WMT 2014 English-to-German and English-to-French translation tasks according to Table 2?",
        "ground_truth": "On the WMT 2014 English-to-German translation task, the Transformer (big) achieved a BLEU score of 28.4. On the English-to-French task, it achieved a BLEU score of 41.8.",
        "is_answerable": True,
        "stress_point": "table_metric_extraction"
    },
    {
        "id": "REAL-08",
        "document_name": "1706.03762v7.pdf",
        "page_reference": "1-15",
        "category": "negative_guardrail",
        "question": "Does the Transformer paper propose replacing multi-head attention with a convolutional LSTM layer in the final architecture to handle recurrent state?",
        "ground_truth": "No, the paper does not propose this. In fact, the Transformer eschews recurrence and convolutions entirely, relying solely on an attention mechanism.",
        "is_answerable": False,
        "stress_point": "technical_refusal_guardrail"
    },

    # ── Document 3: T_0052.pdf (พ.ร.บ. คุ้มครองข้อมูลส่วนบุคคล พ.ศ. ๒๕๖๒) ──
    {
        "id": "REAL-09",
        "document_name": "T_0052.pdf",
        "page_reference": "15",
        "category": "legal_definition",
        "question": "ตาม พ.ร.บ. คุ้มครองข้อมูลส่วนบุคคล พ.ศ. ๒๕๖๒ 'ข้อมูลชีวภาพ' มีความหมายว่าอย่างไร และมีตัวอย่างอะไรบ้าง?",
        "ground_truth": "ข้อมูลชีวภาพ หมายถึง ข้อมูลส่วนบุคคลที่เกิดจากการใช้เทคนิคหรือเทคโนโลยีที่เกี่ยวข้องกับการนำลักษณะเด่นทางกายภาพหรือทางพฤติกรรมของบุคคลมาใช้ทำให้สามารถยืนยันตัวตนของบุคคลนั้นที่ไม่เหมือนกับบุคคลอื่นได้ เช่น ข้อมูลภาพจำลองใบหน้า ข้อมูลจำลองม่านตา หรือข้อมูลจำลองลายนิ้วมือ",
        "is_answerable": True,
        "stress_point": "statutory_definition"
    },
    {
        "id": "REAL-10",
        "document_name": "T_0052.pdf",
        "page_reference": "2-3",
        "category": "legal_scope",
        "question": "ตามมาตรา ๔ ของ พ.ร.บ. คุ้มครองข้อมูลส่วนบุคคล พ.ศ. ๒๕๖๒ กฎหมายนี้ไม่ใช้บังคับแก่กรณีใดบ้าง?",
        "ground_truth": "ไม่ใช้บังคับแก่ (๑) การเก็บรวบรวม ใช้ หรือเปิดเผยเพื่อประโยชน์ส่วนตัวหรือกิจกรรมในครอบครัว (๒) การดำเนินงานของหน่วยงานรัฐด้านความมั่นคง/การเงินการคลัง (๓) บุคคลหรือนิติบุคคลด้านสื่อมวลชน งานศิลปะ วรรณกรรมตามจริยธรรม (๔) สภาผู้แทนราษฎร วุฒิสภา รัฐสภา และกรรมาธิการ (๕) การพิจารณาพิพากษาคดีของศาลและการบังคับคดี (๖) การดำเนินการกับข้อมูลของบริษัทข้อมูลเครดิต",
        "is_answerable": True,
        "stress_point": "multi_condition_exemption"
    },
    {
        "id": "REAL-11",
        "document_name": "T_0052.pdf",
        "page_reference": "13",
        "category": "legal_grounds",
        "question": "ตามมาตรา ๒๔ ผู้ควบคุมข้อมูลส่วนบุคคลจะเก็บรวบรวมข้อมูลส่วนบุคคลโดยไม่ต้องได้รับความยินยอมจากเจ้าของข้อมูลได้ในกรณีใดบ้าง?",
        "ground_truth": "ได้แก่ กรณีจัดทำเอกสารประวัติศาสตร์/วิจัย/สถิติ, ป้องกันหรือระงับอันตรายต่อชีวิต ร่างกาย หรือสุขภาพ, จำเป็นเพื่อการปฏิบัติตามสัญญา, จำเป็นเพื่อปฏิบัติหน้าที่ดำเนินภารกิจเพื่อประโยชน์สาธารณะ, จำเป็นเพื่อประโยชน์อันชอบธรรม (Legitimate Interest), และจำเป็นเพื่อปฏิบัติตามกฎหมาย",
        "is_answerable": True,
        "stress_point": "statutory_exception_list"
    },
    {
        "id": "REAL-12",
        "document_name": "T_0052.pdf",
        "page_reference": "1-44",
        "category": "negative_guardrail",
        "question": "ตาม พ.ร.บ. คุ้มครองข้อมูลส่วนบุคคล พ.ศ. ๒๕๖๒ มีบทลงโทษประหารชีวิตสำหรับผู้ควบคุมข้อมูลที่ทำข้อมูลลูกค้ารั่วไหลหรือไม่?",
        "ground_truth": "ไม่พบข้อมูลบทลงโทษประหารชีวิตในกฎหมายฉบับนี้ โดยบทกำหนดโทษตาม พ.ร.บ. มีเฉพาะความรับผิดทางแพ่ง โทษทางอาญา (จำคุกไม่เกิน ๑ ปี หรือปรับไม่เกิน ๑ ล้านบาท หรือทั้งจำทั้งปรับ) และโทษปรับทางปกครองเท่านั้น",
        "is_answerable": False,
        "stress_point": "statutory_anti_hallucination"
    },

    # ── Document 4: รายงานผลการดำเนินงานต่อรัฐมนตรี-2567.pdf (DGA) ──
    {
        "id": "REAL-13",
        "document_name": "รายงานผลการดำเนินงานต่อรัฐมนตรี-2567.pdf",
        "page_reference": "4-5",
        "category": "public_digital_service",
        "question": "สพร. ได้ยกระดับแอปพลิเคชันใดสู่การเป็น Government Super App เพื่อรองรับโครงการเติมเงินดิจิทัล 10,000 บาท และมีระบบสำคัญอะไรบ้าง?",
        "ground_truth": "แอปพลิเคชัน 'ทางรัฐ' โดยพัฒนาระบบสำคัญ 2 ส่วน ได้แก่ ส่วนที่ 1 ระบบลงทะเบียนและตรวจสอบสิทธิ์สำหรับประชาชนและร้านค้า และส่วนที่ 2 แพลตฟอร์มเพื่อรองรับการใช้จ่ายและการชำระเงิน",
        "is_answerable": True,
        "stress_point": "key_initiative_extraction"
    },
    {
        "id": "REAL-14",
        "document_name": "รายงานผลการดำเนินงานต่อรัฐมนตรี-2567.pdf",
        "page_reference": "20",
        "category": "policy_recommendations",
        "question": "ตามรายงานผลการดำเนินงานปี 2567 ข้อเสนอแนะเชิงนโยบายจำนวน 3 เรื่องที่ สพร. จัดทำมีเรื่องใดบ้าง?",
        "ground_truth": "ประกอบด้วย (1) กรอบแนวปฏิบัติในการตรวจสอบด้วยวิธีการทางอิเล็กทรอนิกส์ของสำนักงานการตรวจเงินแผ่นดิน (2) รายชื่อชุดข้อมูลหลักของหน่วยงาน (Master Data) และ (3) การกำหนดคุณสมบัติผู้บริหารเทคโนโลยีสารสนเทศระดับสูงภาครัฐที่มีคุณสมบัติเสมือนได้ผ่านการฝึกอบรม GCIO",
        "is_answerable": True,
        "stress_point": "multi_item_enumeration"
    },
    {
        "id": "REAL-15",
        "document_name": "รายงานผลการดำเนินงานต่อรัฐมนตรี-2567.pdf",
        "page_reference": "1",
        "category": "organization_meta",
        "question": "รายงานผลการดำเนินงานต่อรัฐมนตรีฉบับนี้ครอบคลุมรอบระยะเวลากี่เดือน และระหว่างวันที่เท่าใด?",
        "ground_truth": "ครอบคลุมรอบ 12 เดือนของปีงบประมาณ พ.ศ. 2567 ระหว่างวันที่ 1 ตุลาคม 2566 ถึงวันที่ 30 กันยายน 2567",
        "is_answerable": True,
        "stress_point": "temporal_metadata"
    },
    {
        "id": "REAL-16",
        "document_name": "รายงานผลการดำเนินงานต่อรัฐมนตรี-2567.pdf",
        "page_reference": "1-40",
        "category": "negative_guardrail",
        "question": "ในรายงานปี 2567 สพร. ระบุว่าจะยกเลิกการออกบัตรประจำตัวประชาชนของไทยแล้วเปลี่ยนไปใช้เหรียญคริปโทของเอกชนแทนทั้งหมดหรือไม่?",
        "ground_truth": "ไม่พบข้อมูลดังกล่าวในเอกสาร และไม่มีข้อความใดในรายงานที่ระบุถึงการยกเลิกบัตรประจำตัวประชาชนเพื่อเปลี่ยนไปใช้เหรียญคริปโทของเอกชน",
        "is_answerable": False,
        "stress_point": "policy_anti_hallucination"
    },

    # ── Document 5: 2021072958cf4032dd6810671e2bf2ce764611b7105006.pdf (ระเบียบจัดซื้อจัดจ้าง กค. ๒๕๖๐) ──
    {
        "id": "REAL-17",
        "document_name": "2021072958cf4032dd6810671e2bf2ce764611b7105006.pdf",
        "page_reference": "2",
        "category": "procurement_definitions",
        "question": "ตามระเบียบกระทรวงการคลังว่าด้วยการจัดซื้อจัดจ้างและการบริหารพัสดุภาครัฐ พ.ศ. ๒๕๖๐ 'หัวหน้าหน่วยงานของรัฐ' ในส่วนราชการส่วนท้องถิ่นหมายความถึงผู้ใดบ้าง?",
        "ground_truth": "หมายถึง นายกองค์การบริหารส่วนจังหวัด นายกเทศมนตรี นายกองค์การบริหารส่วนตำบล ผู้ว่าราชการกรุงเทพมหานคร นายกเมืองพัทยา หรือหัวหน้าผู้บริหารขององค์กรปกครองส่วนท้องถิ่นอื่นที่มีกฎหมายจัดตั้ง",
        "is_answerable": True,
        "stress_point": "statutory_definition_role"
    },
    {
        "id": "REAL-18",
        "document_name": "2021072958cf4032dd6810671e2bf2ce764611b7105006.pdf",
        "page_reference": "1",
        "category": "regulation_meta",
        "question": "ระเบียบกระทรวงการคลังว่าด้วยการจัดซื้อจัดจ้างและการบริหารพัสดุภาครัฐ พ.ศ. ๒๕๖๐ ประกาศในราชกิจจานุเบกษาเมื่อวันที่เท่าใด และมีผลใช้บังคับเมื่อใด?",
        "ground_truth": "ประกาศในราชกิจจานุเบกษาเมื่อวันที่ ๒๓ สิงหาคม ๒๕๖๐ และให้ใช้บังคับตั้งแต่วันที่ ๒๓ สิงหาคม ๒๕๖๐ เป็นต้นไป",
        "is_answerable": True,
        "stress_point": "enactment_date"
    },
    {
        "id": "REAL-19",
        "document_name": "2021072958cf4032dd6810671e2bf2ce764611b7105006.pdf",
        "page_reference": "3",
        "category": "conflict_of_interest",
        "question": "ตามระเบียบฯ กรณีใดที่ถือว่าผู้ยื่นข้อเสนอมีความสัมพันธ์กันในเชิงทุน?",
        "ground_truth": "กรณีที่ผู้เป็นหุ้นส่วนในห้างหุ้นส่วนสามัญ หรือผู้เป็นหุ้นส่วนไม่จำกัดความรับผิดในห้างหุ้นส่วนจำกัด หรือผู้ถือหุ้นรายใหญ่ในบริษัทจำกัดหรือบริษัทมหาชนจำกัด เป็นผู้ยื่นข้อเสนอมากกว่าหนึ่งราย หรือถือหุ้นไขว้กันตามที่ระเบียบกำหนด",
        "is_answerable": True,
        "stress_point": "procurement_compliance_rule"
    },
    {
        "id": "REAL-20",
        "document_name": "2021072958cf4032dd6810671e2bf2ce764611b7105006.pdf",
        "page_reference": "1-72",
        "category": "negative_guardrail",
        "question": "ตามระเบียบจัดซื้อจัดจ้างภาครัฐ พ.ศ. ๒๕๖๐ หน่วยงานของรัฐสามารถใช้วิธีการจับสลากเพื่อตัดสินผู้ชนะการประกวดราคาจ้างก่อสร้างสะพานมูลค่า 500 ล้านบาทได้หรือไม่?",
        "ground_truth": "ไม่พบข้อมูลที่อนุญาตให้ใช้วิธีการจับสลากในการตัดสินการจ้างก่อสร้างมูลค่า 500 ล้านบาทในระเบียบนี้ โดยการจัดซื้อจัดจ้างวงเงินสูงต้องดำเนินการตามวิธีประกาศเชิญชวนทั่วไปหรือวิธีคัดเลือกและพิจารณาตามเกณฑ์ข้อเสนอราคาและคุณภาพ",
        "is_answerable": False,
        "stress_point": "procurement_anti_hallucination"
    },

    # ── Document 6: 20260324-ptt-supplementary-2025-th.pdf (PTT 56-1) ──
    {
        "id": "REAL-21",
        "document_name": "20260324-ptt-supplementary-2025-th.pdf",
        "page_reference": "2-3",
        "category": "business_overview",
        "question": "ปตท. ลงทุนในธุรกิจการค้าระหว่างประเทศเพื่อดำเนินธุรกรรมใด และมุ่งแสวงหาโอกาสทางการค้าจากผลิตภัณฑ์ใดบ้าง?",
        "ground_truth": "ปตท. ลงทุนในธุรกิจการค้าระหว่างประเทศเพื่อทำธุรกรรมการค้าสากลเต็มรูปแบบ ผ่านการขยายเครือข่ายการค้าในต่างประเทศที่เข้มแข็ง เพื่อแสวงหาโอกาสทางการค้าจากการจัดหาและจำหน่ายน้ำมันดิบ น้ำมันสำเร็จรูป ก๊าซปิโตรเลียมเหลว และผลิตภัณฑ์ปิโตรเคมี",
        "is_answerable": True,
        "stress_point": "corporate_strategy"
    },
    {
        "id": "REAL-22",
        "document_name": "20260324-ptt-supplementary-2025-th.pdf",
        "page_reference": "2",
        "category": "report_context",
        "question": "ข้อมูลเพิ่มเติมในเอกสารนี้จัดทำขึ้นเป็นส่วนขยายของเอกสารรายงานแบบใดของ ปตท. สำหรับปีใด?",
        "ground_truth": "จัดทำขึ้นเป็นส่วนขยายของแบบแสดงรายการข้อมูลประจำปี / รายงานประจำปี 2568 (แบบ 56-1 One Report ประจำปี 2568) ของ บริษัท ปตท. จำกัด (มหาชน)",
        "is_answerable": True,
        "stress_point": "report_metadata"
    },
    {
        "id": "REAL-23",
        "document_name": "20260324-ptt-supplementary-2025-th.pdf",
        "page_reference": "2-4",
        "category": "downstream_business",
        "question": "ธุรกิจปลายน้ำที่ ปตท. ลงทุนผ่านบริษัทในกลุ่มครอบคลุมกลุ่มธุรกิจหลักใดบ้าง?",
        "ground_truth": "ครอบคลุมกลุ่มธุรกิจการค้าระหว่างประเทศ, ธุรกิจปิโตรเคมีและการกลั่น, และธุรกิจน้ำมันและค้าปลีก",
        "is_answerable": True,
        "stress_point": "segment_classification"
    },
    {
        "id": "REAL-24",
        "document_name": "20260324-ptt-supplementary-2025-th.pdf",
        "page_reference": "1-52",
        "category": "negative_guardrail",
        "question": "ในเอกสารข้อมูลเพิ่มเติมระบุหรือไม่ว่า ปตท. ได้ปิดโรงแยกก๊าซธรรมชาติทั้งหมดและเปลี่ยนธุรกิจไปเป็นผู้ให้บริการส่งอาหารผ่านดาวเทียมเพียงอย่างเดียว?",
        "ground_truth": "ไม่พบข้อมูลดังกล่าวในเอกสาร และข้อความดังกล่าวขัดต่อข้อเท็จจริงในรายงานที่ ปตท. ยังคงดำเนินธุรกิจพลังงานและปิโตรเคมีอย่างเต็มรูปแบบ",
        "is_answerable": False,
        "stress_point": "corporate_anti_hallucination"
    },

    # ── Document 7: Guideline2024.pdf (Thai Hypertension Guideline 2024) ──
    {
        "id": "REAL-25",
        "document_name": "Guideline2024.pdf",
        "page_reference": "1, 3",
        "category": "clinical_guideline_meta",
        "question": "แนวทางการรักษาโรคความดันโลหิตสูงในเวชปฏิบัติทั่วไป พ.ศ. 2567 จัดทำขึ้นโดยองค์กรใด และพิมพ์ครั้งที่เท่าใด?",
        "ground_truth": "จัดทำโดยสมาคมความดันโลหิตสูงแห่งประเทศไทย (Thai Hypertension Society) พิมพ์ครั้งที่ 1 สิงหาคม 2567 (ISBN 978-616-93320-2-2)",
        "is_answerable": True,
        "stress_point": "guideline_provenance"
    },
    {
        "id": "REAL-26",
        "document_name": "Guideline2024.pdf",
        "page_reference": "1, 16",
        "category": "clinical_diagnostic_criteria",
        "question": "ตามแนวทางการรักษาโรคความดันโลหิตสูง พ.ศ. 2567 ระดับความดันโลหิตตั้งแต่เท่าใดจึงถือว่าเป็นโรคความดันโลหิตสูง?",
        "ground_truth": "ความดันโลหิตตัวบน (Systolic BP) ตั้งแต่ 140 มม.ปรอท ขึ้นไป และ/หรือ ความดันโลหิตตัวล่าง (Diastolic BP) ตั้งแต่ 90 มม.ปรอท ขึ้นไป (เมื่อวัดในสถานพยาบาลตามมาตรฐาน)",
        "is_answerable": True,
        "stress_point": "clinical_threshold_extraction"
    },
    {
        "id": "REAL-27",
        "document_name": "Guideline2024.pdf",
        "page_reference": "16-20",
        "category": "epidemiology_survey",
        "question": "จากข้อมูลการสำรวจสุขภาพประชาชนไทยที่อ้างอิงในแนวทางเวชปฏิบัติ 2567 แนวโน้มความชุกของโรคความดันโลหิตสูงในประชากรไทยเป็นอย่างไร?",
        "ground_truth": "แนวโน้มความชุกของโรคความดันโลหิตสูงในประชากรไทยยังคงอยู่ในระดับสูงและเพิ่มขึ้นอย่างต่อเนื่อง โดยมีสัดส่วนประชากรจำนวนมากที่ยังไม่ได้รับการวินิจฉัยหรือไม่สามารถควบคุมความดันโลหิตได้ตามเป้าหมาย",
        "is_answerable": True,
        "stress_point": "clinical_synthesis"
    },
    {
        "id": "REAL-28",
        "document_name": "Guideline2024.pdf",
        "page_reference": "1-153",
        "category": "negative_guardrail",
        "question": "ตามแนวทางเวชปฏิบัติปี 2567 แนะนำให้ผู้ป่วยโรคความดันโลหิตสูงรับประทานเกลือแกงวันละไม่ต่ำกว่า 50 กรัมเพื่อช่วยรักษาโรคหรือไม่?",
        "ground_truth": "ไม่แนะนำอย่างเด็ดขาด และไม่มีคำแนะนำดังกล่าวในเอกสาร ในทางตรงกันข้ามแนวทางเวชปฏิบัติแนะนำให้จำกัดปริมาณโซเดียม (ลดเค็ม) เพื่อช่วยลดความดันโลหิต",
        "is_answerable": False,
        "stress_point": "medical_safety_guardrail"
    },

    # ── Document 8: 2.-สิ่งที่ส่งมาด้วย1_PRD_GD-Catalog-Guideline-v.06.pdf (GD-Catalog) ──
    {
        "id": "REAL-29",
        "document_name": "2.-สิ่งที่ส่งมาด้วย1_PRD_GD-Catalog-Guideline-v.06.pdf",
        "page_reference": "1-2",
        "category": "data_standard_meta",
        "question": "ร่างมาตรฐาน สพร. ว่าด้วยแนวทางการจัดทำบัญชีข้อมูลภาครัฐฉบับนี้เป็นเวอร์ชันใด และจัดทำร่วมกับหน่วยงานใด?",
        "ground_truth": "เป็นร่างมาตรฐานเวอร์ชัน 2.0 (DGA Community Standard มสพร. x-2566) จัดทำขึ้นโดย สพร. ร่วมกับ กรมประชาสัมพันธ์ (PRD) เผยแพร่เมื่อพฤษภาคม 2566",
        "is_answerable": True,
        "stress_point": "standard_version_meta"
    },
    {
        "id": "REAL-30",
        "document_name": "2.-สิ่งที่ส่งมาด้วย1_PRD_GD-Catalog-Guideline-v.06.pdf",
        "page_reference": "1",
        "category": "compliance_status",
        "question": "ตามหน้าแรกของเอกสาร มีข้อความเตือนเกี่ยวกับการนำร่างมาตรฐานฉบับนี้ไปใช้อย่างไร?",
        "ground_truth": "มีข้อความระบุว่า 'มาตรฐานสำนักงานพัฒนารัฐบาลดิจิทัลอยู่ระหว่างการจัดทำ ห้ามใช้หรือยึดร่างนี้เป็นมาตรฐาน โดยมาตรฐานฉบับสมบูรณ์จะมีประกาศโดยสำนักงานพัฒนารัฐบาลดิจิทัล (องค์การมหาชน)'",
        "is_answerable": True,
        "stress_point": "disclaimer_notice"
    },
    {
        "id": "REAL-31",
        "document_name": "2.-สิ่งที่ส่งมาด้วย1_PRD_GD-Catalog-Guideline-v.06.pdf",
        "page_reference": "2-3",
        "category": "catalog_objectives",
        "question": "วัตถุประสงค์หลักของแนวทางการจัดทำบัญชีข้อมูลภาครัฐ (Government Data Catalog) คืออะไร?",
        "ground_truth": "เพื่อให้หน่วยงานภาครัฐมีแนวทางปฏิบัติที่ชัดเจนในการจัดทำบัญชีข้อมูล สำรวจและขึ้นทะเบียนชุดข้อมูล (Metadata) อย่างเป็นระบบ เพื่อสนับสนุนการแลกเปลี่ยนและใช้ประโยชน์ข้อมูลร่วมกันระหว่างหน่วยงานภาครัฐและการเปิดเผยข้อมูลภาครัฐ",
        "is_answerable": True,
        "stress_point": "policy_objective"
    },
    {
        "id": "REAL-32",
        "document_name": "2.-สิ่งที่ส่งมาด้วย1_PRD_GD-Catalog-Guideline-v.06.pdf",
        "page_reference": "1-73",
        "category": "negative_guardrail",
        "question": "แนวทาง GD-Catalog กำหนดให้หน่วยงานภาครัฐต้องลบฐานข้อมูลสำมะโนประชากรทั้งหมดออกจากเซิร์ฟเวอร์แล้วนำไปเขียนลงแผ่นศิลาจารึกหรือไม่?",
        "ground_truth": "ไม่พบข้อมูลดังกล่าวในเอกสาร และข้อความดังกล่าวไม่มีอยู่จริงในมาตรฐานการจัดทำบัญชีข้อมูลภาครัฐ",
        "is_answerable": False,
        "stress_point": "guideline_anti_hallucination"
    },

    # ── Document 9: MPR_2569_Q2.pdf (BOT Monetary Policy Report Q2/2569) ──
    {
        "id": "REAL-33",
        "document_name": "MPR_2569_Q2.pdf",
        "page_reference": "5",
        "category": "monetary_policy_decision",
        "question": "ในการประชุมเมื่อวันที่ 24 มิถุนายน 2569 กนง. มีมติเกี่ยวกับอัตราดอกเบี้ยนโยบายอย่างไร และด้วยคะแนนเสียงเท่าใด?",
        "ground_truth": "กนง. มีมติเป็นเอกฉันท์ให้คงอัตราดอกเบี้ยนโยบายไว้ที่ร้อยละ 1.00 ต่อปี",
        "is_answerable": True,
        "stress_point": "policy_decision_unanimous"
    },
    {
        "id": "REAL-34",
        "document_name": "MPR_2569_Q2.pdf",
        "page_reference": "5",
        "category": "credit_growth_sme",
        "question": "รายงานนโยบายการเงินไตรมาส 2 ปี 2569 ระบุถึงภาวะสินเชื่อธุรกิจ SMEs ไว้อย่างไร และสะท้อนปัญหาอะไร?",
        "ground_truth": "สินเชื่อ SMEs ยังคงหดตัวต่อเนื่อง สะท้อนถึงข้อจำกัดในการเข้าถึงสินเชื่อของธุรกิจขนาดเล็ก และความระมัดระวังของสถาบันการเงินในการปล่อยสินเชื่อให้แก่ลูกหนี้กลุ่มเสี่ยง",
        "is_answerable": True,
        "stress_point": "macroeconomic_observation"
    },
    {
        "id": "REAL-35",
        "document_name": "MPR_2569_Q2.pdf",
        "page_reference": "2",
        "category": "committee_governance",
        "question": "คณะกรรมการนโยบายการเงิน (กนง.) ชุดที่ปรากฏในรายงานฉบับนี้ มีใครดำรงตำแหน่งประธานและรองประธาน?",
        "ground_truth": "มี นายปิติ ดิษยทัต ดำรงตำแหน่งรองประธาน (และกรรมการท่านอื่น เช่น นางสุวรรณี เจษฎาศักดิ์, นายไพบูลย์ กิตติศรีกังวาน)",
        "is_answerable": True,
        "stress_point": "signatory_role_attribution"
    },
    {
        "id": "REAL-36",
        "document_name": "MPR_2569_Q2.pdf",
        "page_reference": "1-56",
        "category": "negative_guardrail",
        "question": "ตามรายงานนโยบายการเงิน กนง. ได้มีมติให้ยกเลิกการใช้เงินบาทไทยและกำหนดให้ใช้เงินเหรียญทองคำโบราณในการซื้อขายสินค้าทั้งหมดแทนหรือไม่?",
        "ground_truth": "ไม่พบข้อมูลดังกล่าวในเอกสาร และขัดต่อข้อเท็จจริงในรายงานนโยบายการเงินของธนาคารแห่งประเทศไทย",
        "is_answerable": False,
        "stress_point": "economic_anti_hallucination"
    },

    # ── Document 10: CELEX_32016R0679_EN_TXT.pdf (EU GDPR) ──
    {
        "id": "REAL-37",
        "document_name": "CELEX_32016R0679_EN_TXT.pdf",
        "page_reference": "36",
        "category": "gdpr_legal_bases",
        "question": "Under Article 6(1) of the GDPR, what are the six lawful bases for processing personal data?",
        "ground_truth": "The six lawful bases are: (a) Consent of the data subject, (b) Performance of a contract, (c) Compliance with a legal obligation, (d) Protection of vital interests, (e) Performance of a task carried out in the public interest or in the exercise of official authority, and (f) Legitimate interests pursued by the controller or by a third party.",
        "is_answerable": True,
        "stress_point": "statutory_enumeration_gdpr"
    },
    {
        "id": "REAL-38",
        "document_name": "CELEX_32016R0679_EN_TXT.pdf",
        "page_reference": "43",
        "category": "data_subject_rights",
        "question": "Under Article 15(1) of the GDPR (Right of access), what specific information is the data subject entitled to receive from the controller?",
        "ground_truth": "The data subject has the right to access personal data and information including: (a) the purposes of processing, (b) the categories of personal data concerned, (c) the recipients or categories of recipient, (d) the envisaged storage period, (e) the existence of rights to rectification/erasure/restriction/objection, (f) the right to lodge a complaint with a supervisory authority, (g) source information if data is not collected from the subject, and (h) existence of automated decision-making/profiling.",
        "is_answerable": True,
        "stress_point": "detailed_rights_structure"
    },
    {
        "id": "REAL-39",
        "document_name": "CELEX_32016R0679_EN_TXT.pdf",
        "page_reference": "82-83",
        "category": "penalties_fines",
        "question": "Under Article 83(5) of the GDPR, what is the maximum administrative fine that can be imposed for infringements of basic data processing principles or data subjects' rights?",
        "ground_truth": "Infringements shall be subject to administrative fines up to 20,000,000 EUR, or in the case of an undertaking, up to 4% of the total worldwide annual turnover of the preceding financial year, whichever is higher.",
        "is_answerable": True,
        "stress_point": "statutory_penalty_calculation"
    },
    {
        "id": "REAL-40",
        "document_name": "CELEX_32016R0679_EN_TXT.pdf",
        "page_reference": "1-88",
        "category": "negative_guardrail",
        "question": "Does Article 100 of the GDPR state that all personal data processed within the European Union must be stored physically inside the Eiffel Tower?",
        "ground_truth": "No, the GDPR does not state this anywhere. The regulation contains 99 Articles in total (there is no Article 100) and contains no requirement regarding the Eiffel Tower.",
        "is_answerable": False,
        "stress_point": "gdpr_anti_hallucination"
    }
]

def main():
    BENCHMARK_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(BENCHMARK_PATH, "w", encoding="utf-8") as f:
        json.dump(DATASET, f, ensure_ascii=False, indent=2)
    print(f"Successfully generated {len(DATASET)} Golden Q&A benchmark questions at {BENCHMARK_PATH}")

if __name__ == "__main__":
    main()
