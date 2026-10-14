"""Document absence grammar, with unrelated vault/nursery synthetic examples."""
import pytest

from app.services.refusal_utils import is_pure_refusal


ABSENCES = [
    ("ไม่พบบันทึกความชื้นของห้องเก็บเมล็ดในเอกสาร [1]", "บันทึกความชื้นของห้องเก็บเมล็ด"),
    ("ยังไม่พบวันตรวจสอบห้องเก็บอาหารในไฟล์ [1]", "วันตรวจสอบห้องเก็บอาหาร"),
    ("ไม่มีกำหนดเวลาเปิดโรงเรือนตามประกาศ [1] [2]", "กำหนดเวลาเปิดโรงเรือน"),
    ("เอกสารไม่ได้ระบุระดับความเป็นกรดของแปลงสมุนไพรที่ตรวจสอบ [1]", "ระดับความเป็นกรดของแปลงสมุนไพร"),
    ("บันทึกความชื้นของห้องเก็บเมล็ดไม่ปรากฏในเอกสาร [1]", "บันทึกความชื้นของห้องเก็บเมล็ด"),
    ("วันตรวจสอบห้องเก็บอาหารไม่มีระบุในไฟล์ [1]", "วันตรวจสอบห้องเก็บอาหาร"),
    ("ไม่มีข้อมูลเกี่ยวกับบันทึกความชื้นของห้องเก็บเมล็ดในเอกสาร [1]", "บันทึกความชื้นของห้องเก็บเมล็ด"),
]


@pytest.mark.parametrize("response,query", ABSENCES)
def test_subject_can_precede_or_follow_absence_verb(response, query):
    assert is_pure_refusal(response, citation_count=2, query_text=query)
    assert is_pure_refusal(response, citation_count=2)


@pytest.mark.parametrize("joiner", ["\n- ", " / "])
def test_multiple_clauses_must_each_assert_only_absence(joiner):
    clauses = ["ไม่มีข้อมูลเกี่ยวกับบันทึกความชื้นของห้องเก็บเมล็ดในเอกสาร [1]",
               "บันทึกความชื้นของห้องเก็บเมล็ดไม่ปรากฏในเอกสาร [2]"]
    assert is_pure_refusal("- " + joiner.join(clauses), citation_count=2,
                           query_text="บันทึกความชื้นของห้องเก็บเมล็ด")


@pytest.mark.parametrize("conjunction", ["แต่", "อย่างไรก็ตาม", "คือ", "ได้แก่"])
def test_substantive_follow_on_is_never_a_pure_refusal(conjunction):
    value = f"ไม่พบบันทึกความชื้นในเอกสาร {conjunction} โรงเรือนเปิดทุกวัน [1]"
    assert not is_pure_refusal(value, citation_count=2, query_text="บันทึกความชื้นและเวลาเปิดโรงเรือน")


@pytest.mark.parametrize("joiner", ["\n- ", " / "])
def test_factual_clause_cannot_hide_in_a_multiple_clause_refusal(joiner):
    response = "ไม่พบบันทึกความชื้นในเอกสาร [1]" + joiner + "โรงเรือนเปิดทุกวัน [2]"
    assert not is_pure_refusal(response, citation_count=2, query_text="บันทึกความชื้น")


def test_unmentioned_identifiers_and_invalid_citations_remain_rejected():
    assert not is_pure_refusal("ไม่พบบันทึกความชื้นปี 2099 ของ XYZ Corp ในเอกสาร [1]",
                               citation_count=2, query_text="บันทึกความชื้น")
    assert not is_pure_refusal("ไม่พบบันทึกความชื้นในเอกสาร [3]",
                               citation_count=2, query_text="บันทึกความชื้น")


@pytest.mark.parametrize("response", ["ไม่มีผู้เข้าชมโรงเรือน", "ไม่มีการใช้สารกำจัดแมลงในแปลงสมุนไพร"])
def test_physical_negative_fact_without_document_absence_is_not_a_refusal(response):
    assert not is_pure_refusal(response)


@pytest.mark.parametrize("denial,query", [
    ("ความชื้น_ห้องเก็บเมล็ด: ไม่", "บันทึกความชื้นของห้องเก็บเมล็ด"),
    ("การตรวจสอบ_ห้องอาหาร: ไม่มี", "วันตรวจสอบห้องเก็บอาหาร"),
    ("เมล็ดพันธุ์_พิเศษ: false", "มีเมล็ดพันธุ์พิเศษหรือไม่"),
])
def test_boolean_denial_of_query_owned_field_is_not_document_absence(denial, query):
    # Query ownership does not turn a factual boolean into an absence notice.
    assert not is_pure_refusal(denial, query_text=query)


def test_boolean_denial_of_unrelated_field_is_not_a_refusal():
    assert not is_pure_refusal("สถานะ_ดาวเทียม: ไม่", query_text="บันทึกความชื้นของห้องเก็บเมล็ด")
