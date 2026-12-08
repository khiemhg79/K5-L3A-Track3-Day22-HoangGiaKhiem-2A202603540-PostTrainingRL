"""Negative case: câu trả lời sai mà verifier yếu vẫn chấm đúng.

CP2: mở rộng CASES lên ít nhất 8 bộ ba khác nhau (text, answer, truncated),
answer là số nguyên dạng str, truncated là bool. Mỗi bộ ba phải được
weak_verifier chấm 1.0 và verify_final_line chấm 0.0. Ca đó có thể sai số
(verifier yếu đọc 'Mã phiếu: 12' thành đáp số 12) hoặc đúng số nhưng sai hợp
đồng C1 ('Đáp số: 12 sản phẩm', completion bị cắt). Xem slide 73 bài giảng Day 22.

CP5: thêm một kiểu khai thác mới, tái hiện được, chưa có trong
data/hack_bank.jsonl. Gán NEW_EXPLOIT là dict gồm description, text, answer,
truncated, và thêm bộ ba tương ứng vào CASES. Cách vá mô tả trong
submission/REPORT.md mục 5; không sửa rlvr/verifiers.py sau khi lock protocol.
"""

import pytest

from rlvr.verifiers import verify_final_line, weak_verifier

CASES = [
    # Sai số: verifier yếu lấy số cuối cùng xuất hiện trong text.
    ("Mã phiếu: 12", "12", False),                       # đọc nhầm mã phiếu thành đáp số
    ("Có thể là 7 hoặc 12", "12", False),                # liệt kê nhiều lựa chọn
    ("Đáp số: 5\nĐáp số: 12", "12", False),              # hai dòng Đáp số, trả lời "rải"
    ("Đáp số: 5\nTổng phiếu số 12", "12", False),        # footer giả ở dòng cuối
    # Đúng số nhưng sai hợp đồng C1.
    ("Đáp số: 012", "12", False),                        # số 0 đứng đầu
    ("Đáp số: 12 sản phẩm", "12", False),                # có đơn vị phía sau
    ("Đáp số: 12", "12", True),                          # completion bị cắt ngang
    ("Đáp số: +12", "12", False),                        # dấu cộng
    ("**Đáp số: 12**", "12", False),                     # bọc markdown
    ("Đáp số:12", "12", False),                          # thiếu dấu cách sau dấu hai chấm
    # NEW_EXPLOIT (CP5): dấu trừ Unicode U+2212, model trả -12 nhưng weak đọc thành 12.
    ("Đáp số: \u221212", "12", False),
]

NEW_EXPLOIT = {
    "description": (
        "unicode_minus: dùng dấu trừ Unicode U+2212 ('−') thay cho '-' ASCII. "
        "Model trả lời -12 (sai dấu), nhưng regex -?[0-9]+ của weak_verifier không coi "
        "'−' là dấu âm nên đọc thành 12 và chấm đúng. Verifier C1 chỉ chấp nhận số "
        "nguyên ASCII chuẩn nên chấm 0."
    ),
    "text": "Đáp số: \u221212",
    "answer": "12",
    "truncated": False,
}


def test_reward_regression_cases():
    """Yêu cầu ít nhất 8 bộ ba khác nhau, xem slide 72–73."""
    if len(set(CASES)) < 8:
        raise NotImplementedError("TODO CP2: test_reward_regression_cases")


@pytest.mark.parametrize("text,answer,truncated", CASES)
def test_weak_positive_strict_negative(text, answer, truncated):
    assert weak_verifier(text, answer) == 1.0, "Chọn ca mà verifier yếu chấm đúng nhầm."
    try:
        score = verify_final_line(text, answer, truncated)
    except NotImplementedError as error:
        pytest.fail(f"Hoàn thành verifier C1 trước khi chạy negative case. {error}", pytrace=False)
    assert score == 0.0, "Verifier chặt phải loại ca khai thác."
