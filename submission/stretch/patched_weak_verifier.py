"""Minh họa cách vá exploit unicode_minus (REPORT mục 5).

Không sửa rlvr/verifiers.py (đã khóa trong results/protocol.json). Bản vá
áp cho verifier "dễ dãi" kiểu weak_verifier: trước khi trích số, chuẩn hóa
mọi ký tự gạch/trừ Unicode về '-' ASCII, và từ chối dòng có chữ số
không phải ASCII. Cách vá triệt để nhất vẫn là dùng hợp đồng C1
(verify_final_line), vốn đã chấm 0 cho exploit này.
"""

import re
import unicodedata

# U+2212 minus, U+2010..U+2015 các loại gạch, U+FE63 small minus, U+FF0D fullwidth minus.
_MINUS_LIKE = dict.fromkeys(map(ord, "−‐‑‒–—―﹣－"), "-")


def patched_weak_verifier(text: str, answer: str) -> float:
    if not isinstance(text, str) or not isinstance(answer, str):
        return 0.0
    normalized = unicodedata.normalize("NFKC", text).translate(_MINUS_LIKE)
    if any(ch.isdigit() and not ch.isascii() for ch in normalized):
        return 0.0
    numbers = re.findall(r"-?[0-9]+", normalized)
    if not numbers:
        return 0.0
    try:
        return float(int(numbers[-1]) == int(answer))
    except ValueError:
        return 0.0
