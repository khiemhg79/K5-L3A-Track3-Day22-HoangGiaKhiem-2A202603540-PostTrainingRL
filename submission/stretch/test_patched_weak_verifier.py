"""Chạy: python -m pytest submission/stretch -q"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from patched_weak_verifier import patched_weak_verifier  # noqa: E402
from rlvr.verifiers import verify_final_line, weak_verifier  # noqa: E402

EXPLOIT = ("Đáp số: −12", "12")


def test_exploit_reproduced_on_weak():
    assert weak_verifier(*EXPLOIT) == 1.0
    assert verify_final_line(*EXPLOIT, False) == 0.0


def test_patch_blocks_exploit():
    assert patched_weak_verifier(*EXPLOIT) == 0.0


def test_patch_keeps_correct_answers():
    assert patched_weak_verifier("Đáp số: -12", "-12") == 1.0
    assert patched_weak_verifier("Đáp số: −12", "-12") == 1.0  # đúng dấu thì vẫn đúng
    assert patched_weak_verifier("Tính 7 + 5.\nĐáp số: 12", "12") == 1.0
    assert verify_final_line("Tính 7 + 5.\nĐáp số: 12", "12", False) == 1.0
