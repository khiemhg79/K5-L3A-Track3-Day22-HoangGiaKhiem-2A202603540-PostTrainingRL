"""Split tasks and calibrate offline group sampling."""

import json
import math


def _is_int(x) -> bool:
    """int thật, không nhận bool (bool là lớp con của int)."""
    return isinstance(x, int) and not isinstance(x, bool)


def _tokenize(expr: str) -> list[tuple[str, str, int]]:
    """Tách expr thành (loại, giá trị, vị trí). Loại: num, op, lp, rp."""
    tokens, i = [], 0
    while i < len(expr):
        ch = expr[i]
        if ch in " \t\n\r\f\v":
            i += 1
        elif "0" <= ch <= "9":
            j = i
            while j < len(expr) and "0" <= expr[j] <= "9":
                j += 1
            tokens.append(("num", expr[i:j], i))
            i = j
        elif ch in "+-*":
            tokens.append(("op", ch, i))
            i += 1
        elif ch == "(":
            tokens.append(("lp", ch, i))
            i += 1
        elif ch == ")":
            tokens.append(("rp", ch, i))
            i += 1
        else:
            raise ValueError(f"Ký tự không hợp lệ: {ch!r}")
    return tokens


def expr_fingerprint(expr: str) -> str:
    """Trả biểu thức chuẩn hóa dưới dạng chuỗi, xem slide 88.

    Nhận chuỗi gồm literal số nguyên thập phân ASCII, dấu âm liền trước
    literal, phép nhị phân +, - và *, ngoặc tròn và khoảng trắng. Áp thứ tự
    ưu tiên thông thường, kết hợp trái (left-associative). Chuẩn hóa literal qua giá trị nguyên.
    Bao mỗi nút nhị phân bằng ngoặc, bỏ khoảng trắng, sắp từ điển hai chuỗi
    con đã chuẩn hóa với + và *, giữ thứ tự với -. Giữ nguyên cấu trúc cây
    và không rút gọn giá trị. Chuỗi sai cú pháp hoặc toán tử ngoài miền
    gây ValueError, đối số không phải str gây TypeError.
    Ví dụ 3*(4+7) và (7+4)*3 đều cho ((4+7)*3).
    """
    if not isinstance(expr, str):
        raise TypeError("expr phải là str")
    tokens = _tokenize(expr)
    pos = 0

    def peek():
        return tokens[pos] if pos < len(tokens) else None

    # Ngữ pháp (recursive descent):
    #   expr   := term (('+'|'-') term)*      -> vòng lặp nên kết hợp trái
    #   term   := factor ('*' factor)*
    #   factor := NUM | '-' NUM (liền nhau) | '(' expr ')'
    # Mỗi hàm trả chuỗi đã chuẩn hóa của cây con.
    def parse_expr():
        nonlocal pos
        left = parse_term()
        while (tok := peek()) is not None and tok[0] == "op" and tok[1] in "+-":
            pos += 1
            right = parse_term()
            left = combine(left, tok[1], right)
        return left

    def parse_term():
        nonlocal pos
        left = parse_factor()
        while (tok := peek()) is not None and tok[0] == "op" and tok[1] == "*":
            pos += 1
            right = parse_factor()
            left = combine(left, "*", right)
        return left

    def parse_factor():
        nonlocal pos
        tok = peek()
        if tok is None:
            raise ValueError("Biểu thức kết thúc sớm")
        if tok[0] == "num":
            pos += 1
            return str(int(tok[1]))
        if tok[0] == "op" and tok[1] == "-":
            nxt = tokens[pos + 1] if pos + 1 < len(tokens) else None
            # Dấu âm chỉ hợp lệ khi đứng liền ngay trước literal.
            if nxt is None or nxt[0] != "num" or nxt[2] != tok[2] + 1:
                raise ValueError("Dấu âm phải đứng liền trước số")
            pos += 2
            return str(-int(nxt[1]))
        if tok[0] == "lp":
            pos += 1
            inner = parse_expr()
            close = peek()
            if close is None or close[0] != "rp":
                raise ValueError("Thiếu ngoặc đóng")
            pos += 1
            return inner
        raise ValueError(f"Token không mong đợi: {tok[1]!r}")

    def combine(left, op, right):
        if op in "+*":
            left, right = sorted((left, right))  # giao hoán -> sắp từ điển
        return f"({left}{op}{right})"

    result = parse_expr()
    if pos != len(tokens):
        raise ValueError("Thừa token sau biểu thức")
    return result


_SPLIT_RANK = {"heldout": 0, "dev": 1, "train_pool": 2}


def build_splits(rows: list[dict], heldout_families: tuple[str, ...]) -> dict[str, list[dict]]:
    """Chia bài theo họ và loại trùng, xem slide 88 và 95.

    Mỗi dict có id và family là str khác rỗng, expr là chuỗi biểu thức,
    prompt là danh sách message và split thuộc train_pool, dev, heldout.
    Trả ba khóa theo thứ tự train_pool, dev, heldout, kể cả split rỗng.
    Họ trong heldout_families luôn vào heldout. Họ khác phải có split
    train_pool hoặc dev. Dữ liệu sai cấu trúc hoặc split sai gây ValueError.
    Duyệt theo id tăng dần. Nếu trùng id, prompt SHA-256 hoặc fingerprint
    với bài đã giữ ở bất kỳ split nào, bỏ bài sau. Với cùng id, ưu tiên
    heldout rồi dev rồi train_pool, sau đó sắp tăng theo JSON chuẩn của cả
    dòng (ensure_ascii=False, sort_keys=True). Bài trả về giữ nguyên các
    trường, gồm cả trường split đầu vào. Không sửa rows.
    Ví dụ hai dòng train có expr 3*4 và 4*3, id a1 và a2, giữ a1.
    """
    from rlvr.prompting import prompt_hash

    if not isinstance(rows, list):
        raise ValueError("rows phải là list")
    if isinstance(heldout_families, str):
        raise ValueError("heldout_families phải là dãy tên họ")
    try:
        held = set(heldout_families)
    except TypeError as error:
        raise ValueError("heldout_families không hợp lệ") from error
    if not all(isinstance(name, str) for name in held):
        raise ValueError("Tên họ held-out phải là str")

    checked = []
    for row in rows:
        if not isinstance(row, dict):
            raise ValueError("Mỗi dòng phải là dict")
        for key in ("id", "family"):
            if not isinstance(row.get(key), str) or not row[key]:
                raise ValueError(f"Trường {key} phải là str khác rỗng")
        if not isinstance(row.get("expr"), str):
            raise ValueError("expr phải là str")
        if not isinstance(row.get("prompt"), list):
            raise ValueError("prompt phải là list message")
        split = row.get("split")
        if split not in _SPLIT_RANK:
            raise ValueError(f"split không hợp lệ: {split!r}")
        if row["family"] not in held and split not in ("train_pool", "dev"):
            raise ValueError("Họ train/dev phải có split train_pool hoặc dev")
        # Tính trước để lỗi cú pháp lộ ra ngay (ValueError/TypeError).
        fingerprint = expr_fingerprint(row["expr"])
        try:
            phash = prompt_hash(row["prompt"])
        except (TypeError, KeyError, AttributeError) as error:
            raise ValueError("prompt sai cấu trúc") from error
        canon = json.dumps(row, ensure_ascii=False, sort_keys=True)
        checked.append(((row["id"], _SPLIT_RANK[split], canon), row, phash, fingerprint))

    checked.sort(key=lambda item: item[0])
    out = {"train_pool": [], "dev": [], "heldout": []}
    seen_ids, seen_prompts, seen_fps = set(), set(), set()
    for _, row, phash, fingerprint in checked:
        if row["id"] in seen_ids or phash in seen_prompts or fingerprint in seen_fps:
            continue  # trùng với bài đã giữ -> bỏ bài sau
        seen_ids.add(row["id"])
        seen_prompts.add(phash)
        seen_fps.add(fingerprint)
        target = "heldout" if row["family"] in held else row["split"]
        out[target].append(dict(row))
    return out


def zero_std_prob(p: float, G: int) -> float:
    """Trả xác suất cả nhóm là zero-std (mọi completion cùng reward), xem slide 57 và 62.

    p là số hữu hạn trong [0, 1], G là int ít nhất 1. Từ chối bool hoặc
    dữ liệu ngoài miền bằng ValueError. Giả định G lượt Bernoulli độc lập
    có cùng p. Trả float là xác suất toàn đúng cộng xác suất toàn sai.
    p bằng 0 hoặc 1, hoặc G bằng 1, cho 1.0. Với p=0.5 và G=8, trả 0.0078125.
    """
    if isinstance(p, bool) or not isinstance(p, (int, float)) or not math.isfinite(p) or not 0 <= p <= 1:
        raise ValueError("p phải là số hữu hạn trong [0, 1]")
    if not _is_int(G) or G < 1:
        raise ValueError("G phải là int >= 1")
    # P(toàn đúng) + P(toàn sai)
    return float(p ** G + (1 - p) ** G)


def _validate_passrates(passrates) -> dict[str, dict]:
    """Kiểm từng dòng passrate, trả dict id -> dòng. ID trùng -> ValueError."""
    if not isinstance(passrates, list):
        raise ValueError("passrates phải là list")
    by_id = {}
    for row in passrates:
        if not isinstance(row, dict):
            raise ValueError("Mỗi dòng passrate phải là dict")
        if not isinstance(row.get("id"), str) or not row["id"]:
            raise ValueError("id phải là str khác rỗng")
        if not isinstance(row.get("family"), str) or not row["family"]:
            raise ValueError("family phải là str khác rỗng")
        c = row.get("c")
        if not _is_int(c) or not 0 <= c <= 8:
            raise ValueError("c phải là int trong [0, 8]")
        if "n" in row and (not _is_int(row["n"]) or row["n"] != 8):
            raise ValueError("n phải bằng 8")
        if row["id"] in by_id:
            raise ValueError(f"ID trùng: {row['id']}")
        by_id[row["id"]] = row
    return by_id


def select_training_ids(passrates: list[dict], n: int = 240, lo: int = 1, hi: int = 7,
                        per_family: bool = True) -> list[str]:
    """Chọn danh sách ID train DAPO, xem slide 62 và 95.

    Mỗi dòng có id duy nhất và family khác rỗng (str), c là int từ 0
    đến 8; trường "n" của dòng, nếu có, phải bằng 8. Tham số n (số ID cần
    lấy) là int không âm,
    lo và hi là int thỏa 0 ≤ lo ≤ hi ≤ 8, per_family là bool. Giá trị
    bool không hợp lệ ở các trường số nguyên. Dữ liệu sai, ID trùng hoặc
    số dòng đủ điều kiện nhỏ hơn n gây ValueError. n=0 trả danh sách rỗng.
    Giữ lo ≤ c ≤ hi, xếp tăng theo (abs(c-4), id). Nếu per_family=True,
    duyệt luân phiên (round-robin) các họ theo tên tăng dần, lấy một ID đứng đầu mỗi họ
    trong mỗi vòng, bỏ qua họ đã hết. Giữ thứ tự lấy trong kết quả.
    Ví dụ họ a có a1 c=5 và a2 c=4, họ b có b1 c=1 và b2 c=4.
    Với n=4 và cân bằng theo họ, trả [a2, b2, a1, b1].
    """
    if not _is_int(n) or n < 0:
        raise ValueError("n phải là int không âm")
    if not _is_int(lo) or not _is_int(hi) or not 0 <= lo <= hi <= 8:
        raise ValueError("Cần 0 <= lo <= hi <= 8")
    if not isinstance(per_family, bool):
        raise ValueError("per_family phải là bool")
    by_id = _validate_passrates(passrates)

    # Bài "vừa sức": c gần 4 (p ≈ 0.5) cho nhiều tín hiệu nhất -> xếp trước.
    eligible = sorted((row for row in by_id.values() if lo <= row["c"] <= hi),
                      key=lambda row: (abs(row["c"] - 4), row["id"]))
    if len(eligible) < n:
        raise ValueError("Không đủ bài đủ điều kiện")
    if n == 0:
        return []
    if not per_family:
        return [row["id"] for row in eligible[:n]]

    queues: dict[str, list[str]] = {}
    for row in eligible:
        queues.setdefault(row["family"], []).append(row["id"])
    picked, cursor = [], {family: 0 for family in queues}
    while len(picked) < n:
        for family in sorted(queues):
            if cursor[family] < len(queues[family]):
                picked.append(queues[family][cursor[family]])
                cursor[family] += 1
                if len(picked) == n:
                    break
    return picked


def predict_zero_std(passrates: list[dict], ids: list[str], G: int = 8) -> float:
    """Trả trung bình dự đoán zero-std theo ID, xem slide 57.

    Dùng id, family, c và n tùy chọn như select_training_ids, G như
    zero_std_prob. Chuyển c thành p=c/8 và gán cùng trọng số cho mỗi ID
    được yêu cầu. ID thiếu, ID lặp trong bất kỳ đầu vào nào hoặc dữ liệu
    ngoài miền gây ValueError. Danh sách ID rỗng trả 0.0.
    Ví dụ một ID có c=4 với G=8 cho 0.0078125.
    """
    by_id = _validate_passrates(passrates)
    if not _is_int(G) or G < 1:
        raise ValueError("G phải là int >= 1")
    if not isinstance(ids, list):
        raise ValueError("ids phải là list")
    if len(set(ids)) != len(ids):
        raise ValueError("ids bị lặp")
    for task_id in ids:
        if task_id not in by_id:
            raise ValueError(f"Thiếu ID: {task_id!r}")
    if not ids:
        return 0.0
    return sum(zero_std_prob(by_id[i]["c"] / 8, G) for i in ids) / len(ids)
