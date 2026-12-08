"""Pass-at-k and paired, family-stratified intervals."""

import math
import random


def _is_int(x) -> bool:
    return isinstance(x, int) and not isinstance(x, bool)


def _is_num(x) -> bool:
    return isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x)


def pass_at_k(n: int, c: int, k: int) -> float:
    """Trả ước lượng pass@k, xem slide 89–90.

    n, c, k là int, không nhận bool. Đòi 1 ≤ k ≤ n và 0 ≤ c ≤ n,
    ngoài miền gây ValueError. Lấy một trừ xác suất rút k mẫu sai
    không hoàn lại trong n mẫu có c đúng, xác suất đó bằng 0 khi n-c < k.
    Trả float. Ví dụ n=4, c=2, k=2 cho 5/6.
    """
    # Pseudo-code
    # 1. Kiểm tra miền -> ValueError.
    # 2. Nếu n - c < k: return 1.0
    # 3. return 1 - C(n - c, k) / C(n, k)      (math.comb)
    if not (_is_int(n) and _is_int(c) and _is_int(k)):
        raise ValueError("n, c, k phải là int")
    if not 1 <= k <= n or not 0 <= c <= n:
        raise ValueError("Cần 1 <= k <= n và 0 <= c <= n")
    if n - c < k:
        return 1.0  # không thể rút k mẫu mà toàn sai
    # 1 - P(k mẫu rút không hoàn lại đều sai)
    return float(1 - math.comb(n - c, k) / math.comb(n, k))


def paired_bootstrap(a: dict[str, float], b: dict[str, float], families: dict[str, str],
                     iters: int = 2000, seed: int = 2209) -> tuple[float, float, float]:
    """Trả (mean(a-b), lo 95%, hi 95%), xem slide 90 và 93.

    Ba dict phải có cùng tập ID str khác rỗng và ít nhất một ID. a và b
    chứa số hữu hạn, families chứa tên họ str khác rỗng. iters là int
    dương, seed là int, không nhận bool cho tham số số. Đầu vào sai gây
    ValueError. Sắp họ rồi ID theo thứ tự từ điển. Trong mỗi vòng, từ
    cùng một random.Random(seed), mỗi họ m ID lấy m lần với hoàn lại
    bằng randrange(m), dùng cùng ID cho a và b. Tính trung bình delta
    trên toàn bộ ID đã lấy, nên họ góp theo số ID của nó. Điểm ước lượng
    dùng toàn bộ cặp gốc, không lấy trung bình các vòng.
    Sắp các trung bình vòng, dùng chỉ số zero-based ceil(p*iters)-1 với
    p=0.025 và 0.975, không nội suy hay làm tròn giá trị trả về. Với
    2000 vòng, chỉ số là 49 và 1949. Nếu mọi delta là 0.25, cả ba số
    trả về đều bằng 0.25, kể cả họ một phần tử.
    """
    # Pseudo-code
    # 1. Kiểm tra ba dict cùng tập id, iters, seed -> ValueError.
    # 2. delta[id] = a[id] - b[id]; gom delta theo family (family và id đều sắp tăng).
    # 3. rng = random.Random(seed)
    # 4. Lặp iters vòng: trong mỗi family có m id, rút m lần rng.randrange(m)
    #    (có hoàn lại); trung bình mọi delta đã rút -> một giá trị của vòng.
    # 5. Sắp các giá trị vòng; lo, hi = phần tử thứ ceil(p * iters) - 1, p = 0.025 và 0.975.
    # 6. return (trung bình delta gốc, lo, hi)
    for d in (a, b, families):
        if not isinstance(d, dict):
            raise ValueError("a, b, families phải là dict")
    ids = set(a)
    if not ids or set(b) != ids or set(families) != ids:
        raise ValueError("Ba dict phải có cùng tập ID khác rỗng")
    for i in ids:
        if not isinstance(i, str) or not i:
            raise ValueError("ID phải là str khác rỗng")
        if not _is_num(a[i]) or not _is_num(b[i]):
            raise ValueError("Giá trị a, b phải là số hữu hạn")
        if not isinstance(families[i], str) or not families[i]:
            raise ValueError("Tên họ phải là str khác rỗng")
    if not _is_int(iters) or iters <= 0:
        raise ValueError("iters phải là int dương")
    if not _is_int(seed):
        raise ValueError("seed phải là int")

    delta = {i: a[i] - b[i] for i in ids}
    by_family: dict[str, list[float]] = {}
    for i in sorted(ids):
        by_family.setdefault(families[i], []).append(delta[i])
    strata = [by_family[f] for f in sorted(by_family)]
    total = len(ids)

    rng = random.Random(seed)
    means = []
    for _ in range(iters):
        acc = 0.0
        for values in strata:  # phân tầng: lấy mẫu lại trong từng họ, giữ cỡ họ
            m = len(values)
            for _ in range(m):
                acc += values[rng.randrange(m)]
        means.append(acc / total)
    means.sort()
    lo = means[math.ceil(0.025 * iters) - 1]
    hi = means[math.ceil(0.975 * iters) - 1]
    point = sum(delta[i] for i in sorted(ids)) / total
    return point, lo, hi


def summarize(rows: list[dict], k_list=(1, 4)) -> dict:
    """Gộp completion đã chấm theo checkpoint và họ, xem slide 87–91.

    Mỗi dòng có checkpoint, family, id là str khác rỗng, sample_idx
    int không âm, greedy/formatted/truncated là bool, correct là int 0
    hoặc 1, length là int không âm. Mỗi cặp checkpoint và id có một họ,
    ít nhất một mẫu thường và đúng một greedy. Không trùng sample_idx
    trong cặp. k_list là dãy int dương duy nhất, k ≤ số mẫu thường của
    mọi cặp. Schema hoặc miền sai gây ValueError. Rows rỗng trả {}.
    Trả dict checkpoint theo thứ tự tên. Mỗi checkpoint có pass_at_<k>
    (trung bình đều pass@k của từng id trên mẫu thường), greedy_accuracy
    (trung bình correct trên greedy), format_rate, truncation_rate và
    mean_length (trung bình đều trên mọi dòng gồm greedy), và by_family.
    by_family sắp theo tên họ và dùng các khóa số tương tự trên mỗi họ.
    Không làm tròn. Ví dụ bốn mẫu thường, hai correct, một greedy đúng
    có pass_at_1=0.5, pass_at_4=1.0 và greedy_accuracy=1.0.
    """
    # Pseudo-code
    # 1. Kiểm tra schema và miền -> ValueError. rows rỗng -> {}.
    # 2. Gom rows theo checkpoint. Với mỗi checkpoint (và với mỗi family trong by_family):
    #        pass_at_k: với mỗi id, n = số mẫu thường (greedy=False), c = số đúng;
    #                   trung bình pass_at_k(n, c, k) trên các id
    #        greedy_accuracy: trung bình correct trên các dòng greedy
    #        format_rate, truncation_rate, mean_length: trung bình trên mọi dòng
    if not isinstance(rows, list):
        raise ValueError("rows phải là list")
    try:
        ks = list(k_list)
    except TypeError as error:
        raise ValueError("k_list phải là dãy int") from error
    if not ks or len(set(ks)) != len(ks) or not all(_is_int(k) and k > 0 for k in ks):
        raise ValueError("k_list phải là dãy int dương duy nhất")
    if not rows:
        return {}

    groups: dict[tuple[str, str], dict] = {}
    for row in rows:
        if not isinstance(row, dict):
            raise ValueError("Mỗi dòng phải là dict")
        for key in ("checkpoint", "family", "id"):
            if not isinstance(row.get(key), str) or not row[key]:
                raise ValueError(f"{key} phải là str khác rỗng")
        if not _is_int(row.get("sample_idx")) or row["sample_idx"] < 0:
            raise ValueError("sample_idx phải là int không âm")
        for key in ("greedy", "formatted", "truncated"):
            if not isinstance(row.get(key), bool):
                raise ValueError(f"{key} phải là bool")
        if not _is_int(row.get("correct")) or row["correct"] not in (0, 1):
            raise ValueError("correct phải là int 0 hoặc 1")
        if not _is_int(row.get("length")) or row["length"] < 0:
            raise ValueError("length phải là int không âm")
        pair = groups.setdefault((row["checkpoint"], row["id"]),
                                 {"family": row["family"], "idx": set(), "rows": []})
        if pair["family"] != row["family"]:
            raise ValueError("Một ID chỉ thuộc một họ")
        if row["sample_idx"] in pair["idx"]:
            raise ValueError("Trùng sample_idx trong cùng checkpoint và id")
        pair["idx"].add(row["sample_idx"])
        pair["rows"].append(row)

    for (ckpt, task_id), pair in groups.items():
        sampled = [r for r in pair["rows"] if not r["greedy"]]
        greedy = [r for r in pair["rows"] if r["greedy"]]
        if not sampled or len(greedy) != 1:
            raise ValueError(f"{ckpt}/{task_id} cần ít nhất một mẫu thường và đúng một greedy")
        if max(ks) > len(sampled):
            raise ValueError("k lớn hơn số mẫu thường")

    def stats(pairs: list[dict]) -> dict:
        out = {}
        for k in ks:
            values = []
            for pair in pairs:
                sampled = [r for r in pair["rows"] if not r["greedy"]]
                values.append(pass_at_k(len(sampled), sum(r["correct"] for r in sampled), k))
            out[f"pass_at_{k}"] = sum(values) / len(values)
        greedy = [r for pair in pairs for r in pair["rows"] if r["greedy"]]
        every = [r for pair in pairs for r in pair["rows"]]
        out["greedy_accuracy"] = sum(r["correct"] for r in greedy) / len(greedy)
        out["format_rate"] = sum(r["formatted"] for r in every) / len(every)
        out["truncation_rate"] = sum(r["truncated"] for r in every) / len(every)
        out["mean_length"] = sum(r["length"] for r in every) / len(every)
        return out

    result = {}
    for ckpt in sorted({c for c, _ in groups}):
        pairs = [groups[key] for key in sorted(groups) if key[0] == ckpt]
        summary = stats(pairs)
        summary["by_family"] = {
            fam: stats([p for p in pairs if p["family"] == fam])
            for fam in sorted({p["family"] for p in pairs})
        }
        result[ckpt] = summary
    return result
