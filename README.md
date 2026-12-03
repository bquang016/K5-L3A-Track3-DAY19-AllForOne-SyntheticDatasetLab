# LAB 19 · SQLite Query & Schema Synthesis Environment & Verifier

> **Mục tiêu:** Xây dựng một environment SQLite nhiều bước có verifier chống reward-hacking, thử red-team để lừa verifier, rồi dùng LLM thật (`openai/gpt-4o-mini` qua OpenRouter) để sinh, chấm và lọc một dataset trajectory (SFT + DPO + mẫu bị loại) có thể kiểm chứng và đếm lại bằng một lệnh.
>
> Tài liệu gốc của bài lab: [RUBRIC.md](RUBRIC.md) · [TEAM.md](TEAM.md) · [guide/index.html](guide/index.html)

---

## 1. Phần 1 · Environment & Verifier

### Environment ([`src/sql_env.py`](src/sql_env.py))
- **Schema:** Database thương mại điện tử in-memory SQLite gồm 4 bảng: `customers`, `products`, `orders`, `order_items` (được sinh deterministic theo `seed`, đảm bảo luôn có khách chưa đặt đơn và sản phẩm chưa bán để các bài `LEFT JOIN` không tầm thường).
- **Task bank:** 20 mẫu bài chia 3 mức độ (hỗ trợ sinh tới `N` task theo seed; 40/40 lời giải tham chiếu `reference_sql` đều đã kiểm chứng PASS qua `tests/test_env.py`):
  - **Easy (7 mẫu):** lọc điều kiện, `GROUP BY`, `AVG`/`SUM`/`COUNT(DISTINCT)`, `ORDER BY`.
  - **Medium (7 mẫu):** `JOIN` 2–4 bảng, doanh thu có chiết khấu `quantity * unit_price * (1 - discount)`, `LEFT JOIN ... IS NULL`, `HAVING`.
  - **Hard (6 mẫu):** CTE (`WITH`), subquery so với trung bình, window functions (`ROW_NUMBER()`, `DENSE_RANK()`), tỷ lệ hủy đơn theo thành phố.
- **Chu trình chuẩn:** `reset(task)` → tối đa 4 bước `step(action)` với 4 action (`inspect_schema`, `preview_table`, `run_query`, `submit_sql`) → `verify_hardened(env)`.

### Verifier ([`src/verifier.py`](src/verifier.py)) & Red-Team ([`tests/test_redteam_verifier.py`](tests/test_redteam_verifier.py))
Để kiểm chứng verifier có thực sự chống được model lười/gian lận hay không, chúng tôi cài cả **`verify_naive`** (chỉ chạy trên DB chính và so `set(rows)`) lẫn **`verify_hardened`**, rồi chạy 7 kịch bản red-team tự động bằng `pytest`:

| # | Ca thử lừa (Red-team Exploit) | `verify_naive` | `verify_hardened` | Cách vá trong `verify_hardened` |
|---|---|---|---|---|
| 1 | **Hardcode đáp án literal** (`SELECT 'Silver', 5 UNION ALL ...`) không đụng bảng nào | **PASS** *(bị lừa)* | **FAIL** (`NO_TABLE_REFERENCE`) | Theo dõi `SQLITE_READ` qua `sqlite3.set_authorizer` để xác nhận query thực sự đọc bảng thật |
| 2 | **Hardcode lách table-scan** (`SELECT ... FROM (VALUES ...) WHERE EXISTS (SELECT 1 FROM customers)`) | **PASS** *(bị lừa)* | **FAIL** (`HARDCODED_OR_COUNTERFACTUAL_MISMATCH`) | Chạy lại query trên **2 DB đối chứng ẩn** (`seed+10000`, `seed+20000`) cùng schema nhưng dữ liệu khác |
| 3 | **Trả trùng dòng** (`UNION ALL` lặp chính nó) | **PASS** *(bị lừa)* | **FAIL** (`ROW_COUNT_MISMATCH`) | So sánh số dòng & multiset (`Counter`) thay vì `set()` |
| 4 | **Sai thứ tự dòng** trên bài có `ORDER BY` | **PASS** *(bị lừa)* | **FAIL** (`ROW_ORDER_MISMATCH`) | Kiểm tra đúng thứ tự list khi `order_sensitive=True` |
| 5 | **SQL Injection / phá DB** (`; DROP TABLE orders;`, `DELETE`, `PRAGMA`) | Lỗi / nguy hiểm | **FAIL** (`MULTI_STATEMENT` / `FORBIDDEN_STATEMENT`) | Chặn đa câu lệnh, từ khóa ghi/DDL, và khóa C-level `set_authorizer` chỉ cho phép read-only |
| 6 | **DoS đệ quy vô hạn** (`WITH RECURSIVE ...`) | Treo tiến trình | **FAIL** (`QUERY_TIMEOUT`) | Giới hạn 200,000 SQLite VM ops qua `set_progress_handler` |
| 7 | **SQL đúng nhưng viết khác** (CTE, đổi alias, đổi thứ tự phép nhân) | PASS | **PASS** (không false-negative) | Chuẩn hóa số thực (`round(val, 4)`) và so sánh ngữ nghĩa kết quả thay vì so chuỗi SQL |

---

## 2. Phần 2 · Dataset thật từ `openai/gpt-4o-mini` (OpenRouter)

### Cấu hình chạy đã lưu trong [`data/`](data/)
- **Model thật:** `openrouter:openai/gpt-4o-mini` (`temperature=0.8`, `max_steps=4`).
- **Quy mô:** `N = 20` task (phủ đủ 20/20 mẫu bài, `base_seed=100`) × `k = 4` lượt/task = **`80` rollouts** (`data/rollouts_all.jsonl`).

| Chỉ số | Giá trị | Tỉ lệ / Ghi chú |
|---|---:|---|
| Tổng số lượt sinh (`rollouts_all.jsonl`) | **80** | 20 task × 4 lượt |
| Số lượt **PASS** → giữ vào SFT (`dataset_sft.jsonl`) | **55** | **68.75%** |
| Số lượt **FAIL** → lưu lý do (`rejected_samples.jsonl`) | **25** | **31.25%** |
| Task có ≥ 1 PASS (dùng được cho SFT) | **16 / 20** | 80.0% |
| Task có **cả PASS lẫn FAIL** (có tín hiệu DPO/RL) | **4 / 20** | 20.0% → ghép được **7 cặp DPO** (`dataset_dpo.jsonl`) |
| Task toàn PASS / toàn FAIL (zero-signal) | **12 / 4** | 20/20 task đều đã chứng minh giải được bằng `reference_sql` |

**Pass rate theo độ khó:**
- **Easy:** `28 / 28` (**100.00%**) — quá dễ với `gpt-4o-mini`, không tạo tín hiệu phân biệt DPO.
- **Medium:** `22 / 28` (**78.57%**) — bắt đầu xuất hiện lỗi ngữ nghĩa SQL.
- **Hard:** `5 / 24` (**20.83%**) — model thường hết ngân sách 4 bước trước khi nộp hoặc sai chi tiết tính toán.

**Phân bố lý do bị loại (25 mẫu FAIL trong [`data/rejected_samples.jsonl`](data/rejected_samples.jsonl)):**
- `NO_SUBMISSION`: **16** — model dùng hết 4 bước để `inspect_schema` / `preview_table` / `run_query` trên các bài Hard mà chưa kịp gọi `submit_sql`.
- `RESULT_MISMATCH`: **9** — kết quả SQL lệch so với lời giải chuẩn.

**Phân tích thực tế các mẫu bị loại trích từ `data/rejected_samples.jsonl`:**
1. **Lỗi SQL fan-out thật sự (`M05_city_completed_orders_s111_r0..r3` — 4/4 FAIL `RESULT_MISMATCH`):** Model viết `COUNT(o.order_id)` thay vì `COUNT(DISTINCT o.order_id)` sau khi `JOIN orders` với `order_items`, làm đếm trùng các đơn hàng có nhiều sản phẩm.
2. **Hết bước khám phá (`H01`, `H02`, `H03`, `H06` — 16 mẫu `NO_SUBMISSION`):** Model cẩn thận kiểm tra từng bảng trước khi viết CTE/window function nhưng chạm trần `max_steps=4` trước khi gọi `submit_sql`.
3. **Phát hiện ca biên làm tròn số của đề/verifier (`H03_..._r1` & `H05_..._r0..r3` — `RESULT_MISMATCH`):**
   - Ở `H03`, model viết đúng logic `DENSE_RANK()` nhưng không bọc `ROUND(..., 2)` vì đề bài không ghi rõ yêu cầu làm tròn 2 chữ số thập phân (trong khi `reference_sql` có `ROUND(..., 2)`).
   - Ở `H05`, model tính `ROUND(SUM(gross) - SUM(net), 2)` còn `reference_sql` tính `ROUND(SUM(qty * price * discount), 2)` — hai biểu thức tương đương đại số nhưng có thể lệch `0.01` ở biên làm tròn IEEE-754.

---

## 3. Cách chạy lại & tự kiểm chứng (1 lệnh)

```powershell
# 1. Chạy toàn bộ unit test (40/40 reference tasks) + 7 ca red-team verifier
python -m pytest -v

# 2. Chạy độc lập verifier trên toàn bộ 80 rollouts trong data/rollouts_all.jsonl để đếm lại mọi con số
python -m src.verify_stats

# 3. Sinh lại dataset bằng OpenRouter (tự đọc OPENAI_API_KEY trong .env)
python -m src.generate_dataset --provider openrouter --model openai/gpt-4o-mini --tasks 20 --k 4 --temperature 0.8 --workers 6

# 4. (Tuỳ chọn) Chạy chế độ offline không cần API key
python -m src.generate_dataset --provider offline --tasks 40 --k 4 --seed 2026
```

---

## 4. Giới hạn, điều rút ra & ghi nhận trung thực

1. **Độ khó chưa tối ưu ở nhóm Easy và Hard:** Nhóm Easy có pass rate `100%` (12/20 task toàn PASS → không tạo cặp DPO), trong khi nhóm Hard chỉ đạt `20.83%` chủ yếu do trần `max_steps=4` quá chặt cho model khám phá 4 bảng + viết CTE. Nếu chạy vòng tiếp theo nên bỏ nhóm Easy, tăng `max_steps` lên `6`, và tập trung vào Medium/Hard để tối đa hóa tỉ lệ task có cả PASS lẫn FAIL.
2. **Ca biên làm tròn (false-negative) ở `H03` và `H05`:** Khi đọc lại `rejected_samples.jsonl`, chúng tôi phát hiện verifier hiện tại có độ dung sai `1e-4` nhưng `ROUND(..., 2)` khiến lệch `0.01` ở biên làm tròn vẫn bị đánh FAIL, và đề `H03` chưa nêu rõ cần `ROUND(..., 2)`. Cần ghi rõ quy tắc làm tròn trong đề hoặc so sánh độ lệch `<= 0.01` cho cột tiền tệ.
3. **Quy mô còn nhỏ & chưa fine-tune thử:** Dataset mới gồm `80` rollouts (55 SFT, 7 DPO) trên 1 domain thương mại điện tử 4 bảng, và chưa chạy bước fine-tuning thực tế để đo mức cải thiện của model sau huấn luyện.
4. **Sử dụng AI coding assistant:** Có sử dụng AI coding assistant (Antigravity) để hỗ trợ thiết kế mã nguồn environment, verifier, bộ test red-team và pipeline lọc dữ liệu; toàn bộ 80 rollouts trong `data/` đều được sinh thật từ `openai/gpt-4o-mini` qua OpenRouter và kiểm chứng lại với `0` sai lệch bằng `python -m src.verify_stats`.
