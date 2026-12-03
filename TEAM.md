# Team

LAB 19 · Dataset từ environment của bạn. Nhóm 1–3 người · 105 phút trong buổi · nộp 12:45–13:00.

Hai phần: **environment** (task + verifier) và **dataset** (sinh → chấm → lọc). Nộp ba thứ: code, dataset, README một trang. Cách chấm: [RUBRIC.md](RUBRIC.md).

## Thông tin nhóm

- Tên nhóm (`TenNhom`, không dấu, không khoảng trắng): `AllForOne`
- Lớp: `L3A`
- Nơi nộp (repo, notebook hoặc thư mục; hình thức tự do, miễn người khác mở ra và hiểu được): Repo hiện tại (`README.md`, `src/`, `tests/`, `data/`)
- Task nhóm chọn: **SQLite Query & Schema Synthesis Environment** (viết truy vấn SQL nhiều bước trên DB thương mại điện tử 4 bảng sinh theo seed, có verifier chống reward-hacking bằng C-level authorizer + 2 DB đối chứng ẩn)

## Thành viên

Họ tên đầy đủ và MSSV của mọi thành viên. Nhóm một người chỉ điền dòng 1; nhóm hai người để trống dòng 3.

Vai do nhóm tự chia theo hai phần của lab:

- **Environment:** task, `reset` / action / `step`, chỗ model làm việc.
- **Verifier:** code trả PASS hoặc FAIL kèm lý do, và một ca đã thử lừa verifier (kết quả, và cách vá nếu lách được).
- **Dataset và README:** số lượt sinh, số giữ, vài mẫu bị loại kèm lý do, giới hạn còn thiếu.

| STT | Họ và tên | MSSV | Vai |
| --: | --------- | ---- | --- |
|   1 | Bùi Đăng Quang | 2A202603640 | Environment, Verifier, Dataset & README |
|   2 |           |      |     |
|   3 |           |      |     |

## Cá nhân

## BuiDangQuang-2A202603640

### Phần việc phụ trách

- Toàn bộ Phần 1 (Environment & Verifier): `src/sql_env.py`, `src/verifier.py`, `tests/test_env.py`, `tests/test_redteam_verifier.py`.
- Toàn bộ Phần 2 (Sinh bằng LLM thật, chấm, lọc & kiểm chứng số liệu): `src/agents.py`, `src/generate_dataset.py`, `src/verify_stats.py`, `data/*`, `README.md`.

### Đóng góp cụ thể

- **Environment & Task:** Xây dựng môi trường SQLite in-memory 4 bảng (`customers`, `products`, `orders`, `order_items`) sinh deterministic theo seed, hỗ trợ 4 action (`inspect_schema`, `preview_table`, `run_query`, `submit_sql`) và 20 mẫu bài (Easy/Medium/Hard) với 40/40 lời giải tham chiếu đã kiểm chứng qua `pytest`.
- **Verifier & Red-teaming:** Cài đặt cả `verify_naive` và `verify_hardened`. Đã thử lừa bằng 6 kịch bản exploit (hardcode literal, hardcode lách table-scan qua `EXISTS`, trùng dòng, sai thứ tự `ORDER BY`, stacked SQL injection/DDL, DoS đệ quy vô hạn). `verify_naive` bị lừa bởi 4 kịch bản đầu; `verify_hardened` chặn toàn bộ nhờ `sqlite3.set_authorizer` + `set_progress_handler` + 2 DB đối chứng ẩn (`seed+10000`, `seed+20000`) + so sánh multiset/order-aware.
- **Dataset thật (OpenRouter `openai/gpt-4o-mini`):** Sinh `80` rollouts (20 task × 4 lượt, `temperature=0.8`), giữ `55` mẫu PASS vào `data/dataset_sft.jsonl` (68.75%), ghép `7` cặp DPO từ `4` task có cả PASS lẫn FAIL (`data/dataset_dpo.jsonl`), và lưu toàn bộ `25` mẫu bị loại kèm lý do (`data/rejected_samples.jsonl`: 16 `NO_SUBMISSION`, 9 `RESULT_MISMATCH`). Khi kiểm tra các mẫu bị loại đã phát hiện cả lỗi SQL thật của model (`COUNT(o.order_id)` thay vì `COUNT(DISTINCT o.order_id)` ở `M05`) lẫn ca biên làm tròn của đề/verifier ở `H03` & `H05`.
- **AI coding assistant:** Có sử dụng AI coding assistant (Antigravity) hỗ trợ viết mã nguồn, test và tài liệu; toàn bộ 80 rollouts thật, test và số liệu được chạy kiểm chứng trực tiếp trên máy.

### Bằng chứng

- Mã nguồn & dữ liệu: `src/sql_env.py`, `src/verifier.py`, `src/agents.py`, `src/generate_dataset.py`, `src/verify_stats.py`, `tests/test_env.py`, `tests/test_redteam_verifier.py`, `data/rollouts_all.jsonl`, `data/dataset_sft.jsonl`, `data/dataset_dpo.jsonl`, `data/rejected_samples.jsonl`, `data/stats.json`.
- Lệnh kiểm chứng độc lập (0 sai lệch):
  - `python -m pytest -v` (10/10 passed, gồm 40/40 reference tasks + 7 ca red-team)
  - `python -m src.verify_stats` (chấm lại 80/80 rollouts thật: 55 PASS, 25 FAIL, 7 cặp DPO, 0 discrepancies)
- **Phần chưa chạy:** Chưa chạy bước fine-tune thực tế trên `dataset_sft.jsonl` / `dataset_dpo.jsonl` (đã ghi rõ trong mục Giới hạn của `README.md`).
