# quantization (v8.65): SoccerNarrate-7B FP8, giữ nguyên weight của tác giả

**Câu hỏi:** dùng nguyên weight `JiaZihan1/SoccerNarrate-7B` nhưng lượng tử hóa sang **FP8 lúc nạp** thì:
- chạy nhanh hơn bao nhiêu trên **Colab L4**?
- chữ của model có kém đi không?

Không train lại, không cần dữ liệu hiệu chỉnh, không ghi checkpoint mới.

- **Lượng tử hóa:** 196 lớp Linear của 28 lớp decoder phần ngôn ngữ (Qwen2.5-7B: q, k, v, o, gate, up, down).
  - Weight chuyển sang `float8_e4m3fn`, kèm scale theo hàng.
  - Activation được lượng tử hóa mỗi lần gọi (W8A8), rồi nhân ma trận FP8 bằng `torch._scaled_mm`.
  - Giữ bf16: bộ mã hóa hình ảnh, `lm_head`, embedding, norm.
- **GPU:** cần compute capability 8.9 trở lên: L4, L40S, H100. T4 và A100 không có FP8.
- **Code SoccerNarrate và code cũ của repo không sửa.** `run_sn_fp8.py` chỉ bọc `yes_flow.run_yes.SoccerNarrateBackend`:
  1. nạp model bằng code của họ;
  2. lượng tử hóa;
  3. gọi `pipeline/yes_run.py` như cũ: cùng giải mã, prompt, seed, chạy tiếp khi mất kết nối, `timing.json`.

| File | Việc |
|---|---|
| `fp8.py` | Chọn lớp; lớp `FP8Linear` (native); torchao (`Float8DynamicActivationFloat8WeightConfig`). `auto` = tự kiểm tra trên GPU rồi chọn torchao hoặc native, scale theo hàng hoặc cả ma trận |
| `profiler.py` | 1 s video tốn bao nhiêu ms ở mỗi phần: đọc ảnh, mã hóa hình ảnh, prefill, sinh token (decode), phần còn lại. Lấy từ bộ đếm của SoccerNarrate (`time_test`) và hook có đồng bộ CUDA |
| `run_sn_fp8.py` | `pipeline.yes_run` với model FP8 (`--fp8 w8a8`, `w8`, hoặc `off` = bf16 cùng bộ đo). Ghi thêm `quant.json` (lớp nào, GPU bao nhiêu GB) và `profile.json` |
| `compare.py` | Chấm các bản trên cùng một hiệp và cùng một đoạn video bằng `pipeline/check_yes.py` (như tuần 6–8). Ra một bảng: recall theo loại, precision, câu goal bịa, độ trễ, câu lặp, câu nền sai, tốc độ, bộ nhớ. Chỉ bước này đọc nhãn |
| `tests/test_quant.py` | Test trên PC (CPU, model Qwen thu nhỏ, FP8 giả lập) |
| `notebooks/colab_fp8_newcastle_v8.65.ipynb` | Hiệp 1 Newcastle – Chelsea trên Colab L4: thử nhanh 60 s, chạy FP8 cả hiệp, chạy bf16 L4 10 phút để so, rồi chấm |

**Đọc kết quả cho đúng:**
- **Model lấy mẫu (temperature 0,9).** Hai lần chạy bf16 đã khác nhau vài điểm, nên chỉ chênh lệch lớn mới có ý nghĩa.
- **FP8 chỉ tăng tốc được prefill và decode của phần ngôn ngữ.** Nếu `profile.json` cho thấy đọc ảnh (VIDEO) hoặc bộ mã hóa hình ảnh chiếm phần lớn thời gian, FP8 sẽ không giúp nhiều.
