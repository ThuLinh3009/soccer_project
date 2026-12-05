# paper/

Code và kết quả phục vụ bài báo. Mỗi thí nghiệm nằm trong một thư mục con.

| Thư mục | Nội dung |
|---|---|
| `baseline_yes/` | **Chỉ luồng YES, chạy đúng như repo SoccerNarrate công bố** (mốc so sánh R0). Gọi nguyên script `baseline_infer.py` của họ, cài đặt mặc định, không sửa code của họ |

## baseline_yes: chạy SoccerNarrate-7B gốc

Mình chỉ thêm những phần bao quanh script của họ, **không đổi kết quả**:

| Thêm | Vì sao |
|---|---|
| `prepare_split.py` | Chọn trận. Script của họ chạy mọi trận có trong `--annos_root`, nên ở đây tạo một cây thư mục rỗng, mỗi trận một thư mục |
| tmux + `--num_shards/--shard_id` (tùy chọn có sẵn của họ) | Chạy N tiến trình trên GPU B300 |
| `--quiet` (tùy chọn của họ) | Không in chữ mỗi giây ra log. Kết quả không đổi |
| `PYTHONBREAKPOINT=0` | `inference.py` của họ còn sót lệnh `breakpoint()` trong nhánh lỗi; nếu chạy vào sẽ treo |
| `status.py --clean` | Script của họ bỏ qua mọi hiệp đã có file `.vtt`, **kể cả file chạy dở** khi bị ngắt. Trước mỗi lần chạy, các file dở được chuyển sang `_incomplete/`, để hiệp đó chạy lại từ đầu |
| Đồng bộ Drive mỗi 10 phút | Chỉ chép file không thay đổi trong 5 phút, tức là các hiệp đã xong |

Cài đặt của họ được giữ nguyên:
- cửa sổ hình 16 s, mỗi bước 1 s;
- `text_round` 16, sink 512 + sliding 512;
- temperature 0,9, repetition penalty 1,05;
- `FPS_MAX_FRAMES=64`;
- `duration` 6000 s (tức là cả hiệp);
- câu lệnh cho mỗi hiệp chọn ngẫu nhiên trong 10 câu, seed 42.

### Điều kiện trước
Đã làm Bước 1–3 của `docs/RUN_VM_v8.7.md`:
1. clone code;
2. `bash scripts/vm_setup.sh` in ra `ALL OK`;
3. `rclone config` cho Google Drive.

### Bước A. Chạy thử: 2 trận eval, mỗi hiệp 5 phút

```bash
bash scripts/vm_fetch_data.sh eval 2                     # chép 2 trận (~4 GB)
bash paper/baseline_yes/run_baseline.sh test eval 2 1    # 1 tiến trình, DURATION=300 cho bản test
tail -f /data/work/paper_runs/test/logs/shard0.log
```

**Kiểm tra:**
- Log in `jobs: 4 (shard 0/1)`, rồi 4 lần `[run] ...`, cuối cùng `done: completed=4 skipped=0 failed=0`.
- Chạy lệnh tiến độ in ở cuối output (`python paper/baseline_yes/status.py ...`). Kết quả phải là `finished 4 | unfinished 0`, kèm `time per 1 s step: p50 ...`. **Ghi lại p50** để tính thời gian chạy đủ.

```bash
bash paper/baseline_yes/run_eval.sh test
```

**Kiểm tra:**
- (1) bảng tóm tắt: `speaking_%`, `words_per_min`, `step_p50_s`, và đoạn lời bình quanh bàn thắng. Ở bản test 5 phút có thể chưa có bàn thắng nào.
- (2) bảng NAMES và EVENTS.
- (3) nếu chưa có API giám khảo, dòng này in `skipped`. Chạy `DRY=1 bash paper/baseline_yes/run_eval.sh test` để kiểm tra script chấm của họ đọc được đầu vào.

**Thử chạy tiếp sau khi bị ngắt:**
1. Trong lúc đang chạy, `tmux kill-session -t snb_test_0`.
2. Chạy lại lệnh `run_baseline.sh` y hệt.
3. Phải thấy dòng `unfinished: ... moved to .../_incomplete/...`, và chỉ các hiệp chưa xong được chạy.

### Bước B. Chạy đủ: 45 trận eval (90 hiệp)

```bash
bash scripts/vm_fetch_data.sh eval                       # 45 trận (~92 GB)
bash paper/baseline_yes/run_baseline.sh full eval 0 8    # 8 tiến trình (~25 GB GPU mỗi tiến trình)
```

- Xem `nvidia-smi` sau vài phút. Nếu bộ nhớ GPU còn dư nhiều, lần sau tăng số tiến trình.
- **Theo dõi:** `tmux ls`; chạy lệnh trong `/data/work/paper_runs/full/status_command.txt`. Lệnh này in số hiệp xong và số giờ còn lại.
- **Bị ngắt:** chạy lại đúng lệnh trên.
- **Khi xong:** `bash paper/baseline_yes/run_eval.sh full`.

### Bước C (tùy chọn). 392 trận train

```bash
bash scripts/vm_fetch_data.sh train
bash paper/baseline_yes/run_baseline.sh train train 0 8
```

Model đã học trên các trận này, nên kết quả chỉ dùng làm thống kê phụ, không dùng làm benchmark.

### Kết quả (trên VM ở `/data/work/paper_runs/<run>/`, chép lên Drive ở `soccer_project/paper_runs/<run>/`)

| Đường dẫn | Nội dung |
|---|---|
| `SoccerNarrate-7B/<league>_<season>/<match>/{1,2}_720p.vtt` | lời bình theo từng giây (đúng bố cục mà script chấm của họ đọc) |
| `summary/summary.md`, `summary.json`, `per_half.csv` | thống kê và đoạn lời bình quanh bàn thắng |
| `proxy_eval/summary.json` | tên cầu thủ so với đội hình (có hàng bình luận viên thật làm tham chiếu), nhắc sự kiện so với Labels-v2 |
| `official_eval/` | SoccerNarrate-Eval chính thức (cần giám khảo Qwen3-235B) |
| `logs/` | log từng tiến trình |

**Số trong paper của họ để so** (SoccerNarrate-7B, 45 trận, SoccerNarrate-Eval):

| | Recall | Precision | F1 |
|---|---|---|---|
| trung bình theo lớp | 71,8 | 38,5 | 46,9 |
| trung bình chung | 61,3 | 48,8 | 54,4 |

Model lấy mẫu với temperature 0,9 nên kết quả sẽ lệch một chút. Script của họ không đặt seed cho từng hiệp.
