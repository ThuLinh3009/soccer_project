# paper/

Code và kết quả phục vụ bài báo. **Mọi code của paper nằm trong `paper/`** và chỉ dùng các file trong thư mục này (từ v8.25), không phụ thuộc phần còn lại của repo.

> **Chạy trên server (người được giao chạy): đọc [`server/README.md`](server/README.md).**
> Hướng dẫn từ đầu đến cuối: lấy code, lấy dữ liệu, gắn API giám khảo Qwen3, gắn mã Hugging Face, chạy, kết quả, lỗi thường gặp.

| Thư mục | Nội dung |
|---|---|
| `server/` | **Luồng YES trên server thuê, 2 code, đều là code của tác giả SoccerNarrate, chưa cải tiến:** code 1 `run_test45_pretrained.sh` (weight gốc trên 45 trận test); code 2 `run_retrain_split.sh` (train lại từ đầu, chia train 347 / val 45 / test 45). Hướng dẫn: [`server/README.md`](server/README.md) |
| `baseline_yes/` | Các bước dùng chung quanh script của tác giả: chọn trận, theo dõi / chạy lại hiệp dở, tóm tắt; và cách chạy cũ trên Colab / Modal / VM (bên dưới) |
| `sn_common/` | (v8.25) Phần dùng chung, chép từ `yes_flow/` để `paper/` chạy độc lập: danh sách trận (`lists/`), bản vá tương thích transformers 4.57.1, đọc `.vtt` |
| `.gitattributes` | File `.sh` luôn xuống dòng kiểu LF, kể cả khi lấy code trên Windows |

Nén dữ liệu trên Drive cho server: `notebooks/colab_pack_dataset_v8.29.ipynb` (người làm paper chạy).

## baseline_yes: chạy SoccerNarrate-7B gốc

Mình chỉ thêm những phần bao quanh script của họ, **không đổi kết quả**:

| Thêm | Vì sao |
|---|---|
| `sn_compat.py` (+ `sn_common/sn_compat.py`) | Code công bố của họ **không chạy được với các phiên bản transformers ghi trong repo của họ** (4.51.3 / 4.52.4). Dùng transformers **4.57.1**, đúng phiên bản đã lưu checkpoint, và trước khi chạy script của họ thì bổ sung 4 chỗ tương thích (chi tiết trong file). Không sửa dòng nào trong code của họ, và không đổi phép tính của model |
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

### Chạy trên Colab A100 (v8.16): `notebooks/colab_sn_test45_v8.29.ipynb`

Notebook làm đúng theo README của repo gốc:
1. clone `SoccerNarrate`;
2. cài môi trường suy luận;
3. tải weight `JiaZihan1/SoccerNarrate-7B` từ Hugging Face;
4. chạy lệnh **"SoccerNarrate-Eval Test-Set Inference"** (`baseline_infer.py --model_path --annos_root --video_root --output_root`) trên 45 video test;
5. chấm bằng `eval/llm_as_a_judge/soccernet_vtt_event_mentions.py` của họ.

Video đọc **thẳng từ Drive mount**, không chép. Kết quả ghi lên Drive ở `soccer_project/work/sn_test45/<test|full>/`.

| Cell | Làm gì | Kiểm tra |
|---|---|---|
| 1 | `MODE = "test"` (2 hiệp đầu, mỗi hiệp 5 phút, dùng `--max_jobs 2 --duration 300` có sẵn trong script của họ) hoặc `"full"` (90 hiệp) | |
| 2 | mount Drive, clone repo gốc (commit 8bba5f3) + repo này | in `## v8.16`, tên GPU A100 |
| 3 | môi trường suy luận (Python 3.11, torch 2.7.1, transformers 4.57.1, flash-attn 2.8.3) | dòng cuối `ALL OK` |
| 4 | tải weight từ Hugging Face vào `/content/SoccerNarrate-7B` | thấy 4 file `model-0000x-of-00004.safetensors` |
| 5 | tạo `--annos_root` của tập test 45 trận (xem bên dưới) | `45` |
| 6 | chạy lệnh test-set inference của README | `jobs: 2` (test) / `jobs: 90` (full), cuối cùng `done: completed=...` |
| 7 | tiến độ | `finished 2` (test) |
| 8 | đọc thử `.vtt`, thống kê + đoạn quanh bàn thắng, SoccerNarrate-Eval (nếu có Secrets `QWEN_*`) | |

**Có cần chia tập không?** Không có bước chia train / valid / test nào: không train, chỉ chạy checkpoint của họ trên 45 trận test. Nhưng script `baseline_infer.py` của họ cần biết **trận nào thuộc tập test**:
- README truyền `--annos_root /path/to/SoccerNet/asr/annos/test`. Script **chỉ đọc tên các thư mục con** `<giải>_<mùa>/<trận>/` trong đó, không đọc file bên trong.
- Thư mục `asr/annos/test` của họ **không được công bố**. Trên Hugging Face chỉ có `sft/` và `dpo/`.
- Vì vậy cell 5 tạo lại đúng các thư mục đó (rỗng), từ danh sách 45 trận test đọc ra từ `sft/soccernet_test_with_seeks.jsonl` của họ (`paper/sn_common/lists/snarr_eval_45.txt`).
- Không có `--annos_root` thì script của họ chạy **mọi** video trong `--video_root`, tức cả 500 trận.

**Vì sao đọc thẳng từ Drive được:**
- Model xử lý chậm (khoảng 0,5 s cho mỗi giây video trên A100), nên chỉ cần đọc video khoảng 0,5 MB/s, Drive mount đáp ứng dư.
- Nếu Drive bị gián đoạn giữa chừng, script của họ dừng hiệp đó và để lại file dở. Cell 6 tự chuyển file dở sang `_incomplete/` rồi chạy lại hiệp đó, nên không mất kết quả.

**Colab mất kết nối:** chạy lại cell 1 → 6. Các hiệp đã xong (trên Drive) được bỏ qua.

### Chạy trên Modal (v8.14): `paper/baseline_yes/modal_app.py`

Cùng cách chạy như notebook Colab: weight từ Hugging Face, script `baseline_infer.py` của họ không sửa (chạy qua `sn_compat.py`). Khác ở chỗ chạy trên GPU thuê của Modal, không bị ngắt, và chạy được nhiều GPU song song (mỗi máy nhận một phần trận nhờ `--num_shards/--shard_id` có sẵn của họ).

- **Dữ liệu:** tải thẳng từ Hugging Face vào ổ lưu trữ (Volume) `sn-data` của Modal:
  - weight;
  - video từ `SoccerNet/SoccerNet_raw_HQ`, nhánh `videos-720p`;
  - nhãn từ `SoccerNet/SN-Labels`.
- **Cài một lần trên máy bạn:**
  1. `pip install modal`
  2. `modal token new`
  3. `modal secret create huggingface HF_TOKEN=<token HF có quyền SoccerNet>`
- **Chạy:**
  - `modal run paper/baseline_yes/modal_app.py --mode test`: 1 trận, 2 hiệp × 5 phút, dưới $1.
  - `modal run --detach paper/baseline_yes/modal_app.py --mode full --shards 10`: 45 trận trên 10 GPU.
  - `--action status`: xem tiến độ.
  - `--action eval`: tóm tắt + SoccerNarrate-Eval. Bước chấm chỉ chạy khi đặt `SN_JUDGE=1` và đã tạo secret `qwen-judge`.
  - `mkdir modal_dl; cd modal_dl; modal volume get sn-data work/<mode> .`: tải kết quả về máy (trên Windows phải tải vào `.` của một thư mục có sẵn).
- **GPU:** mặc định H100. Đổi bằng biến môi trường `SN_GPU`, ví dụ `A100-80GB` hoặc `L4`.

### Điều kiện trước (VM)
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
