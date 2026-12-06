# Chạy SoccerNarrate trên server thuê (v8.24)

Thư mục này có 2 file code, mỗi file chạy từ đầu đến cuối: dựng môi trường, lấy dữ liệu, chạy model, chấm bằng giám khảo Qwen3 và ra bảng metric.

| File | Làm gì | Ra gì |
|---|---|---|
| `run_test45_pretrained.sh` (**code 1**) | Lấy weight `JiaZihan1/SoccerNarrate-7B` có sẵn trên Hugging Face, chạy code của tác giả **không sửa gì** trên **45 trận test** (90 hiệp) | `.vtt` bình luận, điểm của giám khảo, `metrics.md` đặt cạnh số trong Table 2 của paper |
| `run_retrain_split.sh` (**code 2**) | **Train lại từ đầu** bằng code của tác giả (SFT rồi DPO), chia **train 347 / val 45 / test 45 trận**, rồi test và chấm giống code 1 | checkpoint, `.vtt`, điểm, `metrics.md` so 3 dòng: paper, weight gốc, bản train lại |

**Cả hai đều KHÔNG phải bản cải tiến.** Code, siêu tham số và cách chấm đều là của tác giả.
- Code 1 tái lập kết quả của họ bằng weight họ công bố.
- Code 2 train lại bằng chính code đó và chỉ đổi **cách chia dữ liệu**. Tác giả gộp train + valid để train và theo dõi loss trên tập test; ở đây giữ riêng 45 trận val. Mục đích là so hai cách chia trên cùng 45 trận test.

Mỗi code đi với một bộ zip riêng:

| Code | Bộ dữ liệu zip | Vì sao |
|---|---|---|
| Code 1 | **bản full, không chia**: 1 file `dataset_full/SoccerNet_full.zip` | Code của họ tự chọn trận cần chạy (danh sách 45 trận test của họ), nên dữ liệu không cần chia sẵn; script chỉ giải nén 45 trận đó |
| Code 2 | **bản chia**: 3 file `dataset_split3/SoccerNet_train.zip`, `SoccerNet_val.zip`, `SoccerNet_test.zip` | Train cần đúng 3 tập train 347 / val 45 / test 45 |

Cả hai đều chạy lại được bất cứ lúc nào: bước nào xong rồi thì bỏ qua, hiệp nào đang chạy dở thì chạy lại từ 0 s.

## 1. Server cần gì

| | Code 1 | Code 2 |
|---|---|---|
| GPU | NVIDIA ≥ 40 GB (H100 / A100 80 GB / B200 / B300), 1 card trở lên | **8 GPU** 80 GB như README của tác giả (chạy được với 1, 2 hoặc 4 GPU, xem mục 5) |
| Ổ đĩa (mặc định `/data`) | khoảng **1,2 TB** nếu dùng bản zip full (khoảng 995 GB file zip, rồi khoảng 92 GB video test được giải nén ra); khoảng 150 GB nếu tải từ Hugging Face | khoảng **1,5 TB** (870 GB video, 3 weight × 17 GB, mỗi checkpoint train khoảng 100 GB) |
| Hệ điều hành | Linux, có driver NVIDIA, `sudo` để cài git / ffmpeg / unzip | như code 1 |
| Mạng | Hugging Face, GitHub, PyPI, API của giám khảo | như code 1 |

Ổ dữ liệu không phải `/data` thì đặt `export DATA=/đường/dẫn` trước khi chạy. Mọi đường dẫn khác đều suy ra từ đó (xem `config.sh`).

## 2. Lấy code

```bash
git clone https://github.com/ThuLinh3009/soccer_project.git
cd soccer_project                                # thư mục gốc của repo, nơi có paper/ và yes_flow/
```

## 3. Lấy dữ liệu (chọn một cách)

Video SoccerNet thuộc **NDA**: người chạy server phải là người đã được SoccerNet duyệt.

**Cách A: các file zip trên Google Drive** (do `notebooks/colab_pack_dataset_v8.24.ipynb` tạo), chép về `/data/zips`.

Trước hết cài rclone, rồi chạy `rclone config` để tạo một remote tên `gdrive` (Google Drive của người được chia sẻ thư mục). Nếu thư mục được chia sẻ cho bạn mà không nằm trong Drive của bạn, thêm `--drive-shared-with-me` vào các lệnh dưới.

```bash
# CODE 1: bản full, không chia: 1 file SoccerNet_full.zip (khoảng 995 GB)
rclone copy gdrive:soccer_project/dataset_full /data/zips --progress --multi-thread-streams 8

# CODE 2: bản chia: 3 file SoccerNet_train.zip, SoccerNet_val.zip, SoccerNet_test.zip (khoảng 870 GB)
rclone copy gdrive:soccer_project/dataset_split3 /data/zips --progress --multi-thread-streams 8
```
- Script tự giải nén vào `/data/SoccerNet/...` khi chạy, chỉ những trận cần dùng. Mỗi file được kiểm tra CRC khi giải nén; file đã có và cùng kích thước thì bỏ qua.
  - Code 1 với `SoccerNet_full.zip`: chỉ 45 trận test, khoảng 92 GB.
  - Code 2: cả 3 file.
- Nếu `/data/zips` có đủ file chia cho các tập cần, script dùng chúng; nếu không thì dùng `SoccerNet_full.zip`. Hai bộ chứa cùng các file video, nên kết quả không đổi. Vì vậy code 1 cũng chạy được chỉ với `SoccerNet_test.zip` (khoảng 92 GB).
- Đọc được cả các file chia phần cũ (v8.17–v8.20: `SoccerNet_<tập>_partNN.zip`, `SoccerNet_labels.zip`, `SoccerNet_full_partNN.zip`).
- rclone đứt giữa chừng: chạy lại đúng lệnh. File chưa tải xong được tải lại.
- Kiểm tra trước khi chạy (không bắt buộc): `unzip -tq /data/zips/SoccerNet_test.zip` kiểm tra CRC của mọi file.

**Cách B: tải thẳng từ Hugging Face** bằng token của tài khoản đã được SoccerNet duyệt. Không cần file zip, thường nhanh hơn:
```bash
read -s HF_TOKEN; export HF_TOKEN
```
Khi không có file zip trong `/data/zips`, script tự dùng cách này.

## 4. Khóa API của giám khảo Qwen3

Giám khảo là **Qwen3-235B-A22B-Instruct-2507**, giống paper, gọi qua API kiểu OpenAI (ví dụ OpenRouter).

Chỉ gõ khóa trong terminal, **không ghi vào file**:
```bash
export QWEN_API_URL=https://openrouter.ai/api/v1/chat/completions
export QWEN_MODEL=qwen/qwen3-235b-a22b-2507
read -s QWEN_API_KEY; export QWEN_API_KEY
```
Mỗi lần chạy, script đều gửi thử 1 câu cho giám khảo trước khi bắt đầu. Chi phí chấm 45 trận khoảng $3–7.

## 5. Chạy

Luôn chạy **bản thử** trước, mất khoảng 10–40 phút. Sau đó chạy bản đủ trong `tmux`, để mất kết nối SSH cũng không dừng:

```bash
tmux new -s sn

# CODE 1
SMOKE=1 bash paper/server/run_test45_pretrained.sh   # 1 trận, 2 hiệp × 5 phút: kiểm tra toàn bộ quy trình
bash paper/server/run_test45_pretrained.sh           # 45 trận

# CODE 2
SMOKE=1 bash paper/server/run_retrain_split.sh       # 64 mẫu SFT, 256 cặp DPO, test 2 × 5 phút: kiểm tra toàn bộ quy trình
bash paper/server/run_retrain_split.sh               # train thật rồi test
EVAL_SFT=1 EVAL_VAL=1 bash paper/server/run_retrain_split.sh   # thêm: chấm checkpoint SFT, chấm trên 45 trận val
```
- Thoát tmux mà vẫn để chạy: `Ctrl-b d`. Vào lại: `tmux attach -t sn`.
- Bị dừng vì bất kỳ lý do gì: chạy lại **đúng lệnh đó**.

**Thời gian (ước tính):**
- **Code 1:** đo trên H100 là 0,62 s cho mỗi giây video. 90 hiệp (69 giờ video) cần khoảng **43 giờ GPU**, chia cho số GPU (8 H100 ≈ 5,5 giờ), cộng khoảng 1 giờ chấm.
  - GPU rất lớn (B300 288 GB) chạy được nhiều tiến trình mỗi card: `PROCS_PER_GPU=3`.
- **Code 2:** thời gian train phụ thuộc phần cứng, tác giả không công bố. Xem tốc độ ở `logs/sft.log` sau vài chục bước để ước tính. Phần test sau đó mất như code 1.

**Số GPU khác 8 (code 2):**
- README của tác giả train trên 8 GPU, batch = 8 × 16 = 128.
- SFT: script tự đặt gradient accumulation = 128 / số GPU, nên batch vẫn là 128.
- DPO: file `dpo.sh` của họ ghi cứng 16, nên batch = số GPU × 16. Chỉ bằng của họ khi có 8 GPU; script sẽ in cảnh báo.

## 6. Kết quả

| | Code 1: `/data/work/test45_pretrained/` | Code 2: `/data/work/retrain_val45/` |
|---|---|---|
| Bình luận | `SoccerNarrate-7B/<giải>_<mùa>/<trận>/{1,2}_720p.vtt` | `test45/SoccerNarrate-7B-retrain/...` |
| Điểm giám khảo | `official_eval/SoccerNarrate-7B/sliding_window_event_mentions_summary.json` (+ `.jsonl` từng cửa sổ) | `test45/official_eval/...` |
| **Bảng metric** | `metrics.md`, `metrics.json` | `metrics.md`: paper / weight gốc (nếu đã chạy code 1) / train lại |
| Khác | `summary/` (tỷ lệ nói, số từ/phút, thời gian mỗi bước), `logs/` | `data/split.json`, `ckpt/`, `logs/sft.log`, `logs/dpo.log` |

Các cột trong bảng giống Table 2 của paper:
- **Recall** = `event_recall@delta`;
- **Precision** = `temporal_precision`;
- **F1** = `temporal_f1`;
- "Class" là trung bình 14 lớp sự kiện (`macro_avg`), "Overall" là tính trên tất cả sự kiện (`overall`).

Số của paper: **71,8 / 61,3 | 38,5 / 48,8 | 46,9 / 54,4**.

**Giám khảo chấm đủ chưa:** dòng cuối `metrics.md` ghi `x of y windows judged`.
- Nếu API lỗi nhiều lần liền (ví dụ bị giới hạn tần suất), script của tác giả bỏ qua cửa sổ đó và tính metric trên phần còn lại.
- Vì vậy script tự chạy lại giám khảo, tối đa 4 lần, mỗi lần chỉ hỏi các cửa sổ còn thiếu.
- Nếu vẫn thiếu, dòng cuối có `WARNING: NOT ALL WINDOWS JUDGED`: chạy lại đúng lệnh đó (phần suy luận đã xong sẽ được bỏ qua).

Gửi lại cho người làm paper: `metrics.md`, `metrics.json`, các thư mục `official_eval/` và các file `.vtt`. Tất cả đều nhỏ, vài chục MB.

## 7. Chia dữ liệu (code 2)

| Tập | Số trận | Danh sách | Dùng để |
|---|---|---|---|
| test | 45 | `yes_flow/lists/snarr_eval_45.txt` | tập test của tác giả, giữ nguyên, nên so được với paper và code 1 |
| val | 45 | `yes_flow/lists/split3_val45.txt` | loss validation khi SFT; chấm thêm nếu `EVAL_VAL=1` |
| train | 347 | `yes_flow/lists/split3_train.txt` | mẫu SFT (46.196) và cặp DPO (12.085) |

- Val được lấy từ 392 trận train của tác giả bằng `paper/server/make_split.py lists`, seed cố định 2026, chia theo tỷ lệ từng giải.
- Dữ liệu train là bản tác giả đã công bố (`JiaZihan1/SoccerNarrate-Data`), được cắt theo 3 danh sách trên. Không trận test nào nằm trong dữ liệu train; script sẽ dừng nếu thấy.
- Khác với tác giả: họ gộp valid vào train và theo dõi loss trên tập test. Ở đây val được giữ riêng, nên model train lại thấy ít hơn 45 trận so với weight gốc.

## 8. Một thay đổi duy nhất so với môi trường của tác giả

Dùng **transformers 4.57.1**, là phiên bản đã ghi cả hai checkpoint họ công bố (xem `config.json` của SoccerNarrate-7B và -7B-SFT). Với các phiên bản họ ghi trong file môi trường (4.51.3 / 4.52.4), code của họ không import được.

Để code chạy được với 4.57.1:
- `yes_flow/sn_compat.py` trả lại vài tên mà transformers đã bỏ, trước khi code của họ chạy;
- với torchrun, việc này được nạp qua `compat_site/sitecustomize.py`.

**Không một dòng code nào của tác giả bị sửa.** Script SFT/DPO, siêu tham số, cách lấy mẫu khi sinh chữ và cách chấm đều giữ nguyên.

Đã kiểm tra trên máy local, trong Linux container, không có GPU:
- `train.py`, `train_dpo.py` và code suy luận đều import được;
- file train/val sau khi cắt được bộ nạp dữ liệu của họ đọc đủ 46.196 / 6.106 mẫu;
- quy trình suy luận (chia GPU, chạy lại hiệp dở, giám khảo ở chế độ `--dry-run`, bảng metric) chạy đúng với một model giả.

**Chưa kiểm tra được trên GPU thật:** bước train SFT / DPO. Vì vậy hãy chạy `SMOKE=1` trước.
