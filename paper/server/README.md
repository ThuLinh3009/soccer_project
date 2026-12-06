# Hướng dẫn chạy SoccerNarrate (luồng YES) trên server thuê (v8.25)

Tài liệu này dành cho người chạy trên server. Đọc theo thứ tự từ mục 1 đến mục 8.

## 0. Hai code là gì

| | **Code 1**: `run_test45_pretrained.sh` | **Code 2**: `run_retrain_split.sh` |
|---|---|---|
| Làm gì | Lấy weight **`JiaZihan1/SoccerNarrate-7B`** có sẵn trên Hugging Face, chạy trên **45 trận test** (90 hiệp) | **Train lại từ đầu** (SFT rồi DPO) trên dữ liệu chia **train 347 / val 45 / test 45 trận**, rồi test trên đúng 45 trận đó |
| Dữ liệu cần | 45 trận test | 437 trận (README tác giả ghi 436; file train của họ có 392 trận + 45 trận test) |
| GPU | 1 card ≥ 40 GB trở lên (càng nhiều càng nhanh) | **8 GPU 80 GB** như tác giả (chạy được với 1, 2, 4 GPU) |
| Ra gì | bình luận `.vtt`, điểm giám khảo, `metrics.md` đặt cạnh số trong Table 2 của paper | checkpoint, `.vtt`, điểm, `metrics.md` so 3 dòng: paper / weight gốc / bản train lại |

**Cả hai đều KHÔNG phải bản cải tiến.** Code, siêu tham số, cách sinh chữ và cách chấm đều là của tác giả (repo `MCG-NJU/SoccerNarrate`, commit `8bba5f3`).
- Code 1 tái lập kết quả của họ bằng weight họ công bố.
- Code 2 dùng chính code đó, chỉ đổi **cách chia dữ liệu**. Tác giả gộp train + valid để train và theo dõi loss trên tập test; ở đây giữ riêng 45 trận val.

Mỗi script tự làm từ đầu đến cuối: dựng môi trường → lấy dữ liệu → (train) → chạy model → chấm bằng giám khảo Qwen3 → bảng metric.

## 1. Chuẩn bị: server và 3 thứ cần có

**Server:**

| | Code 1 | Code 2 |
|---|---|---|
| GPU | NVIDIA ≥ 40 GB (H100, A100 80 GB, B200, B300) | 8 × 80 GB |
| Ổ đĩa (mặc định `/data`) | khoảng **250 GB** nếu chép `SoccerNet_test.zip`; khoảng **1,2 TB** nếu chép `SoccerNet_full.zip` | khoảng **2 TB** (870 GB zip + 870 GB video giải nén + weight + checkpoint) |
| Hệ điều hành | Linux có driver NVIDIA (`nvidia-smi` chạy được), có `sudo` | như code 1 |
| Mạng ra ngoài | GitHub, PyPI, Hugging Face, API giám khảo | như code 1 |

Ổ lớn không ở `/data` thì trước mọi lệnh gõ `export DATA=/đường/dẫn/ổ/lớn`. Mọi đường dẫn khác đều suy ra từ đó.

**3 thứ cần có:**
1. **Khóa API giám khảo Qwen3** (bắt buộc), xem mục 4.
2. **Quyền vào thư mục dữ liệu trên Google Drive** do người làm paper chia sẻ, xem mục 3. Hoặc một tài khoản Hugging Face đã được SoccerNet duyệt.
3. **Mã Hugging Face** (`HF_TOKEN`): chỉ bắt buộc khi lấy video từ Hugging Face thay vì Drive. Nên đặt trong mọi trường hợp, xem mục 5.

Video SoccerNet thuộc **NDA**: người chạy phải là người đã ký NDA của SoccerNet.

## 2. Lấy code

```bash
git clone https://github.com/ThuLinh3009/soccer_project.git
cd soccer_project            # mọi lệnh dưới đây chạy từ thư mục này
git log --oneline -1         # ghi lại mã commit này cùng với kết quả
```

Code cho paper nằm hết trong `paper/` (xem mục 9). Các thư mục khác của repo không được dùng. Khi người làm paper báo có bản sửa: `git pull`, rồi chạy lại **đúng lệnh cũ**.

## 3. Lấy dữ liệu từ Google Drive

Các file zip do người làm paper nén sẵn trên Drive:

| Thư mục trên Drive | File | Dùng cho |
|---|---|---|
| `soccer_project/dataset_split3/` | `SoccerNet_test.zip` (≈ 93 GB), `SoccerNet_val.zip` (≈ 92 GB), `SoccerNet_train.zip` (≈ 701 GB) | code 2 (cả 3 file); code 1 (chỉ cần `SoccerNet_test.zip`) |
| `soccer_project/dataset_full/` | `SoccerNet_full.zip` (≈ 995 GB, mọi trận, không chia) | code 1 (script chỉ giải nén 45 trận test) |

Mỗi trận trong zip có `1_720p.mkv`, `2_720p.mkv`, `Labels-v2.json`, `Labels-caption.json`.

**Chép về server bằng rclone:**
```bash
sudo -v ; curl https://rclone.org/install.sh | sudo bash     # cài rclone
rclone config        # n (new remote) → tên: gdrive → kiểu: drive → làm theo hướng dẫn đăng nhập
                     # server không có trình duyệt: chọn "n" ở câu "Use web browser", chạy lệnh rclone authorize
                     # nó in ra trên máy có trình duyệt, rồi dán kết quả vào

# CODE 1: chỉ file test
rclone copy gdrive:soccer_project/dataset_split3/SoccerNet_test.zip /data/zips --progress --multi-thread-streams 8
# CODE 2: cả 3 file
rclone copy gdrive:soccer_project/dataset_split3 /data/zips --progress --multi-thread-streams 8
```
- Thư mục được **chia sẻ** cho bạn (không nằm trong Drive của bạn): thêm `--drive-shared-with-me` vào lệnh `rclone copy`, và bỏ `soccer_project/` ở đầu đường dẫn nếu thư mục được chia sẻ là `dataset_split3` trực tiếp.
- rclone đứt giữa chừng: chạy lại đúng lệnh. File đã đủ được bỏ qua.
- Không cần tự giải nén. Script tự giải nén vào `/data/SoccerNet/...`, chỉ các trận cần, và kiểm tra CRC từng file.
- Kiểm tra file zip trước (không bắt buộc): `unzip -tq /data/zips/SoccerNet_test.zip` phải in `No errors detected`.

**Không có quyền Drive?** Script tự tải từ Hugging Face khi `/data/zips` trống, nhưng cần `HF_TOKEN` của tài khoản đã được SoccerNet duyệt (mục 5).

## 4. Gắn API giám khảo Qwen3 (bắt buộc)

Giám khảo là **Qwen3-235B-A22B-Instruct-2507**, giống paper, gọi qua API kiểu OpenAI. Ví dụ với OpenRouter:
1. Tạo tài khoản ở https://openrouter.ai, nạp tiền (chấm 45 trận tốn khoảng $3–7), tạo khóa ở mục **Keys**.
2. Trên server, trong **chính cửa sổ tmux sẽ chạy code** (mục 6), gõ:
```bash
export QWEN_API_URL=https://openrouter.ai/api/v1/chat/completions
export QWEN_MODEL=qwen/qwen3-235b-a22b-2507
read -s QWEN_API_KEY; export QWEN_API_KEY      # dán khóa rồi Enter; khóa không hiện ra
```
3. Kiểm tra ngay:
```bash
python3 paper/server/check_judge.py            # phải in: judge OK: answered 'OK'
```
(Nếu `python3` chưa có `requests`: `pip install requests`, hoặc bỏ qua bước này. Script chạy cũng tự kiểm tra trước khi bắt đầu.)

Dùng nhà cung cấp khác (vLLM tự dựng, Alibaba DashScope, ...) thì chỉ đổi `QWEN_API_URL` và `QWEN_MODEL` cho đúng tên model của họ.

**Không ghi khóa vào file nào** (script, `.bashrc`, repo). Biến môi trường mất khi đóng terminal: mở terminal mới thì gõ lại 3 dòng trên.

## 5. Gắn mã Hugging Face (`HF_TOKEN`)

| Tải gì | Repo trên Hugging Face | Cần token? |
|---|---|---|
| Weight SoccerNarrate-7B (code 1) | `JiaZihan1/SoccerNarrate-7B` | không (public) |
| Model gốc để train (code 2) | `mit-han-lab/StreamingVLM` | không (public) |
| Dữ liệu train SFT/DPO (code 2) | `JiaZihan1/SoccerNarrate-Data` | không (public) |
| Video 720p (chỉ khi không dùng zip) | `SoccerNet/SoccerNet_raw_HQ` | **có**: tài khoản phải được SoccerNet duyệt và bấm xin quyền ở trang dataset |

Không bắt buộc với zip, nhưng **nên đặt**: không có token thì Hugging Face giới hạn tốc độ và số lần tải, nên dễ lỗi khi tải weight 17 GB.

1. Vào https://huggingface.co/settings/tokens → **Create new token** → kiểu **Read** → sao chép.
2. Trên server, cùng cửa sổ tmux:
```bash
read -s HF_TOKEN; export HF_TOKEN              # dán token rồi Enter
```
Các script tự dùng `HF_TOKEN`, không cần `huggingface-cli login`. Cũng không ghi token vào file.

## 6. Chạy

Luôn chạy trong **tmux**, để mất SSH cũng không dừng. Luôn chạy **bản thử (`SMOKE=1`)** trước.

```bash
tmux new -s sn                    # mở phiên; đặt QWEN_* (mục 4) và HF_TOKEN (mục 5) trong phiên này
cd soccer_project
```

**Code 1** (weight gốc, 45 trận test):
```bash
SMOKE=1 bash paper/server/run_test45_pretrained.sh   # khoảng 30–60 phút lần đầu (cài môi trường); 1 trận, 2 hiệp × 5 phút
bash paper/server/run_test45_pretrained.sh           # bản đủ: 90 hiệp
```

**Code 2** (train lại):
```bash
SMOKE=1 bash paper/server/run_retrain_split.sh       # vài bước train trên 64 mẫu SFT, 256 cặp DPO, test 2 × 5 phút
bash paper/server/run_retrain_split.sh               # train thật rồi test
EVAL_SFT=1 EVAL_VAL=1 bash paper/server/run_retrain_split.sh   # (tùy chọn) chấm thêm checkpoint SFT và 45 trận val
```

- Thoát tmux mà vẫn để chạy: `Ctrl-b` rồi `d`. Vào lại: `tmux attach -t sn`.
- **Bị dừng vì bất cứ lý do gì** (mất điện, lỗi mạng, hết tiền API): sửa nguyên nhân rồi chạy lại **đúng lệnh đó**.
  - Bước nào xong rồi được bỏ qua.
  - Hiệp suy luận chạy dở được chạy lại từ 0 s.
  - Bước train bị ngắt giữa chừng thì train lại bước đó từ đầu, vì code của tác giả không train tiếp được.
- Code 1 và code 2 dùng chung môi trường suy luận và chung thư mục video. Chạy code 1 trước thì code 2 không phải cài lại.

**Các bước script in ra:**

| Code 1 | Code 2 |
|---|---|
| 1. cài môi trường suy luận (lần đầu 10–60 phút) | 1. cài môi trường suy luận + môi trường train |
| 2. gửi thử 1 câu cho giám khảo | 2. gửi thử giám khảo |
| 3. giải nén 45 trận test, kiểm tra đủ file | 3. giải nén 437 trận |
| 4. tải weight SoccerNarrate-7B | 4. cắt dữ liệu train của tác giả theo split: 46.196 mẫu SFT train, 6.106 mẫu val, 12.085 cặp DPO; dừng nếu thấy trận test |
| 5. suy luận 90 hiệp trên mọi GPU | 5. tải model gốc StreamingVLM |
| 6. tóm tắt, giám khảo chấm, bảng metric | 6. SFT (lr 1e-5, 1 epoch, batch 128) |
| | 7. DPO (lr 1e-6, beta 0,1, model tham chiếu = SFT) |
| | 8. suy luận + chấm trên 45 trận test, bảng 3 dòng |

**Thời gian (ước tính):**
- **Code 1:** 0,62 s cho mỗi giây video trên một H100. 90 hiệp (69 giờ video) ≈ **43 giờ GPU**, chia cho số GPU (8 × H100 ≈ 5,5 giờ), cộng khoảng 1 giờ chấm. GPU rất lớn (B300 288 GB): `export PROCS_PER_GPU=3` để chạy 3 tiến trình mỗi card.
- **Code 2:** tác giả không công bố thời gian train. Sau vài chục bước, xem `logs/sft.log` để ước tính. Phần test sau đó mất như code 1.

## 7. Theo dõi và kết quả

**Theo dõi:**
```bash
nvidia-smi                                                         # GPU có đang chạy không
find /data/work/test45_pretrained/SoccerNarrate-7B -name "*.vtt" | wc -l   # code 1: số hiệp đã có (đủ là 90)
tail -f /data/work/test45_pretrained/logs/shard0.log               # log suy luận
tail -f /data/work/retrain_val45/logs/sft.log                      # code 2: log train (loss, bước, thời gian)
```

**Kết quả:**

| | Code 1: `/data/work/test45_pretrained/` | Code 2: `/data/work/retrain_val45/` |
|---|---|---|
| **Bảng metric** | `metrics.md`, `metrics.json` | `metrics.md`: paper / weight gốc (nếu đã chạy code 1) / train lại |
| Bình luận | `SoccerNarrate-7B/<giải>_<mùa>/<trận>/{1,2}_720p.vtt` | `test45/SoccerNarrate-7B-retrain/...` |
| Điểm giám khảo | `official_eval/SoccerNarrate-7B/sliding_window_event_mentions_summary.json` (+ `.jsonl`: từng cửa sổ) | `test45/official_eval/...` |
| Khác | `summary/` (tỷ lệ nói, số từ/phút, thời gian mỗi bước), `logs/` | `data/split.json`, `ckpt/`, `logs/sft.log`, `logs/dpo.log` |

Các cột giống Table 2 của paper: **Recall** = `event_recall@delta`, **Precision** = `temporal_precision`, **F1** = `temporal_f1`. "Class" là trung bình 14 lớp sự kiện, "Overall" là tính trên mọi sự kiện. Số của paper: **71,8 / 61,3 | 38,5 / 48,8 | 46,9 / 54,4**. Model sinh chữ với temperature 0,9 nên số sẽ lệch một chút.

**Giám khảo chấm đủ chưa:** dòng cuối `metrics.md` ghi `x of y windows judged`.
- Nếu API lỗi nhiều lần liền, script tự hỏi lại các cửa sổ còn thiếu, tối đa 4 lượt.
- Nếu vẫn thiếu, có dòng `WARNING: NOT ALL WINDOWS JUDGED`: chạy lại đúng lệnh (phần suy luận đã xong được bỏ qua).

**Gửi lại cho người làm paper:** mã commit (`git log --oneline -1`), `metrics.md`, `metrics.json`, các thư mục `official_eval/` và `summary/`, các file `.vtt`, các file `logs/`. Tất cả chỉ vài chục MB:
```bash
cd /data/work && tar czf results_code1.tgz --exclude='*.mkv' test45_pretrained
cd /data/work && tar czf results_code2.tgz --exclude='ckpt' --exclude='data' retrain_val45
```
Code 2: checkpoint cuối (`ckpt/dpo/...`, khoảng 17 GB trọng số) gửi riêng nếu người làm paper cần.

## 8. Lỗi thường gặp

| Thấy | Làm gì |
|---|---|
| `set QWEN_API_URL, QWEN_API_KEY, QWEN_MODEL first` | Chưa gắn API trong cửa sổ đang chạy: làm lại mục 4 |
| `judge NOT reachable: HTTP 401` / `402` | Khóa sai / tài khoản API hết tiền |
| `no GPU found` | `nvidia-smi` không chạy: driver NVIDIA chưa cài |
| `no zip files and no HF_TOKEN` | `/data/zips` trống: chép zip (mục 3) hoặc đặt `HF_TOKEN` (mục 5) |
| `N files still missing` | Zip chép thiếu hoặc lỗi: chạy lại `rclone copy`, rồi chạy lại script |
| `the prebuilt flash-attn does not run on this GPU: building it` | Bình thường với GPU mới (B200/B300): script tự build, mất 30–60 phút |
| `No space left on device` | Ổ đầy: xem mục 1; đặt `DATA` sang ổ lớn hơn. Code 2: xoá `/data/zips` sau khi đã giải nén xong |
| `NGPU=... does not divide 128` (code 2) | Dùng 1, 2, 4 hoặc 8 GPU: `export CUDA_VISIBLE_DEVICES=0,1,2,3 NGPU=4` |
| `STOP: N halves still not finished after 3 rounds` | Xem `logs/shard*.log` để tìm lỗi, sửa rồi chạy lại |
| Hết bộ nhớ GPU (`CUDA out of memory`) khi suy luận | `export PROCS_PER_GPU=1` (mặc định) |

## 9. Trong `paper/` có gì

| Đường dẫn | Nội dung |
|---|---|
| `server/run_test45_pretrained.sh` | **Code 1** |
| `server/run_retrain_split.sh` | **Code 2** |
| `server/config.sh` | Mọi đường dẫn và cài đặt; đổi bằng `export` trước khi chạy (`DATA`, `NGPU`, `PROCS_PER_GPU`, `JUDGE_WORKERS`, ...) |
| `server/setup_env.sh` | Dựng môi trường Python (suy luận / train) |
| `server/fetch_data.py` | Giải nén video + nhãn các trận cần từ zip (hoặc tải từ Hugging Face), kiểm tra đủ file |
| `server/make_split.py` | Cắt dữ liệu train của tác giả theo split train / val / test |
| `server/infer_and_eval.sh` | Suy luận trên mọi GPU + chấm + bảng (dùng chung cho 2 code) |
| `server/check_judge.py`, `server/paper_table.py` | Thử giám khảo; bảng giống Table 2 |
| `server/compat_site/`, `sn_common/sn_compat.py` | Bản vá tương thích transformers 4.57.1 (mục 10) |
| `baseline_yes/` | Chọn trận (`prepare_split.py`), tiến độ / chạy lại hiệp dở (`status.py`), tóm tắt (`summarize.py`) |
| `sn_common/lists/` | Danh sách trận: `snarr_eval_45.txt` (test 45), `split3_val45.txt` (val 45), `split3_train.txt` (train 347), `snarr_train.txt` (392 trận train của tác giả) |
| `server/pack_drive_dataset.py`, `server/drive_zip_upload.py` | (Người làm paper dùng) nén dữ liệu trên Drive thành các file zip ở mục 3 |

**Cách chia (code 2):**
- **test:** 45 trận, giữ nguyên tập test của tác giả, nên so được với paper và code 1.
- **val:** 45 trận, lấy từ 392 trận train của tác giả bằng `make_split.py lists`, seed cố định 2026, chia theo tỷ lệ từng giải.
- **train:** 347 trận còn lại.

Dữ liệu train là bản tác giả công bố (`JiaZihan1/SoccerNarrate-Data`), được cắt theo 3 danh sách trên.

## 10. Một thay đổi duy nhất so với môi trường của tác giả

Dùng **transformers 4.57.1**, là phiên bản đã ghi cả hai checkpoint họ công bố (xem `config.json` của SoccerNarrate-7B và -7B-SFT). Với các phiên bản họ ghi trong file môi trường (4.51.3 / 4.52.4), code của họ không import được.
- `sn_common/sn_compat.py` trả lại vài tên mà transformers đã bỏ, trước khi code của họ chạy.
- Với các tiến trình `torchrun` khi train, việc này được nạp qua `server/compat_site/sitecustomize.py`.

**Không một dòng code nào của tác giả bị sửa.**

**Đã kiểm tra** trên máy local, trong Linux container, không có GPU:
- code train / suy luận của tác giả import được;
- dữ liệu train/val sau khi cắt được bộ nạp dữ liệu của họ đọc đủ 46.196 / 6.106 mẫu;
- quy trình suy luận (chia GPU, chạy lại hiệp dở, giám khảo, chấm bù khi API lỗi, bảng metric) chạy đúng với model giả;
- giải nén từ zip.

**Chưa kiểm tra được trên GPU thật:** train SFT / DPO và suy luận thật. Vì vậy phải chạy `SMOKE=1` trước.
