# Chạy luồng YES + NO trên VM B300 (v8.7)

VM: 1× B300 (288 GB), RAM 192 GB, 28 vCPU, NVMe 3 TB. Dữ liệu nằm trên Google Drive: `soccer_project/SoccerNet/<giải>/<mùa>/<trận>/`.

Đường dẫn mặc định nằm trong `scripts/vm_env.sh`:
- code ở `~/soccernet-caption-deltalab`;
- SoccerNarrate ở `/opt/SoccerNarrate`;
- môi trường Python ở `/opt/sn-venv`;
- dữ liệu ở `/data/SoccerNet`;
- kết quả ở `/data/work`.

Mỗi bước dưới đây có phần **Kiểm tra**. Chỉ sang bước sau khi kết quả đúng như mô tả.

## Bước 1. Lấy code

```bash
git clone https://github.com/ThuLinh3009/soccer_project.git ~/soccernet-caption-deltalab
cd ~/soccernet-caption-deltalab && git log --oneline -1 && grep -m1 "^## v" CHANGELOG.md
```

**Kiểm tra:** dòng cuối in `## v8.7`.

## Bước 2. Cài môi trường (khoảng 15–20 phút; thêm 30–60 phút nếu phải build flash-attn)

```bash
bash scripts/vm_setup.sh
```

Script này làm lần lượt:
- cài git, ffmpeg, tmux, rclone, uv;
- clone SoccerNarrate (commit 8bba5f3);
- tạo môi trường Python 3.11, cài torch 2.7.1 bản CUDA 12.8 (có kernel cho Blackwell), transformers 4.51.3 và các gói khác;
- cài flash-attn: nếu bản dựng sẵn không chạy được trên B300 thì tự build lại cho sm_100;
- tải model 16,6 GB;
- chạy kiểm tra môi trường.

**Kiểm tra:** cuối output có `ALL OK`. Các dòng quan trọng:
- `OK 1 torch sees the GPU`: có tên B300, compute capability 10.x;
- `OK 2 bf16 matmul`;
- `OK 3 flash-attn runs`;
- `OK 5 SoccerNarrate inference imports`.

Nếu có dòng `FAIL`, gửi lại toàn bộ output để xử lý.

## Bước 3. Kết nối Google Drive (một lần)

```bash
rclone config
```

Trả lời lần lượt:
1. `n` (tạo remote mới), đặt tên `gdrive`;
2. storage chọn `drive`;
3. client_id và client_secret để trống;
4. scope chọn `1` (full access);
5. ở câu "Use auto config?" chọn `n`. rclone sẽ in ra một lệnh `rclone authorize "drive" "..."`;
6. chạy lệnh đó **trên máy của bạn** (máy có trình duyệt, đã cài rclone), đăng nhập Google, rồi dán chuỗi token in ra vào VM;
7. "Configure as Shared Drive?" chọn `n`.

**Kiểm tra:** `rclone lsd gdrive:soccer_project/SoccerNet` liệt kê các thư mục giải (england_epl, spain_laliga, …).

Token chỉ nằm trong `~/.config/rclone/rclone.conf` trên VM. Không đưa file này vào git.

## Bước 4. Chạy thử: 2 trận, mỗi hiệp 5 phút (khoảng 30 phút)

```bash
bash scripts/vm_fetch_data.sh eval 2                               # chép 2 trận eval (~4 GB)
source scripts/vm_env.sh && source $VENV/bin/activate
python -m yes_flow.check_env --sn_repo $SN_REPO --load_model \
  --video "$DATA/england_epl/2015-2016/2016-03-01 - 22-45 Norwich 1 - 2 Chelsea/1_720p.mkv"
bash scripts/vm_run_yes.sh r0 eval 1 --subset 2 --duration 300     # bản gốc
bash scripts/vm_run_yes.sh c1 eval 1 --subset 2 --duration 300     # có đội hình
tail -f $WORK/logs/yes_r0_shard0.log                                # Ctrl-C để thoát xem, tiến trình vẫn chạy
```

**Kiểm tra:**
- `check_env` in `OK 4 decord reads the video` (1280x720, khoảng 45 phút) và `OK 6 model loads`.
- Log in 4 dòng `-> done`, mỗi dòng có `RTF` và `step p50`. RTF < 1 nghĩa là chạy nhanh hơn thời gian thực.
- Ghi lại `step p50`: dùng để tính tổng thời gian ở Bước 6.
- `ls "$WORK/yes_runs/r0/england_epl_2015-2016/2016-03-01 - 22-45 Norwich 1 - 2 Chelsea/"` có `1_720p.vtt` và `2_720p.vtt`.
- Mở thử một file: mỗi giây có một cue, có dòng `Infer Time`, im lặng ghi `...`.
- Log của c1 có `roster ... tokens`, con số phải < 480.
- Trên Drive có `soccer_project/yes_runs/r0/...`.

**Thử chạy tiếp sau khi bị dừng:** chạy lại đúng lệnh `vm_run_yes.sh` của r0. Log phải in `done 4 | to run 0`.

## Bước 5. Chạy thử phần còn lại trên 2 trận đó (CPU, vài phút)

```bash
bash scripts/vm_run_rest.sh c1 eval 2
```

**Kiểm tra:**
- Mỗi trận có `LIVE leak check: 0 no-flow lines ...`.
- Có bảng của bộ xếp lịch với 3 cột `none / all / priority`.
- Có bảng `NAMES` với các hàng `r0/raw`, `r0/checked`, `c1/raw`, `c1/checked`, `human/raw`. Với 5 phút mỗi hiệp, số liệu còn ít; mục đích ở đây là kiểm tra code chạy đúng.
- Có bảng `EVENTS`.
- Mở một file `$WORK/sched_c1/*_priority.txt` để xem lời bình đã xếp lịch: `[CALL]` là câu gọi bàn thắng; `[CUT: ...]` là phần câu NO bị cắt.

## Bước 6. Chạy thật: 45 trận eval

Mỗi tiến trình chiếm khoảng 25 GB bộ nhớ GPU. Chạy R0 và C1 song song, mỗi cấu hình 4 tiến trình (8 tiến trình, khoảng 200 GB trên 288 GB). Xem `nvidia-smi` sau vài phút: nếu bộ nhớ còn dư và GPU chưa đầy thì lần sau tăng lên 5 tiến trình mỗi cấu hình.

```bash
bash scripts/vm_fetch_data.sh eval                 # 45 trận (~92 GB)
bash scripts/vm_run_yes.sh r0 eval 4               # R0: bản gốc
bash scripts/vm_run_yes.sh c1 eval 4               # C1: có đội hình (cùng GPU, song song)
nohup bash scripts/vm_fetch_data.sh train > $WORK/logs/fetch_train.log 2>&1 &   # chép 392 trận train trong nền
```

**Theo dõi:**
- `tmux ls`;
- `grep -h "\-> " $WORK/logs/yes_*_shard*.log | tail`: mỗi dòng in số giờ còn lại của shard đó;
- `nvidia-smi`.

**Ước tính thời gian:** mỗi cấu hình mất khoảng 90 hiệp × 2.700 bước × step p50 ÷ (số tiến trình × hiệu suất khi chạy chung GPU). Kiểm tra lại bằng số đo ở Bước 4 và số giờ còn lại in trong log.

Khi R0 và C1 xong 45 trận, chạy:

```bash
bash scripts/vm_run_rest.sh c1 eval 0
```

## Bước 7. (Nếu còn thời gian) 392 trận train

```bash
bash scripts/vm_run_yes.sh c1 train 8
```

Model đã học trên các trận này, nên số đo trên đó **chỉ đưa vào phụ lục**.

## Bước 8. Kết quả trên Drive

| Thư mục | Nội dung |
|---|---|
| `soccer_project/yes_runs/{r0,c1}/` | file .vtt và manifest |
| `soccer_project/results/yes_eval/summary.json` | bảng tên cầu thủ và bảng sự kiện |
| `soccer_project/results/sched_c1/summary.json` | bảng bộ xếp lịch, kèm file timeline của chính sách `priority` |
| `soccer_project/results/no_pool/` | câu NO của từng trận |

Event F1 của SoccerNarrate-Eval cần endpoint giám khảo Qwen3-235B, xem `$SN_REPO/eval/llm_as_a_judge/`. Bước này chạy riêng nếu có API.
