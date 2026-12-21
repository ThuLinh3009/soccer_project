# Chạy riêng luồng NO trước (v8.52): Newcastle Utd 2-2 Chelsea

Mục đích: kiểm tra 2 model local của luồng NO trên GPU thật, trước khi chạy cả YES + NO
([04_CHAY_NEWCASTLE.md](04_CHAY_NEWCASTLE.md)). Không cần SoccerNarrate, `.vtt`, nhãn hay key API.

```
metadata trước trận ──► Qwen3-4B-Instruct-2507 (vLLM) ──► lời NO theo thời gian ──► Qwen3-TTS (Ryan) ──► âm thanh từng hiệp (+ video)
  (lineups, prekickoff)      viết xong thì tắt              commentary_timeline.txt     voice/tts_v2.py xếp clip
```

Kho câu NO ở đây được làm giống hệt lần chạy cả YES + NO (`no_flow_v2 --live --continuous --no_events`). Lần chạy
đó chỉ lấy câu từ kho để lấp chỗ trống giữa các câu của SoccerNarrate. Vì vậy, nếu lời và giọng ở bước này ổn thì
bước sau chỉ còn phải kiểm tra phần ghép.

## Chạy

**Colab L4:**
https://colab.research.google.com/github/ThuLinh3009/soccer_project/blob/main/no_flow_local/notebooks/colab_local_newcastle_no_v8.56.ipynb

Trước khi chạy, upload nguyên thư mục metadata của trận trên PC
`video_test\metadata\2015-09-26 - 19-30 Newcastle Utd 2 - 2 Chelsea\` (2,2 MB) vào
`MyDrive/soccer_project/video_test/metadata/`. Video không cần: notebook mặc định `VIDEO = 0`, chỉ làm âm thanh.

Chạy cell 1 → 5. Mặc định chỉ chạy 10 phút đầu hiệp 1.

**RunPod L40S:**

Trên PC, chép metadata lên pod. Chép thêm video nếu muốn có mp4; với `VIDEO=0` thì không cần video. Không chép nhãn:

```
G="2015-09-26 - 19-30 Newcastle Utd 2 - 2 Chelsea"
scp -P <port> -r "video_test/metadata/$G" root@<ip>:"/workspace/data/metadata/"
scp -P <port> "video_test/england_epl/2015-2016/$G/"{1,2}_720p.mkv root@<ip>:"/workspace/data/video/$G/"
```

Trên pod:

```
tmux new -s no
cd /workspace/soccer_project && git pull
bash no_flow_local/runpod_newcastle_no.sh                            # 10 phút đầu hiệp 1
HALVES="1 2" DURATION=0 RESUME=1 bash no_flow_local/runpod_newcastle_no.sh   # cả trận (dùng lại phần đã làm)
```

| Tuỳ chọn | Mặc định | Ý nghĩa |
|---|---|---|
| `HALVES` | `1` | `"1 2"` = cả 2 hiệp |
| `DURATION` | `600` | Chỉ đọc N giây đầu mỗi hiệp; LLM cũng chỉ viết phần này, phần còn lại giữ câu mẫu. `0` = cả hiệp |
| `VIDEO` | RunPod `1`, Colab `0` | `0` = chỉ âm thanh, không cần video. Khi đó độ dài hiệp lấy từ `HALF_LENGTHS`, rồi `metadata/<trận>/half_lengths.txt`, nếu không có thì là 46 phút |
| `VOICE` | `Ryan` | Hoặc `Aiden` |
| `TTS_PAUSE` | 0.45 | (v8.55) Giây nghỉ giữa hai câu (v8.54: trung bình 1,65 s) |
| `WPS` | 2.1 (v8.55) | Tốc độ nói (từ/giây) để xếp lịch lời; giọng Ryan đo được 2,08-2,17. Lấy số đo trong `LOCAL.md` sau lần đầu, chạy lại với `OVERWRITE=1` |
| `NO_REUSE` | 5400 | (v8.54) Một fact chỉ được nói lại sau chừng ấy giây trận đấu (90 phút: gần như không lặp). Fact chưa nói luôn đi trước; không để khoảng lặng |
| `OLD_FILLER` | 0 | (v8.54) 1 = cách chọn fact cũ (để so sánh: chủ đề nhỏ lặp mỗi 10 phút) |
| `RESUME` | `0` | `1` = chạy tiếp, dùng lại lời và clip đã làm |

Đầu ra nằm ở `/workspace/data/output/no_local_v8.52/<trận>/` (Colab: `video_test/output_no_local_v8.56/<trận>/` trên Drive):

| File | Xem gì |
|---|---|
| `NO_ONLY.md` | Số câu, số câu LLM viết / giữ mẫu, khoảng lặng dài nhất, câu trễ, 10 câu đầu mỗi hiệp |
| `LOCAL.md`, `local_report.json` | Thời gian LLM mỗi câu, tốc độ giọng đo được (từ/giây), nhanh hơn thời gian thực bao nhiêu lần |
| `no/<trận>/commentary_timeline.txt` | Toàn bộ lời NO theo thời gian |
| `no_local.log` | Log của LLM, có dòng `LIVE leak check` (câu có thể nói điều chỉ biết sau khi bóng lăn) |
| `video/1_demo.m4a` (có `DURATION`) hoặc `video/1_commentary.m4a` | Giọng để nghe |
| `video/1_demo.mp4`, `1_commentary.mp4` | Video có giọng (`VIDEO=1`) |
| `vllm.log` | Log server vLLM (xem khi LLM không chạy lên) |

## Kiểm tra gì

1. **Chạy được:** cả 2 model tải về và chạy trên L4 / L40S; `local_report.json` có `failed: 0`.
2. **Lời:** đọc `commentary_timeline.txt`.
   - Đúng tên, số áo, HLV, sân, bảng xếp hạng.
   - Câu tiếng Anh tự nhiên.
   - Không có câu nói về bàn thắng hay thẻ phạt của trận này.
   - Tỉ lệ LLM viết / giữ mẫu nằm trong `NO_ONLY.md`. Câu bị bộ kiểm tra loại thì giữ câu mẫu, nên tỉ lệ thấp nghĩa là
     Qwen3-4B hay viết sai.
3. **Giọng:** nghe file `.m4a`.
   - Tên cầu thủ (Mitrović, Wijnaldum, Coloccini…) có đọc rõ không.
   - Giọng có ổn định giữa các câu không.
   - Có câu nào bị cắt hay lặp không.
4. **Thời gian:** xem `NO_ONLY.md`.
   - Khoảng lặng dài nhất và số câu trễ hơn 5 s.
   - Tốc độ đo được (`LOCAL.md`) so với `WPS` dùng để xếp lịch. Nếu lệch nhiều, chạy lại với `WPS=<số đo>`
     `OVERWRITE=1`.
5. **Tốc độ:** số giây mỗi câu của LLM và hệ số thời gian thực của Qwen3-TTS. Dùng hai số này để ước thời gian chạy
   cả trận.

Nếu cả 5 điểm đều ổn, chạy cả YES + NO theo [04_CHAY_NEWCASTLE.md](04_CHAY_NEWCASTLE.md). Kho câu của lần đó được làm
lại theo độ dài hiệp lấy từ `.vtt`, nên không dùng chung với lần chạy này.

## Trạng thái

- Đã test trên PC (không GPU): `python -m no_flow_local.tests.test_local --only no`. Server LLM giả trả lại FACT, giọng
  là tiếng bíp, 5 phút đầu hiệp 1.
  - 33 câu, LLM viết đủ 33; 33 clip, `tts_v2` lấy hết từ cache, không gọi API.
  - Khoảng lặng dài nhất 5 s.
  - `LIVE leak check` báo 2 câu nói về số bàn thắng trước đây của cầu thủ. Đây là báo động giả của bộ kiểm tra cũ,
    có từ trước.
- Chưa chạy trên GPU.
