# Changelog

Mỗi lần sửa code thì tăng phiên bản. Notebook Colab được đặt tên theo phiên bản: `colab_run_vX.Y.ipynb`.
Code nằm trên GitHub: https://github.com/ThuLinh3009/soccer_project. Mỗi phiên bản là một commit.

## v8.67 (2026-12-30)
**Phụ đề in thẳng vào hình cho cả trận là kết quả chính. Encode bằng GPU trên Colab.** Lý do: phụ đề dạng track trong `.mkv` (v8.66) không hiện trên trang xem của Google Drive, điện thoại, Windows Media Player, phải mở VLC và bật track. Chữ in vào hình thì trình phát nào cũng thấy.
- **Không đổi:** code cũ; cách tạo phụ đề của v8.66 (thời gian, màu, tách dòng).
- **`subtitles/make_subs.py --burn`:**
  - `--encoder auto` (mặc định): thử encode ngắn bằng `h264_nvenc` (GPU NVIDIA). Chạy được thì dùng GPU (`-preset p4 -rc vbr -cq 23`), không thì dùng `libx264` (CPU). Nếu GPU lỗi giữa chừng thì làm lại bằng CPU.
  - Có thể ép bằng `--encoder h264_nvenc` / `libx264`.
  - In tiến độ mỗi 30 giây: % đã làm, giờ video đã encode / tổng, tốc độ, số phút đã chạy.
  - `-movflags +faststart` để Drive và trình duyệt phát được trước khi tải hết.
- **Notebook `subtitles/notebooks/colab_subs_v8.67.ipynb`** (thay `colab_subs_v8.66.ipynb`), runtime GPU T4 hoặc L4 (A100 không có NVENC), 4 cell:
  1. Cấu hình: `START`/`END` bỏ trống = cả trận; `MAKE_MKV = False`.
  2. Tìm output trên Drive, làm `.srt`/`.ass` và danh sách câu sự kiện, chép vào `video/` trên Drive.
  3. In chữ vào hình, ra **`video/match_commentary_burned.mp4`** trên Drive (cả trận). Không làm lại nếu đã có, trừ khi `OVERWRITE = True`.
  4. Bảng câu sự kiện kèm giờ trong video.
- **Test trên PC:**
  - `subtitles/tests/test_subs.py` đạt; máy không có GPU nên tự chọn `libx264`.
  - Notebook chạy với Drive giả (bản ghép 7 phút của v8.63): cell 1–4 chạy hết, `match_commentary_burned.mp4` có chữ trong hình.
  - Chưa chạy thử phần NVENC vì PC không có GPU NVIDIA. Nếu NVENC không chạy trên Colab thì tự chuyển sang CPU.

## v8.66 (2026-12-30)
**Thư mục mới `subtitles/`: phụ đề cho video bình luận. Chữ là câu người xem nghe thấy, hiện đúng lúc nghe thấy. Test trên Newcastle Utd 2-2 Chelsea.**
- **Không đổi:** code cũ (`voice/`, `pipeline/`, `yes_flow/`, `yes_spot/`, `no_flow_local/`, `quantization/`). Chỉ đọc file đầu ra của bước giọng đọc.
- **`subtitles/make_subs.py`:**
  - Nguồn: `video/audio_timeline.json`, file do `voice/tts_v2.py` ghi. Mỗi clip có giây bắt đầu/kết thúc thật (sau khi dời và tăng tốc) và câu đã nói (câu NO bị cắt chỉ còn phần đã nói).
  - `timeline/commentary_timeline.json` (tùy chọn) cho biết loại câu và câu nào bị cắt.
  - Mỗi clip thành một hoặc nhiều dòng phụ đề:
    - tối đa 2 dòng × 42 ký tự, hai dòng dài gần bằng nhau;
    - câu dài tách theo dấu chấm câu, rồi theo từ, thời gian chia theo số ký tự;
    - dòng phụ đề ở lại thêm 0,4 s sau giọng đọc nhưng không đè lên câu sau, không vượt quá độ dài hiệp;
    - câu bị cắt kết thúc bằng "…".
  - Màu: vàng = câu sự kiện (YES), xanh lá nhạt = câu nền SoccerNarrate (YES), trắng = câu NO.
  - Ra `video/subtitles/`:
    - `1_commentary.srt/.ass`, `2_commentary.srt/.ass` (thời gian trong video từng hiệp);
    - `match_commentary.srt/.ass` (thời gian trong `match_commentary.mp4`: hiệp 2 cộng độ dài hiệp 1, lấy từ `half_lengths` của timeline hoặc `--half_lengths`);
    - `match_commentary_plain.srt` (không màu);
    - `match_commentary_events.csv`: các câu sự kiện (vàng), mỗi câu một dòng, gồm giờ trong `match_commentary.mp4`, hiệp, giờ trong video hiệp, số giây đọc, có bị cắt không, câu. Dùng để dò từng sự kiện;
    - `subs_report.json`.
  - Video (ffmpeg, `--ffmpeg` hoặc biến `FFMPEG`):
    - `--sidecar`: `.srt` và `.ass` cùng tên đặt cạnh video, VLC tự nạp;
    - `--soft`: `_sub.mp4` có track phụ đề bật/tắt được (mov_text, không màu);
    - `--mkv`: `_sub.mkv` có track `.ass` (giữ màu);
    - `--burn`: `_burned.mp4`, chữ in vào hình (encode lại bằng libx264).
    - `--start/--end` cắt một đoạn trận để xem nhanh.
    - Không ghi đè file có sẵn nếu không có `--overwrite`.
- **`subtitles/tests/test_subs.py`:** timeline giả, kiểm tra:
  - câu bị cắt, câu dài, độ dài dòng;
  - dòng không đè nhau, không vượt quá hiệp, dời hiệp 2;
  - màu `.srt` / `.ass`;
  - nếu có ffmpeg: sidecar, mp4 có track phụ đề, mkv, một đoạn in chữ.
  - Kết quả: đạt.
- **Notebook `subtitles/notebooks/colab_subs_v8.66.ipynb`** (runtime CPU, không chạy lại model), làm phụ đề cho một output đã có trên Drive. Mặc định là v8.63 (ghép SoccerNarrate + E2E-Spot, Newcastle), thư mục `video_test/output_fuse_v8.63/fuse_offline/<trận>/`. Đổi `RUN` hoặc `RUN_DIR` để dùng output khác.
  1. Cấu hình.
  2. Drive và code. Tìm output, chép video về máy Colab, làm phụ đề, `.mkv` có màu và đoạn in chữ mẫu (`BURN_PARTS`). Chép lại vào `video/` trên Drive, không ghi đè file có sẵn nếu `OVERWRITE = False`. Không có `match_commentary.mp4` thì chỉ làm file phụ đề.
  3. Bảng câu sự kiện kèm giờ trong video, lọc được theo chữ (`KEY`).
  4. Tùy chọn: in chữ vào hình cho cả trận.
  - Test trên PC với Drive giả (bản ghép 7 phút của v8.63, có và không có video): cell 1–3 chạy hết, file ra đúng chỗ.
- **Kết quả Newcastle (`output_v8.47`):**
  - 963 câu thành 1365 dòng phụ đề (hiệp 1: 643, hiệp 2: 722);
  - 199 câu sự kiện, 294 câu nền, 470 câu NO, 108 câu bị cắt;
  - dòng dài nhất 42 ký tự.
  - Bàn thắng 41:45: "Goal!" hiện lúc 41:51, "The goal! Papier scores…" lúc 41:54, đúng lúc nghe thấy.
- **Lệnh:** `python -m subtitles.make_subs --audio_timeline "<out>/video/audio_timeline.json" --video "<out>/video/match_commentary.mp4" --sidecar --mkv`

## v8.65 (2026-12-29)
**Thư mục mới `quantization/`: SoccerNarrate-7B FP8, giữ nguyên weight của tác giả, test hiệp 1 Newcastle Utd 2-2 Chelsea trên Colab L4.**
- **Không đổi:** code cũ (`pipeline/`, `yes_flow/`, `yes_spot/`, `no_flow_local/`) và code SoccerNarrate.

- **`quantization/fp8.py`:** lượng tử hóa sau khi code của họ nạp model bf16, không train lại, không cần dữ liệu hiệu chỉnh.
  - 196 lớp Linear của 28 lớp decoder phần ngôn ngữ (q, k, v, o, gate, up, down) chuyển sang `float8_e4m3fn`.
  - W8A8: activation lượng tử hóa mỗi lần gọi, nhân ma trận FP8 bằng `torch._scaled_mm`.
  - Giữ bf16: bộ mã hóa hình ảnh, `lm_head`, embedding, lớp có kích thước không chia hết cho 16. Tùy chọn `--fp8_scope llm_vision` và `--fp8_lm_head` để lượng tử hóa cả các lớp này.
  - Hai cách làm:
    - torchao (`Float8DynamicActivationFloat8WeightConfig`);
    - lớp `FP8Linear` của mình (native).
  - `auto`: tự kiểm tra trên GPU rồi chọn torchao hoặc native, scale theo hàng hoặc cả ma trận. Không có GPU FP8 (compute capability < 8.9) thì dừng, báo lý do.
- **`quantization/profiler.py`:** đo 1 s video tốn bao nhiêu ms ở mỗi phần: đọc ảnh, processor, bộ mã hóa hình ảnh, prefill, decode (ms/token), phần còn lại của `generate`. Số liệu lấy từ bộ đếm sẵn có của SoccerNarrate (`time_test=True`, cùng đầu ra) và hook có đồng bộ CUDA.
- **`quantization/run_sn_fp8.py`:** `pipeline.yes_run` không đổi, chỉ thay lớp backend.
  - Giữ nguyên: cùng giải mã, prompt, seed mỗi hiệp, chạy tiếp khi mất kết nối.
  - Ghi thêm `quant.json`, `profile.json`. `timing.json` ghi GPU kèm chế độ, ví dụ `NVIDIA L4 (fp8 w8a8 torchao row)`.
  - `--fp8 off` chạy bf16 với cùng bộ đo.
- **`quantization/compare.py`:** chấm nhiều bản trên cùng hiệp và cùng đoạn video bằng `pipeline/check_yes.py` (Labels-v2, cửa sổ −10/+20 s).
  - Chỉ số: recall (cả @5 s, @10 s), recall theo loại, precision, câu goal đúng / bịa, độ trễ p50/p90, câu lặp nguyên văn, câu nền sai / nghi.
  - Tốc độ: lấy từ `Infer Time` trong `.vtt` (cùng đoạn cho mọi bản) và từ `timing.json`. Kèm thời gian theo phần và bộ nhớ.
  - Ra `.md` và `.json`. Chỉ bước này đọc nhãn.
- **Notebook `quantization/notebooks/colab_fp8_newcastle_v8.65.ipynb`** (L4), 7 cell:
  1. cấu hình;
  2. Drive, kiểm GPU có FP8, chép video hiệp 1 (không chép nhãn);
  3. môi trường SoccerNarrate + `torchao==0.11.0` (không cài được thì dùng native), tải weight;
  4. thử nhanh FP8 60 s: in chế độ, bộ nhớ, thời gian theo phần, chữ của model; dừng nếu chữ trông hỏng;
  5. FP8 cả hiệp 1, ghi thẳng lên Drive;
  6. (tùy chọn) bf16 trên L4, 10 phút đầu, để so tốc độ cùng GPU;
  7. chấm: FP8 L4 với bf16 L40S (v8.47) cả hiệp, và cả ba bản trên 10 phút đầu → `video_test/output_quant_v8.65/SO_SANH_FP8_h1_*.md`.
- **Đã test trên PC** (`python -m quantization.tests.test_quant`; CPU, torch 2.14, FP8 giả lập):
  - `FP8Linear` sai số tương đối 2,5–3,7% so với bf16 (theo hàng / cả ma trận, W8A8 / W8, có bias, số token không chia hết cho 16).
  - Model thu nhỏ cùng tên lớp Qwen2.5-VL: chỉ 14 lớp decoder bị lượng tử hóa; vision, `lm_head`, lớp kích thước lẻ giữ nguyên; đầu ra lệch 3%.
  - Profiler đếm đúng số lần gọi vision / prefill / decode.
  - `run_sn_fp8` chạy hết qua `yes_run` với backend giả: `quant.json`, `profile.json`, `timing.json` đúng; chạy lại thì báo hiệp đã xong; `--fp8 off` chạy được.
  - **Chạy tiếp sau khi mất kết nối:** backend giả dừng ở giây 45 của 80; chạy lại cùng lệnh thì tiếp từ 00:45, lấy các từ cuối làm "previous text", ra một `.vtt` đủ 80 giây, `timing.json` ghi `resumed_at [45]`. `timing.json` (code cũ `yes_run`) chỉ ghi đoạn chạy xong; tốc độ trong bảng so sánh lấy từ `Infer Time` từng giây của `.vtt`, nên vẫn đủ cả hiệp.
  - Notebook: máy ảo mới thì cell 5 và 6 dừng, báo chạy cell 3 trước (môi trường SoccerNarrate và weight nằm trong `/content`, bị xoá khi đổi máy).
  - `compare` chạy trên `.vtt` v8.47 hiệp 1 thật với nhãn Newcastle.
  - Mọi cell notebook parse được.
  - **Chưa chạy trên GPU thật.** Đường `torch._scaled_mm` và torchao chỉ được kiểm tra trên Colab: cell 4 tự kiểm tra trước khi chạy.

## v8.64 (2026-12-28)
**Notebook ghép SoccerNarrate + E2E-Spot offline chạy được trận Brazil 1-2 Norway (World Cup 2026).** Code chạy (`yes_spot/fuse.py`, `run_fused.py`, `live_multi.py`, luồng NO Qwen3-4B + Qwen3-TTS Ryan) **không đổi**, vẫn ghi `spot-v8.63` / `local-v8.58`.

- **Notebook `yes_spot/notebooks/colab_fuse_v8.64.ipynb`** (thay `colab_fuse_newcastle_v8.63.ipynb`), dùng cho mọi trận test; `GAME` mặc định `2026-07-05 - Brazil 1 - 2 Norway`, đổi sang Newcastle thì chạy như v8.63.
  - Cell 2: tìm video `<trận>/1_720p.mkv` hoặc `.mp4` ở mọi thư mục dưới `video_test/` (Brazil–Norway: `fifa_world-cup/2026/<trận>/`); chữ SoccerNarrate có sẵn thêm `output/yes_v8.37/<trận>/` (bản chạy tuần 6–7).
  - **Đáp án để chấm:** `Labels-v2.json` nếu có (trận SoccerNet), không thì timeline FIFA `metadata/<trận>/raw/timeline.json`. Bản metadata chép cho pipeline **bỏ `raw/` và `all_metadata.csv`** (dữ liệu sau trận, pipeline không đọc); cell 2 dừng nếu `raw/timeline.json` lọt vào. `events.csv` / `goals.csv` vẫn được chép như trận Newcastle: chỉ bộ kiểm lộ kết quả của luồng NO đọc, không dùng để viết câu.
  - Cell 6: trận SoccerNet như v8.63 (`eval_half` + `compare_fused`). Trận FIFA: `eval_half --no_score` (tốc độ) + `evaluation.compare_versions` (cùng bộ chấm, cùng độ lệch video `1=12,2=0` như tuần 7) → `KET_QUA_GHEP_v8.64.md`, có cột "SoccerNarrate (.vtt, chưa lọc)" để đối chiếu. FIFA ghi đủ bàn thắng, penalty, thẻ, thay người, giao bóng; phạt góc / sút / việt vị / phạm lỗi chỉ một phần (câu không có trong FIFA là CHECK, không tính sai); không có ném biên, bóng ra ngoài.
  - Drive: `video_test/output_fuse_v8.64/`.
- **Đã test trên PC** (CPU, 5 phút đầu hiệp 1 Brazil–Norway):
  - E2E-Spot offline weight thật: video 30 fps → 2,0 ảnh/giây (stride 15, như script tác giả), 12 đoạn, 10,5 s/đoạn; 9 sự kiện (Kick-off 0 s, 3 bóng ra ngoài, 2 ném biên, sút trúng đích 157 s, **Goal 157,5 s điểm 0,78**, đá phạt gián tiếp 204,5 s).
  - Ghép với chữ SoccerNarrate v8.37, LLM giả, giọng giả, metadata đã bỏ `raw/`: chạy đến DONE; 8 câu sự kiện. SoccerNarrate cũng nói bàn thắng ở đó, nên bản ghép xác nhận và đọc "It's in the back of the net!" (161 s). **Theo FIFA, lúc đó (giây trận 154 + 12) là việt vị của Sørloth**: nhiều khả năng bàn bị từ chối. Bản ghép hiện không phân biệt được, cần xem trên cả trận.
  - `compare_versions` (timeline FIFA) và `eval_half --no_score` chạy được trên kết quả; số của bài test 5 phút không phải kết quả.
  - Cell 1–2 chạy giả lập với Drive giả: tìm đúng video, metadata, `.vtt`; đáp án = `fifa`; metadata của pipeline không có `raw/`. Mọi cell code parse được.

## v8.63 (2026-12-24)
**Notebook Colab chỉ chạy bản ghép SoccerNarrate + E2E-Spot offline.** Kết quả chạy riêng SoccerNarrate (v8.47) và chạy riêng E2E-Spot (v8.61) đã có, nên bỏ các cấu hình so sánh của v8.62. Code ghép (`fuse.py`, `run_fused.py`, `live_multi.py`, `compare_fused.py`) và luồng NO (Qwen3-4B + Qwen3-TTS) không đổi.

- **Notebook `yes_spot/notebooks/colab_fuse_newcastle_v8.63.ipynb`** (thay `colab_fuse_newcastle_v8.62.ipynb`), 7 cell:
  1. cấu hình (`SPOT_MODE = "offline"`, cấu hình duy nhất `fuse_offline`);
  2. Drive, code, video, metadata, chữ SoccerNarrate đã chạy (`output_v8.47/yes/<trận>/*.vtt`); không chép nhãn;
  3. SoccerNarrate chạy lại, chỉ khi thiếu `.vtt`;
  4. E2E-Spot offline cả 2 hiệp (`live_multi --lookaheads --offline`); điểm offline v8.61 trên Drive được dùng lại; in số sự kiện theo nhãn;
  5. ghép: Qwen3-4B viết câu NO → YES = SoccerNarrate + E2E-Spot → Qwen3-TTS → video (`run_local.sh`, `FILL_MODULE=yes_spot.run_fused`);
  6. chấm với nhãn (`eval_half` + `compare_fused` một cấu hình → `KET_QUA_GHEP_v8.63.md`; cột "SoccerNarrate (.vtt, chưa lọc)" vẫn có trong bảng để đối chiếu);
  7. chép kết quả lên Drive (`video_test/output_fuse_v8.63/`).
- GPU: mặc định **L4** (đã chạy ở v8.55/v8.56). Trên GPU không có bf16 (T4), cell 5 tự thêm `--dtype half` cho vLLM; Qwen3-TTS tự chạy fp16. T4 chưa thử.
- Bỏ: chấm riêng E2E-Spot (cell 5 cũ), các cấu hình giọng giả `A_sn_only`, `B_offline`, `D_spot_only_offline` (cell 7 cũ).
- **Test trên PC:** các cell parse được; `compare_fused` với một cấu hình duy nhất chạy được (bản thử 5 phút của v8.62).

## v8.62 (2026-12-24)
**Luồng YES = SoccerNarrate + E2E-Spot, ghép bằng luật (không LLM). Luồng NO (Qwen3-4B-Instruct-2507) và giọng (Qwen3-TTS) giữ nguyên.** Test cả trận Newcastle Utd 2-2 Chelsea trên Colab GPU, **bước 1: E2E-Spot OFFLINE như paper** (weight công bố); bản live để cải tiến sau.

- **Vì sao offline trước:** số công bố của E2E-Spot (ECCV 2022) là offline: đoạn 100 ảnh chồng 50%, lọc trùng trên cả hiệp, mỗi ảnh được chấm với ~24 s hình sau nó; phần thời gian là GRU hai chiều, được train với ngữ cảnh hai bên. Chạy live (ảnh cần chấm ở cuối đoạn) là cách dùng ngoài điều kiện train: v8.61 live (0, 1) chỉ đạt recall 24,6% (offline 77,2%). Bước 1 kiểm tra cách ghép với model dùng đúng như paper; kết quả dùng được cho video đã quay xong, không phải live.

- **Vì sao:** SoccerNarrate không bắt sự kiện, chỉ sinh chữ; sự kiện được dò bằng từ khoá trên chữ. Kết quả cả trận (v8.47): recall 22,7%, precision 34,5%, 15 bàn thắng bịa. E2E-Spot được train để bắt sự kiện (17 nhãn Labels-v2) nhưng không có chữ, không có tên cầu thủ. Ghép lại: E2E-Spot quyết định *sự kiện gì, lúc nào*; SoccerNarrate cho *câu để đọc*.
- **`yes_spot/live_multi.py` (mới):** E2E-Spot live với nhiều độ trễ L trong **một lượt**. Mỗi đoạn 100 ảnh kết thúc ở ảnh f cho điểm của ảnh f − L với mọi L; kết quả giống hệt `spot.infer(lookahead=L, live_step=1)` (đã kiểm bằng test). Chế độ offline (`--offline`, như paper) là chế độ chính của bước 1; `--lookaheads` không kèm số = chỉ chạy offline. Ghi `spot_events_h<hiệp>_<chế độ>.json` (t, t_said, nhãn, điểm), không đọc nhãn của trận. Điểm có sẵn của v8.61 được dùng lại.
- **`yes_spot/fuse.py` (mới), luật ghép, chạy live** (chỉ dùng những gì đã biết tại mỗi giây):
  1. E2E-Spot báo sự kiện nhóm g → dùng câu SoccerNarrate cùng nhóm có `event_t` trong [t − 5, t + 15] s, nếu câu đó đến kịp trong thời gian chờ (P2: 6 s, P3: 4 s). Không kịp thì đọc **câu mẫu** của nhãn (2–3 câu tiếng Anh cho mỗi nhãn, đọc xoay vòng, không có tên đội). P1 (bàn thắng, penalty, thẻ đỏ): hô ngay "Goal!" + câu mẫu; câu SoccerNarrate đến sau vẫn được đọc để nêu tên, không hô lại.
  2. Bàn thắng / penalty / thẻ đỏ / thẻ vàng của SoccerNarrate chỉ được đọc là sự kiện khi E2E-Spot xác nhận cùng nhóm (trong [event_t − 15, event_t + 5] s, biết trước `arrive` + 4 s). Không được xác nhận thì bỏ nhóm đó; câu không còn nhóm nào trở thành câu nền, `fill_check` REPLACE và luồng NO nói thay.
  3. Sút, phạt góc, phạm lỗi... của SoccerNarrate giữ nguyên (SoccerNarrate bắt các nhóm này tốt hơn E2E-Spot live).
  4. Không nói một sự kiện hai lần (cùng nhóm trong 10 s; câu SoccerNarrate đến sau câu mẫu của nó).
  5. Ném biên, bóng ra ngoài, phá bóng của E2E-Spot (P4) không đọc (`--voice_p4` để bật).
  - Các chế độ: `fuse` (mặc định), `spot_only` (chỉ câu mẫu của E2E-Spot), `sn_only` (như v8.58).
  - Câu mẫu không chiếm giây nào của `.vtt`, nên không làm mất câu nền của SoccerNarrate.
- **`yes_spot/run_fused.py` (mới):** chạy `no_flow_local/run_fill_local.py` không đổi, chỉ bọc `event_lines.build` (sau bộ sửa v8.56 `event_fix`). Ghi thêm `FUSE.md`, `fuse_report.json`, `yes/fuse_decisions.json`. Dừng nếu file sự kiện có cột lấy từ nhãn.
- **`yes_spot/compare_fused.py` (mới):** bảng so sánh các cấu hình theo phần nghe được: tổng, theo nhóm sự kiện (recall / precision), độ trễ theo nhóm, và việc bộ ghép đã làm. Nhãn chỉ đọc ở bước này.
- **`no_flow_local/run_local.sh`:** thêm biến `FILL_MODULE` (mặc định vẫn là `no_flow_local.run_fill_local`). Code luồng NO và giọng đọc không đổi; `no_flow_local` VERSION giữ `local-v8.58`, nên kho câu NO của các lần chạy trước vẫn dùng lại được nếu cùng tham số.
- **Notebook `yes_spot/notebooks/colab_fuse_newcastle_v8.62.ipynb`:**
  - E2E-Spot **offline** cả trận (`MAIN_MODE = "offline"`; điểm offline của v8.61 trên Drive được dùng lại);
  - cấu hình chính `B_offline_real`: Qwen3-4B viết câu NO → ghép YES → Qwen3-TTS → video;
  - các cấu hình `A_sn_only`, `B_offline`, `D_spot_only_offline` chạy với giọng giả (2,1 từ/giây), cùng kho câu NO;
  - chấm tất cả bằng `no_flow_local.eval_half` + `compare_fused` → `SO_SANH_KET_HOP_v8.62.md`;
  - bản live để sau: `LOOKAHEADS = [8]` (hoặc nhiều số) chạy thêm E2E-Spot live và cấu hình `B_live<L>`, `MAIN_MODE = "live8s1"` đổi cấu hình chính. `live_multi --lookaheads` (không số) = chỉ offline.
- **Đã kiểm tra trên PC** (`python -m yes_spot.tests.test_fuse`, không GPU):
  - `live_multi` cho cùng điểm và cùng thời điểm quyết định với `spot.infer` cho L = 0, 3, 6 (model giả);
  - 9 tình huống luật ghép trên câu và sự kiện viết tay;
  - cả chuỗi 5 phút đầu hiệp 1 (chữ SoccerNarrate v8.47, LLM giả, giọng giả, **sự kiện E2E-Spot bịa ở các mốc cố định**, chỉ để kiểm tra đường chạy): chạy đến DONE; cả hai cấu hình dùng cùng một kho câu NO; `eval_half` và `compare_fused` chạy được. Số liệu của bài test này không phải kết quả.
  - Lệnh kiểu cell 7 (dùng lại kho câu NO, không có server LLM, giọng giả, `spot_only`) chạy đến DONE và không viết lại kho câu.
  - E2E-Spot offline với **weight thật** trên CPU, 2 phút đầu hiệp 1 (ảnh có sẵn của v8.59): `live_multi --lookaheads --offline` cho đúng 2 sự kiện như v8.59 (Kick-off 0,0 s điểm 0,567; Foul 69,6 s điểm 0,878). Ghép với chữ SoccerNarrate 5 phút đầu: 2 câu mẫu (Kick-off, Foul); 2 câu SoccerNarrate không được xác nhận nên không đọc như sự kiện ("That was a great goal from Ayoze" ở giây 60; một câu nhắc penalty ở giây 384).
- **Chưa có:** kết quả cả trận (E2E-Spot cả trận và Qwen3-TTS cần GPU: Colab). Bản live của E2E-Spot (chờ L khung) chưa đo, để bước sau.

## v8.61 (2026-12-23)
**`yes_spot/run_match.py` (mới): E2E-Spot trên CẢ TRẬN, so với nhãn Labels-v2 của trận theo từng loại, chạy cả 2 chế độ offline và live.**

- **Yêu cầu:**
  - không chia sự kiện chính / hiếm: so từng loại nhãn của trận (17 loại Labels-v2);
  - hai chế độ: offline (như paper, nhìn trước: mức trần) và live `(0, 1)` (không nhìn trước).

  Chạy trên **toàn bộ video 2 hiệp**, không giới hạn số phút. Cả trận Newcastle 2-2 Chelsea có 268 nhãn Labels-v2 (hiệp 1: 137, hiệp 2: 131), trong đó 4 bàn thắng, 3 thẻ vàng, 6 lần thay người, 4 việt vị.
- **Chấm theo đúng tên nhãn:** "Shots on target" phải được báo là "Shots on target".
  - Nhãn ở giây v bắt được nếu model báo cùng loại trong [v − 10 s, v + 20 s]; thêm cột ±5 s.
  - Một lần báo ở giây s là đúng nếu có nhãn cùng loại trong [s − 20 s, s + 10 s].
  - Chế độ live chấm theo lúc báo. Mỗi hiệp chạy như `run_test.py`: tách ảnh → điểm số (lưu cache) → sự kiện.
- **Báo cáo** `KET_QUA_TRAN_<chế độ>.md`:
  1. theo từng loại nhãn;
  2. theo hiệp, kèm độ trễ;
  3. so với SoccerNarrate theo nhóm loại (nếu có `--sn_check`; SoccerNarrate sinh chữ nên chỉ chấm được theo nhóm);
  4. tốc độ.

  Đầu báo cáo có dòng "Đã chạy": số phút video và số nhãn đã dùng / tổng số nhãn của mỗi hiệp. Dòng này ghi **CẢ TRẬN**, hoặc **CHƯA ĐỦ TRẬN** nếu video ngắn hơn nhãn.

  Kèm `nhan_<chế độ>.csv` (từng nhãn: bắt được không, báo lúc nào, trễ bao nhiêu) và `du_doan_<chế độ>.csv` (từng sự kiện model báo: đúng hay không).
- **Notebook mới** `yes_spot/notebooks/colab_spot_match_newcastle_v8.61.ipynb`:
  - `MODES = ["offline", (0, 1)]`;
  - cell 3 (tuỳ chọn) chấm SoccerNarrate bằng `pipeline/check_yes.py` trên file `.vtt` đủ 2 hiệp tìm thấy trên Drive (ưu tiên `output_v8.47/yes/<trận>`; nếu không có thì hướng dẫn upload từ PC).

  Notebook một hiệp đổi tên sang `_v8.61`.
- **Đã test trên PC** (CPU, chỉ để kiểm code: 2 phút đầu mỗi hiệp; báo cáo ghi đúng là CHƯA ĐỦ TRẬN): chạy trọn đường; bảng theo nhãn, theo hiệp, theo nhóm và 2 file csv đúng; phần SoccerNarrate cắt cùng đoạn.

## v8.60 (2026-12-23)
**`yes_spot/`: đo spotter khi chạy live mà KHÔNG nhìn trước.** Kết quả v8.59 (Colab GPU, hiệp 1 Newcastle) **chưa hợp lệ cho live**.

- **Kết quả v8.59** (để so sánh về sau):
  - offline: recall 81,0 % (sự kiện chính 71,4 %), precision 99,1 %;
  - "live 4": recall 74,5 %, precision 95,2 %;
  - SoccerNarrate: 19,9 % / 33,8 %;
  - GPU: model 50 s cho cả hiệp.
- **Vì sao chưa hợp lệ:**
  1. Offline nhìn trước tới ~24 s.
  2. Bản "live" chấm mỗi ảnh bằng đoạn kéo dài 2-7 s sau nó, nhưng lại ghi sự kiện ở **lúc xảy ra**.
  3. NMS chọn đỉnh cao nhất trên cả hiệp: một đỉnh đến sau có thể bỏ một đỉnh trước, tức là dùng điểm của tương lai.
- **Sửa** (`spot.py`, `run_test.py`):
  - `infer` trả thêm `decide`: ảnh cuối cùng mà điểm của mỗi ảnh đã dùng, tức lúc sớm nhất hệ thống live biết điểm đó. Chạy theo lô (8 đoạn mỗi lần trên GPU).
  - `--lookahead 0 --live_step 1`: mỗi ảnh được chấm bằng đoạn 100 ảnh kết thúc ở chính nó.
  - `events_online`: đọc điểm theo thứ tự `decide`. Mỗi loại sự kiện được nói ở lần đầu vượt ngưỡng, sau đó loại đó im 10 s. Không bao giờ rút lại.
  - Recall, precision, ±5 s và cách B đều tính theo **lúc nói** (`t_said`). Thêm độ trễ từ lúc xảy ra tới lúc nói (p50 / p90).
  - Offline giữ lại làm mức trần, ghi rõ "NHÌN TRƯỚC, chỉ tham khảo".
- **Test trên PC:**
  - model giả (điểm của mỗi ảnh = ảnh cuối của đoạn): với `lookahead 0, step 1`, mỗi ảnh dùng 0 ảnh sau nó và `decide` = chính ảnh đó;
  - với `step` / `lookahead` lớn hơn, quyết định không bao giờ đến trước các ảnh đã dùng;
  - `events_online` nói ở ảnh đầu tiên vượt ngưỡng (không đợi đỉnh cao hơn đến sau);
  - chạy trọn đường trên 2 phút video thật.
- **Notebook** `colab_spot_newcastle_v8.60.ipynb`:
  - cell 3 offline (tham khảo);
  - cell 4 chạy `LIVE_RUNS = [(0, 1), (4, 1)]`. Cấu hình (4, 1) đợi ~2 s rồi mới quyết định: chậm hơn nhưng vẫn chỉ dùng ảnh đã tới.

## v8.59 (2026-12-23)
**`yes_spot/` (mới): thêm model bắt sự kiện E2E-Spot cho luồng YES. Mới đo, chưa ghép vào pipeline.** Code chạy YES / NO / giọng không đổi; notebook `no_flow_local` giữ `_v8.58`.

- **Vì sao:** SoccerNarrate bắt sự kiện kém trên Labels-v2.
  - Hiệp 1 Newcastle v8.56: recall 19,9 %, precision 33,8 %.
  - Cả trận (`.vtt` v8.47): 23 %, precision 34,5 %; câu "goal" đúng 3/18.
  - SoccerNarrate là model sinh lời bình, không phải bộ phát hiện sự kiện. Nó gần như không nói ném biên / bóng ra ngoài (137/264 nhãn cả trận) và hay hô nhầm bàn thắng / phạt đền / thẻ.
  - Brazil – Norway trông tốt hơn (47,5 %) chỉ vì đáp án FIFA ít loại hơn. So cùng các loại sự kiện: Newcastle 61 %, Brazil – Norway 49 %.
- **Chọn model:** E2E-Spot (ECCV 2022, BSD-3), checkpoint `soccer_rny008gsm_gru_rgb`: SoccerNet-v2, 17 loại Labels-v2, **chỉ học tập train**.
  - Trận Newcastle thuộc tập **test** của SoccerNet-v2 (kiểm bằng `SoccerNet.utils.getListGames`).
  - `soccer_challenge_*` học cả train + valid + test → không dùng để chấm trên trận test (lộ đáp án). Bản này có thể dùng cho trận mới thật.
  - Đã xem và loại:
    - T-DEED: có config 17 loại nhưng không rõ tập huấn luyện, paper không có kết quả SoccerNet-v2;
    - OSL-ActionSpotting, sn-spotting: không có checkpoint;
    - E2E-Spot-MBS: chỉ Ball Action Spotting, không có weight.
  - SoccerNarrate-7B cũng chưa học trận Newcastle: trận có trong `snarr_eval_45.txt`, không có trong `snarr_train.txt`.
- **Code:**
  - `frames.py`: tách ảnh như script của tác giả.
  - `spot.py`: nạp model (code tác giả ở `../third_party/spot`, không sửa; hai chỗ chỉnh khi chạy: GSM bỏ `torch.cuda.FloatTensor`, không tải weight ImageNet; cần `timm==0.6.13`), chạy offline như `test_e2e.py` hoặc live (`--lookahead`), NMS theo loại.
  - `run_test.py`: chấm theo Labels-v2 (cửa sổ [-10, +20] s như bộ chấm YES, và ±5 s), bảng ngưỡng để tham khảo. Ngưỡng 0.5 chọn trước, không chỉnh theo trận test.
  - **Cách B** (đã chốt): sự kiện chính luôn nói; ném biên / bóng ra ngoài / phá bóng chỉ nói khi giọng YES đang im (theo `audio_timeline.json` của một lần chạy); sự kiện cách nhau ≤ 4 s gộp 1 câu; báo số câu sự kiện mỗi phút.
  - Cột SoccerNarrate cùng hiệp lấy từ thư mục `check_yes`.
- **Notebook:** `yes_spot/notebooks/colab_spot_newcastle_v8.59.ipynb` (GPU):
  - cell 3 offline; cell 4 live (`LIVE_LOOKAHEAD = 4` ảnh ≈ 2 s);
  - so với giọng v8.56 và SoccerNarrate v8.56 nếu đã chạy cell 8 của notebook half v8.58;
  - kết quả lên Drive `output_spot_v8.59/<trận>/`.
- **Đã test trên PC** (CPU, 2 phút đầu hiệp 1):
  - checkpoint nạp khớp hoàn toàn (446 tham số, 0 thiếu / 0 thừa), 7,5 s mỗi đoạn 100 ảnh;
  - offline bắt 2/2 nhãn (phạm lỗi, giao bóng), 0 báo sai;
  - live (`--lookahead 4`) bắt 1/2.

  Chưa có kết quả cả hiệp: chạy trên Colab GPU.

## v8.58 (2026-12-22)
**Đo được lần chạy v8.56 bằng notebook, trên máy ảo mới.** Code chạy (YES, NO, giọng) không đổi.

- **Lỗi của v8.57** khi chỉ muốn đo lần chạy v8.56 đã có trên Drive:
  - cell 2 dừng với "Đã có kết quả cũ" (`RESUME = False`);
  - cell 8 gọi `/content/envs/local-main/bin/python`, môi trường chỉ có sau khi chạy cell 4;
  - báo cáo ghi phiên bản của công cụ chấm (local-v8.57) thay vì của lần chạy được chấm.
- **Notebook** (`colab_local_newcastle_half_v8.58.ipynb`, `colab_local_newcastle_v8.58.ipynb`):
  - `ONLY_EVAL = True` ở cell 1 → chạy cell 1, 2, 8. Cell 2 không chép video, không dừng vì kết quả cũ, không chép chữ `YES_FROM` vào thư mục của lần chạy. Cell 8 đọc thẳng kết quả trên Drive.
  - Cell 8 dùng Python của Colab khi chưa có môi trường của cell 4. Bộ chấm chỉ cần `numpy` (đã kiểm các import cấp module của `no_flow_local.eval_half` và `evaluation.eval_sn_match`). `BENCH_TTS` / `BENCH_LLM` vẫn cần môi trường của cell 4 và báo rõ nếu thiếu.
  - In 15 dòng cuối của bộ chấm (thay vì 3) để thấy lỗi.
- **`eval_half.py`:** `--label` mặc định là phiên bản của lần chạy: `local_report.json`, nếu không có thì `[local-v8.xx]` trong log. Không dùng `report.json`, vì nó ghi phiên bản của pipeline cũ (v8.50). Đầu báo cáo ghi cả hai: phiên bản lần chạy và phiên bản công cụ chấm.
- **Đã test trên PC:** báo cáo ghi "local-v8.56" khi log có `[local-v8.56]`; số liệu không đổi (recall 16,2 %). Các ô code của notebook qua kiểm tra cú pháp.

## v8.57 (2026-12-22)
**`no_flow_local/eval_half.py` (mới): điểm theo nhãn và tốc độ từng model của một hiệp, cả khi trận chưa chạy xong.** Code chạy (YES, NO, giọng, xếp lịch) không đổi.

- **Vì sao:** output v8.56 hiệp 1 (Colab L4) chưa có điểm và chưa có số đo tốc độ.
  - `evaluation.eval_sn_match` luôn chấm tới hết hiệp theo nhãn, nên hiệp đang chạy dở bị tính là bỏ sót sự kiện và im lặng.
  - Thời gian từng model nằm rải rác ở nhiều file log; khi clip lấy từ cache thì không đo được giọng.
- **Điểm** (`evaluation/eval_sn_match.py` không sửa, chạy trên một bản sao đã cắt):
  - `--halves`, `--duration N`: nhãn, `.vtt`, clip nghe được, kho câu NO và độ dài hiệp đều cắt ở N giây.
  - Bản nhãn đã cắt nằm trong thư mục tạm, xoá ngay sau khi chấm; không bao giờ nằm trong thư mục kết quả (được chép lên Drive).
  - Thiếu `yes/<hiệp>_events.json` / `report.json` thì dựng lại từ lịch đọc và ghi rõ trong báo cáo. Thiếu kho câu NO thì báo mục 4 không dùng được.
- **Tốc độ** (`speed.json`, bảng trong `KET_QUA.md`):
  - SoccerNarrate-7B: `timing.json` của `pipeline/yes_run.py` (giây tính / giây video, GPU, chạy tiếp từ đâu), cộng "Infer Time" từng giây trong `.vtt` (p50 / p90 / max).
  - Qwen3-4B: `local_report.json` / `no_local.log` (số câu trả lời, giây mỗi câu, thời gian bật vLLM).
  - Qwen3-TTS: `local_report.json` / `video/tts.log` / log chạy (thời gian nạp, clip mới, x thời gian thực, từ/giây đo trên clip).
  - Model không chạy trong lần đó thì đo lại trên chính các câu của hiệp: `--bench_tts N` (wav mới trong thư mục chấm, không đụng cache), `--bench_llm N` (system prompt của luồng NO + một fact mỗi yêu cầu; `--vllm_python` bật server nếu chưa có).
- **Notebook:** đổi tên sang `_v8.57`. Cell 8 mới trong `colab_local_newcastle_half_v8.57.ipynb` và `colab_local_newcastle_v8.57.ipynb`: `EVAL_DURATION`, `BENCH_TTS`, `BENCH_LLM`. Mất máy ảo thì chạy cell 1, 2, 8 (đọc kết quả trên Drive). Thư mục Drive giữ `output_local*_v8.56/` vì code chạy không đổi.
- **Đã test trên PC** với output v8.56 hiệp 1:
  - Cả hiệp: số trùng lần chấm tay (recall sự kiện nghe được 16,2 %, precision 31,9 %, câu bàn thắng đúng 1/5, khoảng lặng dài nhất 6,5 s, 83 % thời gian có lời).
  - `--duration 600`: recall 12,5 %, precision 33,3 %, khoảng lặng dài nhất 5,4 s.
  - `--no_score`, `--bench_tts` với giọng giả, `--bench_llm` với server giả (`tests/fake_llm_server.py`) đều chạy. Không còn file nhãn nào trong thư mục kết quả.
- **Chưa đo được** từ các file v8.56 đã gửi: tốc độ Qwen3-4B và thời gian cả hiệp của SoccerNarrate (thiếu `local_report.json`, `no_local.log`, `timing.json`); tốc độ Qwen3-TTS (463/463 clip lấy từ cache). Chạy cell 8 trên Colab (bật `BENCH_TTS`) để có các số này.

## v8.56 (2026-12-21)
**`no_flow_local/`: sự kiện YES phải đúng, lời NO phải đúng, NO lấp nền và khoảng trống.** Phân việc: luồng YES bình luận sự kiện, luồng NO lấp câu nền của YES (khi câu nền sai) và các khoảng im lặng.

- **Sự kiện YES** (`event_fix.py`, mới; `yes_flow/event_lines.py` không sửa). Trong 10 phút v8.55, cả hai tiếng gọi P1 người xem nghe đều sai:
  - Một câu chỉ là câu sự kiện khi từ sự kiện nói về việc đang xảy ra. Câu không phải sự kiện trở thành câu nền, được kiểm tra như mọi câu nền khác. Các trường hợp bị loại:
    - "goal" nghĩa là mục tiêu ("their goal is to win this match" → trước đây gọi "Goal!");
    - phạt đền nói chung ("many penalty shots" → trước đây gọi "Penalty!");
    - cú sút chưa xảy ra ("is going to shoot");
    - "penalty area" bị cắt ngang giữa hai giây.
  - Thử trên 25 hiệp SoccerNarrate của 13 trận khác (`outputs/modal_dl/full`): 20/40 lần gọi phạt đền là "penalty area" bị cắt đôi, đã loại. Bàn thắng 113 → 112, cú sút 216 → 213. Đã đọc từng câu bị loại: đều không phải sự kiện lúc đó.
  - Cầu thủ dự bị (theo đội hình trước trận) chưa vào sân cho tới khi nghe thấy câu thay người có tên anh ta:
    - câu nền nhắc tới anh ta → câu NO thay ("Ball recovered by Willian" ở phút 2);
    - câu sự kiện nhắc tới anh ta → tên đổi thành "the player".
- **Lời NO** (`fact_fix.py`, `no_local.py`): câu LLM viết bị loại (dùng câu template đúng) khi:
  - nói về đội kia khi fact chỉ nói một đội ("Newcastle United were founded in 1905", thật ra là Chelsea);
  - có tên riêng không có trong fact, trong prompt hay dữ liệu trước trận.

  Trên 92 câu LLM thật của v8.53 + v8.54, các kiểm tra loại 3 câu, cả 3 đều sai (Anita "plays for Chelsea" ×2, "two losses"); không loại nhầm câu nào.
  Câu "Newcastle United were founded in 1905" của v8.53 không bị bắt ở đây, vì fact cũ chỉ ghi "the club". Từ v8.55, fact có chủ ngữ ("Founded in 1905, Chelsea have…"), nên câu này bị loại (có test).
- **Khoảng lặng** (`repack.py`): lần chạy v8.55 trên Colab L4 (10 phút đầu hiệp 1) có khoảng lặng dài nhất 68,4 s; tỉ lệ có lời chỉ 58,3%.
- **Khoảng lặng: nguyên nhân:**
  - Luật của bộ xếp lịch live: trong 20 s sau một sự kiện YES P1-P3, câu NO dài tối đa 6 s.
  - Khi không câu NO nào đủ ngắn, `repack` bỏ qua cả khoảng trống tới câu YES kế tiếp. Ví dụ sau câu "Could have been a foul" (07:34), cả 60 s không có lời.
  - Bản test YES + NO trên PC (giọng giả 2,6 từ/giây, câu ngắn hơn) không gặp lỗi này.
- **Khoảng lặng: sửa:**
  - Luồng YES nói các sự kiện; luồng NO chỉ lấp phần nền giữa chúng. Câu YES giữ đúng thời điểm.
  - Câu NO được đặt vào mọi khoảng trống mà nó vừa trước câu YES kế tiếp. Vì vậy nó không bao giờ đè lên lời bình sự kiện.
  - Bỏ giới hạn "6 s trong 20 s sau sự kiện" ở bước xếp lại. Vẫn giữ 8 s không có câu NO sau tiếng gọi "Goal!" / sự kiện P1.
  - Đầu video không còn im 10 s:
    - câu chào (A1-A3 ở hiệp 1, D1 "The second half is under way" ở hiệp 2) bắt đầu 0,3 s sau đầu hiệp;
    - trước đây lịch đặt câu chào ở giây 5, rồi bị một câu FILL đọc trước đẩy sang giây 10; câu FILL đó lại bị bỏ khi xếp lại.
  - Câu FILL bị lịch cắt dở vì sự kiện ("Ayoze Perez", "Chelsea, based in Fulham, London,") được đọc trọn ở chỗ trống khác, hoặc không đọc. Không còn mẩu câu đứng một mình (v8.55: 7 câu NO nghe dở dang).
- **Đã test trên PC:**
  - Xếp lại timeline thật của lần chạy v8.55 với clip giả theo tốc độ đo được (2,25 từ/giây):
    - khoảng lặng dài nhất 59,5 s → 4,0 s;
    - tỉ lệ có lời 62% → 87%;
    - câu chào bắt đầu ở 0,3 s.
  - Với 2,0 và 2,5 từ/giây: dài nhất 5,5 s và 4,5 s. Các khoảng 3-5 s còn lại đều ngay trước một câu YES: không câu NO nào đủ ngắn.
  - `python -m no_flow_local.tests.test_local`: ALL OK, có test mới `test_event_fix`.
- `LOCAL.md` ghi số câu sự kiện bị bỏ, tên dự bị được thay, câu nền nhắc cầu thủ dự bị.
- **Giới hạn:** bắt được bao nhiêu sự kiện (recall 12,5% ở v8.55) là giới hạn của SoccerNarrate. Model gần như không nói ném biên / bóng ra ngoài (14 trên 24 sự kiện của 10 phút đầu). Bản này làm sự kiện được nói ra đúng hơn, nhưng không bắt thêm sự kiện.
- **Notebook mới `colab_local_newcastle_half_v8.56.ipynb`: video có lời bình của cả 1 hiệp** (`HALF = 1` hoặc `2`).
  - Đầu ra: `video/1_commentary.mp4`; trên Drive: `output_local_half_v8.56/`.
  - Mặc định dùng lại chữ SoccerNarrate 10 phút đầu của lần chạy v8.55 (`YES_FROM`); SoccerNarrate viết tiếp từ phút 10.
- `run_fill_local.py`:
  - chạy một hiệp thì LLM chỉ viết câu NO cho hiệp đó (`--llm_half`); hiệp kia dùng template;
  - kho câu NO chỉ được dùng lại khi làm cùng cách (`no/made_with_fill.json`). Kho của lần 10 phút, hay của lần một hiệp, được viết lại khi chạy cả hiệp hoặc cả trận.
- Notebook YES + NO (bản 10 phút và bản cả hiệp): cell 4 chép kho câu NO + clip giọng lên Drive 10 phút một lần. Máy ảo bị xoá thì `RESUME = True` chạy tiếp, không làm lại.
- Đã chạy thử cả hiệp 1 trên PC (LLM giả, giọng giả 2,25 từ/giây, chữ SoccerNarrate của v8.47):
  - 465 câu, câu đầu ở 0,3 s, câu cuối kết thúc ở 2698 s / 2700 s;
  - khoảng lặng dài nhất 7,9 s; LLM viết 385 câu cho hiệp 1, 0 câu cho hiệp 2.
- Notebook: `colab_local_newcastle_v8.56.ipynb` (10 phút), `colab_local_newcastle_half_v8.56.ipynb` (cả hiệp), `colab_local_newcastle_no_v8.56.ipynb` (chỉ NO); Drive `output_local_v8.56/`, `output_local_half_v8.56/`, `output_no_local_v8.56/`.
- **Chưa sửa:**
  - Hai tông giọng của Qwen3-TTS.
  - Tiếng thừa ("ah ah ah").

## v8.55 (2026-12-21)
**`no_flow_local/`: ít khoảng lặng hơn, lời NO đúng hơn, và chạy cả YES + NO ra video trên Colab L4.** Bản v8.54 (10 phút đầu) có khoảng nghỉ trung bình 1,65 s giữa hai câu (dài nhất 3,9 s), 4/57 câu sai sự thật. Phần tiếng thừa của Qwen3-TTS ("ah ah ah", "uh") chưa sửa trong bản này.

- **Khoảng lặng: nguyên nhân** (trong code cũ, không sửa, chỉ vá lúc chạy):
  - `script_v2.speech_len` cộng thêm 1 s cho mỗi câu, nên clip thật ngắn hơn lịch khoảng 1 s. Lịch đi trước khoảng 6 phút mỗi hiệp, `tts_v2` phải chờ hoặc giãn câu.
  - `tts_v2` cho câu sau bắt đầu ở giây chẵn kế tiếp (thêm 0-1 s mỗi lần), cộng `--spread` tới 2 s.
  - Lịch giả định 2,45 từ/giây, giọng Ryan đo được 2,08-2,17.
- **Khoảng lặng: sửa**
  - `no_local.py`: độ dài câu = 0,15 + số từ / WPS (bỏ 1 s thừa); WPS mặc định 2,1 cho cả YES và NO.
  - `tts_place.py` (mới): chạy `voice/tts_v2.py` với khoảng nghỉ làm tròn 0,05 s; `--tts_pause` 0,45 s (`TTS_PAUSE=`), `--tts_spread` 0,3 s.
  - `repack.py` (mới): sau khi có clip, câu NO được xếp lại sát nhau theo độ dài thật của clip. Câu YES, câu gọi sự kiện, câu bắt buộc giữ đúng thời điểm. Không chen câu NO ngay sau bàn thắng.
  - Chạy một đoạn (`DURATION`): lịch được làm dài thêm `--pull_extra` (YES + NO: 120 s, chỉ NO: 180 s), giọng dừng ở `DURATION`; câu NO phía sau được kéo vào, nên cuối đoạn không im.
  - `max_quiet` 3 s, `gap_after_yes` 0,6 s, `max_gap` 2,5 s (bản cũ: 8 s, 1 s, 15 s).
- **Độ chính xác của lời NO** (`fact_fix.py`, mới):
  - Sửa cách nói sai trong dữ liệu: "These two sides have met 5 times" → "In their last 5 meetings", bỏ "(1)", "with International" → "with his national team".
  - Câu mở đầu thiếu chủ ngữ ("Throughout its history…") được thêm chủ ngữ; không thêm được thì không nói.
  - Câu LLM bị loại khi gán cầu thủ sang đội khác (vd Anita "represents Chelsea") hoặc có số liệu không có trong fact (vd "two losses in 2015").
  - Không nói lại cùng một số liệu (khán giả, bảng xếp hạng) đã có trong câu mở đầu.
- **YES + NO ra video** (`notebooks/colab_local_newcastle_v8.55.ipynb`, Colab L4):
  - SoccerNarrate viết chữ (YES) → Qwen3-4B viết câu NO → Qwen3-TTS đọc cả hai → ghép vào video 720p.
  - Mặc định thử 10 phút đầu hiệp 1 (`video/1_demo.mp4`); cả trận: `HALVES = [1, 2]`, `DURATION = 0` (`match_commentary.mp4`).
  - `YES_FROM`: dùng lại `.vtt` SoccerNarrate có sẵn. Kết quả trên Drive: `video_test/output_local_v8.55/`.
  - Khi chạy một đoạn, LLM chỉ viết câu NO của phần được đọc (trước đây viết cả trận).
- Notebook chỉ NO: `colab_local_newcastle_no_v8.55.ipynb`, có `TTS_PAUSE`, Drive `output_no_local_v8.55/`.
- `LOCAL.md`: ghi đúng tốc độ lịch của kho câu NO và số câu được xếp lại.
- **Đã test trên PC:**
  - Giả lập xếp clip với tốc độ thật đo từ 53 clip của v8.54, cả trận: nghỉ trung bình 0,50 s giữa hai câu (v8.54: 1,75 s), 0 câu trễ quá 5 s; 834 câu, 808 fact khác nhau, mỗi fact nhiều nhất 2 lần.
  - Template cả trận: khoảng lặng dài nhất 2,6 s (hiệp 1) / 2,8 s (hiệp 2).
  - Kiểm tra mới trên 113 câu LLM thật của v8.53 + v8.54: loại đúng 2 câu sai (Anita / Chelsea, "two losses"), không loại nhầm câu nào.
  - `python -m no_flow_local.tests.test_local`: ALL OK.
  - YES + NO giả lập 5 phút: câu cuối kết thúc ở 295 s / 300 s.
  - Còn khoảng nghỉ 3-5 s trước một số câu YES (câu YES phải đúng thời điểm) và 10 s đầu video (câu chào ở giây 10).

## v8.54 (2026-12-21)
**`no_flow_local/`: luồng NO bớt lặp câu, vẫn không có khoảng lặng.** Lần chạy 10 phút (v8.53) cho thấy cả trận có 623 câu nhưng chỉ 370 fact khác nhau. Câu "The 2015–16 Premier League is the 24th season…" và "We're at St. James' Park…" mỗi câu bị đọc 10 lần.

- **Nguyên nhân** (nằm trong `commentary/script_v2.py` `Filler`, file này không sửa):
  - Các chủ đề được nói lần lượt, đều nhau. Chủ đề nhỏ hết fact rất nhanh (sân 3, giải 5, đội 8), rồi cứ sau `--fill_reuse` 600 s (10 phút) lại quay về câu cũ. Trong khi đó hơn 300 fact sự nghiệp / danh hiệu chưa từng được nói.
  - Thời gian tính bằng `half * 10000 + second`, nên sang hiệp 2 mọi fact của hiệp 1 đều được coi là đã nói từ rất lâu.
- **`no_flow_local/fill_rotation.py`** (mới): `LocalFiller` thay `script_v2.Filler`, chỉ trong tiến trình chạy local.
  - Đổi mốc thời gian của hiệp 1 sang đồng hồ hiệp 2, nên thời gian chờ đếm theo phút thật của trận.
  - Khi cách chọn cũ không ra câu, lấy một fact chưa từng nói, kể cả thuộc chủ đề vừa nói. Không có khoảng lặng, không lặp, chừng nào còn fact mới.
  - Chỉ khi mọi fact đã được nói mới cho fact nói lâu nhất quay lại.
  - `no_local.py` dùng nó mặc định; `--old_filler` (`OLD_FILLER=1`) quay về cách chọn cũ để so sánh.
- **`run_fill_local.py`** (dùng chung cho chạy chỉ NO và chạy YES + NO):
  - `--no_fill_reuse` mặc định 5400 s (`NO_REUSE=`): một fact chỉ được nói lại sau 90 phút trận.
  - `--no_wps` mặc định 2,2 (giọng Ryan đo được 2,17; trước là 2,6, nên câu quá dài, bị đọc nhanh và trễ tới 10 s). `WPS=` vẫn ghi đè được.
- `run_no_local.py`: viết lại lời khi đổi `NO_REUSE` / WPS / cách chọn fact / phiên bản (`no/made_with.json`).
- **Notebook** đổi tên theo phiên bản:
  - chỉ luồng NO: `colab_local_newcastle_no_v8.54.ipynb`, có thêm `NO_REUSE`, thư mục Drive `output_no_local_v8.54/`, và **cell 6 nghe thử giọng** Ryan / Aiden với 3 kiểu đọc;
  - YES + NO: `colab_local_newcastle_v8.54.ipynb`.
- **Đã test trên PC** (cả trận Newcastle–Chelsea, chế độ template, không LLM):

  | | Cũ (v8.53) | Mới (v8.54) |
  |---|---|---|
  | Số câu NO | 623 | 720 |
  | Fact khác nhau | 370 | 706 |
  | Fact nói hơn 1 lần | 92 | 14 (lần 2 đều sau phút 91) |
  | Một câu nói nhiều nhất | 10 lần | 2 lần |
  | Khoảng lặng dài nhất | 10,7 s | 3,1 s |

  Test mới `test_fill_repeats` và mọi test cũ của `no_flow_local.tests.test_local` đều qua.
- **Còn lại:**
  - Sau khoảng phút 15, phần lớn câu (khoảng 80%) là sự nghiệp / danh hiệu cầu thủ, vì dữ liệu crawl chủ yếu có loại fact này. LLM sẽ viết lại cho tự nhiên hơn template, nhưng chủ đề vẫn ít đa dạng.
  - Các lỗi dữ liệu đã thấy ở v8.53 chưa sửa trong bản này: "with International", "(1)", "met 5 times", câu lead không có chủ ngữ.

## v8.53 (2026-12-21)
**`no_flow_local/`: sửa lỗi notebook Colab dừng ở cell 2 với `AssertionError: Không có .../video_test/metadata/<trận>/lineups.csv`.** Nguyên nhân: metadata trận Newcastle–Chelsea có trên PC nhưng chưa có trên Drive (trước đây trận này chạy trên RunPod, dữ liệu được chép bằng `scp`).

- **Hai notebook** (đổi tên theo phiên bản):
  - chỉ luồng NO: `colab_local_newcastle_no_v8.53.ipynb`;
  - YES + NO: `colab_local_newcastle_v8.53.ipynb`.
- Cell 2 tự tìm metadata trên Drive: `soccer_project/video_test/metadata/`, `soccer_project/metadata/`, `MyDrive/*/soccer_project/...`. Không thấy thì in các chỗ đã tìm, liệt kê những gì đang có, và báo cần upload thư mục nào (2,2 MB) vào đâu.
- Video cũng được tìm trong `video_test/` thay vì một đường dẫn cố định.
- **Notebook chỉ luồng NO mặc định `VIDEO = 0`**: không cần upload video (~1,8 GB), chỉ làm âm thanh.
- `run_no_local.py`: khi không có video, độ dài 2 hiệp lấy từ `metadata/<trận>/half_lengths.txt` (Newcastle: 2700, 3161 s), thay vì 46 phút.
- Thư mục kết quả trên Drive của notebook NO: `video_test/output_no_local_v8.53/`.
- Đã test trên PC: không có video thì độ dài hiệp lấy đúng từ `half_lengths.txt`; mọi test của `no_flow_local.tests.test_local` vẫn qua.

## v8.52 (2026-12-21)
**`no_flow_local/`: chạy riêng luồng NO local để test trước, rồi mới chạy cả YES + NO.** Không SoccerNarrate, không `.vtt`, không nhãn, không key.

- **`no_flow_local/run_no_local.py`:**
  - Qwen3-4B-Instruct-2507 (vLLM) viết lời NO từ dữ liệu trước giờ bóng lăn. Kho câu giống hệt kho mà lần chạy YES + NO dùng (`no_flow_v2 --live --continuous --no_events`).
  - Qwen3-TTS đọc lời; `voice/tts_v2.py` (không sửa) xếp các clip thành âm thanh từng hiệp, và video nếu có `--video_dir`.
  - Dùng lại `local_run_no` / `local_make_clips` của `run_fill_local.py`.
  - Độ dài hiệp lấy từ video (ffprobe), hoặc `--half_lengths`, nếu không có thì 46 phút.
  - Với `--duration`: chỉ đọc N giây đầu, và LLM chỉ viết phần đó (`--llm_end`).
  - Lời được làm lại khi độ dài hiệp hoặc phần LLM viết thay đổi (`no/made_with.json`), ví dụ khi chạy cả trận sau lần thử 10 phút. Clip giọng của câu không đổi được dùng lại.
  - Báo cáo `NO_ONLY.md` / `no_only_report.json`: số câu, số câu LLM viết / giữ mẫu, khoảng lặng dài nhất, câu trễ, 10 câu đầu mỗi hiệp.
- **`no_flow_local/run_local.sh`** thêm `NO_ONLY=1`:
  - bỏ bước SoccerNarrate, chạy `run_no_local.py`;
  - ghi vào `no_local_v8.52/`;
  - đổi âm thanh từng hiệp sang `.m4a` để nghe trên PC;
  - thêm `HALF_LENGTHS` để đặt độ dài hiệp khi không có video.
- **Hai bản chạy:**
  - RunPod: `no_flow_local/runpod_newcastle_no.sh` (mặc định 10 phút đầu hiệp 1);
  - Colab L4: `no_flow_local/notebooks/colab_local_newcastle_no_v8.52.ipynb`, có ô nghe giọng.
  - Hướng dẫn: `no_flow_local/docs/05_CHAY_NO_TRUOC.md`.
- `WPS` nay cũng đặt nhịp của lời NO (`no_flow_v2 --wps`) khi chạy riêng luồng NO.
- Bản YES + NO (v8.51: `runpod_newcastle.sh`, notebook `_v8.51`, thư mục `fill_local_v8.51/`) không đổi.
- **Đã test trên PC** (không GPU, `python -m no_flow_local.tests.test_local`, thêm `test_no_only`):
  - 5 phút đầu hiệp 1: 33 câu, LLM giả viết đủ 33, 33 clip, `tts_v2` lấy hết từ cache, khoảng lặng dài nhất 5 s;
  - chạy lại với 10 phút: lời được làm lại, 33 clip cũ được dùng lại;
  - bài test YES + NO cũ vẫn qua.
- **Chưa chạy trên GPU.**

## v8.51 (2026-12-21)
**Hướng thử nghiệm mới `no_flow_local/`: YES + NO chạy hoàn toàn local, không API, không key.** Luồng NO viết câu bằng `Qwen/Qwen3-4B-Instruct-2507` (vLLM), giọng đọc bằng Qwen3-TTS (`Qwen/Qwen3-TTS-12Hz-1.7B-CustomVoice`, giọng Ryan). Trận test: Newcastle Utd 2-2 Chelsea (có nhãn).

- **Không sửa file nào ngoài `no_flow_local/`.** Pipeline cũ (`pipeline/test_pipeline_fill.py`, `commentary/no_flow_v2.py`, `voice/tts_v2.py`) được import. Chỉ 2 bước được thay lúc chạy:
  - bước viết kho câu NO: `no_flow_v2` chạy với client local thay cho client OpenRouter. Vẫn cùng prompt, cùng bộ kiểm tra câu, cùng câu dự phòng;
  - bước làm clip giọng: Qwen3-TTS làm mọi clip vào đúng cache mà `tts_v2` đọc, nên `tts_v2` không gọi API nào. Cơ chế giống `--tts fake` có sẵn.
- **Hai bản chạy:**
  - Colab L4: `no_flow_local/notebooks/colab_local_newcastle_v8.51.ipynb`, có ô chấm với nhãn;
  - RunPod L40S: `no_flow_local/runpod_newcastle.sh`.
  - Lõi chung: `no_flow_local/run_local.sh`.
- **Chạy lại từ đầu, mỗi lúc một model trên GPU:**
  1. YES: SoccerNarrate-7B chạy trên video 2 hiệp (RunPod: `scripts/fpt_yes_run.sh`; Colab: `pipeline.yes_run`) vào thư mục mới `yes_local_v8.51/`;
  2. NO: server vLLM bật, viết xong kho câu NO thì tắt;
  3. giọng: Qwen3-TTS mới được nạp.
  - Không dùng gì của lần chạy cũ (`.vtt`, kho câu NO, clip giọng). Thư mục kết quả đã có dữ liệu thì dừng, trừ khi `RESUME=1` (Colab: `RESUME = True`) để chạy tiếp.
- **Bảo vệ nhãn:** dừng ngay nếu thấy `Labels-v2.json` / `Labels-caption.json` trong thư mục metadata, video hoặc `.vtt`. Nhãn chỉ được đọc ở bước chấm `evaluation.eval_sn_match`.
- **Báo cáo mới `LOCAL.md` / `local_report.json`:**
  - NO: số câu, số câu LLM viết, số giây mỗi câu;
  - giọng: số clip, số clip lỗi, tốc độ nói đo được (từ/giây), nhanh hơn thời gian thực bao nhiêu lần;
  - GPU, tổng thời gian.
- **Đã test trên PC** (không GPU, `python -m no_flow_local.tests.test_local`): 5 phút đầu hiệp 1, server LLM giả trả lại FACT, giọng là tiếng bíp. SoccerNarrate không chạy được trên PC, nên bài test dùng `.vtt` v8.47 có sẵn thay cho bước YES.
  - Kho câu NO 623 câu viết qua client local (LLM được hỏi 33 câu, viết đủ 33).
  - 57 clip được làm; `tts_v2` lấy đủ 57 từ cache, không gọi API.
  - Bộ chặn nhãn hoạt động.
  - `eval_sn_match` chạy được trên kết quả.
- **Chưa chạy trên GPU** (chuỗi SoccerNarrate → vLLM + Qwen3-4B → Qwen3-TTS trong một lần chạy, cài môi trường Colab / RunPod).
- Notebook cũ trong `notebooks/` giữ tên `_v8.50`, để không ảnh hưởng các hướng đang chạy khác. Notebook của hướng này nằm trong `no_flow_local/notebooks/`.

## v8.50 (2026-12-16)
**Video đầu ra không còn tiếng bình luận viên gốc: mặc định tắt âm thanh của video gốc khi ghép giọng AI.**

- Trước đây `--original_volume` mặc định là 0.25 (`voice/tts_v2.py`, `pipeline/test_pipeline_fill.py`). Âm thanh gốc của bản truyền hình, gồm cả giọng bình luận viên thật, được trộn dưới giọng AI ở 25% âm lượng, nên vẫn nghe thấy hai người cùng bình luận. Nay mặc định là 0: video chỉ có giọng AI.
- `scripts/runpod_fill_run.sh` thêm tuỳ chọn `ORIGINAL_VOLUME` (mặc định 0). Đặt `ORIGINAL_VOLUME=0.25` nếu muốn quay lại kiểu trộn cũ.
- Trận Newcastle–Chelsea (v8.48) được ghép lại trên RunPod từ hai file giọng AI có sẵn (`video/1_commentary.wav`, `2_commentary.wav`), không chạy lại LLM hay TTS. Kết quả nằm ở `video_ai_only/`: `match_commentary.mp4` và `match_commentary_small.mp4`.
- Chưa làm: giữ tiếng khán giả nhưng bỏ giọng bình luận viên gốc. Cần tách nguồn âm thanh (ví dụ Demucs), xem `docs/PAPER_PROPOSAL_v2.md`.
- Notebook đổi tên sang `_v8.50`.

## v8.49 (2026-12-16)
**Sửa bộ chấm câu NO trong `evaluation/eval_sn_match.py`: bỏ các lỗi chấm oan, kết quả khớp với kiểm tay.**

- Dạng sở hữu "X's" bị coi là tên lạ: "Newcastle Utd's", "Chelsea's" thành UNSUPPORTED, và "Chelsea's Stamford Bridge" thành WRONG ("không có trong trận"). Nay bỏ "'s" trước khi kiểm (chỉ ở phần chấm NO, phần chấm YES `pipeline/check_yes.py` không đổi).
- Tên có nguyên văn trong fact nguồn thì không bị đánh UNSUPPORTED nữa, ví dụ "Premierleague.com".
- Câu đếm phong độ ("two wins and three losses in their last five") suy ra từ fact "last five results: loss, win, loss, loss and win" không còn bị coi là thêm số.
- Trận Newcastle–Chelsea (RunPod L40S, v8.47/v8.48), 470 câu NO nghe được:
  - trước khi sửa: 7 WRONG + 39 UNSUPPORTED;
  - sau khi sửa: **0 WRONG + 1 UNSUPPORTED**.
  - Kiểm tay cả 46 câu: 38 câu oan do "'s", 2 câu oan do ".com", 5 câu đếm phong độ đúng. Chỉ 1 câu sai thật: Matic "2012, 2013 và 2014", trong khi fact ghi "2012, 2013 and 2013" (bản thân fact cũng lỗi).
- Notebook đổi tên sang `_v8.49`.

## v8.48 (2026-12-16)
**Tuỳ chọn `VIDEO=0` cho `scripts/runpod_fill_run.sh` / `runpod_sn_match.sh`: không ghép video có lời bình.**

- Vẫn tạo clip giọng và `video/audio_timeline.json`, vì mọi metric "nghe được" tính từ đó: recall và độ trễ khi nghe, khoảng lặng, câu NO bị cắt. Chỉ bỏ bước ffmpeg ghép mp4, nên không truyền `--video_dir` cho `pipeline/test_pipeline_fill.py`.
- Dùng cho lần chạy trận Newcastle–Chelsea trên RunPod: người dùng chỉ cần metric, không cần video.

## v8.47 (2026-12-16)
**Trận Newcastle Utd 2–2 Chelsea: thêm fact Wikipedia trước ngày đấu cho luồng NO, chấm cả YES lẫn NO bằng một lệnh, và chạy lại từ đầu trên RunPod L40S.**

- **`crawler/prekickoff_club.py` (mới): fact Wikipedia trước trận cho trận CLB.**
  - FIFA không có dữ liệu Ngoại hạng Anh, nên nguồn duy nhất là Wikipedia, mỗi trang lấy **bản sửa cuối cùng trước 00:00 UTC ngày thi đấu** (26/09/2015). Không lấy giờ bóng lăn vì giờ trong SoccerNet ("18:30") không phải UTC thật (thực tế 16:30 UTC); lấy mốc đầu ngày để chắc chắn không lọt tin tức trong ngày.
  - Trang được đọc: mọi cầu thủ trong danh sách (đá chính và dự bị), hai HLV, hai CLB, sân St James' Park, trang "2015–16 Premier League" và trang mùa 2015–16 của từng CLB.
  - Tìm đúng trang cầu thủ: dùng tìm kiếm Wikipedia để có các ứng viên, rồi chỉ giữ trang mà **bản trước ngày đấu** là tiểu sử cầu thủ và có **CLB hiện tại đúng là CLB của trận này**. Tên một chữ (Pedro, Oscar, Willian, Kenedy, Ramires) cũng xử lý được. Không trang nào qua được kiểm tra thì cầu thủ đó không có fact (ghi vào `rejected.csv`).
  - Dùng lại các hàm của `crawler/prekickoff_facts.py` (v8.42): câu cố định từ infobox, danh hiệu, và nguyên câu trong phần mở đầu bài. Không có LLM, không bịa.
  - Số trận / bàn cho đội tuyển của cầu thủ CLB **không dùng** (không có nguồn thứ hai để đối chiếu). Chỉ giữ "ra mắt đội tuyển năm …" và các cấp trẻ.
  - Kết quả trận này:
    - **715 fact** cho 42 chủ thể: 401 sự nghiệp, 265 danh hiệu, 18 lịch sử CLB, 18 HLV, 8 sân, 5 giải. Đủ 36/36 cầu thủ (kể cả Falcao, đang được Monaco cho mượn) và cả 2 HLV, từ 45 trang Wikipedia.
    - Bản sửa mới nhất trong các trang đã đọc: 25/09/2015 23:32 UTC.
    - 27 fact bị loại: 26 về số trận / bàn ở đội tuyển, và 1 câu "Falcao joined Monaco" vì CLB không khớp Chelsea.
  - Đội tuyển chính là đội có nhiều trận nhất trong infobox (Fàbregas là Tây Ban Nha, không phải đội Catalonia không chính thức). Cầu thủ đang được cho mượn vẫn được nhận.
  - Tìm kiếm Wikipedia bị giới hạn tốc độ (lỗi 429): lần chạy đầu mất khoảng 40 phút. Các lần sau đọc cache `prekickoff/raw/` (`--offline`), không gửi request nào.
- **`crawler/prekickoff_facts.py`:**
  - `person_facts` nhận `ctx["club_match"]` và `ctx["nation"]`. Trước đây đội tuyển được so với tên đội của trận, nên với trận CLB sẽ ghi sai "played for Newcastle Utd at youth level".
  - HLV: lấy **lần dẫn dắt cuối cùng** ở đội này (Mourinho: Chelsea 2004–07 rồi từ 2013). Trước đây lấy lần đầu, nên ra câu sai "took charge of Chelsea in 2004".
  - Một mùa trong một năm: "In 2009, … played 21 league games …" thay cho "Between 2009, …".
  - Các dòng đánh số trong infobox có chỗ trống (Mourinho: dòng HLV 1 rồi 5–10) không còn làm dừng việc đọc. Bỏ các vai "(coach)", vì đó là trợ lý chứ không phải HLV trưởng.
- **`evaluation/eval_sn_match.py` (mới): một lệnh trên PC chấm cả YES và NO bằng nhãn của trận, ra báo cáo tiếng Việt `eval/BAO_CAO.md`.**
  1. YES, những gì SoccerNarrate nói (`check_yes --labels_dir`): recall theo từng loại sự kiện, precision, độ trễ, câu nền của SoccerNarrate đúng hay sai.
  2. YES, tên cầu thủ (cùng thước đo với baseline 45 trận, `yes_flow/evaluate.py`): tên có trong trận không, cầu thủ có đang trên sân không, có nêu đúng tên người ghi bàn / bị thẻ không.
  3. YES + NO, những gì nghe được (`compare_versions --labels_dir`): recall và độ trễ của câu sự kiện theo lúc clip thật sự phát, tỉ lệ LLM, lộ kết quả, câu lặp, khoảng lặng dài nhất…
  4. **Mới: câu NO có đúng không.** Mỗi câu NO nghe được, và mọi câu trong kho NO, được kiểm tra:
     - tên, tỉ số, phút, sân, giải so với nhãn tại đúng giây đó;
     - đối chiếu với **fact nguồn** của câu: LLM chỉ được diễn đạt lại, mọi con số hay tên mới mà fact nguồn không có thì ghi UNSUPPORTED;
     - kết luận theo thứ tự WRONG > UNSUPPORTED > DOUBT > OK / SOURCED;
     - tỉ số các trận cũ (phong độ, đối đầu) lấy từ fact nguồn không bị tính nhầm là tỉ số trận này;
     - câu NO bị cắt giữa chừng vì câu sự kiện YES chen vào được chấm theo câu gốc và đếm riêng;
     - kiểm tra lộ tương lai: nói tỉ số chung cuộc trước bàn cuối, nói số khán giả, nói về kết thúc trận.
- **`scripts/runpod_sn_match.sh`:**
  - Thư mục mới `yes_v8.47/`, `fill_v8.47/`. **Chạy hoàn toàn từ đầu trên RunPod**: không dùng .vtt Modal, không dùng kho NO cũ, không dùng clip giọng cũ. Script dừng nếu thư mục không rỗng, trừ khi đặt `RESUME=1` (để chạy tiếp sau khi bị ngắt).
  - In số fact Wikipedia; cảnh báo nếu chưa có `prekickoff/facts.csv`.
  - Ghi sẵn lệnh chấm một bước trên PC.
- **Đã kiểm tra trên máy** (hiệp 2, .vtt Modal chỉ dùng để thử cục bộ, NO viết bằng template, giọng giả):
  - So với v8.46 (chưa có fact Wikipedia):
    - kho câu NO: 237 → 460 câu;
    - số fact khác nhau: 68 → 326;
    - câu nghe bị lặp: 86 → 39;
    - số fact khác nhau được nghe: 181;
    - khoảng lặng dài nhất: 13,7 s → 9,1 s.
  - `eval_sn_match`: 276 câu NO được nghe, 0 WRONG, 0 UNSUPPORTED, 0 câu lộ kết quả. YES (.vtt Modal, hiệp 2): recall 21,9% (28/128), precision 29,5%.
  - Kiểm tra trên câu mẫu:
    - LLM thêm "from Ajax for 12 million pounds" → UNSUPPORTED;
    - "Newcastle lead 2-0" khi tỉ số thật là 1-0 → WRONG;
    - nói "2-2" trước bàn cuối → bị gắn cờ lộ kết quả.
  - **Phát hiện (chưa sửa):** 86 câu NO bị câu sự kiện YES cắt ngang, trong đó **37 câu bị cắt giữa câu**, ví dụ "St James' Park has been the home ground of Newcastle United since 1892 and". Báo cáo đếm riêng loại này.
  - Máy này không có ffmpeg nên không ghép được video; trên pod có ffmpeg.
  - Chưa chạy thử với OpenRouter: máy không có `OPENROUTER_API_KEY`. Lần chạy RunPod sẽ là lần đầu luồng NO dùng LLM với fact mới.

## v8.46 (2026-12-15)
**Trận test mới có nhãn: `england_epl/2015-2016/2015-09-26 - 19-30 Newcastle Utd 2 - 2 Chelsea`.** Trận này nằm trong 45 trận test SoccerNarrate để riêng (không có trong tập train), và chưa từng dùng để tinh chỉnh gì. Pipeline chạy giống Brazil–Norway (live, không nhìn trước), nhưng chấm điểm bằng **nhãn SoccerNet** `Labels-v2` (thời gian video, chính xác khoảng 1 s) thay cho timeline FIFA.

- **`crawler/soccernet_adapter.py`:**
  - Chế độ chạy một trận: `--game`, `--labels_dir`, `--out_dir` (ghi thẳng vào `video_test/metadata/<trận>`), `--video_dir` (ghi `half_lengths.txt`).
  - Phong độ, đối đầu và bảng xếp hạng lấy từ football-data (`crawler/football_data.py`, cache `metadata/football-data`). **Chỉ tính các trận trước ngày thi đấu**: 5 trận gần nhất mỗi đội, 5 lần gặp gần nhất, bảng xếp hạng mùa đang đá. Trước đây ba file này để trống.
  - Hai đội giữ tên SoccerNet ("Newcastle Utd"); các đội khác giữ tên football-data.
  - Kết quả cho trận này: 10 dòng phong độ, 5 lần gặp (gần nhất 10/01/2015), bảng sau 6 vòng (Chelsea thứ 15 với 7 điểm, Newcastle thứ 19 với 2 điểm). Trọng tài Martin Atkinson; HLV McClaren và Mourinho; sơ đồ 4-4-2 và 4-2-3-1.
- **`evaluation/compare_versions.py`:**
  - Thêm `--labels_dir`: đáp án là `Labels-v2.json` của trận, độ lệch thời gian bằng 0.
  - Mọi loại sự kiện của Labels-v2 đều được ghi đầy đủ, nên precision tính trên tất cả các loại, không còn trạng thái CHECK như với FIFA.
- **`scripts/runpod_sn_match.sh` (mới):** chạy trận SoccerNet trên RunPod L40S:
  - YES: SoccerNarrate chạy cả 2 hiệp, khoảng 80 phút GPU;
  - NO: `openai/gpt-4o-mini` qua OpenRouter;
  - giọng đọc: Gemini TTS qua OpenRouter;
  - script **dừng nếu thấy file nhãn trên pod**: nhãn là đáp án, chỉ dùng để chấm trên PC.
- **`scripts/fpt_yes_run.sh`, `runpod_fill_run.sh`:**
  - Nhận video `.mkv` (video SoccerNet).
  - Sửa lỗi: trước đây, khi không có `1_720p.mp4`, script tự chuyển sang thư mục video Brazil–Norway (`bra_nor`). Với trận dùng `.mkv`, pod sẽ lấy nhầm video Brazil. Giờ chỉ chuyển như vậy với đúng trận Brazil–Norway.
- **`voice/tts_v2.py`:** "Utd" được đọc thành "United" ("Newcastle Utd" → "Newcastle United").
- **Vì sao phải chạy lại YES:** file `.vtt` của lần chạy baseline 45 trận trên Modal chỉ phủ 16,6 phút hiệp 1 (hiệp 2 đủ 52:40).
- **Đã kiểm tra trên máy (trận Newcastle–Chelsea):**
  - Adapter tạo đủ file; mọi dữ liệu phong độ và bảng xếp hạng đều trước 26/09/2015.
  - `test_pipeline_fill --no_llm template --tts fake --halves 2` (dùng file .vtt hiệp 2 của Modal) chạy đến DONE.
  - `compare_versions --labels_dir`: dòng mô hình cho recall 21,9%, khớp với `check_yes --labels_dir` (28/128 = 22%).
  - `no_flow_v2 --llm openrouter`, 4 phút hiệp 2: LLM viết 3/3 câu, kiểm tra lộ kết quả 0 câu.
- **Hạn chế còn lại: kho fact trước trận mỏng.** Chỉ có 68 fact (đội hình, HLV, sân, phong độ, bảng xếp hạng, đối đầu). Trong lần chạy thử hiệp 2, 86/191 câu NO nghe được là câu lặp lại. Trận Brazil–Norway có thêm fact Wikipedia bản trước giờ bóng lăn (v8.42), nhưng crawler đó chỉ làm cho FIFA và đội tuyển quốc gia. Cần làm phiên bản riêng cho CLB nếu muốn chất lượng luồng NO tương đương.

## v8.45 (2026-12-15)
**Phần viết lời luồng NO cũng qua OpenRouter: `openai/gpt-4o-mini`.** Vẫn là gpt-4o-mini như từ v5.9, chỉ đổi đường gọi. Cả viết (gpt-4o-mini) lẫn đọc (gemini-3.8-flash-tts, v8.44) giờ chỉ cần **một key `OPENROUTER_API_KEY`**, không cần `OPENAI_API_KEY`.

- **Vì sao vẫn là gpt-4o-mini:**
  - Kiến thức của model dừng ở 10/2023, trước trận Brazil–Norway (05/07/2026), nên model không thể biết kết quả.
  - Cùng model với kho câu và số đo của các phiên bản trước, nên vẫn so sánh được.
  - Giá $0,15 / $0,60 cho 1M token vào / ra.
  - Các model ra sau 07/2026 (gemini-3.6/3.7/3.8-flash, claude-haiku-5.5) không công bố mốc kiến thức, nên không dùng.
- **`api/openai_client.py`:**
  - Class mới `OpenRouterChat`: gọi `https://openrouter.ai/api/v1/chat/completions`, request giống OpenAI.
  - Tên model không có nhà cung cấp thì tự thêm `openai/`, ví dụ `gpt-4o-mini` thành `openai/gpt-4o-mini`.
  - Lỗi 402 `in_flight_budget_exhausted`: đợi 2–5 s rồi gửi lại, tối đa 60 lần, giống phần giọng đọc. Lỗi 401 và 402 khác được coi là hết quota, LLM dừng và các câu còn lại dùng câu mẫu như trước.
  - `python -m api.openai_client --check --openrouter` để kiểm tra key.
- **`commentary/no_flow_v2.py`:** thêm `--llm openrouter`. `--openai_model` nhận được mọi model id của OpenRouter, ví dụ `openai/gpt-4.1-mini`.
- **`pipeline/test_pipeline.py` và `test_pipeline_fill.py`:** thêm `--no_llm openrouter`. `VERSION = "v8.45"`.
- **Sửa lỗi của v8.44:** phần nhận diện lỗi 402 in-flight giờ đọc toàn bộ nội dung lỗi và khớp cả "in_flight" lẫn "in-flight", ở cả `voice/tts_v2.py` và client chat.
- **`scripts/runpod_fill_run.sh`:**
  - Mặc định `NO_LLM=openrouter`, `TTS=openrouter`.
  - Chỉ cần `read -s OPENROUTER_API_KEY; export OPENROUTER_API_KEY`. `OPENAI_API_KEY` chỉ cần khi `NO_LLM=openai` hoặc `TTS=openai`.
  - `--min_llm_share 0.6` áp dụng cho cả openrouter.
  - Kho câu NO cũ do gpt-4o-mini viết qua OpenAI vẫn được dùng lại (cùng model). `OVERWRITE=1` để viết lại.
- **Đã kiểm tra trên máy (Brazil–Norway):**
  - `--check --openrouter` trả về OK.
  - `no_flow_v2 --llm openrouter --fill_llm`, chỉ phút 10:00–13:00 hiệp 1: LLM viết 13/18 câu (72%). 5 câu bị bộ kiểm tra sẵn có loại (tên lạ, từ chỉ diễn biến trận) và thay bằng câu mẫu. Kiểm tra lộ kết quả: 0 câu.
  - `test_pipeline_fill --no_llm openrouter --fill_llm --tts openrouter`, phút 10–11, **chạy khi không có `OPENAI_API_KEY`**: chạy hết đến DONE. Kho câu ghi `llm openrouter / openai/gpt-4o-mini`; 13 clip, 0 lỗi; khoảng lặng dài nhất 5,1 s.

## v8.44 (2026-12-15)
**Giọng đọc qua OpenRouter: `google/gemini-3.8-flash-tts`.** Lý do: thẻ không nạp được tiền vào OpenAI, nên TTS chuyển sang OpenRouter. Phần viết lời (luồng NO, `gpt-4o-mini`) **không đổi**, vẫn dùng `OPENAI_API_KEY`.

- **`voice/tts_v2.py`: engine mới `--engine openrouter`.**
  - Gọi `https://openrouter.ai/api/v1/audio/speech` với cùng dạng request như OpenAI (model, input, voice, `instructions`, pcm). Vì vậy các style epic/calm giữ nguyên.
  - Mặc định: model `google/gemini-3.8-flash-tts`, giọng `Puck`. Gemini có 30 giọng: Puck, Fenrir, Charon, Orus…
  - Các tuỳ chọn `--openai_model`, `--openai_voice_*`, `--openai_speed`, `--openai_style*` dùng được cho cả engine này.
  - Key lấy từ biến môi trường `OPENROUTER_API_KEY`, không ghi ra file.
  - Gemini trên OpenRouter không có `speed`; việc tăng tốc vẫn làm trên máy (WSOLA) như trước.
  - Tần số mẫu đọc từ header `Content-Type` (`audio/pcm;rate=24000;channels=1`).
  - Lỗi 402 `in_flight_budget_exhausted`: credit còn lại không đủ cho tất cả request chạy song song cùng lúc, không phải hết tiền. Engine đợi 2–5 s rồi gửi lại, tối đa 60 lần. Lỗi 401 và 402 khác thì dừng như trước.
  - Cache clip: khoá gồm cả engine và model, nên clip của OpenAI không bị dùng nhầm. Khoá của OpenAI giữ nguyên như cũ, nên clip đã có vẫn được dùng lại.
  - `--openai_model` / `--openai_voice_*` không ghi thì lấy mặc định theo engine. Với OpenAI vẫn là gpt-4o-mini-tts, ash, onyx như cũ.
- **`pipeline/test_pipeline_fill.py`:**
  - `--tts openrouter`. `--tts_model`, `--voice_yes`, `--voice_no` không ghi thì lấy mặc định theo engine: openrouter là Gemini Puck cho mọi câu; openai vẫn là ash.
  - `VERSION = "v8.44"`.
- **`scripts/runpod_fill_run.sh`:**
  - Mặc định `TTS=openrouter`, cần `read -s OPENROUTER_API_KEY; export OPENROUTER_API_KEY`.
  - `TTS_MODEL=...` để đổi model.
  - `VOICE_YES` / `VOICE_NO` để trống thì dùng giọng mặc định của engine.
  - `OPENAI_API_KEY` chỉ bắt buộc khi `NO_LLM=openai` hoặc `TTS=openai`.
- **`voice/voice_samples.py`:**
  - `--engine openrouter` tạo mẫu 8 giọng Gemini để nghe trước khi chọn (Puck, Fenrir, Charon, Orus, Algenib, Alnilam, Iapetus, Sadaltager).
  - Câu mẫu đổi sang trận nam Brazil–Norway, không dùng trận WSL nữa.
- **Đã kiểm tra trên máy (Brazil–Norway, hiệp 1, 10:00–11:00):**
  - Gọi API trả PCM 24 kHz mono.
  - `tts_v2 --engine openrouter`: 13 clip, 0 lỗi, Puck đọc 2,78 từ/s.
  - `test_pipeline_fill --no_llm template --tts openrouter`: chạy hết chuỗi đến DONE, 8 luồng song song, 0 lỗi. Lỗi 402 in-flight gặp ở lần chạy đầu đã được xử lý bằng cách gửi lại.
  - 8 mẫu giọng nằm ở `outputs/voice_samples_gemini/`.
  - Chi phí các lần thử: khoảng 0,06 USD.

## v8.43 (2026-12-15)
**So sánh các phiên bản bằng cùng một bộ số đo, trên cùng trận Brazil–Norway.** Module mới `evaluation/compare_versions.py`.

- **Vì sao:** trước đây chỉ có số đo của mô hình SoccerNarrate (v8.37, file .vtt). Chưa có số của các phiên bản v8.39–v8.41, tức là điều người xem thật sự nghe được sau khi xếp lịch và TTS.
- **YES**, chấm so với timeline FIFA với đúng đáp án, cửa sổ thời gian và độ lệch video như `pipeline/check_yes.py` (hiệp 1 +12 s, hiệp 2 +0 s):
  - recall, recall@5s, recall@10s; độ trễ p50/p90 tính theo lúc câu **được nói ra** (thời điểm clip phát);
  - precision trên câu sự kiện; câu bàn thắng thật/tổng;
  - các câu hô ngắn "Goal!", "Penalty!", "Red card!" đếm riêng, không gộp vào câu sự kiện.
  - Dòng mô hình tính đúng như check_yes; đã kiểm tra khớp với báo cáo v8.37: recall 29/61, câu sự kiện 25 OK / 54 sai / 89 cần xem, câu bàn thắng 3/31.
- **NO:**
  - kho câu: số câu, tỉ lệ do LLM viết, số fact khác nhau, kết quả kiểm tra lộ kết quả;
  - số câu nghe được, tỉ lệ câu nghe được do LLM viết, số câu bị nhắc lại, số fact khác nhau nghe được.
- **Âm thanh:**
  - tỉ lệ thời gian có tiếng, khoảng lặng dài nhất, câu trễ nhất;
  - số câu trễ quá 5 s, số câu bị bỏ vì quá trễ;
  - tỉ lệ clip phải tăng tốc tới mức trần 1,25×; số từ mỗi giây đo được.
- **Output:** `version_metrics.md`, `.csv`, `.json`, mỗi phiên bản một cột.
- **Ghi chú:** v8.40 và v8.41 dùng lại kho câu NO của v8.39 (cùng md5), nên phần kho câu giống nhau. Bản demo v8.38 (5 phút) không đưa vào bảng.

## v8.42 (2026-12-15)
**Crawl thêm fact trước giờ bóng lăn cho luồng NO: FIFA (chính thức) + Wikipedia đúng bản trước giờ bóng lăn.** Module mới `crawler/prekickoff_facts.py`.

- **Vì sao:** kho câu NO cạn vì chỉ có 116 fact (khoảng 10 phút nói không lặp), trong khi cả trận cần khoảng 60 phút. Mỗi fact phải nhắc lại khoảng 6 lần, và luật "10 phút mới được nhắc lại" để lại những lỗ 46–48 s trong kho câu ở hiệp 2.
- **Chỉ dùng dữ liệu có trước giờ bóng lăn** (trận Brazil–Norway: 20:00 UTC 05/07/2026):
  - **FIFA API:** chỉ các trận của giải đã đá xong trước giờ bóng lăn (90/104 trận):
    - số bàn và kiến tạo của từng cầu thủ trong giải;
    - bàn thắng, bàn thua và số trận giữ sạch lưới của hai đội;
    - vua phá lưới tạm thời của giải;
    - đối thủ ở vòng sau;
    - các lần gặp nhau trước đây (FIFA chỉ có trận World Cup 1998, nên câu nói rõ "tại World Cup", không khẳng định tổng số lần gặp).
  - **Wikipedia:** lấy bản sửa cuối cùng **trước giờ bóng lăn** của mỗi trang, vì trang hôm nay đã biết kết quả. Ví dụ: `national_teams.csv` cũ ghi thành tích World Cup tốt nhất của Norway là "Quarter-finals (2026)". Trang gồm:
    - 52 cầu thủ: nơi sinh, chiều cao, lò đào tạo, CLB hiện tại và năm đến, các CLB cũ, số trận và bàn ở CLB cũ, năm lên tuyển, các tuyển trẻ, danh hiệu (theo từng CLB; bỏ á quân), câu mở đầu bài viết;
    - 2 HLV, 2 đội tuyển (biệt danh, kỷ lục khoác áo, vua phá lưới, lần đầu dự World Cup), trang "<đội> at the FIFA World Cup", sân MetLife, trang giải.
- **Không có LLM trong bước crawl:** fact sinh từ hộp thông tin và mục danh hiệu theo câu mẫu cố định; câu mở đầu bài lấy nguyên văn (chỉ bỏ phần trong ngoặc, "He" đổi thành tên).
- **Kiểm tra chéo; mâu thuẫn thì bỏ fact và ghi lý do vào `rejected.csv`:**
  - nơi sinh: so với Wikidata và FIFA;
  - chiều cao: so với FIFA (lệch quá 2 cm thì bỏ);
  - CLB hiện tại: so với danh sách đội hình World Cup;
  - số trận và bàn cho tuyển: chỉ dùng khi hộp thông tin được cập nhật sau trận gần nhất của đội, số trận nằm trong khoảng hợp lệ, và số bàn đúng bằng số bàn trước giải cộng số bàn FIFA ghi trong giải.
- **Output** `<metadata>/prekickoff/`:
  - `facts.csv`: mỗi fact có nguồn, link phiên bản Wikipedia và thời điểm;
  - `rejected.csv`, `sources.csv`;
  - `raw/` (bộ nhớ đệm: chạy lại không gửi yêu cầu mới).
- **Lịch sự với Wikipedia:**
  - mỗi trang chỉ hỏi mã phiên bản, nội dung tải gộp 50 trang một lần, 1,5 s giữa hai yêu cầu, chờ theo `Retry-After`;
  - `--contact` (biến `WIKI_CONTACT`) thêm liên hệ vào User-Agent theo chính sách robot của Wikimedia;
  - `--offline` chỉ dùng bộ nhớ đệm.
- **Nối vào luồng NO:**
  - `commentary/script_v2.py`: `MatchContext` đọc `prekickoff/facts.csv`, chỉ những dòng trước giờ bóng lăn. `Filler` thêm mỗi fact thành một mục; nhóm mới: `career`, `honours`, `tourn`, `history`, `coach`, `stadium`, mỗi nhóm có thời gian chờ riêng. Fact của cầu thủ đá chính đi trước, các cầu thủ luân phiên nhau;
  - `commentary/no_flow_v2.py`: bộ kiểm tra lộ kết quả không còn báo nhầm câu "X has scored five goals at this World Cup so far" (số liệu trước trận). "X scored in the first half" vẫn bị chặn.
- **Đã thử trên máy** (FIFA đầy đủ + 5 trang cầu thủ, vì Wikipedia tạm chặn sau lần chạy đầu gửi quá dày):
  - 171 fact; 1 fact bị loại (nơi sinh của Gabriel Magalhães: Wikipedia và Wikidata khác nhau);
  - kho câu NO cả trận (mẫu câu, không LLM): 285 fact khác nhau (trước 116), không còn lỗ nào trên 15 s (trước có 36 lỗ, dài nhất 48 s).

## v8.41 (2026-12-15)
**Bản test "fill": một giọng ash, câu NO đọc theo phong cách YES, không câu nào trễ quá 20 s, không im lặng quá 20 s.**

- **Vấn đề của bản v8.40 (đọc tất cả bằng ash, chạy cả trận trên RunPod):**
  - câu NO vẫn đọc theo phong cách "dẫn chương trình", nên ash chỉ đọc 1,99 từ/s;
  - câu dồn về sau: trung vị trễ 6–9 s, câu trễ nhất 42 s, 694 câu trễ hơn 5 s;
  - bản hai giọng v8.39 cũng còn khoảng lặng 26,7 s (hiệp 2, phút 39:04): sau một tình huống nóng, lịch chỉ cho câu NO dài tối đa 6–8 s, nên các câu dài hơn bị bỏ qua và kênh để trống.
- **Sửa:**
  - `pipeline/test_pipeline_fill.py`:
    - `--no_style yes` (mặc định): câu NO đọc theo phong cách câu YES (sôi nổi, nhanh); `presenter` thì như cũ;
    - `--voice_no ash` (mặc định mới).
  - `voice/live_scheduler_fill.py`:
    - kênh im `--max_quiet 8` s thì câu NO dài bao nhiêu cũng được nói;
    - nếu chưa có câu nào đến giờ thì lấy sớm câu FILL kế tiếp trong `--pull 60` s tới. Không lấy câu bắt buộc, và không lấy câu nói về đồng hồ ("minutes", "stoppage", "half-time"…);
    - tốc độ lịch `--wps_yes` / `--wps_no` 2,45 (trước 2,6), đúng tốc độ đo được của ash.
  - `voice/tts_v2.py`: `--max_late` / `--max_late_fill` (mặc định 0 = tắt, các pipeline cũ không đổi). Câu sẽ phải bắt đầu trễ hơn giới hạn thì bỏ, không đọc, và được ghi vào `skipped_late` của `audio_timeline.json`. Pipeline fill dùng 20 s cho câu sự kiện và 6 s cho câu NO / câu nền YES, nên câu sự kiện luôn kịp.
  - **Kiểm tra trên âm thanh thật:**
    - sau khi có clip, pipeline đặt câu (chỉ âm thanh, chưa ghép video) rồi đo khoảng lặng;
    - khoảng lặng dài hơn `--max_gap 15` s được chèn thêm câu NO, mỗi câu sau `--gap_wait 2` s im lặng: câu FILL chưa nói, nếu hết thì câu đã nói cách đó hơn `--fill_reuse` s;
    - lặp tối đa `--gap_passes 3` lần, sau đó mới ghép video.
  - `summary.md` có thêm bảng "Âm thanh thật": im lặng dài nhất, câu trễ nhất, câu bỏ vì quá trễ, câu chèn vào khoảng lặng. Trong `commentary_timeline.txt`, câu lấy sớm ghi `[early]`, câu chèn ghi `[gap fill]`.
  - `scripts/runpod_fill_run.sh`: `VOICE_NO` mặc định `ash`; thêm biến `NO_STYLE`, `MAX_LATE`, `MAX_GAP`.
- **Đã thử trên máy:**
  - cả trận Brazil–Norway, kho câu NO gpt-4o-mini của v8.39, giọng giả đọc chậm 2,1 từ/s (trường hợp xấu);
  - câu trễ nhất 6,0 s (hiệp 1) / 6,9 s (hiệp 2);
  - im lặng dài nhất 9,2 s / 12,2 s; 4 / 11 câu bỏ vì quá trễ;
  - hiệp 2 có 3 câu chèn vào khoảng lặng 34 s ở phút 8:14 (chỗ đó kho câu đã dùng hết).
- Các notebook đổi tên sang `_v8.41`.

## v8.40 (2026-12-15)
**`scripts/runpod_fill_run.sh`: chọn giọng OpenAI qua biến môi trường; có thể đọc cả trận bằng một giọng.**

- **Biến mới:** `VOICE_YES` (mặc định `ash`) và `VOICE_NO` (mặc định `onyx`). Script chuyển chúng sang `--voice_yes` / `--voice_no` của `pipeline/test_pipeline_fill.py`.
- **Một giọng cho tất cả:** đặt `VOICE_NO=ash` thì mọi câu (sự kiện, câu nền YES, câu NO) đều dùng giọng ash của luồng YES. Phong cách đọc vẫn theo loại câu:
  - câu sự kiện đọc nhanh, sôi nổi;
  - câu bàn thắng đọc phấn khích;
  - câu NO đọc ấm hơn.
- **Đã thử trên máy** (timeline cả trận Brazil–Norway của v8.39):
  - với `VOICE_NO=ash`: 1.210/1.210 câu dùng ash;
  - 446 clip YES đã có trong bộ nhớ đệm, chỉ cần đọc mới 610 clip.
- **Kết quả v8.39, cả trận trên RunPod:**
  - gpt-4o-mini viết 597/739 câu (81%);
  - có tiếng 86% thời gian ở hiệp 1 và 79% ở hiệp 2;
  - kiểm tra rò rỉ báo 1 câu, nhưng đó là danh sách dự bị trước trận, không phải rò rỉ thật;
  - giọng đo được: ash 2,45 từ/s, onyx 2,22 từ/s (lịch tính 2,6), nên nhiều câu bị tăng tốc tới mức trần 1,25 lần.
- Các notebook đổi tên sang `_v8.40`.

## v8.39 (2026-12-15)
**`pipeline/test_pipeline_fill.py`: kho câu NO luôn đúng độ dài cả 2 hiệp.**

- **Lỗi thấy trên RunPod** (bản thử `HALVES=1`, phút 10–15 hiệp 1): kho câu NO được làm cho cả trận, nhưng hiệp 2 không chạy nên độ dài hiệp 2 lấy giá trị mặc định 46 phút thay vì 58 phút. Lần chạy cả trận dùng lại kho này thì 12 phút cuối hiệp 2 không có câu NO.
- **Sửa:**
  - độ dài của hiệp không chạy được đọc từ file `.vtt` của hiệp đó;
  - kho câu đã có nhưng làm cho độ dài hiệp khác thì tự làm lại (in ra lý do).
- **Đã thử trên máy:** chạy `--halves 1` → kho ghi [3108, 3480] s; chạy lại cả trận → dùng lại kho; kho cũ [3108, 2760] → làm lại.
- **Kết quả bản thử trên RunPod (v8.38):** gpt-4o-mini viết 538/654 câu (82%; còn lại dùng khuôn câu, chủ yếu vì từ bị cấm như "scored", "leads"); kiểm tra rò rỉ: 0 câu; giọng đo được: ash 2,42 từ/s, onyx 2,22 từ/s.
- Thư mục output trên RunPod vẫn là `fill_v8.38` (để dùng lại clip giọng đã làm). Các notebook đổi tên sang `_v8.39`.

## v8.38 (2026-12-15)
**Bản test mới "fill": luồng YES (SoccerNarrate, bản paper test) giữ câu sự kiện + câu nền đúng; luồng NO lấp chỗ trống và thay câu nền sai; rồi TTS ra video.** Code cũ không sửa: `pipeline/test_pipeline.py`, `voice/live_scheduler.py` giữ nguyên.

- **File mới:**
  - `pipeline/fill_check.py`: kiểm tra **trực tiếp** từng câu nền của SoccerNarrate, chỉ dùng dữ liệu trước giờ bóng lăn (đội hình, HLV, trọng tài, giải, vòng, sân) và đồng hồ trận, không đọc tỉ số / bàn thắng / thẻ / thay người. Dùng lại `FactChecker` của `pipeline/check_yes.py` (không có đáp án).
    - `KEEP`: không có thông tin sai → YES đọc (tên sửa theo cách viết trong đội hình);
    - `REPLACE`: tên không có trong trận, sân / giải / đội khác, kỷ lục / lịch sử / chuyển nhượng (không kiểm được), nói tỉ số, dẫn trước, ăn mừng hay bàn thắng (trực tiếp thì chưa biết tỉ số; bàn thắng chỉ do câu sự kiện nói) → không đọc, NO nói thay;
    - `SHORT`: mẩu dưới 3 từ → không đọc.
    - Thêm: quốc tịch số nhiều ("Norwegians") và tên nước không bị coi là tên người; 2 cầu thủ trùng tên (2 Danilo) vẫn được chấp nhận.
  - `voice/live_scheduler_fill.py`: một kênh giọng, bước 0,1 s, không nhìn trước. Câu sự kiện ngắt NO như cũ; câu nền KEEP ngắt câu FILL của NO **chỉ ở cuối một câu** (không để lại mẩu cụt), chờ quá 4 s thì bỏ; NO nói vào mọi khoảng lặng (YES im lặng, câu REPLACE / SHORT). Ước lượng tốc độ giọng YES 2,6 từ/s (trước 3,0).
  - `pipeline/test_pipeline_fill.py`: YES (`.vtt` có sẵn hoặc fake) → câu sự kiện + câu nền đã kiểm tra → kho câu NO (`no_flow_v2 --no_events --live --continuous`, `gpt-4o-mini`) → xếp lịch → `gpt-4o-mini-tts` (tạo clip song song 8 luồng, sau đó `voice/tts_v2.py` ghép) → `video/1_commentary.mp4`, `2_commentary.mp4` và **`match_commentary.mp4`** (nối 2 hiệp). Kèm `background_live.csv` (từng câu nền + lý do), `summary.md`, `report.json`. `--tts fake`: tiếng bíp thay giọng, không tốn tiền.
  - `scripts/runpod_fill_run.sh`: chạy trên RunPod L40S. Dùng lại `.vtt` của lần chạy v8.37; nếu chưa có thì gọi `scripts/fpt_yes_run.sh` chạy SoccerNarrate trước. Môi trường Python nhẹ riêng cho NO + giọng (`$DATA/envs/no-tts`). Key chỉ lấy từ biến môi trường.
- **Đã thử trên máy (Brazil–Norway, `.vtt` v8.37, NO bằng khuôn câu, không tốn tiền):**

  | Hiệp | Câu nền KEEP / REPLACE / SHORT | Thời gian có tiếng: sự kiện / YES nền / NO | Có tiếng | Im lặng dài nhất | Giây REPLACE do NO nói |
  |---|---|---|---|---|---|
  | 1 | 162 / 203 / 29 | 7% / 18% / 61% | 85% | 18 s | 63% |
  | 2 | 206 / 204 / 42 | 11% / 20% / 48% | 78% | 26 s | 50% |

  - Lý do REPLACE nhiều nhất: tên không có trong trận (hiệp 1: 258 lần, hiệp 2: 231).
  - Chuỗi giọng + video: chạy với tiếng bíp và 2 video thử 3 phút → `match_commentary.mp4` dài 6:00, có tiếng. Nhánh OpenAI song song được thử bằng bản giả (8 luồng, 1 clip lỗi được báo và `tts_v2` thử lại).
- **Còn tồn tại (không đổi trong bản này):** câu sự kiện vẫn gọi "Goal!" khi SoccerNarrate nói có bàn thắng; hiệp 1 thực tế 0-0 nhưng có 16 lần gọi (goal / penalty / red).
- Các notebook đổi tên sang `_v8.38` (thư mục output bên trong giữ nguyên `yes_v8.37`, để dùng lại kết quả đã chạy).

## v8.37 (2026-12-10)
**`scripts/fpt_yes_run.sh` chạy được trên RunPod (L40S, RTX PRO 6000), không chỉ máy ảo FPT.**

- Trên RunPod, khi pod tắt chỉ thư mục `/workspace` được giữ, phần còn lại của ổ bị xóa. Cách chạy: `DATA=/workspace/data`.
- **Python và bộ nhớ đệm của uv** giờ cũng nằm trong `$DATA` (`UV_PYTHON_INSTALL_DIR`, `UV_CACHE_DIR`). Trước đây chúng nằm ngoài `/workspace`, nên sau khi tắt và bật lại pod, môi trường Python sẽ hỏng vì mất Python gốc.
- **Khi chạy lại:** script chỉ bỏ qua bước cài đặt nếu môi trường cũ **thật sự import được** torch, flash-attn và transformers; nếu không thì cài lại. Trước đây chỉ kiểm tra có file đánh dấu `.ready`.
- **GPU:** L40S (48 GB, Ada sm_89) dùng được mã sm_80 có trong bản flash-attn dựng sẵn (cùng thế hệ 8.x). Vì dưới 70 GB nên 2 hiệp chạy lần lượt.
- Các notebook đổi tên sang `_v8.37`; output ở `yes_v8.37`.
- **Đã thử:** `FAKE=1` chạy đủ đến `DONE`.

## v8.36 (2026-12-10)
**Notebook `colab_yes_brazil_norway`: model ghi kết quả vào ổ của máy Colab, không ghi thẳng lên Drive.**

- **Lỗi thấy trên Colab** (L4, `soccer_project` là lối tắt Drive từ tài khoản Google khác):
  - model nạp xong rồi dừng ở `FileNotFoundError: .../yes_v8.34/<trận>/1_720p.vtt.part`;
  - `yes_run.py` đã gọi `os.makedirs(out)` mà không có lỗi, nhưng thư mục `yes_v8.34` không có trên Drive.
  - Vậy trên lối tắt này, Drive không giữ lại thư mục mới tạo. Ghi kết quả thẳng lên Drive là không an toàn.
- **Cách làm mới:**
  - model ghi vào `/content/yes_out/<trận>/`;
  - cell 5 chép kết quả + log lên Drive mỗi 2 phút. Chép lỗi thì chỉ báo, model vẫn chạy;
  - cell 2 kiểm tra Drive có ghi được không. Nếu không, notebook vẫn chạy và báo rằng kết quả chỉ nằm trên máy Colab và trong zip tải về;
  - sang phiên Colab mới, cell 2 lấy lại phần đã chạy từ Drive (nếu có) để chạy tiếp;
  - cell 6 nén từ `/content/yes_out`, **tải zip thẳng về máy**, rồi thử chép thêm một bản lên Drive.
- Các notebook đổi tên sang `_v8.36`.
- **Đã thử:**
  - cú pháp mọi cell;
  - phần chép Drive của cell 2 chạy trên thư mục tạm:
    - lấy lại `.vtt.part` từ "Drive" về máy;
    - chép kết quả và log lên "Drive";
    - khi không ghi được Drive thì bỏ qua, không lỗi.

## v8.35 (2026-12-10)
**Cell 6 của notebook `colab_yes_brazil_norway` báo rõ khi chưa có kết quả.**

- **Lỗi:** người dùng chạy cell 6 trên Colab L4 và gặp `FileNotFoundError` khi tạo `yes_output_v8.34.zip`, vì thư mục output trên Drive không tồn tại. Cell 6 tạo zip mà không kiểm tra trước.
- **Cell 6 giờ in ra trước khi nén:**
  - thư mục output có tồn tại không;
  - hiệp nào đã xong (`.vtt`) và hiệp nào đang dở (`.vtt.part`).
- Chưa có hiệp nào xong thì cell dừng, kèm hướng dẫn: chạy cell 2 → 5, hoặc gửi output của cell 5.
- Các notebook đổi tên sang `_v8.35`.
- **Đã thử:** cú pháp mọi cell (bộ chuyển đổi của IPython).

## v8.34 (2026-12-09)
**Sửa notebook `colab_yes_brazil_norway`: khi model không chạy được, notebook giấu mất lỗi.**

Người dùng chạy notebook bằng một tài khoản Google khác, với `soccer_project` là lối tắt Drive từ tài khoản cũ. Cell 5 báo "xong" sau 2 phút rồi dừng với `FileNotFoundError: run_1_2.log`.

- **Nguyên nhân trong code:**
  - Cell 5 chạy lệnh `cd <repo> && python -m pipeline.yes_run ... >> "<log trên Drive>" 2>&1`.
  - Nếu `cd` lỗi, hoặc không tạo được file log trên Drive (ví dụ lối tắt chỉ có quyền xem), thì lỗi đi ra màn hình nền của Colab, không ai thấy, và cũng không có file log.
  - Cell 5 sau đó đọc file log không tồn tại nên dừng ở `FileNotFoundError`, che mất lỗi thật.
- **Cell 2:**
  - ghi thử một file vào thư mục output. Nếu không ghi được thì dừng ngay và nói rõ: lối tắt từ tài khoản khác phải được chia sẻ với quyền **Người chỉnh sửa (Editor)**;
  - kiểm tra code đã clone được.
- **Cell 5:**
  - log ghi ở ổ của máy Colab (`/content/yes_logs/run_*.log`) và giữ **mọi** lỗi của lệnh, kể cả dòng lệnh đã chạy;
  - chạy xong thì chép log lên thư mục output;
  - hiệp nào không ra `.vtt` thì in luôn 40 dòng cuối của log;
  - nếu chưa có Python của môi trường cài đặt (cell 3 chưa chạy) thì dừng và báo.
- **Cell 6:** đưa log từ `/content/yes_logs` vào file zip.
- Các notebook và output đổi sang `v8.34`.
- **Đã thử:** cú pháp mọi cell (bộ chuyển đổi của IPython). Một lệnh lỗi (`cd` vào thư mục không có) giờ để lại lỗi trong log.

## v8.33 (2026-12-09)
**Kiểm tra lại các giả định cho máy ảo FPT RTX PRO 6000; script chỉ cài trình biên dịch CUDA khi thật sự cần.**

- **Đã kiểm tra flash-attn trên RTX PRO 6000 (Blackwell, sm_120)** bằng cách tải bản dựng sẵn `flash_attn-2.8.3+cu12torch2.7cxx11abiTRUE-cp311` (bản `setup_env.sh` cài), rồi đọc các khối mã GPU trong file `.so`:
  - có mã cho **sm_80, sm_90, sm_100 và sm_120**, mỗi loại đủ 72/72 khối;
  - khớp với code của họ: bản 2.8.3 được dựng bằng CUDA 12.9.1, danh sách kiến trúc mặc định là `80;90;100;120`;
  - nên trên RTX PRO 6000, H100 hay B300 **không cần tự build flash-attn**. Các lỗi build sm_120 được báo trên GitHub (nvcc crash ở kernel backward) chỉ xảy ra khi tự build.
- **`scripts/fpt_yes_run.sh`:**
  - bỏ việc luôn cài `cuda-toolkit-12-8`. Image Blackwell của FPT có CUDA 13.1, nên bản cũ sẽ cài thêm vài GB không cần thiết;
  - giờ chỉ cài CUDA 12.8 rồi chạy lại khi bước dựng môi trường thất bại (tức là phải build flash-attn);
  - output ở `/data/output/yes_v8.33/`.
- **Thông tin FPT đã đọc trong tài liệu của họ** (docs.fptcloud.com):
  - đăng nhập bằng user `root`;
  - máy có ổ NVMe tạm vẫn bị **tính tiền khi đã tắt**: phải xóa máy để dừng tính tiền;
  - với ổ NVMe tạm, IP công khai (floating IP) có thể phải gán sau khi tạo, với cổng 22 → 22.
- Các notebook đổi tên sang `_v8.33`.

## v8.32 (2026-12-09)
**Luồng YES (SoccerNarrate-7B) cho trận Brazil–Norway trên máy ảo thuê FPT AI Factory** (1 × RTX PRO 6000 Blackwell 96 GB, Ubuntu 24.04). Chạy model giống `pipeline/yes_run.py` của v8.31: chỉ video, không metadata.

- **`scripts/fpt_yes_run.sh` (mới):** một lệnh làm từ đầu đến cuối, chạy lại được sau mọi lần dừng.
  1. kiểm tra GPU;
  2. kiểm tra video `1_720p.mp4`, `2_720p.mp4`;
  3. cài gói hệ thống và trình biên dịch CUDA 12.8, chỉ khi chưa có. Trình biên dịch chỉ dùng khi flash-attn dựng sẵn không chạy trên GPU này (Blackwell sm_120);
  4. môi trường Python bằng `paper/server/setup_env.sh infer` (torch 2.7.1 bản CUDA 12.8, transformers 4.57.1, flash-attn 2.8.3);
  5. tải weight;
  6. kiểm tra môi trường (`ALL OK`);
  7. chạy 2 hiệp song song (GPU từ 70 GB) và báo tiến độ mỗi 2 phút;
  8. in tốc độ và 20 câu đầu mỗi hiệp, nén `yes_output.tgz`.
  - `DURATION=600` để thử 10 phút mỗi hiệp. Chạy lại với `DURATION=0` thì tiếp từ phút 10.
- **Sửa `pipeline/yes_run.py`:** khi 2 hiệp chạy song song, hai tiến trình ghi đè `timing.json` của nhau nên mất số liệu một hiệp (lỗi này cũng có trong notebook v8.31). Giờ việc ghi có khóa file: đọc lại file rồi chỉ sửa phần của hiệp mình.
- Các notebook đổi tên sang `_v8.32`; output của notebook ở `video_test/output/yes_v8.32/`.
- **Đã thử trên máy** (backend giả, `FAKE=1`):
  - chạy lần lượt 2 hiệp × 120 giây, rồi chạy song song lên 180 giây: cả hai hiệp tiếp từ 02:00;
  - 2 hiệp ghi `timing.json` cùng lúc: 3/3 lần đủ cả hai hiệp.
- **Chưa thử trên GPU thật:** bước 3–6 (cài CUDA, dựng môi trường, có thể phải build flash-attn cho sm_120).

## v8.31 (2026-12-09)
**Pipeline chỉ luồng YES cho trận Brazil 1–2 Norway (World Cup 2026):** SoccerNarrate-7B chạy trên video, đúng như tác giả chạy. Không dùng metadata, không có đội hình trong đầu vào, không có luồng NO, chưa chấm điểm.

- **`pipeline/yes_run.py` (mới):**
  - **Đầu vào:** thư mục video (`1_720p.mp4`, `2_720p.mp4`).
  - **Đầu ra:**
    - `<hiệp>_720p.vtt`: mỗi giây một dòng, định dạng gốc của SoccerNarrate;
    - `<hiệp>_720p.txt`: ghép thành câu, kèm giờ trong video (`mm:ss`), để đọc và đối chiếu với video;
    - `timing.json`: số giây tính cho 1 giây video, GPU, các điểm chạy tiếp.
  - Giải mã giống script benchmark của họ (`SoccerNarrateBackend`); previous text rỗng.
  - **Hiệp bị ngắt giữa chừng:** chạy lại thì tiếp từ giây đã có; model nhận lại những câu cuối nó đã nói. Hiệp đã xong không chạy lại (`--overwrite` để chạy lại).
  - **Hiệp đã chạy ngắn hơn yêu cầu** (ví dụ bản thử 10 phút): chạy tiếp từ cuối của nó.
  - Báo tiến độ mỗi 2 phút. `--fake` để thử không cần model.
- **Notebook mới `notebooks/colab_yes_brazil_norway_v8.31.ipynb`** (A100), 6 cell:
  1. cấu hình;
  2. Drive, code, tìm video 720p, kiểm tra GPU (T4 thì dừng);
  3. cài môi trường;
  4. lấy weight từ cache;
  5. chạy nền và báo tiến độ (2 hiệp song song nếu GPU từ 70 GB trở lên);
  6. tốc độ, 60 câu đầu mỗi hiệp, nén thành `yes_output_v8.31.zip`.
  - Kết quả ở `video_test/output/yes_v8.31/<trận>/`.
- Các notebook khác đổi tên sang `_v8.31`.
- **Đã thử trên máy** (backend giả):
  - bị ngắt ở giây 250, chạy lại thì tiếp từ 04:10, đủ 600 giây không thiếu không trùng;
  - chạy lại lần nữa thì bỏ qua (đã xong);
  - từ file `.vtt` thật của SoccerNarrate (Man City–Chelsea hiệp 1), file `.txt` có 413 câu từ 2838 giây có lời;
  - cú pháp mọi cell đã kiểm tra bằng bộ chuyển đổi của IPython.

## v8.30 (2026-12-09)
**Chạy luồng YES trên cả trận Brazil–Norway trên Colab và lấy toàn bộ kết quả.** Mỗi hiệp mất khoảng 2 giờ trên L4, nên cần chạy tiếp được sau khi bị ngắt, có báo tiến độ và có đo tốc độ.

- **Chạy tiếp sau khi bị ngắt** (`pipeline/test_pipeline.py`):
  - SoccerNarrate ghi `.vtt` từng giây trong lúc chạy, nên khi chạy lại, hiệp đang dở **chạy tiếp từ giây đã có** thay vì chạy lại từ 0 (dùng `skip_first_chunk` trong code của họ).
  - Trạng thái streaming cũ bị mất: model nhận lại đội hình + khoảng 60 từ cuối nó đã nói làm "previous text".
  - Phần chạy tiếp được ghi vào `<hiệp>_720p.vtt.part.seg<giây>` rồi ghép vào `.part`. Bị ngắt nhiều lần vẫn ghép đúng.
  - `--no_resume` để chạy lại từ 0; `--overwrite` xoá cả phần đang dở.
- **Báo tiến độ:** cứ `--progress_every` giây (mặc định 120) in ra số phút video đã xong, số giây tính cho mỗi giây video, thời gian còn lại.
- **Đo tốc độ:** `<out>/yes/<hiệp>_timing.json` ghi GPU, thời gian tính, số giây tính cho mỗi giây video, và các điểm chạy tiếp. `check_yes` đưa bảng "Tốc độ của SoccerNarrate" vào `summary.md`. Số này dưới 1 nghĩa là nhanh hơn thời gian thực, điều kiện cần cho bình luận trực tiếp.
- `--no_check`: chạy `--only_yes` mà chưa kiểm tra (khi 2 hiệp chạy song song thì kiểm tra một lần sau khi cả hai xong).
- `yes_flow/run_yes.py`: `SoccerNarrateBackend.run()` và `FakeBackend.run()` nhận thêm `start` (giây bắt đầu).
- **Notebook mới `notebooks/colab_yes_full_v8.30.ipynb`** (A100):
  - **cell 2:** kiểm tra GPU (T4 thì dừng); GPU từ 70 GB trở lên (A100 80 GB, H100) thì 2 hiệp chạy song song;
  - **cell 4:** lấy weight từ cache mà cell 3 đã tải, không tải lại 16,6 GB;
  - **cell 5:** chạy nền, báo tiến độ mỗi 2 phút. Dừng cell không dừng việc chạy; chạy lại cell thì chỉ xem tiếp tiến độ;
  - **cell 6:** `check_yes` cả trận;
  - **cell 7:** pipeline đầy đủ (câu sự kiện YES + câu nền NO khuôn mẫu, miễn phí) trên cùng `.vtt`;
  - **cell 8:** nén tất cả thành `results_v8.30.zip` để tải về.
  - Kết quả ở `video_test/output/yes_full_v8.30/<trận>/`.
- Các notebook khác đổi tên sang `_v8.30`; `colab_yes_only` và `colab_test_pipeline_sn` ghi kết quả vào thư mục `_v8.30`.
- **Đã thử trên máy** (backend giả, metadata Brazil–Norway):
  - bị ngắt ở giây 400, chạy lại thì tiếp từ 06:40;
  - bị ngắt 2 lần (giây 200 và 400), lần chạy thứ 3 ghép đủ 600 cue, không thiếu, không trùng giây;
  - 2 hiệp chạy song song bằng 2 tiến trình vào cùng thư mục, sau đó `check_yes` và pipeline đầy đủ chạy đúng;
  - cú pháp mọi cell của 3 notebook đã kiểm tra bằng bộ chuyển đổi của IPython.
- **Giới hạn:**
  - giây chạy tiếp không giống hệt một lần chạy liền mạch (mất trạng thái streaming); các giây này được ghi trong `summary.md`;
  - phần đang chạy dở lúc bị ngắt không được tính giờ;
  - pipeline đầy đủ (cell 7) vẫn đặt câu hết hiệp / hết trận của luồng NO theo độ dài video (chưa sửa).

## v8.29 (2026-12-09)
**Bước 1 của so sánh: chỉ chạy luồng YES (SoccerNarrate) rồi kiểm tra với diễn biến thật của trận.** Chưa chạy luồng NO. Mục đích: xem SoccerNarrate có bắt đúng sự kiện không, có bỏ lỡ sự kiện nào không, và câu nền có đúng không.

- **`pipeline/check_yes.py` (mới).**
  - **Đầu vào:** file `.vtt` của SoccerNarrate và metadata của trận.
  - **Đáp án** (chỉ dùng để chấm, pipeline không đọc):
    - **FIFA:** `metadata/<trận>/raw/timeline.json`. Giờ của từng sự kiện tính tới giây, bằng dấu thời gian trừ giờ bắt đầu hiệp; đội và cầu thủ lấy từ `events.csv`. Nếu không có `raw/` thì dùng `events.csv` (chỉ chính xác tới phút).
    - **SoccerNet:** `Labels-v2.json` (17 lớp, theo giờ video), cộng `Labels-caption.json` cho thay người.
  - **Độ lệch video so với đồng hồ trận:**
    - với FIFA, tự tìm độ lệch khớp nhiều sự kiện nhất (lấy giá trị giữa của khoảng hoà điểm), hoặc nhập tay bằng `--offset 1=20,2=15`;
    - với Labels-v2, độ lệch bằng 0.
  - **Sự kiện:**
    - sự kiện thật ở giây v được tính là **bắt được** nếu SoccerNarrate nói đúng loại đó trong [v − 10 s, v + 20 s] (recall, độ trễ);
    - mỗi câu sự kiện được tính là **có thật** nếu có sự kiện thật cùng loại ở gần (precision);
    - câu hô bàn thắng chỉ đúng khi có bàn thắng thật;
    - FIFA không ghi đủ mọi loại sự kiện (ném biên, phát bóng, đá phạt, phần lớn phạm lỗi), nên câu thuộc các loại này được đánh dấu `CHECK` (cần xem video), không tính là sai.
  - **Câu nền** (mọi câu ngoài câu sự kiện), kiểm tra các thông tin sau:
    - **tên:** có trong trận không, cầu thủ có đang trên sân lúc đó không;
    - **tỉ số:** "2-1", "goalless", "all square", "<đội> lead", so với tỉ số thật tại giây đó;
    - **đồng hồ:** "30th minute", "20 minutes gone", "ten minutes left", lệch quá 3 phút là sai;
    - **giải đấu:** ví dụ "this Premier League game" trong một trận World Cup;
    - **sân;**
    - **đội khác;**
    - **lịch sử, kỷ lục, chuyển nhượng:** không kiểm được bằng dữ liệu trận.

    Mỗi câu được kết luận: `WRONG` > `DOUBT` > `OK` > `UNVERIFIABLE` > `PLAY` (chỉ mô tả lối chơi, phải xem video).
  - **Kết quả:**
    - `summary.md`;
    - `yes_review.txt`: toàn bộ lời SoccerNarrate theo giờ video kèm kết luận, có chèn các sự kiện bị bỏ lỡ;
    - `events_truth.csv`;
    - `events_yes.csv`, có cột `manual` để ghi tay sau khi xem video;
    - `background.csv`.
- **`pipeline/test_pipeline.py`:** thêm `--only_yes`. Chạy luồng YES (dùng lại `.vtt` nếu đã có), rồi chạy `check_yes`, kết quả ghi vào `<out>/check_yes/`. Có thêm `--labels_dir` và `--offset`.
- **`yes_flow/event_lines.py`:**
  - mỗi câu sự kiện có thêm `t_last` (giây của cue cuối), để tách phần câu nền;
  - các từ chỉ số ("Twelve minutes gone") không còn bị coi là tên.
- **Notebook mới `notebooks/colab_yes_only_v8.29.ipynb`:**
  - cell 2 tìm các `.vtt` đã chạy trước đó trên Drive (ví dụ bản 10 phút của v8.28) và dùng lại nếu đủ dài; khi đó không cần GPU (bỏ qua cell 3–4);
  - cell 5 chạy `--only_yes`;
  - cell 6 hiện `summary.md` và `yes_review.txt`;
  - cell 7 kiểm tra lại với độ lệch tự nhập.
- Notebook test pipeline đổi tên thành `colab_test_pipeline_sn_v8.29.ipynb`, kết quả ghi vào `output/test_pipeline_v8.29/`. Các notebook khác chỉ đổi tên sang `_v8.29`.
- **Đã thử trên máy:**
  - **Man City 3–0 Chelsea**, file `.vtt` thật của SoccerNarrate, đáp án Labels-v2:

    | | Hiệp 1 | Hiệp 2 |
    |---|---|---|
    | Sự kiện thật bắt được (mọi loại) | 26/108 (24%) | 25/121 (21%) |
    | Bàn thắng bắt được | 1/1 | 0/2 |
    | Thẻ vàng bắt được | 1/2 | 4/4 |
    | Câu hô bàn thắng có thật | 1/1 | 0/7 |
    | Câu nền có thông tin sai | 140/410 câu (34%) | 60/361 câu (17%) |
    | Câu nền chỉ mô tả lối chơi (phải xem video) | 31% | 38% |

    - Tên bị đánh dấu sai đúng với thực tế: Otamendi, De Bruyne và Pedro chưa có mặt ở hai đội ngày 16/08/2015; Courtois bị treo giò; trọng tài là Atkinson, không phải Clattenburg.
    - Ném biên, bóng ra ngoài và phá bóng gần như không được bình luận (0–13%).
  - **Brazil–Norway**, file `.vtt` giả: lệch 20 s, có sự kiện thật, một bàn thắng giả, và câu nền đúng / sai biết trước. Mọi kết luận khớp, độ lệch tự tìm được là +18 / +20 s.
  - Pipeline đầy đủ trên Man City–Chelsea cho đúng số của v8.28 (68 / 87 câu sự kiện, 9 / 12 tên đổi thành "the player").
- **Giới hạn:**
  - câu `PLAY` và câu `CHECK` chỉ kiểm được bằng cách xem video;
  - thông tin lịch sử, kỷ lục, chuyển nhượng cần nguồn ngoài;
  - tên đồng bình luận viên ("Steve") bị tính là tên không có trong trận.

## v8.28 (2026-12-08)
**Test pipeline mới cho 1 trận**, chạy như trận đang đá trực tiếp (không biết trước tương lai):
- **luồng YES:** SoccerNarrate-7B, weight tải từ Hugging Face; **chỉ giữ câu sự kiện**;
- **luồng NO:** nói **toàn bộ câu nền** từ metadata trước trận.

Lý do: câu nền của SoccerNarrate là kiến thức của các mùa nó được học (2014–2017), nên hay sai (ví dụ trận Man City–Chelsea: Pedro, Courtois, trọng tài Clattenburg). Metadata crawl trước trận thì đúng với trận đang đá.

- **`pipeline/test_pipeline.py` (mới):** đầu vào là metadata của trận (crawl trước giờ bóng lăn) và video 2 hiệp.
  1. **Đội hình** (`lineups.csv`) được đưa vào phần "previous text" của SoccerNarrate, và cũng là danh sách tên được phép nói.
  2. **Luồng YES** (`--yes sn`): SoccerNarrate-7B chạy trên video, dùng lại `yes_flow/run_yes.py`.
     - Weight `JiaZihan1/SoccerNarrate-7B` được tải về `--weights_dir` lần đầu.
     - `--yes vtt` dùng file `.vtt` có sẵn; `--yes fake` không cần model, để thử chuỗi xử lý.
  3. **Câu sự kiện** (`yes_flow/event_lines.py`): xem mục dưới.
  4. **Luồng NO:** `commentary/no_flow_v2.py --no_events --live --continuous`.
     - Một thông tin được nhắc lại sau `--fill_reuse` giây (mặc định 600).
     - `--no_llm openai` để gpt-4o-mini viết lại câu (tốn phí).
  5. **Scheduler**, chế độ mới `events`: xem mục dưới.
  6. **Kết quả:**
     - `<out>/timeline/commentary_timeline.json` (+ `.txt`), đúng định dạng `voice/tts_v2.py` đọc được;
     - `<out>/report.json`;
     - giọng đọc khi có `--tts openai|kokoro` (mặc định không đọc).
  - Bước đã xong thì dùng lại (file `.vtt` đủ cả hiệp, bộ câu NO): chạy lại đúng lệnh sau khi bị ngắt.
- **`yes_flow/event_lines.py` (mới):** tách câu sự kiện từ output YES, chỉ dùng những gì đã nói đến giây đó.
  - Bỏ các từ lặp lại từ cue trước ("touch. touch.").
  - Một cue có loại sự kiện mới sẽ mở một câu: lấy thêm tối đa 2 cue trước, rồi đọc tiếp đến hết câu (tối đa 3 cue sau).
  - **Bỏ chữ "goal" không phải bàn thắng vừa xảy ra:** "both teams can score", "easy to score", "need a goal", "the face of the goal", "can find an equaliser".
  - **Kiểm tra tên** với đội hình (`yes_flow/names.py`): tên không có trong trận đổi thành "the player"; tên viết sai được sửa theo đội hình.
  - Tên ở đầu câu cũng được kiểm tra; quốc tịch ("The Scotsman", "Argentinean") không bị coi là tên.
  - Mọi giây còn lại là câu nền và bị bỏ.
- **`yes_flow/roster.py`:** thêm `pre_kickoff_from_metadata()`.
  - Lấy đội hình, HLV, trọng tài, sân, ngày, vòng từ thư mục metadata (`fifa_crawl`, `prepare_metadata`, `soccernet_adapter`), dùng cho trận mới không có `Labels-caption.json`.
  - Không đọc tỉ số, khán giả, sự kiện.
- **`yes_flow/yes_events.py`:** thêm 3 loại P3 cho 3 lớp nhãn Labels-caption trước đây chưa có: `whistle` (hết hiệp / hết trận), `injury`, `addedtime` (bù giờ).
- **`yes_flow/names.py`:** "Didn't", "Couldn't" (mọi dạng n't / 're / 've / 'll / 'd / 'm) không còn bị coi là tên.
- **`voice/live_scheduler.py`:**
  - chế độ mới `events`: mọi sự kiện P1–P4 ngắt câu NO ở chỗ ngắt câu gần nhất; P1 có câu hô đọc sẵn;
  - thêm `defaults()` để code khác gọi `simulate()`;
  - các chế độ cũ không đổi: chạy lại trận Man City–Chelsea cho đúng số cũ (5 câu NO, 84% thời gian có tiếng nói).
- **Notebook mới `notebooks/colab_test_pipeline_sn_v8.28.ipynb`** (A100; L4 chạy được đoạn thử): cell 1 → 6.
  - Cell 1: cấu hình (trận, `DURATION = 600` để thử 10 phút mỗi hiệp).
  - Cell 3: cài môi trường (`scripts/colab_setup.sh`).
  - Cell 4: tải weight.
  - Cell 5: chạy pipeline.
  - Cell 6: timeline, báo cáo.
  - Cell 7 (tuỳ chọn, tốn phí): giọng đọc OpenAI cho đoạn demo.
  - Notebook cũ `colab_test_pipeline` (model DeLTA cũ) giữ nguyên.
- **Đã thử trên máy (không GPU, câu NO dùng khuôn, không tốn phí):**
  - **Man City 3–0 Chelsea**, file `.vtt` thật của SoccerNarrate, metadata từ `soccernet_adapter`:

    | | Hiệp 1 | Hiệp 2 |
    |---|---|---|
    | Giây YES có nói | 2838 | 2810 |
    | Câu sự kiện | 68 (P1 2, P2 19, P3 44, P4 3) | 87 (P1 7, P2 25, P3 44, P4 11) |
    | Câu nền YES bị bỏ | 2539 s | 2397 s |
    | Tên không có trong trận → "the player" | 9 | 12 |
    | Thời gian có tiếng nói | 28% | 15% |
    | Im lặng dài nhất | 41,7 s | 60,4 s |
    | Sự kiện bị bỏ vì chờ lâu | 0 | 0 |

    - Leak check của luồng NO: 0 câu.
    - Bàn thắng thật ở hiệp 1 (31:00) được bắt đúng (31:02). 6 chữ "goal" giả bị bỏ.
    - Hiệp 2 còn 7 câu "goal" mà model nói sai, trong khi 2 bàn thật (33:43, 39:12) model không nói. Đây là giới hạn của SoccerNarrate, bộ lọc không sửa được.
  - **Brazil 1–2 Norway** (metadata FIFA, `--yes fake`, 10 phút mỗi hiệp): chuỗi xử lý chạy hết.
    - Đội hình đưa vào model dài 295 token (dưới 512).
    - Thời gian có tiếng nói 52% / 71%. Leak check 0.
  - **Còn yếu:**
    - Metadata của trận SoccerNet (`soccernet_adapter`) không có phong độ, đối đầu, BXH, và ở chế độ `--live` luồng NO không đọc lại đội hình sau giờ nghỉ. Vì vậy hiệp 2 có ít câu NO (15% thời gian có tiếng nói).
    - Trận crawl từ FIFA có nhiều thông tin hơn.
    - Câu YES bị "dính chữ" (ví dụ "StillIvanovic,putit") vẫn được đọc nguyên văn.
- **Chưa chạy SoccerNarrate thật** trong pipeline này: cần GPU (notebook mới).
- Đổi tên các notebook sang `_v8.28`.

## v8.27 (2026-12-08)
Thêm cách tải bộ **SoccerNet-v3** (`Frames-v3.zip` + `Labels-v3.json`, 400 trận train/valid/test, khoảng 47 GB) từ Hugging Face lên Google Drive trên Colab.

- **Dữ liệu:** giống đoạn code `SoccerNetDownloader(LocalDirectory="soccernetv3").downloadGames(files=["Labels-v3.json", "Frames-v3.zip"], split=["train","valid","test"], task="frames")`.
  - `Frames-v3.zip` nằm ở `SoccerNet/SoccerNet_raw_HQ`, nhánh `frames-v3`. Repo này cần quyền, cùng quyền với video 720p.
  - `Labels-v3.json` nằm ở `SoccerNet/SN-Labels` (công khai).
- **Script mới** `features/download_v3.py`:
  - tải từng file về ổ tạm Colab, chép lên Drive dưới tên `.part`, kiểm tra kích thước rồi đổi tên;
  - file đã đủ trên Drive thì bỏ qua, nên chạy lại được khi Colab ngắt;
  - `--dry_run` chỉ in số file và dung lượng cần tải.
- **Notebook mới** `notebooks/colab_download_v3_v8.27.ipynb`:
  - lưu vào `MyDrive/soccer_project/soccernetv3/<giải>/<mùa>/<trận>/`;
  - chạy cell 1 → 6.
- **Đã thử trên máy:**
  - chạy `--dry_run` với thư mục `soccernetv3` có sẵn: script thấy đủ 400 trận trên Hugging Face (800 file, 47,4 GB), nhận ra 349 file đã có (59 zip + 290 nhãn);
  - tải thật 1 file `Frames-v3.zip`: file nằm đúng chỗ, chạy lại thì script bỏ qua file đó.
- Đổi tên các notebook sang `_v8.27`.

## v8.26 (2026-12-06)
Sửa bước kiểm tra sau khi gửi xong một file zip. Lần chạy thật đầu tiên trên Colab dừng với `size on Drive None != 92750895631` khi `SoccerNet_test.zip` vừa gửi xong.

- **Nguyên nhân:** khi nhận byte cuối, Drive trả về thông tin file chỉ gồm `id` và `name`, **không có `size`**, trừ khi yêu cầu trường đó (`fields`). Bước kiểm tra đọc `size` từ câu trả lời này, nên được `None`. Máy chủ Drive giả lập dùng để thử luôn trả `size`, nên không thấy lỗi.
- **File không hỏng:** Drive chỉ tạo file khi đã nhận đủ byte. `SoccerNet_test.zip` (92,75 GB) đã nằm đủ trên Drive. **Không xoá nó.** Lời khuyên "Delete it on Drive" trong thông báo lỗi là sai trong trường hợp này.
- **Sửa** (`drive_zip_upload.py`):
  - khi bắt đầu gửi thì yêu cầu `fields=id,name,size`;
  - nếu câu trả lời vẫn không có `size` thì hỏi lại bằng `files.get`;
  - đọc lại phần cuối file bằng khoảng byte cụ thể (`bytes=<đầu>-<cuối>`).
- **File đã gửi xong nhưng chưa được kiểm tra** (đúng trường hợp `SoccerNet_test.zip`):
  - khi chạy lại, script thấy file trên Drive đúng kích thước nên coi là xong, không gửi lại;
  - script đọc lại danh mục cuối file (tên, kích thước, CRC của từng file con) từ Drive và so với trạng thái đã lưu, rồi in `checked ... (read back from Drive)` và gửi tiếp các file còn lại.
- **Đã thử** trên máy chủ Drive giả lập, đã sửa để giống Drive thật (cuối lượt gửi không trả `size` nếu không yêu cầu):
  - code v8.25 cho đúng lỗi như trên Colab;
  - sau đó code v8.26 nhận file test là xong, kiểm tra đọc lại khớp, gửi `val` và `train`;
  - lần chạy cuối báo đủ 3 file, không có file trùng.
- Đổi tên các notebook sang `_v8.26`.

## v8.25 (2026-12-06)
Gom toàn bộ code của paper vào `paper/`, và viết hướng dẫn chạy cho người chạy server.

- **`paper/` chạy độc lập:** 2 code của luồng YES (code 1: weight gốc trên 45 trận test; code 2: train lại, train 347 / val 45 / test 45; đều là code của tác giả, chưa cải tiến) không còn import gì ngoài `paper/`.
  - Thư mục mới `paper/sn_common/`, chép từ `yes_flow/`: `games.py`, `sn_compat.py`, `vtt.py`, `media.py` (`video_seconds`), và `lists/` (`snarr_eval_45`, `snarr_train`, `split3_val45`, `split3_train`). Sửa `yes_flow/` từ nay không làm đổi code của paper.
  - `paper/server/*`, `paper/baseline_yes/{prepare_split,status,summarize,sn_compat}.py`, `compat_site/sitecustomize.py`, `config.sh` (`COMPAT_PATH`), `infer_and_eval.sh` (`PYTHONPATH`) đọc từ `paper/sn_common`.
  - `modal_app.py` và `run_eval.sh` (cách chạy cũ) giữ nguyên.
- **Hướng dẫn mới** `paper/server/README.md`, viết cho người chạy server: hai code là gì, server cần gì, lấy code, chép zip từ Drive bằng rclone (cả trường hợp thư mục được chia sẻ), **gắn API giám khảo Qwen3** (OpenRouter, kiểm tra bằng `check_judge.py`), **gắn mã Hugging Face** (khi nào cần: chỉ kho video `SoccerNet/SoccerNet_raw_HQ` bắt buộc token đã được SoccerNet duyệt; weight, StreamingVLM, SoccerNarrate-Data đều public), chạy bằng tmux, các bước script in ra, thời gian, theo dõi, kết quả, gửi lại kết quả, bảng lỗi thường gặp, nội dung `paper/`.
- `paper/README.md`: trỏ tới hướng dẫn, bảng thư mục mới.
- `paper/.gitattributes`: file `.sh` luôn xuống dòng LF. Với CRLF (lấy code trên Windows rồi nén gửi đi), bash dừng ngay ở `set -euo pipefail`. Lỗi này đã gặp khi thử ở máy local.
- **Kế hoạch nén trên Drive không đổi:** các danh sách trong `sn_common/lists/` giống từng byte bản cũ (cả trong git), nên tổng dung lượng của 3 file zip giữ nguyên. Notebook nén đang chạy trên Colab, nếu lấy code mới, vẫn gửi tiếp file dở. Dòng chú thích do `make_split.py lists` ghi được giữ nguyên chữ vì lý do này.
- **Đã kiểm tra lại sau khi chuyển:**
  - mọi script `--help` chạy;
  - `make_split.py lists` cho lại đúng các danh sách cũ;
  - `make_split.py data` cho 3 file train / val / DPO giống từng byte bản trước;
  - `fetch_data.py` giải nén đúng;
  - kế hoạch nén giống từng byte;
  - trong Linux container: toàn bộ quy trình suy luận → chấm (giám khảo giả lỗi 30%) → bảng chạy đến `DONE`, 7/7 cửa sổ được chấm;
  - bản vá tương thích qua `sitecustomize` được nạp (tắt bằng `SN_COMPAT=0` thì không), và code suy luận của tác giả import được.
- Đổi tên các notebook sang `_v8.25`.

## v8.24 (2026-12-06)
Rà soát lại 2 code chạy trên server; sửa phần chấm bằng giám khảo Qwen3.

- **Lỗi tiềm ẩn:** khi một lần gọi API giám khảo vẫn lỗi sau 3 lần thử (của tác giả), script chấm của họ in `[judge_error]`, **bỏ qua cửa sổ đó** và tính metric trên phần còn lại. Nếu API bị giới hạn tần suất, Recall / Precision sẽ được tính trên một phần tập test mà không ai biết.
- **Sửa** (`infer_and_eval.sh`, dùng chung cho code 1 và code 2): chạy lại giám khảo cho đến khi một lượt không còn lỗi, tối đa `JUDGE_ROUNDS=4` lượt. Script của họ giữ các cửa sổ đã chấm trong `.jsonl` và chỉ hỏi lại các cửa sổ còn thiếu, nên không tốn thêm tiền cho phần đã chấm.
- `paper_table.py`: ghi `x of y windows judged`. Nếu chưa đủ thì thêm `WARNING: NOT ALL WINDOWS JUDGED` vào `metrics.md`.
- **Đã thử trong Linux container** với một giám khảo giả hay báo lỗi HTTP 500:
  - 20% lỗi: các lần thử của họ đủ, 7/7 cửa sổ;
  - 35% lỗi: lượt 1 còn thiếu 1 cửa sổ, lượt 2 chấm bù, 7/7;
  - 60% lỗi: sau 4 lượt vẫn thiếu 2 cửa sổ, bảng in cảnh báo.
- **Đã soát, không cần sửa:**
  - cấu hình ZeRO-3 của tác giả lưu trọng số đầy đủ (`stage3_gather_16bit_weights_on_model_save: true`) và processor vào checkpoint, nên checkpoint SFT dùng được cho DPO và checkpoint DPO dùng được cho suy luận;
  - đường dẫn video trong dữ liệu DPO (`SoccerNet/videos/...`) được nạp qua `DATASET_PATH`, trỏ tới symlink `data/SoccerNet/videos`;
  - train không tải gì từ Hugging Face (`HF_HUB_OFFLINE=1` không gây lỗi);
  - tên biến môi trường của giám khảo (`QWEN_API_URL`, `QWEN_API_KEY`, `QWEN_MODEL`) đúng với script chấm của họ.
- Đổi tên các notebook sang `_v8.24`.

## v8.23 (2026-12-06)
Sửa notebook nén: cell 4 báo `0 zip files ... ALL ZIPS DONE` mà không gửi gì lên Drive.

- **Nguyên nhân:** notebook gọi script bằng `%run`. Sau khi chạy xong, `%run` chép mọi biến của script vào notebook, trong đó có `SETS` (một dict). Biến này ghi đè `SETS = "test45 val45 train"` của notebook. Vì vậy cell tiếp theo truyền `--sets` toàn chữ vô nghĩa, kế hoạch rỗng, và script vẫn in "ALL ZIPS DONE". Cell 3 chạy đúng vì là lần `%run` đầu tiên. **Không có gì bị gửi hay bị hỏng trên Drive.**
- **Sửa:**
  - notebook nạp script như một module và gọi `pack(...)` → `pack_drive_dataset.cli([...])`, không còn chép biến nào vào notebook;
  - `--sets` chỉ nhận `labels test45 val45 train`, giá trị khác thì báo lỗi ngay;
  - kế hoạch rỗng thì dừng và báo lỗi, không in "ALL ZIPS DONE".
- Đã thử: gọi cell 3 → 4 → 5 liên tiếp trong cùng một tiến trình Python (như kernel Colab) với Drive giả lập. Cả 3 file được gửi và kiểm tra, cell 5 báo đủ 3 file `done`, `SETS` của notebook giữ nguyên.
- Đổi tên các notebook sang `_v8.23`.

## v8.22 (2026-12-06)
Sửa bản full (`MODE = "full"`): bỏ qua các thư mục ẩn.

- **Lỗi:** lần chạy đầu trên Colab đếm 502 "thư mục trận", trong đó có 2 thư mục bộ đệm tải về của Hugging Face (`.cache/huggingface/download`, `.cache/huggingface/trees`), không phải trận đấu. Các file trong đó sẽ bị đưa vào `SoccerNet_full.zip`.
- **Sửa:** `pack_drive_dataset.py --mode full` bỏ qua thư mục có tên bắt đầu bằng dấu chấm, ở mọi cấp (giải / mùa / trận). Bản full còn 500 trận. Bản chia không bị ảnh hưởng, vì chỉ lấy các trận trong 3 danh sách.
- Đã thử trên Drive giả lập có thư mục `.cache/huggingface/...`: không còn file nào của `.cache` trong kế hoạch.
- Kế hoạch đổi, nên file đang gửi dở của lần chạy trước sẽ được gửi lại từ đầu (script nhận ra tổng dung lượng khác).
- Đổi tên các notebook sang `_v8.22`.

## v8.21 (2026-12-06)
Nén **mỗi tập thành đúng một file zip**, theo yêu cầu: bản chia = 3 file train / val / test, bản full = 1 file. Không còn các file chia phần 40 GB.

- **Bản chia** (`MODE = "split"`), thư mục `soccer_project/dataset_split3/`: `SoccerNet_train.zip` (347 trận), `SoccerNet_val.zip` (45 trận), `SoccerNet_test.zip` (45 trận). Mỗi trận có 2 video 720p, `Labels-v2.json` và `Labels-caption.json`; mỗi file zip kèm 3 danh sách split. Không còn `SoccerNet_labels.zip` riêng. Dùng cho code 2.
- **Bản full** (`MODE = "full"`), thư mục `soccer_project/dataset_full/`: một file `SoccerNet_full.zip` chứa mọi trận trên Drive. Dùng cho code 1.
- **Cách ghi mới** (`paper/server/drive_zip_upload.py`): file zip được tạo trong lúc gửi và đi thẳng lên Drive bằng API, kiểu tải lên nối tiếp được (resumable upload).
  - Ghi qua thư mục Drive gắn trên Colab không làm được file 690 GB / 1 TB, vì Colab giữ file trên ổ của nó (khoảng 100–200 GB) trước khi gửi.
  - Nội dung zip luôn ra **đúng cùng các byte** (ngày giờ cố định), nên khi Colab mất kết nối hoặc chạm giới hạn ngày của Drive, chạy lại sẽ **tiếp tục từ byte cuối Drive đã nhận**, không làm lại từ đầu. Trạng thái nằm ở `soccer_project/dataset_*_state/`.
  - Drive chỉ tạo file khi nhận đủ, nên trong thư mục không bao giờ có file zip hỏng. Xong mỗi file, script đọc lại kích thước và phần cuối (danh sách mọi file kèm CRC) để so.
  - Giới hạn 750 GB/ngày: Google cho file đang tải lên khi vượt giới hạn được tải xong, nên script luôn bắt đầu file đầu tiên của lần chạy; các file sau chỉ bắt đầu nếu còn dưới `--budget_gb`.
  - Định dạng: zip lưu nguyên (không nén), Zip64, UTF-8. Đọc được bằng Python zipfile, `unzip` 6.0 và 7-Zip.
- `pack_drive_dataset.py`: mặc định mới `--part_gb 0` = một file mỗi tập. `--part_gb N` vẫn làm cách cũ (file chia phần ghi qua thư mục gắn).
- `fetch_data.py` (server): nhận ra `SoccerNet_test/val/train.zip` và `SoccerNet_full.zip`, vẫn đọc được các file chia phần cũ. Mọi trường hợp đều chỉ giải nén các trận cần, có kiểm tra CRC; bỏ tuỳ chọn `--verify` (không còn cần).
- Notebook `colab_pack_dataset_v8.21.ipynb`: thêm `auth.authenticate_user()` (để ghi bằng API); chạy script bằng `%run`.
- **Đã kiểm tra trên máy local:**
  - zip có file lớn hơn 4 GB: Python zipfile `testzip`, `unzip -t` và `7z t` trong Linux container đều không lỗi; bắt đầu tạo từ bất kỳ byte nào cũng ra đúng các byte của bản đầy đủ;
  - với một máy chủ Drive giả lập (15% lần gửi bị lỗi 503, đôi khi chỉ nhận một phần chunk): ngắt giữa chừng rồi chạy lại thì gửi tiếp; dừng đúng khi chạm `--budget_gb`; cả 3 file chia và file full trên Drive giả lập trùng từng byte với bản tạo trên máy;
  - `fetch_data.py` với cả 3 kiểu (3 file chia, 1 file full, file chia phần cũ): code 1 chỉ giải nén 45 trận test, chạy lại thì bỏ qua file đã có.
- **Chưa thử với Google Drive thật** (cần đăng nhập Google trong Colab). Lần chạy đầu tiên trên Colab chính là phép thử: xem cell 3 và các dòng tiến độ.
- Đổi tên các notebook sang `_v8.21`.

## v8.20 (2026-12-06)
Sửa cách script nén nhận biết file zip đã xong, sau khi Colab bị ngắt giữa lúc nén `test45_part03`.

- **Lỗi tiềm ẩn:** trước đây một file zip được coi là xong nếu đúng tên và đúng kích thước đã ghi. Nếu đổi `--part_gb` giữa chừng, các file được chia lại nhưng vẫn mang tên cũ, nên một file có thể bị bỏ qua nhầm dù chứa trận khác.
- **Sửa:** file chỉ được coi là xong khi đúng kích thước **và** đúng danh sách trận của lần chia hiện tại; nếu khác thì làm lại. Danh sách trận được ghi vào `done` trong manifest.
  - Với manifest cũ (v8.17–v8.19, không có danh sách trận ở `done`), so với kế hoạch đã lưu trong manifest, nên **lần chạy đang dở của người dùng vẫn làm tiếp bình thường** (giữ `PART_GB = 40`).
- Script in cảnh báo khi trên Drive còn các file zip của lần chia cũ, không thuộc kế hoạch hiện tại. Script không bao giờ tự xóa file.
- **Đã kiểm tra trên bản giả lập Drive:**
  - manifest cũ và cùng `part_gb`: 11/11 file được nhận là xong;
  - đổi `part_gb`: 3 file có cùng danh sách trận được giữ, 5 file train làm lại, 3 file cũ bị báo là không thuộc kế hoạch;
  - chạy lại lần nữa: tất cả đã xong.
- Đổi tên các notebook sang `_v8.20`.

## v8.19 (2026-12-06)
Mỗi code đi với một bộ dữ liệu: **bản full, không chia → code 1**; **bản chia train / val / test → code 2**. Ghi rõ cả hai đều không phải bản cải tiến.

- **Code 1** (`run_test45_pretrained.sh`, weight gốc trên 45 trận test) dùng **bản zip full, không chia** (`zips_full/SoccerNet_full_partNN.zip`). Code tự chọn 45 trận test theo danh sách của tác giả.
- **Code 2** (`run_retrain_split.sh`, train lại) dùng **bản zip chia** (`zips/`: labels, test45, val45, train). Code, dữ liệu và siêu tham số là của tác giả, chỉ đổi cách chia: tác giả gộp train + valid và theo dõi loss trên test; ở đây giữ riêng 45 trận val.
- `fetch_data.py`: với bản full, **chỉ giải nén các trận cần** (code 1: 45 trận, khoảng 92 GB, thay vì toàn bộ khoảng 995 GB). Dùng `zipfile` (kiểm tra CRC khi giải nén); file đã có và cùng kích thước thì bỏ qua.
  - Đã thử trên bản zip full giả lập gồm 439 trận: chỉ 45 trận test được giải nén.
- `paper/server/README.md`, phần đầu hai file `.sh` và notebook đóng gói: ghi rõ bộ zip nào dùng cho code nào, và dung lượng ổ đĩa cho code 1 khi dùng bản full (khoảng 1,2 TB). Sửa đường dẫn `cd soccer_project` (thư mục gốc của repo).
- Đổi tên các notebook sang `_v8.19`.

## v8.18 (2026-12-06)
Thêm **bản nén full, không chia split**.

- `paper/server/pack_drive_dataset.py --mode full`:
  - nén **mọi thư mục trận** dưới `SoccerNet/` trên Drive (mọi giải, mọi split, mọi file trong thư mục trận: video mọi độ phân giải, Labels-v2, Labels-caption…), theo thứ tự tên;
  - kết quả: `soccer_project/zips_full/SoccerNet_full_partNN.zip` và `manifest_full.json`;
  - bỏ qua các file tải dở (`.part`); trận không có video vẫn được nén các file còn lại và được in cảnh báo.
  - Vẫn giữ các tính năng của bản split: tối đa 40 GB mỗi file, nguyên trận; ghi `.partial` rồi mới đổi tên; chạy lại thì làm tiếp; dừng ở 700 GB mỗi lần chạy.
  - Chế độ `split` (mặc định) giữ nguyên.
- Notebook `colab_pack_dataset_v8.18.ipynb`: thêm biến `MODE = "split" | "full"` ở cell 1.
- `fetch_data.py` (server): khi không có zip theo split, dùng các file `SoccerNet_full_part*.zip`, giải nén hết rồi kiểm tra đủ trận cần.
- **Đã kiểm tra local** trên bản giả lập Drive gồm 439 thư mục trận (437 trận và 2 thư mục thêm: một có video 224p và một file `.part`, một chỉ có nhãn):
  - ra 6 file zip, dừng đúng ở giới hạn rồi chạy lại làm tiếp;
  - đủ 875 video và 730 file json, không có file `.part`;
  - `fetch_data.py` giải nén được các file zip full và tìm ra đúng file thiếu.
- Đổi tên các notebook sang `_v8.18`.

## v8.17 (2026-12-06)
Code để **người khác chạy trên server thuê**: nén dữ liệu trên Drive, code 1 (weight gốc trên 45 trận test) và code 2 (train lại với split train / val / test). Thư mục mới `paper/server/`, hướng dẫn trong `paper/server/README.md`.

- **Nén dữ liệu trên Drive:** `paper/server/pack_drive_dataset.py` và notebook `notebooks/colab_pack_dataset_v8.17.ipynb`.
  - Nén 437 trận thành các file zip (video lưu nguyên, không nén lại), mỗi file tối đa 40 GB và chứa nguyên trận: `SoccerNet_labels.zip`, `SoccerNet_test45_partNN.zip`, `SoccerNet_val45_partNN.zip`, `SoccerNet_train_partNN.zip`, cùng `manifest.json`.
  - Ghi ra `.partial` rồi mới đổi tên khi đã kiểm tra xong; chạy lại thì làm tiếp phần chưa xong. Tự dừng ở 700 GB mỗi lần chạy, vì Drive giới hạn khoảng 750 GB/ngày.
  - Đã thử trên một bản giả lập Drive gồm 437 trận: chia file đúng, dừng đúng ở giới hạn, chạy lại làm tiếp, `unzip -t` không lỗi, giải nén ra `SoccerNet/<giải>/<mùa>/<trận>/`.
- **Chia train / val / test** (`paper/server/make_split.py`):
  - test 45 trận giữ nguyên của SoccerNarrate;
  - val 45 trận lấy từ 392 trận train của họ (seed 2026, theo tỷ lệ từng giải) → `yes_flow/lists/split3_val45.txt`;
  - train 347 trận → `yes_flow/lists/split3_train.txt`.
  - Cắt dữ liệu train họ công bố (`JiaZihan1/SoccerNarrate-Data`) theo các danh sách này: SFT ra 46.196 mẫu train và 6.106 mẫu val (đủ 52.302 mẫu); DPO giữ 12.085 cặp của trận train, bỏ 1.598 cặp của trận val. Không trận test nào có trong dữ liệu train.
  - Dựng lại dòng chỉ mục byte (seek index) ở cuối file SFT. Đã kiểm tra bằng chính hàm `readlastline` của họ: đọc lại đủ mọi mẫu.
- **Code 1** `paper/server/run_test45_pretrained.sh`: dựng môi trường → kiểm tra giám khảo → dữ liệu (zip hoặc Hugging Face) → weight `JiaZihan1/SoccerNarrate-7B` → suy luận trên mọi GPU → giám khảo Qwen3 → `metrics.md` theo Table 2 của paper. Có `SMOKE=1` (1 trận, 2 hiệp × 5 phút).
- **Code 2** `paper/server/run_retrain_split.sh`:
  - SFT bằng `tools/sft_stage_1.sh` của họ, từ `mit-han-lab/StreamingVLM`, lr 1e-5;
  - DPO/MWPA bằng `tools/dpo.sh` của họ, từ checkpoint SFT, lr 1e-6, beta 0,1, có length norm và prefix video, như README của họ;
  - sau đó test và chấm giống code 1, rồi in bảng so sánh paper / weight gốc / bản train lại.
  - Batch SFT giữ bằng 128 như README của họ (gradient accumulation = 128 / số GPU). DPO ghi cứng 16 trong script của họ, nên chỉ bằng của họ khi có 8 GPU.
  - `SMOKE=1` (64 mẫu SFT, 256 cặp DPO), `EVAL_SFT=1`, `EVAL_VAL=1`.
- **Dùng chung:**
  - `setup_env.sh`: 2 môi trường, infer và train;
  - `fetch_data.py`: lấy dữ liệu từ zip hoặc Hugging Face, rồi kiểm tra đủ file;
  - `infer_and_eval.sh`: chia việc theo `--num_shards/--shard_id` của họ, chạy lại hiệp dở tối đa 3 vòng, tóm tắt, chấm, in bảng;
  - `check_judge.py`, `paper_table.py`, `config.sh`.
- **Cách đọc metric** (`paper_table.py`): Recall = `event_recall@delta`, Precision = `temporal_precision`, F1 = `temporal_f1`; Class = `macro_avg`, Overall = `overall`. Kiểm tra trên chính số của paper: R 61,3 và P 48,8 cho F1 54,3 (paper ghi 54,4).
- **Môi trường train:**
  - transformers 4.57.1, là bản đã ghi cả hai checkpoint SoccerNarrate-7B và -7B-SFT;
  - qwen_vl_utils 0.0.14, vì `train_dpo.py` cần `VIDEO_MAX_TOKEN_NUM`, bản 0.0.11 không có;
  - deepspeed 0.17.1 và peft.
  - Bản vá tương thích `sn_compat` được nạp vào mọi tiến trình torchrun qua `paper/server/compat_site/sitecustomize.py`; không sửa dòng code nào của họ. Đã kiểm tra trong Docker: `train.py --help` và `train_dpo.py --help` chạy được.
- **Đã kiểm tra local:** chạy `infer_and_eval.sh` trong Docker với một model giả thay cho `baseline_infer.py`, 2 "GPU", giả lập một tiến trình bị sập: file dở được chuyển sang `_incomplete/` rồi chạy lại; giám khảo thật của họ chạy ở chế độ `--dry-run`; bảng metric in đúng.
- **Chưa kiểm tra được:** train SFT/DPO và suy luận trên GPU thật. Người chạy server cần chạy `SMOKE=1` trước.
- **Bản full trên Modal** dừng ở 14/90 hiệp vì chạm spend limit (workspace bị tạm khóa). 14 hiệp đó đã có trong Volume `sn-data` và được sao lưu về `outputs/modal_dl/full/`.
- Đổi tên các notebook sang `_v8.17`.

## v8.16 (2026-12-05)
Chạy được **bản thử trên Modal (H100)** và **giám khảo SoccerNarrate-Eval** (Qwen3-235B-A22B-Instruct-2507 qua OpenRouter).

- **Sửa lỗi `evaluate`:**
  - Lỗi: `Function has 2 dependencies but container got 3 object ids`.
  - Nguyên nhân: secret `qwen-judge` chỉ được gắn khi trên máy bạn có `SN_JUDGE=1`; trên máy Modal không có biến này nên hai bên thấy số đối tượng khác nhau.
  - Sửa: luôn gắn đúng 1 secret. Có `SN_JUDGE=1` thì dùng secret thật `qwen-judge`, không thì dùng secret rỗng (`modal.Secret.from_dict({})`).
- **Tải kết quả về máy trên Windows:** `modal volume get … ./modal_results/test` bị lỗi quyền ghi. Cách đúng là `mkdir modal_dl; cd modal_dl; modal volume get sn-data work/test .`. Đã sửa hướng dẫn trong `modal_app.py` và `paper/README.md`.
- **Kết quả bản thử trên Modal** (1 trận, 2 hiệp × 5 phút, H100):
  - `done: completed=2`; thời gian mỗi bước **p50 0,52 s**, p95 0,72 s;
  - 6 phút cho 2 hiệp;
  - giám khảo chấm 525 lượt trong 28 s.
  - Điểm chấm (recall@15 0,06, f1_on 0,11) **không có ý nghĩa**: Labels-v2 tính 201 sự kiện của cả 2 hiệp, trong khi bản thử chỉ chạy 5 phút đầu mỗi hiệp.
- **Một điểm cần theo dõi ở bản full:** hiệp 2 của bản thử trên H100 bị "dính chữ" (từ không có dấu cách, ví dụ "Cityseekingto") từ khoảng giây thứ 10; hiệp 1 và bản L4 không bị. Code và tham số của họ giữ nguyên.
- Đổi tên các notebook sang `_v8.16`.

## v8.15 (2026-12-05)
Sửa lỗi lần chạy đầu tiên trên Modal: hàm `download` lỗi ngay khi khởi động (`IndexError: 2` ở `modal_app.py` dòng 38), và Modal khởi động lại liên tục.

- **Nguyên nhân:** trên máy Modal, file nằm ở `/root/modal_app.py`, nên `Path(__file__).parents[2]` (dùng để tìm thư mục repo khi chạy trên máy bạn) không tồn tại.
- **Sửa:** `REPO = parents[2]` chỉ khi `modal.is_local()`; trên máy Modal dùng `/opt/mycode`, nơi code đã được đưa lên.
- Môi trường (torch, flash-attn, SoccerNarrate) đã dựng thành công ở lần chạy lỗi: lỗi xảy ra sau bước đó.
- **Kiểm tra local:** file import được trên máy này, và import được khi giả lập máy Modal (file ở thư mục một cấp, `is_local() = False`).
- App bị lỗi không còn container nào chạy, nên không cần dừng. Đổi tên các notebook sang `_v8.15`.

## v8.14 (2026-12-05)
Chạy SoccerNarrate-7B gốc trên 45 trận test bằng **Modal**: GPU thuê theo giây, không bị ngắt, chạy song song được. Lý do: Colab không kết nối được A100.

- **`paper/baseline_yes/modal_app.py` (mới):**
  - Image Modal có môi trường giống notebook Colab: Python 3.11, torch 2.7.1, transformers 4.57.1, flash-attn 2.8.3 (bản dựng sẵn), repo SoccerNarrate ở commit 8bba5f3, `livecc_utils`.
  - Volume `sn-data` chứa weight, video, nhãn và kết quả.
  - Các hàm:
    - `download`: tải weight và video + nhãn của các trận đã chọn từ Hugging Face; bỏ qua file đã có; tạo `annos_test`;
    - `prepare`: chuyển các file `.vtt` dở sang `_incomplete/`;
    - `infer`: chạy lệnh test-set inference của README qua `sn_compat.py`, chia việc bằng `--num_shards/--shard_id` có sẵn; ghi Volume mỗi phút để không mất hiệp đã xong;
    - `status`: xem tiến độ;
    - `evaluate`: tóm tắt, và SoccerNarrate-Eval nếu có secret `qwen-judge`.
  - Bản test: 1 trận (trận đầu tiên theo thứ tự script họ chạy), 2 hiệp × 5 phút. Bản full: 45 trận trên `--shards N` GPU.
  - Token Hugging Face và API giám khảo nằm trong secret của Modal, không ghi trong code.
- **Đã kiểm tra local:** file import được với `modal` 1.7.0, đủ 5 hàm (`download`, `prepare`, `infer`, `status`, `evaluate`). **Chưa chạy trên Modal.**
- `paper/README.md`: thêm mục Modal. Đổi tên các notebook sang `_v8.14`.

## v8.13 (2026-12-05)
Notebook `colab_sn_test45_v8.13.ipynb`: thấy log ngay trong lúc chạy, và số giờ còn lại ở bản test không còn gây hiểu nhầm.

- **Cell 6:**
  - Bỏ `| tail -n 60`. `tail` giữ toàn bộ output tới khi script chạy xong, nên trước đây cell trông như đứng yên suốt 15–25 phút của bản test.
  - Output giờ chảy liên tục qua `grep --line-buffered`.
  - MODE test: mỗi giây một dòng lời bình. MODE full (`--quiet`): một dòng mỗi hiệp.
- **`paper/baseline_yes/status.py`:**
  - thêm `--max_jobs`, giống tùy chọn của script họ, chọn các hiệp theo đúng thứ tự họ chạy. Cell 6 và 7 truyền `--max_jobs 2` ở MODE test;
  - trước đây bản test báo "not started 90 halves … 7.5 h left", là con số của cả 90 hiệp chứ không phải 2 hiệp đang chạy;
  - đổi chữ thành "h of video left" (giờ video còn lại, không phải giờ chạy).
- Chạy thử local: `--max_jobs 2` đếm đúng 2 hiệp, không có tùy chọn này thì đếm 4 hiệp.
- Đổi tên các notebook sang `_v8.13`.

## v8.12 (2026-12-05)
Sửa lỗi cell 3 trên Colab (L4): `ModuleNotFoundError: No module named 'torch'` ở bước 3 của `colab_setup.sh`.

- **Nguyên nhân:**
  - Colab đặt sẵn biến môi trường `UV_SYSTEM_PYTHON`.
  - Khi đó `uv pip install` cài torch, transformers và các gói khác **vào Python của Colab**, không vào môi trường riêng `/content/sn-venv`, dù đã `source activate`.
  - Đã tái hiện trong Docker: có `UV_SYSTEM_PYTHON=1` thì gói không vào venv; thêm `--python <venv>` thì vào đúng.
- **Sửa:**
  - `scripts/colab_setup.sh`: mọi lệnh `uv pip install` ghi rõ `--python /content/sn-venv/bin/python`; bỏ các biến `UV_SYSTEM_PYTHON` / `UV_PYTHON`.
  - Gọi Python của venv bằng đường dẫn đầy đủ.
  - Thêm 2 dòng kiểm tra: `venv OK: torch … | transformers …` sau bước 2, và `flash-attn 2.8.3` sau bước 3.
  - `scripts/vm_setup.sh`: sửa tương tự.
- **Chạy thử local:** Docker giả lập Colab (`UV_SYSTEM_PYTHON=1`, Python hệ thống 3.12): bước 0–2 cài đúng vào venv Python 3.11 (torch 2.7.1, transformers 4.57.1); Python hệ thống không có torch.
- Notebook `colab_sn_test45_v8.12.ipynb`: ghi rõ L4 chạy được bản test, bản full nên dùng A100. Đổi tên các notebook sang `_v8.12`.

## v8.11 (2026-12-05)
Notebook mới **`notebooks/colab_sn_test45_v8.11.ipynb`**: chạy SoccerNarrate-7B gốc trên 45 video test, làm **đúng theo README của repo gốc**. Thay cho `colab_paper_baseline_v8.10.ipynb` (đã xóa).

- **Các cell theo đúng thứ tự README:**
  1. clone `MCG-NJU/SoccerNarrate` (commit 8bba5f3);
  2. cài môi trường suy luận;
  3. tải weight `JiaZihan1/SoccerNarrate-7B` từ Hugging Face vào `/content/SoccerNarrate-7B`;
  4. chạy lệnh "SoccerNarrate-Eval Test-Set Inference" `baseline_infer.py --model_path --annos_root --video_root --output_root`;
  5. chấm bằng `eval/llm_as_a_judge/soccernet_vtt_event_mentions.py`.
- **Chạy một tiến trình, ngay trong cell** (không chạy nền), để thấy log của script họ. Bản test dùng các tùy chọn có sẵn của họ: `--max_jobs 2 --duration 300`. Bản full dùng `--quiet`.
- **Đọc video thẳng từ Drive mount, bỏ bước chép về ổ Colab.** Model chỉ cần khoảng 0,5 MB/s, Drive mount đáp ứng dư. Khi file đọc bị lỗi, hiệp dở được `status.py --clean` chuyển sang `_incomplete/` và chạy lại.
- **`--annos_root`:** README dùng `SoccerNet/asr/annos/test`, nhưng thư mục này không được công bố. Script của họ chỉ đọc tên thư mục `<giải>_<mùa>/<trận>/` bên trong, nên cell 5 tạo lại 45 thư mục rỗng đó từ danh sách trận test của họ. Không có bước chia tập nào khác (không train / valid).
- `yes_flow/run_yes.py` `video_seconds`: đọc độ dài video bằng PyAV trước (chỉ đọc phần đầu file, nhanh qua Drive mount); decord để sau, vì decord quét cả file.
- `paper/README.md`: viết lại mục Colab (bảng cell, giải thích `--annos_root`, vì sao đọc thẳng từ Drive).
- **Chạy thử local:**
  - cell 5 tạo tập test, `status.py --clean` chạy được;
  - lệnh của cell 6 chạy qua `sn_compat.py` trong Docker (transformers 4.57.1) ở chế độ `--dry_run`: script của họ nhận `--max_jobs 2 --duration 300` và chọn đúng 2 hiệp đầu.
- Đổi tên các notebook sang `_v8.11`.

## v8.10 (2026-12-05)
Sửa lỗi bản gốc trên Colab không chạy: `not started 4 halves`, không có `.vtt`, không có số chấm.

- **Nguyên nhân 1:** gói `av==14.4.0` không có bản dựng sẵn cho Python 3.11. Lệnh cài cả nhóm gói ở `colab_setup.sh` bị dừng, nên `transformers` không được cài và script của họ lỗi ngay khi import. Đã bỏ ràng buộc phiên bản `av`.
- **Nguyên nhân 2 (lỗi trong repo SoccerNarrate):** code công bố của họ **không chạy được với các phiên bản transformers ghi trong repo của họ** (4.51.3 / 4.52.4).
  - Checkpoint của họ được lưu bằng transformers **4.57.1**, nên chuyển sang dùng 4.57.1.
  - Đã thử trong container Linux Python 3.11; ở 4.57.1 cần bổ sung 4 chỗ tương thích (`yes_flow/sn_compat.py`), áp vào **trước khi** chạy script của họ, không sửa dòng nào trong code của họ:
    1. đưa lại tên `flash_attn_varlen_func` vào `modeling_qwen2_vl` (chỉ phần Qwen2-VL dùng, không bao giờ chạy);
    2. đưa lại tên `_flash_attention_forward` vào `modeling_qwen2_5_vl` (cũng chỉ phần Qwen2-VL import);
    3. thuộc tính `_flash_attn_uses_top_left_mask` cho lớp attention (bằng False với flash-attn ≥ 2.1, giống bản cũ);
    4. `get_video_features` / `get_image_features` trả về tuple ở transformers mới; ghép lại thành một tensor như code của họ cần. Số liệu và thứ tự giữ nguyên.
- **Đã kiểm tra trên CPU** (container Linux, transformers 4.57.1, model Qwen2.5-VL tí hon trọng số ngẫu nhiên, video thật 224p; flash-attn được thay bằng SDPA chỉ trong bài thử này):
  - `streaming_inference` của họ chạy trọn 24 s, rồi 90 s có đoạn đội hình trong `previous text`;
  - đi qua cả phần cắt KV cache (text sink 512 + sliding 512);
  - ra `.vtt` đúng định dạng; thời gian mỗi bước ổn định.
  - Lời gọi `_flash_attention_forward` của họ khớp với hàm của transformers 4.57.1.
- `paper/baseline_yes/sn_compat.py`: chạy script `baseline_infer.py` của họ (runpy, giữ nguyên tham số) sau khi áp các sửa trên. `run_baseline.sh`, `yes_flow/run_yes.py`, `yes_flow/check_env.py` dùng chung các sửa này.
- **Notebook `colab_paper_baseline_v8.10.ipynb` báo lỗi rõ ràng:**
  - cell 3 dừng nếu không có `ALL OK`;
  - cell 6 (`run_baseline.sh`) kiểm tra sau 90 s, nếu có tiến trình đã chết thì in 30 dòng log cuối và dừng với lỗi;
  - cell 7 in log nếu tiến trình dừng khi còn hiệp chưa xong;
  - cell 8 không còn lỗi `FileNotFoundError` khi chưa có `summary.md`.
- `scripts/vm_setup.sh`: cùng phiên bản (transformers 4.57.1, bỏ ràng buộc `av`).
- Đổi tên các notebook sang `_v8.10`.

## v8.9 (2026-12-05)
Chạy **paper baseline (SoccerNarrate-7B gốc, chỉ luồng YES)** trên **Colab A100**.

- **`notebooks/colab_paper_baseline_v8.9.ipynb` (mới), 8 cell:**
  - `RUN = "test"` (2 trận, mỗi hiệp 5 phút) rồi `"full"` (45 trận);
  - cài môi trường, chép video và nhãn từ Drive về ổ Colab, chạy nền script `baseline_infer.py` của họ;
  - theo dõi; chờ đến khi xong;
  - chấm (SoccerNarrate-Eval nếu có Secrets `QWEN_*`).
  - Kết quả ghi thẳng lên Drive (`soccer_project/work/paper_runs/<RUN>/`); khi mất kết nối, chạy lại cell 1 → 6.
- **`scripts/colab_setup.sh` (mới):** môi trường giống `env_infer.sh` của họ, trong một venv Python 3.11 riêng (uv), không đụng vào Python và torch của Colab.
  - Gồm: torch 2.7.1 (bản CUDA 12.6, hợp với A100), transformers 4.51.3, qwen_vl_utils 0.0.11, decord 0.6.0, livecc_utils.
  - flash-attn 2.8.3 cài từ bản dựng sẵn (cu12, torch2.7, cp311); không phải build.
  - Tải model, rồi chạy `check_env`.
- **`paper/baseline_yes/run_baseline.sh`:**
  - thêm `LAUNCHER=nohup` cho Colab: chạy nền, ghi PID vào `pids.txt`, không cho chạy trùng khi lần trước chưa xong;
  - chỉ bật vòng đồng bộ rclone khi dùng tmux (VM).
- `paper/README.md`: thêm mục Colab A100 (bảng cell và cách kiểm tra).
- **Chạy thử local** (`LAUNCHER=nohup`, thay script của họ bằng một script giả):
  - 2 tiến trình nhận đúng tham số (`--annos_root`, `--duration 300`, `--num_shards 2 --shard_id k`, `--quiet`), kể cả đường dẫn có dấu cách;
  - lần chạy thứ hai trong lúc lần đầu chưa xong bị chặn đúng.
- Đổi tên các notebook khác sang `_v8.9` (nội dung không đổi).

## v8.8 (2026-12-05)
Thêm thư mục **`paper/`** (code và kết quả cho bài báo) với thí nghiệm đầu tiên **`paper/baseline_yes/`**: chỉ chạy luồng YES, **đúng như repo SoccerNarrate công bố** (mốc R0). Hướng dẫn: `paper/README.md`.

- **Gọi nguyên** `streaming-vlm/streaming_vlm/inference/baseline_infer.py` của họ, với cài đặt mặc định. Không sửa code của họ.
- Những phần thêm bao quanh, không đổi kết quả:
  - `prepare_split.py`: chọn trận, bằng một cây thư mục rỗng đưa vào `--annos_root` của họ;
  - `run_baseline.sh`:
    - chạy N tiến trình trong tmux bằng `--num_shards/--shard_id` có sẵn của họ;
    - thêm `--quiet`;
    - đặt `PYTHONBREAKPOINT=0`;
    - `DURATION=300` cho bản test;
    - chép lên Drive mỗi 10 phút, chỉ chép file không đổi trong 5 phút.
  - `status.py`: xem tiến độ (hiệp xong / dở / chưa chạy, thời gian mỗi bước, số giờ còn lại).
    - `--clean`: chuyển file `.vtt` chạy dở sang `_incomplete/`. Script của họ bỏ qua mọi hiệp đã có file, kể cả file dở.
  - `summarize.py`: thống kê (tỷ lệ giây có lời, số từ/phút, thời gian mỗi bước) và đoạn lời bình quanh bàn thắng.
  - `run_eval.sh`: chạy tóm tắt, rồi `yes_flow/evaluate.py` (tên cầu thủ + nhắc sự kiện), rồi SoccerNarrate-Eval chính thức nếu có endpoint Qwen3-235B (`QWEN_API_URL`); `DRY=1` để chạy script chấm của họ mà không gọi giám khảo.
- **Chạy thử local** (cây dữ liệu giả lập layout VM, video 224p đặt tên thành 720p, chữ do model giả sinh):
  - `baseline_infer.py --dry_run` của họ nhận đúng 4 hiệp từ split;
  - một hiệp dở (120/300 s) được phát hiện và chuyển đi; sau đó script của họ sẽ chạy lại hiệp đó;
  - tóm tắt và `evaluate.py` chạy được.
- Đổi tên các notebook sang `_v8.8` (nội dung không đổi).

## v8.7 (2026-12-05)
Code chạy **luồng YES (SoccerNarrate-7B) + C1 + luồng NO + bộ xếp lịch streaming** trên VM GPU (B300), kèm phần chấm điểm. Hướng dẫn từng bước: `docs/RUN_VM_v8.7.md`.

- **`yes_flow/` (mới):**
  - `games.py`: danh sách trận lấy từ file dữ liệu của SoccerNarrate:
    - `lists/snarr_eval_45.txt`: 45 trận, 90 hiệp;
    - `lists/snarr_train.txt`: 392 trận, 782 hiệp; 2 trận chỉ có 1 hiệp;
    - chọn tập con cố định bằng seed, xen kẽ các giải.
  - `roster.py` (C1): đội hình trước trận từ `Labels-caption.json` thành đoạn chữ cho `--previous_text`.
    - Chỉ đọc qua danh sách trường cho phép. **Không đọc** `facts` (bàn thắng, thẻ, phút thay người), `annotations`, `score`, `attendance`.
    - Danh sách dự bị sắp theo số áo, để thứ tự trong file không lộ ai vào sân trước.
    - Kiểm tra lộ thông tin: không có phút, bàn thắng, thẻ, thay người, tỷ số.
    - 3 kiểu viết: `spoken`, `spoken_num`, `list`. Khoảng 200–320 token, nằm trong 512 token sink.
  - `run_yes.py`: runner nạp model một lần, ghi một file .vtt cho mỗi hiệp.
    - Cấu hình giống `baseline_infer.py` của họ: cùng câu lệnh cho từng hiệp (seed 42), temperature 0,9, `FPS_MAX_FRAMES=64`, cửa sổ 16 s, sink 512 + sliding 512.
    - Seed lấy mẫu cố định cho từng hiệp, giống nhau ở R0 và C1 để so ghép cặp.
    - **Chạy tiếp được sau khi dừng:** ghi vào `_work/` trước; kiểm tra file phủ đủ cả hiệp (code của họ dừng lặng lẽ khi đọc khung lỗi); đổi tên nguyên khối sang tên chính thức; ghi `manifest_shard<k>.jsonl`. Khi dừng giữa chừng, chỉ mất hiệp đang chạy.
    - Lưu ý: `baseline_infer.py` gốc bỏ qua mọi hiệp đã có .vtt, kể cả file chạy dở.
    - Chia shard (nhiều tiến trình trên một GPU); tự đồng bộ lên Drive sau mỗi hiệp (`--sync`); `--backend fake` để test runner không cần GPU.
  - `vtt.py`: đọc và ghi .vtt của SoccerNarrate.
  - `yes_events.py`: chữ YES thành sự kiện và mức ưu tiên P1–P5, **chỉ dùng chữ tới giây t**. Có bảng ánh xạ 17 lớp Labels-v2.
  - `names.py`: dò tên trong chữ YES và khớp với đội hình theo phát âm + chính tả (cùng cách làm của SoccerNarrate: ngưỡng điểm và độ chênh); kiểm tên sau khi sinh.
    - Bỏ các từ thông dụng (`lists/common_words.txt`: từ viết thường trong lời bình train của họ) và tên đội (`lists/team_names.txt`).
  - `evaluate.py`: chấm tên cầu thủ và chấm sự kiện.
    - Tên, cho R0 / C1, trước / sau khi kiểm tên: % tên trong đội hình, % tên ngoài trận, % đang trên sân, nêu tên người ghi bàn, nêu tên người nhận thẻ.
    - Hàng **human**: chấm lời bình luận viên thật (ASR của SoccerNarrate) làm mức tham chiếu.
    - Sự kiện so với Labels-v2: recall, precision, độ trễ.
  - `check_env.py`: kiểm tra GPU, bf16, flash-attn, decord, import code SoccerNarrate, nạp model.
- **`crawler/soccernet_adapter.py` (mới):** `Labels-caption.json` thành thư mục metadata cho luồng NO (cùng dạng CSV với crawler FIFA), kèm `half_lengths.txt`. `goals.csv` / `events.csv` chỉ dùng cho bước kiểm tra lộ thông tin.
- **`commentary/no_flow_v2.py`:**
  - thêm `--no_events`: tạo kho câu NO chỉ từ dữ liệu trước trận, không có sự kiện; đặt thời điểm nói là việc của bộ xếp lịch;
  - thêm `--half_lengths`.
- **`voice/live_scheduler.py` (mới):** bộ xếp lịch mô phỏng streaming theo từng 0,1 s, **không nhìn trước**.
  - So 3 chính sách: `none`, `all`, `priority`.
  - Chính sách `priority`: P1 cắt ngay ở ranh giới cụm (trong 1 s, giảm âm 100 ms), phát câu gọi đọc sẵn, rồi NO im 20 s; P2 cắt câu FILL, câu bắt buộc thì chờ 2 s; P3 / P4 / P5 không cắt và hết hạn sau 6 / 3 / 4 s.
  - Thước đo: thời gian chờ theo mức, NO còn nói sau P1, % câu NO bị cắt, % từ bị mất, % câu bắt buộc được nói, tỷ lệ thời gian có lời, khoảng lặng dài nhất.
- **`scripts/` (mới):** `vm_env.sh`, `vm_setup.sh`, `vm_fetch_data.sh`, `vm_run_yes.sh`, `vm_run_rest.sh`.
  - `vm_setup.sh`: cài torch 2.7.1 bản CUDA 12.8 (có kernel Blackwell); tự build flash-attn cho sm_100 nếu bản dựng sẵn không chạy.
  - `vm_fetch_data.sh`: chép dữ liệu từ Drive bằng rclone (chép về ổ, không mount).
  - `vm_run_yes.sh`: chạy YES trong tmux, nhiều shard.
- **Chạy thử local** (model giả, video 224p, 3 trận có Labels-caption):
  - chạy → giả lập crash → chạy lại: chạy tiếp đúng 4 hiệp còn lại;
  - đội hình của 10 trận local đều qua bước kiểm tra lộ thông tin;
  - luồng NO trên trận SoccerNet: 124 câu (9 câu bắt buộc), kiểm tra lộ thông tin = 0;
  - bộ xếp lịch chạy đủ 3 chính sách;
  - phần chấm điểm chạy được. Hàng human của Man City 3-0 Chelsea: 90,8% tên trong đội hình, 96,9% là cầu thủ đang trên sân.
- Đổi tên các notebook sang `_v8.7` (nội dung không đổi).

## v8.6 (2026-12-04)
Thêm **bản 2 của đề xuất bài báo**: `docs/PAPER_PROPOSAL_v2.md`. Bản 1 (`docs/PAPER_PROPOSAL.md`) giữ nguyên để đối chiếu. Không sửa code.

- **Luồng YES chuyển sang SoccerNarrate-7B** (NeurIPS 2026):
  - đọc thẳng video 720p ở 2 khung/giây, nói theo từng giây, không nhìn tương lai;
  - dùng checkpoint công bố, không train lại;
  - bỏ phần phân tích số giây tương lai f và chính sách cam kết của bản 1.
- **Hai cải tiến mới:**
  - **neo tên cầu thủ vào đội hình trước trận:** đưa đội hình vào phần ngữ cảnh không bị bỏ khỏi KV cache, và kiểm tra tên ngay khi sinh;
  - **bộ xếp lịch giọng nói theo mức ưu tiên P1–P4:** bàn thắng cắt ngang ngay, bóng ra biên chờ hoặc bỏ; cắt ở ranh giới cụm; câu gọi đọc sẵn cho P1.
- **Luồng NO:** giữ cách làm cũ. Thêm yêu cầu chạy theo từng giây (không nhìn trước lúc YES sẽ nói), đọc trạng thái trận từ chữ của SoccerNarrate, và adapter metadata SoccerNet.
- **Đánh giá:**
  - benchmark chính là 45 trận test của SoccerNarrate-Eval, dùng thước đo của họ;
  - thêm thước đo tên cầu thủ, độ trễ đến âm thanh, thước đo cho bộ xếp lịch;
  - luồng NO chấm không cần câu đáp án (3 lớp) và người nghe chấm S1–S4.
- Đổi tên các notebook sang `_v8.6` (nội dung không đổi).

## v8.5 (2026-12-04)
Sửa notebook tải 720p theo kết quả chạy trên Colab của bản v8.3/v8.4.

- **Dung lượng Drive bị báo sai:**
  - Colab báo ổ Drive còn trống 230 GB, trong khi Drive thật chỉ đã dùng 203,3 GB trên 2 TB.
  - Với thư mục nằm trên `/content/drive`, script **không dựa vào con số của Colab nữa**; nếu Drive đầy thật thì Google tự chặn lúc chép.
  - Muốn khai dung lượng trống thì dùng `--free_gb` (ví dụ `--free_gb 1800`).
  - Ổ thường (không phải Drive): in trước số file/trận vừa với chỗ trống theo thứ tự tải, và dừng gọn khi hết chỗ (giữ 2 GB).
- **Repo Challenge cần xin quyền riêng:**
  - Tài khoản đã được duyệt `SoccerNet_raw_HQ` (500 trận) nhưng chưa có quyền `SoccerNet_raw_HQ_Challenge` (50 trận). Ở v8.4, chỉ vì thiếu quyền repo Challenge mà cả lượt chạy bị dừng.
  - Nay mặc định chỉ tải `--splits train valid test`: **500 trận, 1000 file, 995,3 GB**. Trận challenge không có nhãn công khai, bài báo không dùng.
  - Nếu có thêm `challenge` mà thiếu quyền: bỏ qua các trận đó kèm cảnh báo, không dừng cả lượt. Thiếu quyền repo chính thì vẫn dừng.
- **`huggingface_hub` mới trên Colab không dùng `hf_transfer` nữa** (cảnh báo `HF_HUB_ENABLE_HF_TRANSFER is deprecated`): notebook bỏ `hf_transfer`, bật `HF_XET_HIGH_PERFORMANCE=1`.
- **Cell đăng nhập** chỉ kiểm tra quyền repo Challenge khi `SPLITS` có `"challenge"`.
- **Chạy thử local:**
  - Mặc định: quyền `SoccerNet_raw_HQ` OK, 500 trận / 1000 file / 995,3 GB.
  - `--splits test challenge`: bỏ qua challenge kèm cảnh báo, còn 100 trận test (203,8 GB).
  - `--free_gb 1800`: in đúng dung lượng khai báo.

## v8.4 (2026-12-04)
Sửa lỗi notebook tải 720p **chỉ tải về file nhãn JSON, không có video**.

- **Nguyên nhân:**
  - Hugging Face cho **xem danh sách file** của repo video gated mà không cần quyền, nên script vẫn liệt kê đủ 1100 video.
  - Đến lúc **tải file** thì bị chặn (`GatedRepoError 401`): script in một dòng lỗi, tải tiếp nhãn từ repo công khai `SN-Labels` rồi kết thúc.
  - Kết quả là trên Drive chỉ có `Labels-v2.json` / `Labels-caption.json`.
- **`features/download_videos.py`:**
  - Kiểm tra quyền tải (`auth_check`) trước khi tải. Không có quyền thì in hướng dẫn và **dừng, không tải gì**: tài khoản đã được SoccerNet duyệt, token loại Read hoặc Fine-grained có quyền đọc repo gated, Colab Secret `HF_TOKEN`.
  - Lỗi 401/403 giữa chừng cũng dừng kèm hướng dẫn đó, không báo nhầm là "Drive đầy".
  - **Tải video trước, nhãn sau** (khoảng 1000 file nhỏ, ghi lên Drive chậm).
  - Mỗi file in dòng `downloading … (x GB) ...` lúc bắt đầu, để biết đang tải.
- **Notebook `colab_download_720p`:**
  - Cell đăng nhập kiểm tra quyền tải ngay, báo ✅ hoặc ❌ kèm cách sửa.
  - Cell kiểm tra in thêm số video đang nằm ở ổ tạm Colab, chưa chép lên Drive.
- **Chạy thử local:**
  - Với token giả (`HF_TOKEN=hf_invalid…`): báo `access … NO`, thoát mã 1, thư mục đích trống.
  - Với tài khoản đã được duyệt: chạy bình thường. Trước đó (bản v8.3) đã tải thử thành công 1 file 720p.

## v8.3 (2026-12-04)
Thêm công cụ tải video SoccerNet **720p** lên Google Drive (cho SoccerNarrate và phần người chấm của bài báo).

- **`features/download_videos.py`:**
  - Tải từng file từ Hugging Face. Nguồn: `SoccerNet/SoccerNet_raw_HQ` (trận challenge: `SoccerNet_raw_HQ_Challenge`); mỗi chất lượng một nhánh: `videos-224p` / `videos-720p` / `videos-HQ`.
  - Tải về ổ tạm, chép lên thư mục đích dưới tên `.part`, kiểm đúng kích thước rồi mới đổi tên.
  - **Chạy lại được:** file đã có đúng kích thước thì bỏ qua.
  - `--budget_gb 700`: tự dừng trước giới hạn tải lên khoảng 750 GB/ngày của Google Drive.
  - `--first snarr_eval`: tải 45 trận eval của SoccerNarrate trước, rồi các trận test còn lại của SoccerNet-Caption, rồi phần còn lại.
  - `--labels`: tải kèm `Labels-v2.json` và `Labels-caption.json`.
  - `--dry_run`: chỉ in số file, dung lượng, dung lượng trống, số lần chạy cần.
  - Token Hugging Face lấy từ phiên đăng nhập hoặc `HF_TOKEN`; script không đọc, không in, không ghi token.
- **`notebooks/colab_download_720p_v8.3.ipynb`:**
  - Mount Drive → lấy code → đăng nhập Hugging Face bằng Colab Secret `HF_TOKEN` → kiểm tra trước → tải → kiểm tra kết quả trên Drive.
  - Không cần GPU.
- **Chạy thử local:**
  - Nhánh 720p có **550 trận, 1100 file, 1.101,7 GB**: 1000 file (995,3 GB) ở `SoccerNet_raw_HQ` và 100 file (106,4 GB) ở bản Challenge.
  - Tải thử 1 file (Manchester City 3-0 Chelsea, hiệp 1): 1,04 GB, **1280×720, 25 khung hình/giây, dài 47 phút, có tiếng**.
  - Chạy lại lần hai: bỏ qua file đã có. Tải kèm được 198 file nhãn của tập test.
- **Sửa thông tin sai trước đây:** repo `SoccerNet_raw_HQ` **có** bản 720p, nằm ở nhánh `videos-720p`. 60 trận đã tải trước đây lấy từ nhánh `videos-224p`.

## v8.2 (2026-12-03)
Thêm **`docs/PAPER_PROPOSAL.md`**: đề xuất bài báo hội thảo "bình luận bóng đá trực tiếp, không nhìn trước tương lai". Không đổi code.

- 5 câu hỏi nghiên cứu (RQ1–RQ5) và 5 đóng góp (C1–C5).
- Dữ liệu: 471 trận SoccerNet-Caption, Labels-v2, metadata trước trận và sau trận, căn lại giờ caption.
- Phương pháp:
  - luồng YES nhân quả (cửa sổ lệch `--future_s`);
  - cam kết sớm;
  - nói hai nhịp "gọi rồi nói tiếp";
  - luồng NO không lộ thông tin tương lai.
- Pipeline 10 bước, ghi rõ code có sẵn và code cần viết.
- Đánh giá:
  - luồng YES: Recall@δ, LA-METEOR@δ, chia độ trễ thành từng phần;
  - luồng NO: 3 lớp, không cần câu đáp án, không so từng câu với audio gốc;
  - người chấm.
- Kết quả sơ bộ, hạn chế, kế hoạch thời gian, nơi nộp.

## v8.1 (2026-12-03)
Thêm **`evaluation/latency_bench.py`**: đo độ trễ bình luận khi phát trực tiếp, tính từ lúc sự kiện xảy ra trên sân đến lúc câu bình luận bắt đầu phát. Phục vụ hướng nghiên cứu giảm độ trễ. Không đổi code luồng YES / NO.

- **Chia độ trễ thành 6 phần:**
  1. **Chờ nhìn thêm:** đoạn hình của model YES lấy cả 15 giây sau khung hình đang xét, nên điểm của giây i chỉ có sau 14 giây (cửa sổ 30 giây, 1 khung hình/giây). `--lookahead 0` giả lập model chỉ nhìn quá khứ.
  2. **Quyết định:** NMS hiện tại cần cả hiệp. Script chạy lại từng giây với các chính sách trực tiếp:
     - `first`: nói ngay khi điểm vượt ngưỡng;
     - `peak<d>`: nói khi điểm là đỉnh trong ±d giây, tức chờ thêm d giây;
     - `offline`: pipeline hiện tại, chỉ dùng để so độ chính xác.
  3. **Tính toán:** thời gian model bắt sự kiện chạy 1 đoạn hình và model caption sinh 1 câu.
  4. **LLM:** thời gian đến token đầu tiên.
  5. **TTS:** thời gian đến byte âm thanh đầu tiên. Bước 4 và 5 chỉ đo khi có `--api_trials N` và `OPENAI_API_KEY`; key chỉ đọc từ biến môi trường.
  6. **Chờ câu đang phát:** đọc từ `commentary_timeline.json`. Có 2 con số:
     - đúng theo timeline: timeline được xếp khi đã biết trước sự kiện, nên quá lạc quan;
     - kiểu trực tiếp: sự kiện rơi vào giây bất kỳ, gặp câu NO đang đọc thì phải chờ.
- **Bộ phát hiện:**
  - `--detector model`: checkpoint đã train;
  - `--random_init`: model chưa train, chỉ để thử code;
  - `--detector oracle`: bộ phát hiện hoàn hảo, cho mức độ trễ thấp nhất mà riêng phần chờ nhìn thêm và quyết định đã gây ra.
- **Nhãn chuẩn:**
  - `Labels-v2.json` (chính xác khoảng 1 giây) nếu có;
  - nếu không thì `Labels-caption.json`: thời điểm của bình luận chữ trực tiếp, lệch nhiều.
  
  `events.csv` của FIFA chỉ có phút, không dùng được.
- **Kết quả:** `summary.json`, `sweep.csv` (mọi chính sách × ngưỡng: recall, độ trễ p50 / p90, recall@δ), `per_label.csv`, `latency_curves.png`.
- **Chạy thử local** (10 trận caption-2024, bộ phát hiện hoàn hảo, ngưỡng 0.4, sai số vị trí ±15 giây):

  | Chính sách | Chờ nhìn thêm 14 giây (như hiện tại): độ trễ p50 | Chỉ nhìn quá khứ: độ trễ p50 | Recall |
  |---|---|---|---|
  | peak1 | 15 giây | 1 giây | 0,98 |
  | peak3 | 17 giây | 3 giây | 0,98 |
  | peak5 | 19 giây | 5 giây | 0,98 |

  Với timeline NO Brazil – Norway (giả lập v8.0): 38% số giây rơi vào lúc câu NO đang đọc. Khi đó sự kiện phải chờ p50 3,7 giây, p90 8,2 giây. Model chưa train chạy 1 đoạn hình trên CPU mất khoảng 0,02 giây. Chưa đo model đã train, LLM và TTS (máy local không có checkpoint và key).

## v8.0 (2026-12-02)
Luồng NO chuyển sang **chế độ trực tiếp** (hướng A + B): trận được coi như đang đá, chưa có kết quả. Bản trước lấy tỉ số, người ghi bàn, thay người, số khán giả từ dữ liệu FIFA crawl sau trận, nên "biết trước" kết quả.

- **`commentary/no_flow_v2.py --live`** (notebook test, cell 2: `LIVE = True`, mặc định).
- **A. Chỉ dữ liệu có trước giờ bóng lăn** (`MatchContext(live=True)` trong `commentary/script_v2.py`):
  - Không đọc `events.csv` và bàn thắng.
  - Để trống các trường kết quả của `match_info`: số khán giả, tỉ số, đội thắng, số thẻ, số thay người, kiểm soát bóng, bù giờ.
  - Phong độ và đối đầu chỉ lấy các trận trước ngày thi đấu.
  - Vẫn dùng đội hình, dự bị, HLV, CLB, số trận và số bàn trước giải, đường đến trận.
- **Không nói tỉ số:**
  - Bỏ câu nhắc tỉ số, câu tóm tắt bàn thắng, thẻ, thay người.
  - Các câu hết hiệp 1, đầu hiệp 2, 10 phút cuối, bù giờ, hết trận có khuôn riêng không tỉ số.
  - Vòng loại trực tiếp: hết trận chỉ nói "hết thời gian thi đấu chính thức", vì có thể còn hiệp phụ.
- **Không nói đội hình, dự bị sau giờ nghỉ hoặc sau lần thay người đầu tiên** luồng YES thấy, vì YES không cho biết ai vào sân, ai ra sân. CLB và số trận đội tuyển của cầu thủ vẫn được nói.
- **B. Bàn thắng, phạt đền, thẻ từ luồng YES:**
  - Câu NO ngắn, không tên, không đội, ví dụ "It's in the net! A goal here at New York/New Jersey Stadium!".
  - Nhận ra từ caption hoặc nhãn của YES (`yes_reactions`).
- **LLM:**
  - Không nhận `SCORE`, thêm luật `LIVE_RULES`.
  - Câu trả lời có từ về diễn biến trận (lead, goalless, level, scored…) mà câu khuôn không có thì bị loại (`live word`).
- **`--live --events_from_fifa`** (khi Drive chưa có kết quả luồng YES): giả lập luồng YES bắt đúng hết, chỉ loại sự kiện, không tên. Bỏ lỗi thường.
- **Cuối cell 10 in `LIVE leak check`:** số câu NO có thể nói thông tin chỉ có sau giờ bóng lăn (số khán giả, người ghi bàn, cầu thủ vào sân, thẻ). Bước này so với kết quả thật, chỉ để kiểm tra, không dùng để sinh câu.
- **Chạy thử local Brazil – Norway, khuôn câu, không LLM:**

  | Nguồn sự kiện | Câu NO | Có tiếng nói | Lặng dài nhất | Câu lộ kết quả |
  |---|---|---|---|---|
  | Luồng YES giả lập từ FIFA | 337 | 41% / 37% | 42,5 s | 0 |
  | Luồng YES thật v7.8 | 242 | 42% / 42% | 42,5 s | 0 |

  - Luồng YES thật v7.8 không bắt được bàn thắng nào (thật có 3), và báo 1 thẻ sai ở phút 2 - 18:27.
  - Như vậy với YES hiện tại, bàn thắng chưa được bình luận.
  - Chế độ cũ (`LIVE = False`) chạy như v7.9.

## v7.9 (2026-11-23)
Sửa từ 2 file timeline của lần chạy v7.8 trên Colab (Brazil – Norway, 10 phút đầu hiệp 1). Bảng điểm v7.8: khoảng lặng dài nhất 63 giây, 6 câu đọc trễ hơn 5 giây.

- **Khoảng lặng 63 giây (04:07–05:10) do bước ghép audio** (`voice/tts_v2.py`), không phải do kịch bản.
  - Câu lấp chỗ trống nào đi sau một câu lấp khác đều bị coi là "nối tiếp" và kéo lên đọc ngay sau câu trước. Bốn câu dự kiến lúc 03:37, 04:05, 04:27 và 04:58 bị đọc sớm từ 18 đến 61 giây, dồn hết vào 03:20–04:07, rồi im đến 05:10.
  - Sửa: một câu chỉ được nối tiếp khi giờ dự kiến của nó cách câu trước không quá `--join` (5 giây). Không câu nào bị đọc sớm hơn quá 5 giây nữa.
  - Mô phỏng lại với độ dài thật của các clip v7.8: khoảng lặng dài nhất giảm từ 71 xuống 28 giây.
- **6 câu đọc trễ (02:11–02:24 và 07:19–07:56) do tính sai tốc độ đọc.**
  - Kịch bản tính 2,86 từ/giây (2,6 × 1,1). Giọng ash đo được thực tế 2,51 từ/giây ở x1.1, nên câu dài hơn khoảng trống và các câu sau bị đẩy lùi dần.
  - Sửa: notebook `WORDS_PER_SECOND = 2.3` (bản cũ 2.6). Tốc độ dùng để tính kịch bản thành 2,53 từ/giây ở x1.1, khớp với số đo.
- **Câu YES nói sai thông tin trong trận** (đọc toàn bộ timeline cả trận):
  - "The score is 3:1" khi tỉ số đang 0-0, "end the first half" ở hiệp 2, "is booked" khi không có thẻ.
    - Sửa: bỏ những câu YES nói về tỉ số, bàn thắng, thẻ phạt hoặc đầu/cuối hiệp. Các thông tin này lấy từ metadata. Caption nào không còn câu nào thì bỏ cả caption; script in ra số caption bị bỏ.
  - "The the team players …" (do thay `[TEAM]`) → "The team players …".
- **Câu thống kê đếm từ sự kiện YES bị sai**, ví dụ "Twenty-seven corners so far in this half" (mô hình YES báo phạt góc quá nhiều).
  - Sửa: khi sự kiện lấy từ luồng YES thì không nói câu thống kê nữa. Bật lại bằng `--stats_from_yes`. Sự kiện FIFA vẫn đếm như cũ.
- **Cell 13 (bảng điểm) in thêm vị trí lỗi**: khoảng lặng dài nhất nằm ở phút nào, và giờ của từng câu đọc trễ.
- Đã chạy thử local kịch bản template với 103 sự kiện YES của lần chạy v7.8: bỏ 3 caption sai, còn 0 câu thống kê, 0 lỗi "the the".

## v7.8 (2026-11-20)
Sửa chỉ số còn bị đánh dấu trong bảng điểm v7.7 chạy trên Colab (Brazil – Norway, 10 phút đầu, sự kiện từ luồng YES): **khoảng lặng dài nhất 113 giây**. Các chỉ số khác đều đạt: 57% thời gian có tiếng nói, 2,47 từ/giây, tốc độ x1.1, 80% câu NO do gpt-4o-mini viết, 49 thông tin không lặp.

- Nguyên nhân 1: giới hạn mật độ của v7.6 (`--fill_target 0.4`). Khi 5 phút trước đó đã có khoảng 40% thời gian có tiếng nói, bộ lấp đứng chờ, có lúc gần 2 phút dù vẫn còn thông tin.
  - Sửa: `commentary/no_flow_v2.py --max_silence 20` (notebook `MAX_SILENCE = 20`). Im quá 20 giây thì vẫn nói một câu, dù đã chạm giới hạn mật độ.
- Nguyên nhân 2: kho thông tin dùng hết trước khi đủ 20 phút để nhắc lại (ví dụ phút 17:40 đến 20:06).
  - Sửa: im quá 40 giây mà không còn thông tin mới thì cho nhắc lại thông tin đã nói cách đó ít nhất 10 phút.
- Câu tóm tắt thay người hoặc thẻ phạt chỉ nhắc lại sau 20 phút như các thông tin khác (bản cũ 8 phút). Bàn thắng vẫn được nhắc lại sau 8 phút.
- Đã chạy thử local (template), khoảng lặng dài nhất trong lúc bóng lăn:

  | Trận và nguồn sự kiện | v7.7 | v7.8 |
  |---|---|---|
  | Brazil – Norway, sự kiện YES giả lập | 64 giây | 27 giây (không còn khoảng nào > 30 giây) |
  | Brazil – Norway, sự kiện FIFA | 136 giây | 44 giây |
  | Chelsea (chỉ có metadata FIFA) | 162 giây | 43 giây |

  Tỉ lệ thời gian có tiếng nói giữ khoảng 41% (Brazil – Norway) và 25% (Chelsea); 10 phút đầu mỗi hiệp không lặp thông tin.

## v7.7 (2026-11-20)
Chấm điểm tự động đoạn demo, luồng NO tự dùng sự kiện của luồng YES khi có.

- **`evaluation/check_commentary.py` (mới): bảng điểm của đoạn demo**, để so các phiên bản trên cùng một trận.
  - Từ `commentary_timeline.json` và `audio_timeline.json`:
    - % thời gian có tiếng nói;
    - khoảng lặng dài nhất;
    - số từ mỗi giây khi đang nói;
    - tốc độ clip trung bình;
    - số câu bị đọc trễ hơn 5 giây;
    - tỉ lệ câu NO do LLM viết;
    - số thông tin bị lặp (theo mã `facts` của v7.5).
  - Tùy chọn `--video`: nghe lại video bằng Whisper (`faster-whisper`, chạy ngay trên máy, không gửi đi đâu).
    - Kiểm tra số áo đọc cạnh tên cầu thủ có khớp metadata không.
    - Liệt kê các từ viết hoa không giống tên nào trong trận, thường là tên bị giọng đọc phát âm sai.
  - Notebook có **cell 13** chạy bảng điểm này, lưu vào `audio_openai/score_card.json`. Bật Whisper bằng `EVAL_WHISPER = True`.
- **Kết hợp luồng YES:** `NO_EVENTS = "auto"` (mặc định mới). Cell 10 dùng sự kiện của luồng YES nếu Drive đã có `output/yes/<trận>/results_dense_captioning.json` (cell 5–7), nếu không thì dùng FIFA, và in ra nguồn đang dùng. `"yes"` báo lỗi khi chưa có kết quả luồng YES.
- README: thêm `crawler/prepare_metadata.py` và `evaluation/check_commentary.py` vào sơ đồ thư mục.
- Đã chạy thử local:
  - Bảng điểm cho video demo v7.4 (Brazil – Norway) qua Whisper: 73% thời gian có tiếng nói (quá dày), 3,0 từ/giây khi đang nói, không sai số áo. Bắt được tên bị đọc sai: Ajer → "Iyer", Haaland → "Holland", Ørjan Nyland → "Orgion Niwand". Phép kiểm tra số áo bắt đúng một lỗi cài thử ("Marquinhos number 5").
  - Luồng NO với 118 sự kiện YES giả lập: câu sự kiện xen với câu nền, bộ lấp phản ứng theo sự kiện ("Two corners so far in this half"), mật độ khoảng 40% đều cả hai hiệp, 10 phút đầu không lặp thông tin.

## v7.6 (2026-11-20)
Luồng NO có thêm thông tin, nói đều cả hiệp, câu tự nhiên hơn.

- **Metadata đa nguồn** (`crawler/prepare_metadata.py`, mới):
  - Chép bản crawl FIFA mới, thêm `wikipedia/lineups.csv`, `wikipedia/squads.csv`, `tournament_path.csv` vào `video_test/metadata/<trận>/`. Bản cũ được giữ lại thành `<trận>_backup_<ngày>`.
  - **Chỉ giữ thông tin biết trước trận.** Bỏ phút thay người, thẻ phạt, tóm tắt trận của Wikipedia và PDF thống kê sau trận của FIFA.
- **`commentary/script_v2.py` đọc thêm dữ liệu** (nếu có các file trên):
  - **Vị trí chi tiết** theo Wikipedia (hậu vệ phải, tiền vệ trụ, cánh trái...). Chỉ dùng khi đủ 11 người và khớp sơ đồ. Ví dụ Ryerson thành hậu vệ phải, Martinelli thành tiền vệ trung tâm; các hàng của cả hai đội khớp 4-1-2-3.
  - **Hồ sơ cầu thủ:** CLB, số trận và số bàn cho đội tuyển *trước giải* (không dùng số của FIFA vì đã tính cả trận này), tuổi lúc bóng lăn.
  - **Thông tin cả đội:** cầu thủ trẻ nhất / lớn tuổi nhất, tuổi trung bình, người nhiều trận nhất, số cầu thủ chơi ở cùng một giải quốc gia.
  - **Hành trình ở giải:** kết quả vòng bảng, trận knock-out trước trận này. Trùng với kết quả trong `form.csv` thì tính là cùng một thông tin, không nói hai lần.
  - Kho thông tin của Brazil – Norway tăng từ khoảng 60 lên 118 mục.
- **Nói đều cả hiệp:** `--fill_target 0.4`.
  - Bộ lấp dừng khi 5 phút gần nhất đã có tiếng nói hơn 40% thời gian.
  - Mức này tự giảm khi trận ít thông tin, nên không còn kiểu nói dồn rồi im vài phút.
  - Thông tin nhắc lại sau 20 phút (`FILL_REUSE = 1200`).
- **Câu tự nhiên hơn:**
  - Prompt LLM thêm 2 quy tắc: nối hai ý thành một câu liền mạch; không mở đầu giống các câu vừa nói; không lặp kiểu "X wears number N".
  - LLM xem 6 câu gần nhất (bản cũ 3).
- Notebook: cell 3 báo trận có metadata Wikipedia hay chỉ có FIFA; thêm `FILL_TARGET` ở cell 2.
- Đã chạy thử local (template), tỉ lệ thời gian có tiếng nói theo từng đoạn 5 phút:
  - Brazil – Norway (metadata mới): khoảng 40–46%, cả hiệp 40%; 10 phút đầu không lặp thông tin. Bản v7.5: 23%, có khoảng im 2–3 phút.
  - Chelsea và Brazil bản cũ (chỉ FIFA): đều khoảng 20–25%, không còn bị dồn.

## v7.5 (2026-11-20)
Sửa các lỗi nghe thấy trong video demo Brazil – Norway của v7.4: đọc quá nhanh, chỉ có câu template, lặp thông tin, đội hình sai, đọc ký hiệu lỗi.

- **LLM phải chạy thật.** Bản v7.4 âm thầm dùng 100% câu template.
  - Notebook: `REQUIRE_LLM = True` (mặc định). Key OpenAI lỗi thì cell 10 dừng và báo đỏ, không tự chuyển sang template.
  - `commentary/no_flow_v2.py --min_llm_share 0.6`: in ra tỉ lệ câu do LLM viết, dừng báo lỗi nếu dưới 60%.
  - Kiểm tra tên riêng không phân biệt dấu: "Ståle" và "Stale", "Ødegaard" và "Odegaard" là một tên.
  - Câu bắt đầu bằng tên một cầu thủ không có trong thông tin của câu đó bị loại. Bản cũ bỏ qua chữ đầu câu, nên "Haaland leads Norway." vẫn lọt.
- **Nhịp nói.**
  - `OPENAI_SPEED` từ 1.5 giảm về 1.1.
  - `--fill_pause 2.5`: nghỉ 2,5 giây giữa các câu lấp khoảng lặng (bản cũ 0,7 giây).
  - `--fill_min 6`: chỉ lấp khoảng lặng dài hơn 6 giây (bản cũ 3 giây).
  - Tỉ số nhắc cách nhau ít nhất 4 phút (bản cũ 100 giây); câu về số áo cách nhau ít nhất 30 giây.
  - Sửa lỗi: khi mọi chủ đề đang chờ, bộ lấp bỏ luôn cả khoảng lặng còn lại, để lại khoảng im 2–3 phút. Giờ đợi 10 giây rồi thử lại.
- **Chống lặp theo thông tin.**
  - Mỗi thông tin có một mã (`player:Alisson`, `bench:home:*`, `form:away`...), ghi vào timeline ở trường `facts`.
  - Thông tin kịch bản chính đã nói (HLV, đội trưởng, sơ đồ, dự bị, phong độ...) không bị bộ lấp nói lại.
  - Một thông tin chỉ nhắc lại sau `--fill_reuse 1500` giây (25 phút); bản cũ chỉ sau 3 phút. Hết thông tin thì im lặng, không lặp.
- **Đội hình khớp sơ đồ.**
  - Không kể theo hàng (hậu vệ / tiền vệ / tiền đạo) nếu số người trong hàng lệch với sơ đồ. Ví dụ Norway 4-1-2-3 nhưng FIFA chỉ ghi 3 hậu vệ, còn Ryerson bị ghi là FW.
  - Bỏ câu "X plays up front for ..." lấy từ mã vị trí thô của FIFA.
- **Đọc ký hiệu.**
  - Phong độ đọc thành chữ: "draw, win, win, loss and win".
  - Tỉ số đọc thành chữ: "four one away", "one nil"; "Brazil 0, Norway 0" đọc "Brazil nil, Norway nil" (`voice/tts_v2.py`).
- Đã chạy thử local trên Brazil – Norway (template):
  - 10 phút đầu không còn thông tin nào lặp (bản v7.4: số áo kể 2 lần, dự bị 3 lần).
  - Tỉ lệ thời gian có tiếng nói 23% (bản v7.4: 88%, chủ yếu do lặp). Lời bình còn thưa vì kho thông tin của trận chỉ có khoảng 60 mục; v7.6 bổ sung thêm.

## v7.4 (2026-11-20)
- Notebook test (`notebooks/colab_test_pipeline_v7.4.ipynb`): cell 2 mặc định là **test luồng NO trên Brazil – Norway**, mở ra chạy ngay cell 2, 3, 4, 10, 12 mà không phải sửa gì. Trước đây mặc định là Chelsea – Man City nên dễ chạy nhầm trận.
  - Trận: `TEST_GAMES = ["2026-07-05 - Brazil 1 - 2 Norway"]`.
  - Sự kiện: `NO_EVENTS = "fifa"`.
  - Video: `VIDEO_NAME = "{half}_720p.mp4"`.
  - Giọng và tốc độ: `OPENAI_SPEED = 1.5`, giọng `ash` cho cả hai luồng, `OPENAI_STYLE_NO` kiểu bình luận viên nam hào hứng.
  - Đoạn demo: 10 phút đầu hiệp 1 (`DEMO_END = "10:00"`; `""` = cả hiệp).
  - Cuối cell 2 in ra phiên bản notebook, trận, video, giọng và tốc độ đang dùng, để kiểm tra trước khi chạy tiếp.
- `voice/tts_v2.py`: khi có đoạn demo (`--start` / `--end`), chỉ mã hóa video của đoạn demo (`<hiệp>_demo.mp4`).
  - Không còn ghi video cả hiệp `<hiệp>_commentary.mp4`; với video 720p file này khoảng 1,2 GB.
  - Thêm `--full_video` (notebook: `FULL_VIDEO = True`) nếu vẫn cần video cả hiệp.
- Đã chạy thử local trên Brazil – Norway (clip giả trong cache, không gọi API): `1_demo.mp4` dài 64 giây, 1280×720, có tiếng bình luận, đọc x1.5; không tạo `1_commentary.mp4`.

## v7.3 (2026-11-19)
- `voice/tts_v2.py`: thêm `--openai_speed` (mặc định 1.0). Ví dụ `--openai_speed 1.5` làm mọi câu đọc nhanh hơn 1,5 lần mà không đổi cao độ giọng (dùng lại WSOLA).
  - Phần tăng tốc cho vừa khoảng trống được cộng thêm, nhưng tổng tốc độ không quá `--max_total_speed` (mặc định 1,75).
  - Hai lần tăng tốc gộp thành một lần kéo giãn, nên tiếng nghe tốt hơn.
  - Tăng tốc làm sau bước cache, nên đổi tốc độ không phải gọi lại OpenAI.
- `commentary/no_flow_llm.py`: khi không có `1_224p.mp4`, độ dài hiệp lấy từ video có độ phân giải khác, ví dụ `1_720p.mp4`. Nhờ vậy luồng NO chạy được với thư mục chỉ có video 720p.
- Notebook test (`notebooks/colab_test_pipeline_v7.3.ipynb`) có thêm các biến ở cell 2:
  - `NO_EVENTS = "fifa"`: test riêng luồng NO, không cần luồng YES, model hay GPU. Chạy cell 2, 3, 4, 10, 12.
  - `VIDEO_NAME = "{half}_720p.mp4"`: ghép giọng vào video 720p.
  - `OPENAI_SPEED = 1.5`: đọc nhanh 1,5 lần. Cell 10 tự nhân `WORDS_PER_SECOND` với tỉ lệ này để LLM viết câu dài hơn cho vừa khoảng trống.
  - `OPENAI_STYLE_NO`: chỉ dẫn riêng cho giọng đọc luồng NO.
  - `TTS_ONLY`: chọn đọc câu `all`, `no` hoặc `yes`.
  - Cell 3 nhận video `1_*p.mp4` (224p, 720p...).
- Đã chạy thử local trên Brazil – Norway (template, không gọi API):
  - luồng NO chạy với `--wps 2.6` và `--wps 3.9`;
  - `voice.tts_v2 --engine openai --openai_speed 1.5` với clip giả trong cache: mọi clip x1.5, tốc độ đo được 3,9 từ/giây, khớp với lịch; câu sự kiện không bị đọc trễ.

## v7.2 (2026-11-19)
- `crawler/fifa_crawl.py`: API FIFA có lúc ngừng trả lời vài giây (lỗi timeout WinError 10060). Trước đây chỉ cần một request hồ sơ cầu thủ hỏng là cả lần crawl dừng.
  - `get()` giờ thử lại 5 lần, chờ 3, 6, 9, 12 giây giữa các lần; timeout mỗi request là 20 giây.
  - Hồ sơ cầu thủ, HLV, đội, mùa giải, giải đấu gọi qua `get_optional()`: nếu vẫn lỗi thì in "bỏ qua ..." và để trống các cột đó, phần còn lại vẫn crawl đủ.
- Đã chạy thử local: crawl Brazil – Norway (World Cup 2026) đủ 50 cầu thủ có hồ sơ, 81 sự kiện, 3 bàn.

## v7.1 (2026-11-18)
- Đổi tên thư mục `clients/` thành **`api/`** cho dễ hiểu. Thư mục này chứa phần gọi API bên ngoài: `api/openai_client.py`, `api/gemini_client.py`.
  - Lệnh kiểm tra key: `python -m api.openai_client --check`, `python -m api.gemini_client --check`.
  - Import trong `commentary/no_flow_v2.py`, `voice/tts_v2.py`, `voice/voice_samples.py`, các notebook và tài liệu đã đổi theo.
- Đã chạy thử local: các lệnh `--help` chạy được; luồng NO `--llm openai` import được `api.openai_client` và dừng đúng chỗ báo thiếu `OPENAI_API_KEY`; venv Kokoro chạy được `-m voice.tts_v2`.

## v7.0 (2026-11-18)
Sắp xếp lại thư mục. Code chỉ đổi chỗ, cách chạy không đổi kết quả.

- Code chia theo vai trò (sơ đồ trong `README.md`):
  - `deltalab/`: model, train, infer, luồng YES;
  - `features/`: video → npy;
  - `crawler/`: metadata và website crawl;
  - `commentary/`: luồng NO;
  - `voice/`: TTS;
  - `clients/`: OpenAI, Gemini;
  - `evaluation/`;
  - `notebooks/`;
  - `docs/`: HUONG_DAN, NO_FLOW_SCRIPT, assets.
- `models/`, `dataset/`, `metadata/`, `outputs/` vẫn là thư mục dữ liệu, không đưa lên GitHub. `models/` tiếp tục chứa checkpoint, nên code model nằm ở `deltalab/`.
- **Cách chạy mới:** luôn chạy từ thư mục gốc repo, dạng `python -m <thư mục>.<file>`. Ví dụ `python fifa_crawl.py` thành `python -m crawler.fifa_crawl`, và `python crawl_web.py --open` thành `python -m crawler.crawl_web --open`.
  - Tất cả notebook đã đổi sẵn: `run(["python", "-m", "deltalab.infer_match", ...])`; Kokoro dùng `KOKORO_PY -m voice.tts_v2`.
  - Import trong code đổi thành `from deltalab.dataset import ...`, `from clients.gemini_client import ...`.
- Checkpoint `.pth.tar` và mapper `.pt` trên Drive vẫn dùng được, vì chúng chỉ lưu tensor, không lưu đường dẫn module.
- Notebook nằm trong `notebooks/`, nên link Colab đổi thành `.../blob/main/notebooks/colab_test_pipeline_v7.0.ipynb`.
- Đã chạy thử local:
  - Mọi module có giao diện dòng lệnh đều chạy được `python -m ... --help`. Các module của `deltalab` được kiểm tra với thư viện giả, vì máy local không có `wandb` và `sklearn`.
  - Luồng NO với câu khuôn trên trận Chelsea cho ra 1153 câu cho cả 2 hiệp.
  - venv Kokoro chạy được `-m voice.tts_v2`.
  - Website crawl trận chung kết World Cup 2026 Spain – Argentina, lưu vào `metadata/fifa`.

## v6.4 (2026-11-18)
- `fifa_crawl.py`: khi không tìm thấy trận trong mùa giải đã nhập, crawler tìm các trận của hai đội đó trong khoảng 2 năm trước và sau, ở mọi giải (tối đa 6 trận). Thông báo lỗi kèm năm cần nhập cho từng trận. Ví dụ: Brazil – Norway, nhập năm 2025 → gợi ý "2026-07-05 FIFA World Cup 2026: Brazil 1 - 2 Norway → năm 2026".
- `crawl_web.py`: các trận gợi ý hiện thành nút. Bấm vào thì trang tự điền năm và tên giải rồi tìm lại.
- Chế độ "tự động nam/nữ": nếu bên nam không có trận nào để gợi ý mà bên nữ có, trang hiện thông báo của bên nữ.

## v6.3 (2026-11-18)
Website nhỏ để crawl metadata trận đấu, và crawler lấy thêm nhiều trường hơn.

- `crawl_web.py` (mới): chạy `python crawl_web.py --open`, rồi mở http://127.0.0.1:8765.
  - Nhập mùa giải (tên giải, có thể để trống), năm tổ chức, đội 1, đội 2, chọn nam/nữ (mặc định tự động: thử nam rồi nữ).
  - Nếu có nhiều trận thì chọn trận cần crawl. Trang hiện log trong lúc crawl, rồi hiện từng file CSV thành tab, có ô lọc dòng, tải từng file hoặc cả `.zip`.
  - Chỉ dùng thư viện chuẩn Python (không cần Flask). Chỉ nghe ở 127.0.0.1, nên chỉ máy này mở được.
- `fifa_crawl.py` có thêm dữ liệu (thêm cột vào file cũ, không đổi cột có sẵn, nên `script_v2.py` vẫn đọc như trước):
  - `lineups.csv`: hồ sơ FIFA của từng cầu thủ, gồm ngày sinh, tuổi lúc bóng lăn, chiều cao, cân nặng, nơi sinh, quốc tịch, số trận và số bàn cho đội tuyển, ngày ra mắt đội tuyển.
  - `staff.csv`: ngày sinh và tuổi của HLV.
  - `teams.csv` (mới): viết tắt, năm thành lập, thành phố, địa chỉ, liên đoàn châu lục, sơ đồ, HLV.
  - `goals.csv` (mới): người ghi bàn, đội của người ghi bàn, người kiến tạo, loại bàn (`goal`, `penalty`, `own goal`). Với phản lưới nhà, `team` là đội được tính bàn, `scorer_team` là đội của cầu thủ đá phản lưới.
  - `match_info.csv`: thêm khoảng 20 trường, gồm nam/nữ, ngày bắt đầu và kết thúc mùa giải, viết tắt tên đội, HLV hai đội, đội thắng, số phút bù giờ mỗi hiệp, tỉ số tổng hai lượt, địa chỉ và tọa độ sân, sân có mái che không, số bàn, số thẻ vàng, thẻ đỏ, lượt thay người.
  - `all_metadata.csv` (mới): gộp mọi file thành một bảng dài (`section, row, field, value`).
  - Tắt phần hồ sơ bằng `--no_profiles` (bớt khoảng 45 request).
  - Trận nữ: câu đội hình trong `facts.csv` dùng "in front of her" thay vì "him".
  - Lỗi nhập liệu (không tìm thấy đội, năm sai, không có trận) báo bằng `CrawlError`, để web hiện được thông báo lỗi.
- Đã chạy thử local qua web:
  - Chelsea – Man City (WSL 2025/26): 2 trận tìm được; crawl trận 5/9 mất 20 giây, 40 cầu thủ có hồ sơ, 3 bàn (có 1 phản lưới), `all_metadata` 2781 ô.
  - Brazil – Norway (World Cup 2026): 47 giây, 50 cầu thủ, 3 bàn (có 1 phạt đền).
  - Dòng lệnh: Arsenal – Liverpool 2023 tìm được 3 trận, gồm cả FA Cup.

## v6.2 (2026-11-17)
Giọng đọc hào hùng hơn, hợp với bóng đá.

- `tts_v2.py`: `--openai_style epic` (mặc định mới) dặn `gpt-4o-mini-tts` đọc như bình luận viên Anh ở trận lớn: câu sự kiện dồn dập, bàn thắng gào lên ("Goal" kéo dài), dẫn chương trình giọng trầm, uy, có không khí trận đấu. `--openai_style calm` là cách đọc nhẹ nhàng của v5.6. Mỗi phần thay riêng được bằng `--openai_style_yes`, `--openai_style_goal`, `--openai_style_no`.
- `voice_samples.py` (mới): mỗi giọng OpenAI một file wav, cùng đọc 3 câu (sự kiện, bàn thắng, dẫn chương trình), để nghe rồi chọn giọng. Đã tạo đủ 13 giọng kiểu epic (alloy, ash, ballad, coral, echo, fable, nova, onyx, sage, shimmer, verse, marin, cedar), cùng ash và onyx kiểu calm để so sánh. Tốc độ đọc hai kiểu gần như nhau, nên timeline không phải đổi.
- Notebook `colab_test_pipeline_v6.2`, cell 2: `OPENAI_STYLE = "epic"`. Đổi giọng hoặc cách đọc thì cell 12 đọc lại các câu từ đầu (clip cũ không dùng lại được).

## v6.1 (2026-11-17)
- `script_v2.py`: câu lấp khoảng lặng không nhắc tỉ số trong 60 giây trước một bàn thắng. FIFA chỉ ghi phút: bàn "31'" xảy ra trong khoảng 30:00–30:59 nhưng được ghi là 31:00. Lần chạy thử cả hiệp 1 có câu *"We're still goalless…"* lúc 30:53, khi bàn thắng có thể đã có trong video.
- Chạy thử cả hiệp 1 trận Chelsea trên máy local, đúng luồng của notebook (dùng sự kiện FIFA thay luồng YES):
  - `gpt-4o-mini` viết 497 câu NO trong 11,5 phút; 29 câu bị loại và dùng khuôn (22 có từ khen chê như "strong form", 7 quá dài); 65 câu được hỏi lại ngắn hơn.
  - `gpt-4o-mini-tts` đọc 540 câu trong 10 phút, 0 lỗi. 83% thời gian có lời nói, khoảng nghỉ dài nhất 2,7 giây, câu YES lệch 0 giây, câu NO lùi tối đa 9,5 giây so với kịch bản, 22 câu được tăng tốc (tối đa 1,25 lần).
  - Bàn thắng phút 31: sự kiện lúc 31:00, câu báo bàn thắng của luồng NO lúc 31:05–31:13.

## v6.0 (2026-11-17)
Notebook test: chỉ chạy trận Chelsea – Man City, cả hiệp 1. Code Python giữ nguyên.

- Cell 2: `TEST_GAMES = ["2025-09-05 - Chelsea 2 - 1 Manchester City"]`. Cell 3 chỉ giữ các trận trong danh sách này, nên mọi cell sau (TimeSformer, luồng YES, luồng NO, giọng đọc) chỉ chạy trận Chelsea. `[]` = mọi trận trên Drive. Trận Brazil – Norway để test sau.
- Đoạn demo mặc định là cả hiệp 1: `DEMO_HALF = 1`, `DEMO_START, DEMO_END = "00:00", ""`. Cell 10 gọi `gpt-4o-mini` cho cả hiệp 1 (khoảng 540 câu NO), cell 12 đọc cả hiệp 1 bằng `gpt-4o-mini-tts` và ghép vào video.

## v5.9 (2026-11-16)
Luồng NO: LLM **`gpt-4o-mini`** viết câu bình luận, **`gpt-4o-mini-tts`** đọc. Dùng chung một key OpenAI.

- `openai_client.py` (mới): gọi chat model của OpenAI qua REST, không cần SDK. Key lấy từ `OPENAI_API_KEY`. Lỗi 429/5xx thì thử lại; key sai hoặc hết tiền thì dừng gọi LLM, các câu còn lại dùng khuôn. `python openai_client.py --check` để kiểm tra key.
- `no_flow_v2.py`:
  - `--llm openai --openai_model gpt-4o-mini`. Prompt và các bước kiểm tra giống Gemini (đúng số, đúng tên, vừa thời gian trống, không lời khen chê).
  - `--rpm` mặc định: Gemini 12, OpenAI 300.
  - `--llm_half`, `--llm_start`, `--llm_end`: chỉ gọi LLM cho đoạn demo, các câu khác dùng khuôn (chế độ liên tục có hơn 1000 câu mỗi trận).
  - Kiểm tra chặt hơn. Thêm từ cấm: key, vital, star, strong, talented, influential, boast. Câu tự gọi một trận cũ là "last meeting / last encounter" mà dữ liệu không nói vậy thì bị loại. Prompt thêm luật tương ứng.
- Notebook `colab_test_pipeline_v5.9`, cell 2: `NO_LLM = "openai"` (hoặc `"gemini"` / `"template"`), `OPENAI_LLM_MODEL = "gpt-4o-mini"`, `LLM_DEMO_ONLY = True`, `FILL_LLM = True`. Cell 10 đọc secret `OPENAI_API_KEY` và kiểm tra key trước khi chạy; cell 12 dùng lại key đó.
- Chạy thật trên máy local, trận Chelsea, đoạn 28:00–38:00 hiệp 1 (dùng sự kiện FIFA thay luồng YES): `gpt-4o-mini` viết 103/111 câu NO trong khoảng 1 phút. 8 câu bị loại (khen chê, "last meeting") và dùng khuôn; 16 câu quá dài được hỏi lại ngắn hơn. `gpt-4o-mini-tts` đọc 117 câu, 0 lỗi: 80% thời gian có lời nói, khoảng nghỉ dài nhất 2,1 giây, câu YES lệch 0 giây, 12 câu được tăng tốc nhẹ.

## v5.8 (2026-11-16)
Notebook test: luồng NO không dùng ElevenLabs nữa. Giọng đọc của cả hai luồng là OpenAI `gpt-4o-mini-tts`. Chỉ sửa notebook, code Python giữ nguyên.

- Luồng chính: cell 1–7 → 10 → 12. Chỉ làm demo: cell 2, 3, 4, 10, 12.
- Cell 8–9 (bản cũ, ElevenLabs) mặc định bỏ qua, chỉ chạy khi `RUN_OLD_ELEVENLABS = True`. Cell 11 (Gemini TTS) mặc định bỏ qua, chỉ chạy khi `RUN_GEMINI_TTS = True`. Code của các cell này vẫn giữ.
- Cell 10: `GEMINI_LLM_MODEL = "template"` là mặc định. Câu NO lấy từ khuôn của kịch bản 2.0, không gọi LLM và không đọc secret Gemini. Đặt tên model Gemini thì dùng Gemini như trước.
- Phần giới thiệu và secrets: chỉ cần `OPENAI_API_KEY` (cell 12). Không cần key ElevenLabs.

## v5.7 (2026-11-16)
Sửa lỗi `AssertionError: Torch not compiled with CUDA enabled` ở cell 7 (luồng YES, `infer_match.py`) khi Colab chạy runtime CPU (không chọn GPU).

- `infer_match.py`: thêm `--device` (mặc định `cuda`). Máy không có GPU thì tự chuyển sang `cpu` và in `device cpu` ở dòng đầu log. Trên CPU chậm hơn, mỗi trận vài phút.
- `retune.py`: `load_spotting` và `load_caption` nhận thêm tham số `device` (mặc định `cuda` như cũ) và nạp checkpoint với `map_location`, nên checkpoint train trên GPU vẫn mở được trên CPU.
- Bước tạo feature TimeSformer (cell 5–6) vẫn cần GPU. Nếu feature `.npy` đã có trên Drive thì cell 7 chạy được trên CPU.

## v5.6 (2026-11-16)
Giọng đọc OpenAI TTS.

- `tts_v2.py`: `--engine openai`, model `--openai_model gpt-4o-mini-tts`, giọng `--openai_voice_yes ash` (sự kiện) và `--openai_voice_no onyx` (dẫn chương trình). Phong cách đọc gửi qua `instructions`: sự kiện thì nhanh và sôi nổi, bàn thắng thì phấn khích, dẫn chương trình thì ấm và nhịp nhanh. Ký hiệu được đổi thành lời như với Kokoro. Gọi thẳng API bằng `urllib`, không cần cài thư viện. Lỗi 429/5xx thì thử lại; key sai hoặc hết tiền thì dừng, các clip đã tạo được giữ lại.
- Key chỉ đọc từ biến môi trường `OPENAI_API_KEY` (Colab: Secrets), không ghi ra file.
- Notebook `colab_test_pipeline_v5.6`, cell 2: `TTS_ENGINE = "openai"` (hoặc `"kokoro"`), `OPENAI_TTS_MODEL`, `OPENAI_VOICE_YES`, `OPENAI_VOICE_NO`. Cell 12 đọc secret `OPENAI_API_KEY`, chạy bằng Python của Colab (không cần môi trường Kokoro). Kết quả ở `audio_openai/`.
- Chạy thật trên máy local, đoạn 28:00–38:00 hiệp 1 trận Chelsea, timeline liên tục v5.5: 117 câu, 0 câu lỗi. 79% thời gian có lời nói, khoảng nghỉ dài nhất 2,2 giây, câu YES lệch 0 giây, 6 câu được tăng tốc (dưới 1,25 lần). Tốc độ đọc đo được: ash 1,62 từ/giây, onyx 2,18 từ/giây (chậm hơn mức 2,6 dùng khi lập timeline).

## v5.5 (2026-11-16)
Luồng NO **bình luận liên tục, không ngừng**. Kịch bản cũ (câu bắt buộc + thông tin nền) giữ nguyên; phần mới chạy sau nó.

- `script_v2.py`: thêm `Filler` và `fill_continuous()`. Mọi khoảng lặng dài hơn 3 giây giữa 2 câu (YES hoặc NO) được lấp bằng câu `FILL`, độ dài vừa khoảng lặng (số từ = thời gian × tốc độ đọc). Các câu cách nhau 0,7 giây và kết thúc trước câu kế tiếp 1 giây. Không lấp trước câu chào mừng, sau câu hẹn hiệp 2 (C2), sau câu chào tạm biệt (G4) và sau câu báo hiệp phụ (H1).
- Nội dung câu lấp lấy từ metadata FIFA và luồng YES:
  - thông tin tĩnh: cầu thủ và số áo, vị trí, hàng hậu vệ / tiền vệ / tiền đạo, đội trưởng, HLV, sơ đồ, dự bị, phong độ 5 trận, các lần đối đầu, trọng tài, khán giả, sân, giải đấu;
  - thông tin theo thời điểm: tỉ số, số phút còn lại của hiệp, nhắc lại bàn thắng / thẻ / thay người đã xảy ra;
  - thống kê từ luồng YES: đếm phạt góc, phạm lỗi, dứt điểm, cứu thua, đá phạt, việt vị, thẻ vàng trong hiệp ("That's the third corner of the first half"); nói ngay sau câu YES cùng loại.
- Các chủ đề luân phiên (chủ đề nói lâu nhất được ưu tiên). Mỗi câu nói một lần trước; khi đã nói hết thì câu nói lâu nhất được nói lại với cách diễn đạt khác, không lặp trong vòng 3 phút. Cầu thủ đã bị thay ra hoặc bị đuổi thì không được nhắc là đang đá.
- `no_flow_v2.py`: `--continuous` bật chế độ này; `--fill_pause` (0,7 giây); `--fill_llm` cho câu lấp đi qua Gemini (mặc định không: mỗi trận hàng nghìn câu, vượt xa quota miễn phí). Sau khi chạy, in ra mỗi hiệp số phút có lời nói và khoảng lặng dài nhất.
- Notebook `colab_test_pipeline_v5.5`, cell 2: `CONTINUOUS = True`, `FILL_LLM = False`, `NO_FLOW_V2_GAMES = []`. Trước đây cell 10 dùng `NO_FLOW_GAMES` (chỉ trận Brazil) nên bỏ qua trận Chelsea; nay cell 10 có danh sách trận riêng, mặc định chạy mọi trận. Ở chế độ liên tục, cell 10 in các câu của đoạn demo.
- Đã chạy thử với khuôn câu, dùng sự kiện FIFA thay luồng YES. Chelsea – Man City: 1046 câu NO (1011 câu lấp), khoảng 85% thời gian mỗi hiệp có lời nói, khoảng lặng dài nhất 4,4 giây (trước đây: 36 câu). Brazil – Norway: 1221 câu NO, khoảng 83%, khoảng lặng dài nhất 4,5 giây.
- `tts_v2.py`: `--spread` (mặc định 2 giây). Khi chạy thật, clip Kokoro (đã cắt khoảng lặng) ngắn hơn ước tính, nên các câu NO nối tiếp bị dồn lên sớm và để lại khoảng lặng 6–13 giây trước câu YES (câu YES không được đọc sớm hơn sự kiện). Nay thời gian dư được chia đều vào các khoảng nghỉ của chuỗi câu đó, mỗi khoảng nghỉ thêm tối đa 2 giây. Câu YES vẫn đúng giờ.
- Chạy thật Kokoro trên máy local, đoạn 28:00–38:00 hiệp 1 trận Chelsea (114 câu, gồm 6 câu YES): trước khi sửa thì tổng khoảng lặng giữa các câu là 126 giây, khoảng dài nhất 12,7 giây; sau khi sửa thì 78% thời gian có lời nói, khoảng nghỉ phổ biến khoảng 1 giây, dài nhất 3,0 giây, câu YES lệch 0 giây.
- Hạn chế: chỉ có metadata, không nhìn thấy sân, nên sau khoảng 5 phút đầu các thông tin bắt đầu được nhắc lại. Một câu lấp xuất hiện trung bình khoảng 4 lần mỗi trận, nhiều nhất 14–16 lần.

## v5.4 (2026-11-12)
- Notebook test, cell 12: bỏ tuỳ chọn `-q` của lệnh `spacy download` (spaCy 3.8 hiểu `-q` là tên gói và báo lỗi "No compatible package found for '-q'").

## v5.3 (2026-11-12)
Sửa cell 12 của notebook test: Colab dùng Python 3.13 nên `pip install kokoro` lỗi (Kokoro cần Python 3.10–3.12).

- Cell 12 tạo môi trường Python 3.12 riêng bằng `uv` (`/content/kokoro_env`), cài torch bản CPU, Kokoro và gói ngôn ngữ spaCy `en_core_web_sm`, rồi chạy `tts_v2.py` bằng Python của môi trường đó. Chỉ cài một lần mỗi phiên Colab.
- Đã chạy thật Kokoro trên máy local theo đúng cách này (Python 3.12, CPU): 11 câu của đoạn 28:00–38:00 hiệp 1 trận Chelsea, khoảng 1 phút.
- `tts_v2.py`: sửa ghi chú cài đặt.

## v5.2 (2026-11-12)
Giọng đọc **không cần API** (Kokoro, chạy trên Colab) và cắt **đoạn video demo**. Phần Gemini TTS giữ nguyên.

- `tts_v2.py`:
  - `--engine kokoro`: Kokoro-82M (model mã nguồn mở) chạy ngay trên máy, không key, không quota, chỉ tiếng Anh. Cần `pip install "kokoro>=0.9.4" soundfile`, espeak-ng, Python 3.10–3.12. `--engine gemini` (mặc định) như cũ.
  - Giọng Kokoro: `--kokoro_voice_yes am_michael` (sự kiện, tốc độ 1,1), `--kokoro_voice_no bm_george` (dẫn chương trình), bàn thắng tốc độ 1,15.
  - Với Kokoro, ký hiệu được đổi thành lời trước khi đọc: `85'` → "85th minute", `90'+4'` → "90th minute plus 4", `2-1` → "2 1", `1-0` → "1 nil", `3-4-2-1` → "3 4 2 1", `BRIGHT (Chelsea)` → "Bright, Chelsea,".
  - `--start MM:SS --end MM:SS`: chỉ đọc các câu trong đoạn đó của hiệp, ghi thêm `<hiệp>_demo.wav` và `<hiệp>_demo.mp4` (cắt đúng đoạn).
  - `--video_name`: tên file video của hiệp (mặc định `{half}_224p.mp4`; ví dụ `{half}_720p.mp4` nếu cắt bằng `cut_halves.py --height 720`).
- Notebook `colab_test_pipeline_v5.2`:
  - Cell 12 (mới): cài Kokoro, đọc đoạn demo (`DEMO_HALF`, `DEMO_START`, `DEMO_END`), ghép vào video, hiện video ngay trong notebook. Kết quả ở `output/timeline_v2/<trận>/audio_kokoro/`.
  - Chỉ làm demo: chạy cell 2, 3, 4, 10, 12 (không cần GPU nếu đã có kết quả luồng YES trên Drive).
  - Cell 10: `GEMINI_LLM_MODEL = "template"` thì không gọi Gemini; kiểm tra key lỗi thì tự chuyển sang khuôn câu thay vì dừng.
- Chưa chạy thật Kokoro trên máy local (Python 3.13 không cài được); phần code quanh nó đã thử bằng module giả.

## v5.1 (2026-11-12)
Độ dài câu khớp với khoảng trống trên timeline; audio đọc liền mạch, `gameTime` ghi đúng lúc câu được nghe.

- `script_v2.py`:
  - `time_slots()`: mỗi câu (YES và NO) có **slot** = số giây đến câu kế tiếp trên timeline, trừ 0,3 s.
  - `max_words()`: số từ đọc được trong slot = (slot − 0,5 s) × tốc độ đọc (mặc định 2,6 từ/giây tiếng Anh; tiếng Việt tính theo âm tiết, khoảng 4–5 âm tiết/giây).
  - Câu trong chuỗi (A1→A2→A3, C1→C1b→C2, G1→G4) ghi `after` = câu đứng trước.
- `no_flow_v2.py`:
  - Tin nhắn gửi LLM có thêm `TIME: x giây, tối đa n từ`. Quy tắc 5 của system prompt: không bao giờ dài hơn TIME cho phép.
  - Câu trả lời dài hơn slot thì hỏi lại LLM một lần (`--retries 1`), yêu cầu ngắn hơn; vẫn dài thì dùng khuôn câu.
  - Timeline ghi thêm: `slot`, `words`, `max_words`, `est_seconds`, `over`. File `.txt` in `(số từ/tối đa, thời lượng ước tính/slot)` sau mỗi câu.
  - Tham số mới: `--wps` (tốc độ đọc), `--gap`, `--retries`.
  - Không giới hạn token ở API: giới hạn token cắt câu giữa chừng, và model 3.x tính cả token suy nghĩ vào giới hạn. Độ dài được kiểm soát bằng số từ.
- `tts_v2.py`:
  - Cắt khoảng lặng ở 2 đầu mỗi clip, xếp theo độ dài **thật**:
    - câu NO nối tiếp (theo `after`, hoặc dự kiến cách câu trước ≤ `--join` 5 s) bắt đầu ở giây kế tiếp sau khi câu trước kết thúc;
    - câu YES không bao giờ đọc trước sự kiện;
    - không có 2 câu chồng nhau.
  - Clip dài hơn slot thì tăng tốc bằng WSOLA (không đổi cao độ), tối đa `--max_speed 1.25`.
  - `audio_timeline.json`: `gameTime` / `gameTimeEnd` = lúc câu thực sự được nghe, `planned` = giờ trong kịch bản, `speed`, `follows`. Ghi thêm tốc độ đọc đo được (`words_per_second`) để chỉnh `--wps`.
  - Đọc được cả timeline v1 (`no_flow_llm.py`): tự tính slot, đổi `[PLAYER] ([TEAM])` thành "the player (the team)".
  - Chỉ tạo Gemini client khi có câu chưa có trong cache (chạy lại toàn bộ từ cache thì không cần key).
- Notebook `colab_test_pipeline_v5.1`: thêm `WORDS_PER_SECOND`, `TTS_MAX_SPEED`, `TTS_TIMELINE` ("v2" timeline cell 10, "v1" timeline cell 8).

## v5.0 (2026-11-12)
Luồng NO **v2** (kịch bản 2.0 + Gemini) và **giọng đọc** (Gemini TTS). Đây là các file mới; code cũ giữ nguyên (`no_flow_llm.py` với ElevenLabs, cell 8–9 của notebook test vẫn chạy được).

- `script_v2.py` (mới): kịch bản 2.0 của `NO_FLOW_SCRIPT.md` cho mọi trận.
  - Tính biến từ metadata FIFA: loại trận (league / group / knockout / final), vòng sau, tỉ số, đội dẫn, người ghi bàn, phong độ, đối đầu, đội trưởng...
  - Khuôn câu có điều kiện; ưu tiên biến thể đúng loại trận và đúng tỉ số; bỏ khuôn thiếu biến.
  - Xếp lịch:
    - câu bắt buộc: chào mừng, 2 đội + HLV, ý nghĩa trận, tin nóng (bàn, thẻ, thay người, phạt đền, VAR, nghỉ uống nước), nhắc tỉ số mỗi ~10 phút, hết hiệp 1, đầu hiệp 2, phút 80', bù giờ, hết trận;
    - thông tin nền (mỗi chủ đề một lần mỗi trận) trong khoảng trống ≥ 2 phút.
  - Câu bắt buộc trùng câu YES thì lùi lại; không có chỗ thì giữ giờ và tắt câu YES bị đè (`muted`).
  - Câu YES bỏ `[PLAYER]` / `[TEAM]` ("the player", "the team") để đọc thành tiếng.
- `no_flow_v2.py` (mới): Gemini nói lại từng câu của kịch bản.
  - Kiểm tra: số không có trong tin nhắn, tên lạ, quá dài, từ cấm (giờ trong ngày, thời tiết, khen chê). Lỗi thì dùng khuôn câu.
  - Các khoảnh khắc chia nhiều câu (mở đầu, hết hiệp 1, hết trận): mỗi câu chỉ nói phần của nó (quy tắc 10 trong prompt).
- `tts_v2.py` (mới): Gemini TTS.
  - 2 giọng: Puck đọc câu sự kiện, Charon dẫn chương trình; bàn thắng đọc giọng hào hứng.
  - Mỗi câu thành một wav (cache), đặt đúng thời điểm, ghép audio từng hiệp, lồng vào video bằng ffmpeg.
- `gemini_client.py` (mới): gọi Gemini bằng REST, không cần SDK.
  - Key đọc từ biến môi trường `GEMINI_API_KEY`, không ghi vào file.
  - Model TTS 2.5 dùng `generateContent`; model TTS mới (3.x) dùng Interactions API (với `generateContent`, model 3.x đọc cả câu chỉ dẫn giọng thành tiếng).
  - Danh sách model thử lần lượt: model trước hết quota thì chuyển sang model sau.
  - `python gemini_client.py --check`: kiểm tra key, liệt kê model, thử viết câu và đọc giọng.
- Model:
  - Không có model TTS "gemini-2.5-flash-lite". Model TTS Flash-Lite là `gemini-3.8-flash-lite-tts` (mặc định), dự phòng `gemini-2.5-flash-preview-tts`, `gemini-3.1-flash-tts-preview`.
  - Viết câu: `gemini-2.5-flash-lite` → `gemini-3.1-flash-lite` → `gemini-3.5-flash-lite`. Gói miễn phí của `gemini-2.5-flash-lite` chỉ cho 20 lượt gọi, không đủ một trận.
- Chạy thử trận Chelsea – Man City (sự kiện FIFA thay cho YES): 36 câu NO, 33 câu Gemini viết, 3 câu dùng khuôn vì quá dài. TTS 6 câu đầu và ghép audio hiệp 1 chạy được.
- `colab_test_pipeline_v5.0.ipynb`: thêm cell 10 (luồng NO v2) và cell 11 (giọng đọc + video), cần secret `GEMINI_API_KEY`.
- `NO_FLOW_SCRIPT.md`: thêm quy tắc 10 (mỗi câu chỉ nói phần của nó), mục 7 trỏ tới code mới. `HUONG_DAN.md`: hướng dẫn v2.

## v4.15 (2026-11-12)
- `NO_FLOW_SCRIPT.md` viết lại thành **kịch bản 2.0, dùng chung cho mọi trận** (bản 1.0 gắn với trận Brazil – Norway).
  - Mục 1: danh sách biến `{...}` lấy từ metadata FIFA (`match_info`, `staff`, `lineups`, `form`, `head_to_head`, `standings_before`, `events`) và các biến code tính sẵn (`{round_phrase}`, `{next_stage}`, `{score}`, `{leader}`, `{scorers}`...). Thiếu biến thì bỏ khuôn đó.
  - Mục 2: khuôn câu cho từng giai đoạn, có biến thể theo loại trận (league / group / knockout / final) và theo tỉ số (0-0 / hoà / dẫn 1 bàn / dẫn nhiều bàn).
  - Mục 4–5: system prompt và khuôn tin nhắn chung. Mục 6: cùng khuôn điền cho 2 trận (WSL và World Cup).
  - Chưa đưa vào code: chờ duyệt.
- Các notebook: chỉ đổi số phiên bản thành v4.15.

## v4.14 (2026-11-12)
- **Chốt NMS 0.4** cho luồng YES. Đổi NMS không cần train lại (dùng nguyên weight `gpt2-video60-mlp`).
  - Test (10 trận): Recall_loose 0,777, Precision_loose 0,753, 1128 sự kiện (~113 mỗi trận), a_mAP_loose 0,395.
  - Valid:

    | NMS | Recall_loose | Precision_loose | Sự kiện / trận |
    |---|---|---|---|
    | 0.3 | 0,86 | 0,71 | ~160 |
    | **0.4** | **0,76** | **0,75** | **~111** |
    | 0.5 | 0,61 | 0,76 | ~71 |
    | 0.6 | 0,42 | 0,82 | ~35 |
    | 0.7 | 0,21 | 0,80 | ~14 |

  - Tăng ngưỡng từ 0.4 lên 0.6 chỉ tăng precision 7 điểm nhưng mất gần nửa recall: độ đúng bị giới hạn bởi chất lượng model, không phải ngưỡng.
- `infer_match.py`, `colab_test_pipeline_v4.14.ipynb`: NMS mặc định 0.4. `colab_video2caption_v4.14.ipynb`: `FIXED_NMS = 0.4`.
- `NO_FLOW_SCRIPT.md` (mới, kịch bản 1.0): kịch bản bình luận và system prompt cho luồng NO.
  - 9 giai đoạn (mở đầu, hiệp 1, hết hiệp 1, đầu hiệp 2, hiệp 2, cuối trận, hết trận, hiệp phụ, luân lưu) với câu bắt buộc và câu tuỳ chọn.
  - Quy tắc xếp lịch, system prompt tiếng Anh (9 hard rules + quy tắc từng phase), mẫu tin nhắn, câu dự phòng và câu mong đợi cho trận Brazil – Norway.
  - Chưa đưa vào code: chờ duyệt.
- `HUONG_DAN.md`: cập nhật kết quả và bảng NMS.

## v4.13 (2026-11-12)
- Mục tiêu đổi thành **bắt đúng** hơn là bắt nhiều: chọn ngưỡng NMS theo precision (tỉ lệ sự kiện báo ra là pha thật) thay vì METEOR hay recall.
- `colab_video2caption_v4.13.ipynb`:
  - Cell 2: `RETUNE_NMS = ["0.4", "0.5", "0.6", "0.7"]`, `FIXED_NMS = None`, thêm `SELECT_BY = "Precision_loose"` và `MIN_RECALL = 0.4` (bỏ ngưỡng bắt được dưới 40% sự kiện thật).
  - Cell 12: chọn ngưỡng có `SELECT_BY` cao nhất trong các ngưỡng đạt `MIN_RECALL`, rồi chấm trên test mọi ngưỡng và in bảng so sánh.
- `colab_test_pipeline_v4.13.ipynb`: `NMS_THRESHOLD = 0.5` (precision_loose 0,76 trên valid), cell 7b thử 0.4 / 0.5 / 0.6 / 0.7.
- `infer_match.py`: `--nms_threshold` mặc định 0.5.
- `HUONG_DAN.md`: cập nhật ghi chú NMS.

## v4.12 (2026-11-12)
- Kết quả trên 2 trận mới (luồng YES):

  | Trận | NMS 0.5 | NMS 0.4 | NMS 0.3 |
  |---|---|---|---|
  | Chelsea – Man City | 37 | 75 | 118 |
  | Brazil – Norway | 58 | 103 | 158 |

  Nhãn SoccerNet trung bình khoảng 85 sự kiện mỗi trận.
- `eval_vs_fifa.py` (mới): recall của luồng YES trên trận mới, so với `events.csv` của FIFA (bàn, dứt điểm, phạt góc, phạm lỗi, việt vị, thẻ, thay người).
  - FIFA chỉ ghi tới phút, nên sự kiện được tính là bắt được nếu có sự kiện YES trong phút đó (±15 giây).
  - In thêm mức **ngẫu nhiên** (cùng số sự kiện đặt ngẫu nhiên, trung bình 200 lần). Cửa sổ khớp rộng nên ngẫu nhiên cũng đạt recall cao; model chỉ tốt khi vượt xa mức này.
  - "FIFA overlap" là mức thấp nhất của precision, không phải precision (FIFA không ghi mọi pha bóng).
- `infer_match.py`: thêm `--no_caption` (chỉ bắt sự kiện, không sinh câu).
- `colab_test_pipeline_v4.12.ipynb`: thêm cell 7b, chạy NMS 0.3 / 0.4 / 0.5 rồi tính recall so với FIFA cho từng trận. Kết quả lưu ở `output/yes_nms<ngưỡng>/` và `output/recall_vs_fifa.csv`, không ghi đè `output/yes`.
- `colab_video2caption_v4.12.ipynb`: `RETUNE_NMS = ["0.3", "0.4", "0.5"]`, `FIXED_NMS = 0.4`. Cell 12 chấm trên test cả 3 ngưỡng và in bảng so sánh Recall_loose / Precision_loose.

## v4.11 (2026-11-12)
- Đổi ngưỡng NMS mặc định từ 0.5 xuống **0.3**. Trên valid của `gpt2-video60-mlp`, recall_loose tăng từ 0,61 lên 0,86 (precision_loose giảm từ 0,76 xuống 0,71).
- NMS chỉ dùng lúc suy luận (chọn đỉnh sự kiện sau khi model chấm điểm). Lúc train, model được chọn theo loss, nên **đổi NMS không cần train lại**.
- `colab_video2caption_v4.11.ipynb`:
  - Cell 2: thêm `SKIP_TRAIN = True` (đã có checkpoint của `MODEL_NAME` trên Drive thì bỏ qua cell 11) và `FIXED_NMS = 0.3` (`None`: tự chọn theo METEOR như trước).
  - Cell 12: với `FIXED_NMS` chỉ chọn `top_k` trên valid. Chấm trên test cả NMS 0.5 và 0.3, in bảng so sánh Recall / Precision / a_mAP / METEOR / số sự kiện. Bảng được lưu vào `retune_test_compare.csv`.
- `infer_match.py`: `--nms_threshold` mặc định 0.3.
- `colab_test_pipeline_v4.11.ipynb`: `NMS_THRESHOLD = 0.3`.
- `HUONG_DAN.md`: ghi chú NMS 0.3.

## v4.10 (2026-11-11)
- `HUONG_DAN.md` (mới): hướng dẫn tiếng Việt cài đặt và chạy toàn bộ dự án.
  - Tổng quan luồng YES / NO và sơ đồ pipeline.
  - Những thứ cần chuẩn bị, cài đặt local, cấu trúc thư mục trên Drive.
  - 3 giai đoạn: train luồng YES; chuẩn bị trận test (`cut_halves.py`, `fifa_crawl.py`); test pipeline trên Colab.
  - Cách luồng NO tìm khoảng trống, danh sách file chính, lỗi thường gặp, bảo mật.
- `README.md`: thêm link tới `HUONG_DAN.md` ở đầu file.
- Các notebook: chỉ đổi số phiên bản thành v4.10.

## v4.9 (2026-11-11)
- Trận Brazil – Norway: phần lớn lượt gọi LLM bị ElevenLabs từ chối với lỗi "exceeds your quota limit". Credit của gói Free hoặc hạn mức của key đã gần hết.
- `colab_test_pipeline_v4.9.ipynb`: thêm `NO_FLOW_GAMES` ở cell 2 để chỉ chạy luồng NO (gọi LLM, tốn credit) cho các trận được chọn. Mặc định chỉ chạy trận Brazil – Norway, vì trận Chelsea đã chạy xong. Cell 9 bỏ qua trận chưa có timeline.
- Các notebook khác: chỉ đổi số phiên bản thành v4.9.

## v4.8 (2026-11-11)
- Lần chạy luồng NO đầu tiên với sự kiện YES thật (Chelsea – Man City): 53 câu nền, 52 câu do LLM viết. 1 câu phải dùng câu fact gốc vì ElevenLabs ngắt kết nối với lỗi "This request exceeds your quota limit". Sau đó các câu tiếp theo chạy bình thường.
- `no_flow_llm.py`: gặp lỗi quota hoặc giới hạn tốc độ thì chờ 20, 40, rồi 60 giây trước khi thử lại (bản cũ chỉ chờ 2 giây nên cả 3 lần thử đều thất bại).
- Các notebook: chỉ đổi số phiên bản thành v4.8.

## v4.7 (2026-11-11)
- Lần chạy đầu `colab_test_pipeline` trên Colab: luồng YES chạy được (Chelsea – Man City 37 sự kiện), nhưng luồng NO bị ElevenLabs trả **HTTP 401 Invalid API key**.
- `colab_test_pipeline_v4.7.ipynb`, cell 8: kiểm tra key trước khi chạy luồng NO (gọi `GET /v1/convai/agents`). In mã trả về, độ dài key và 3 ký tự đầu (không in cả key). Key không hợp lệ thì dừng ngay với hướng dẫn sửa.
- `no_flow_llm.py`: bỏ dấu cách, xuống dòng và dấu ngoặc thừa quanh key khi đọc `ELEVENLABS_API_KEY`.
- Các notebook khác: chỉ đổi số phiên bản thành v4.7.

## v4.6 (2026-11-11)
Test pipeline trên trận mới không có nhãn: video → luồng YES (model đã train) → khoảng trống → luồng NO (LLM ElevenLabs).
- `colab_test_pipeline_v4.6.ipynb` (mới): chạy trên Colab cho các trận trong `MyDrive/soccer_project/video_test/`.
  - Các bước: video 2 hiệp (`cut_halves.py`) → npy TimeSformer 768 chiều → phép ép đã học → npy 8576 chiều → `infer_match.py` (luồng YES) → `no_flow_llm.py --yes_events` (luồng NO) → timeline.
  - API key ElevenLabs đọc từ Colab Secrets (`ELEVENLABS_API_KEY`), không dán vào cell. Không có key thì chạy chế độ template.
  - npy 768 chiều và kết quả được lưu trên Drive (`video_test/features`, `video_test/output`).
- `infer_match.py` (mới): chạy luồng YES (spotting + dense captioning) trên **thư mục trận bất kỳ**, không cần nhãn và không cần nằm trong danh sách SoccerNet.
  - Dùng cùng checkpoint và cùng cách suy luận như `main.py` / `retune.py`: cửa sổ trượt 30 giây, NMS tham lam, mỗi sự kiện một câu GPT-2 từ clip 30 giây quanh nó.
  - Ghi `results_spotting.json` và `results_dense_captioning.json` cùng định dạng với `main.py`.
  - Lý do: `main.py` / `retune.py` chỉ chạy trên các trận có trong split SoccerNet và luôn chấm điểm bằng nhãn.
  - Đã kiểm thử trên CPU với model ngẫu nhiên và feature giả: NMS, clip và JSON đúng định dạng, `no_flow_llm.py --yes_events` đọc được.
- `feature_mapper.py apply`: thêm `--games` để áp phép ép cho các thư mục trận cho trước (trận mới), thay vì lấy theo split SoccerNet.
- `no_flow_llm.py`: thêm `--agent_cache`, nơi lưu id agent ElevenLabs. Notebook lưu trên Drive để không tạo agent mới mỗi phiên Colab.
- Các notebook khác: chỉ đổi số phiên bản thành v4.6.

## v4.5 (2026-11-11)
- `no_flow_llm.py`: chạy thật với LLM ElevenLabs (agent text-only, `gemini-2.5-flash`) trên 2 trận test, sửa các lỗi phát hiện ra.
  - Sửa lỗi câu trả lời bị lệch một lượt: agent gửi câu trả lời 2 lần (từng mảnh `agent_chat_response_part` và cả câu `agent_response`). Bản cũ lấy bản ghép từ các mảnh, nên câu `agent_response` còn sót lại bị đọc thành câu trả lời của lượt sau, và mỗi câu xuất hiện 2 lần. Nay chỉ lấy `agent_response`; các mảnh chỉ dùng dự phòng khi không nhận được câu hoàn chỉnh.
  - Prompt: cấm thêm chi tiết hay nhận xét không có trong fact ("young", "strong", "crucial"...). Danh sách dài như đội hình hay ghế dự bị chỉ nói phần chính, tối đa 35 từ.
  - Xoá các cụm chỉ thời gian trong ngày ("this afternoon", "tonight") vì LLM không biết giờ thi đấu. Câu dài quá 45 từ thì dùng lại câu fact gốc.
  - Sửa cảnh báo DeprecationWarning của `websockets`.
  - Kết quả với sự kiện FIFA làm mốc tạm:
    - Brazil 1-2 Norway: 51 câu nền.
    - Chelsea 2-1 Man City: 54 câu nền.
    - Không câu nào phải dùng lại câu fact gốc. Phút và tỉ số đều khớp metadata.
- Các notebook: chỉ đổi số phiên bản thành v4.5.

## v4.4 (2026-11-11)
- `no_flow_llm.py` (mới): luồng NO lúc test. LLM của ElevenLabs Agents (chế độ chat chỉ văn bản) sinh câu bình luận nền trong các khoảng trống giữa sự kiện. Không train, không cần nhãn.
  - Đầu vào: thư mục metadata của `fifa_crawl.py` (`facts.csv`, `events.csv`, `match_info.csv`), thư mục video hiệp (`--video_dir`, dùng để lấy độ dài mỗi hiệp) và sự kiện của luồng YES.
  - Sự kiện luồng YES: `--yes_events` (file `results_dense_captioning.json` hoặc `commentary_timeline.json` của model đã train). Khi model YES chưa xong thì tạm dùng `--events_from_fifa`, lấy sự kiện trong `events.csv` làm mốc khoảng trống.
  - Chọn fact cho từng chỗ trống bằng đúng luật của `commentary_timeline.py` (độ ưu tiên, thời điểm fact có hiệu lực, nhắc lại tỉ số...). Sau đó LLM viết lại thành 1 câu nói tự nhiên. Ngữ cảnh gửi cho LLM gồm phút, tỉ số lúc đó, sự kiện gần nhất và vài câu đã nói, để tránh lặp.
  - Chặn LLM bịa số: câu trả lời có con số không có trong ngữ cảnh, hoặc câu quá dài, thì dùng lại câu fact gốc.
  - Agent được tạo 1 lần qua API, id lưu ở `metadata/elevenlabs_agent.json`. Mỗi lần chạy, prompt và model của agent được cập nhật lại. API key lấy từ biến môi trường `ELEVENLABS_API_KEY`, không ghi ra file.
  - `--llm template` chạy offline, không gọi LLM, dùng câu fact gốc.
  - Đầu ra: `commentary_timeline.json` / `.txt` gồm [EVENT]/[FIFA] cho sự kiện và [INFO] cho câu luồng NO.
  - Đã chạy thử offline trên 2 trận test:
    - Brazil 1-2 Norway (World Cup 2026): 45 sự kiện, 51 câu nền.
    - Chelsea 2-1 Man City (WSL 2025/26): 36 sự kiện, 54 câu nền.
  - Đã kiểm thử phần WebSocket với server giả: ping/pong, nhận câu trả lời, tự kết nối lại khi bị ngắt.
- `commentary_timeline.py`: tách phần xếp lịch câu nền thành hàm `schedule_background()` và tách các tham số thành `add_slot_args()`, để dùng chung với `no_flow_llm.py`. Kết quả không đổi.
- Thêm thư viện `websockets`.
- Các notebook: chỉ đổi số phiên bản thành v4.4.

## v4.3 (2026-11-11)
- `cut_halves.py` (mới): cắt video full trận thành `1_224p.mp4` và `2_224p.mp4` theo cấu trúc SoccerNet.
  - Đầu vào: file video, `--t1` / `--t2` là giây giao bóng hiệp 1 / hiệp 2 trong video (dạng giây, `mm:ss` hoặc `hh:mm:ss`), `--out_dir`.
  - Mỗi hiệp bắt đầu đúng tại khung hình giao bóng, nên sự kiện trong `events.csv` của `fifa_crawl.py` (cột `half` và `second`) khớp với video.
  - Encode lại thay vì `-c copy`, vì `-c copy` chỉ cắt được ở keyframe.
  - Thu về 224p, bỏ tiếng, mặc định lấy 50 phút mỗi hiệp. Hiệp 1 không vượt quá điểm giao bóng hiệp 2.
  - Chỉ cần PyAV, không cần cài ffmpeg.
  - Đã kiểm thử trên video giả có đánh số từng khung hình: khung đầu tiên của mỗi hiệp đúng là khung tại `t1` / `t2`, kể cả khi `t2` lẻ (70,4 giây).
- Các notebook: chỉ đổi số phiên bản thành v4.3.

## v4.2 (2026-11-11)
- `fifa_crawl.py`: sửa lỗi tìm nhầm đội khi FIFA có nhiều đội cùng tên và ngang hạng.
  - Ví dụ: FIFA có 2 id "England" đội tuyển nam là 1888255 và 43942, nhưng chỉ id 43942 có trận.
  - `find_team` nay trả về mọi ứng viên ngang hạng. Crawler giữ ứng viên thật sự có trận với đội kia.
  - Đã chạy thử:
    - Mexico 2-3 England, vòng 16 đội World Cup 2026: 52 cầu thủ, 103 sự kiện, 61 câu fact.
    - Arsenal – Liverpool 2023/24: vẫn ra đúng 3 trận như trước.
- Các notebook: chỉ đổi số phiên bản thành v4.2.

## v4.1 (2026-11-11)
Mục tiêu: model bình luận sinh câu đa dạng hơn, không lặp một câu. Vẫn giữ npy 8576 chiều.
- `feature_mapper.py`: viết lại phần train phép ép **MLP** (`--mlp`) để chạy được với 40+ trận.
  - Bản cũ nạp toàn bộ dữ liệu vào RAM cùng lúc (hơn 10 GB với 40 trận).
  - Bản mới chỉ giữ npy 768 chiều (fp32) và npy Baidu (fp16) trên GPU, ghép các giây context của từng batch khi train.
  - Đã kiểm thử trên dữ liệu giả: train chạy được, và mapper lưu ra rồi nạp lại cho kết quả giống hệt.
- `colab_video2caption_v4.1.ipynb`:
  - Cell 2 có thêm cấu hình:
    - `MAPPER_MLP = True`: thử phép ép MLP, giữ nếu tốt hơn ridge trên valid.
    - `MAPPER_CONTEXT = 4`: dùng 9 giây TimeSformer quanh giây t, thay vì 5.
    - `RETUNE_NMS`, `MIN_UNIQUE_RATIO`.
    - Mặc định mới: `MODEL_NAME = "gpt2-video60-mlp"`, `MAX_EPOCHS = 20`.
  - Cell 3: mỗi cấu hình phép ép có file riêng, ví dụ `mapper_timesformer_mlp_c4.pt`. Đổi cấu hình thì tự học lại, không ghi đè phép ép cũ.
  - Cell 12:
    - Chỉ chọn trong các tổ hợp có số câu khác nhau ≥ 10% số sự kiện, rồi mới so METEOR. Trước đây chọn tổ hợp chỉ sinh 3 câu cho 1633 sự kiện.
    - Thử NMS 0.3 và 0.5, thay cho 4 mức.
    - In bảng retune đầy đủ.
  - `run()` bỏ các dòng thanh tiến trình để log gọn.
- `colab_video2npy_v4.1.ipynb`, `colab_run_v4.1.ipynb`, `kaggle_run_v4.1.ipynb`: chỉ đổi số phiên bản.

## v4.0 (2026-11-10)
- `commentary_timeline.py`: thêm tùy chọn `--events_only`. Timeline chỉ gồm các câu bình luận sự kiện (luồng YES), không chèn câu thông tin ngoài lề (luồng NO), không đọc metadata và không crawl.
- `colab_video2caption_v4.0.ipynb`:
  - Cell 13 thành **Timeline sự kiện (luồng YES)** và chạy với `--events_only`. Notebook train chỉ dành cho luồng YES. Luồng NO (metadata → LLM) thuộc bước test pipeline.
  - Sửa ghi chú cell 11: số trận lấy theo cell 5 (ví dụ 60 trận: 40 / 10 / 10), không còn ghi cứng "train 6, valid 2, test 2".
- `colab_video2npy_v4.0.ipynb`, `colab_run_v4.0.ipynb`, `kaggle_run_v4.0.ipynb`: chỉ đổi số phiên bản.

## v3.9 (2026-11-09)
- `fifa_crawl.py` (mới): crawl metadata trận đấu từ FIFA (API JSON công khai mà www.fifa.com dùng) ra CSV cho luồng NO / INFO.
  - **Đầu vào** (tham số dòng lệnh, hoặc nhập từ bàn phím nếu bỏ trống):
    - `--season`: ví dụ `2023` hoặc `2023/2024`.
    - `--team_a`, `--team_b`: câu lạc bộ hoặc đội tuyển.
    - Tùy chọn: `--competition`, `--match`, `--women`, `--form`, `--h2h_years`, `--out`.
  - **Đầu ra:** mỗi trận một thư mục trong `metadata/fifa/`, gồm:
    - `match_info.csv`, `lineups.csv`, `staff.csv`, `events.csv`
    - `standings_before.csv`: tính từ các trận **trước** giờ bóng lăn
    - `form.csv`, `head_to_head.csv`
    - `facts.csv`: câu bình luận có sẵn, kèm `priority`, `live`, `valid_from` / `valid_until` (hiệp, giây), `repeat_every`, cùng dạng `Fact` của `match_facts.py`
    - `raw/*.json`
  - Bàn thắng được nhận theo thời điểm tỉ số thay đổi: có cả bàn phạt đền và phản lưới, không tính loạt luân lưu. Thẻ phạt và thay người chỉ được nói từ phút xảy ra.
  - Phạm vi dữ liệu do FIFA quyết định, ví dụ Premier League chỉ có từ mùa 2020/2021. Các trận SoccerNet 2014–2017 không có.
  - Đã chạy thử: Arsenal – Liverpool mùa 2023/2024 (3 trận) và chung kết World Cup 2022 Argentina – France.
- Các notebook: chỉ đổi số phiên bản thành v3.9.

## v3.8 (2026-11-09)
- `colab_video2caption_v3.8.ipynb`: đọc được video **mp4** và các định dạng khác, không chỉ `*_224p.mkv`.
  - Nhận các file tên bắt đầu bằng số hiệp `1` hoặc `2`, đuôi `.mkv`, `.mp4`, `.avi`, `.mov` hoặc `.webm`. Ví dụ: `1_224p.mkv`, `2_720p.mp4`, `1.mp4`.
  - Một hiệp có nhiều độ phân giải thì ưu tiên 224p, vì trích nhanh nhất.
  - Video được gom về `/content/videos_all/<giải>/<mùa>/<trận>/{1,2}_video` (symlink), rồi trích bằng `--video_name "{half}_video"`.
  - Cảnh báo các trận chỉ có 1 hiệp.
- `colab_video2npy_v3.8.ipynb`, `colab_run_v3.8.ipynb`, `kaggle_run_v3.8.ipynb`: chỉ đổi số phiên bản.

## v3.7 (2026-11-09)
- `colab_video2caption_v3.7.ipynb`: luồng **từ đầu** (video của mình → npy → train model bình luận) chạy được khi **thêm nhiều video**.
  - Video lấy từ `soccer_project/dataset/`: **mọi file `.zip`** (bất kỳ tên) và/hoặc thư mục đã giải nén `<giải>/<mùa>/<trận>/{1,2}_224p.mkv`. Chỉ giải nén video chưa có. Tất cả được gom về `/content/videos_all` bằng symlink.
  - Cell 5 in số trận có video theo split, và báo lỗi nếu split train, valid hoặc test không có trận nào.
  - Cell 12 (mới): thử NMS 0,3 / 0,4 / 0,5 / 0,7 × top_k 1 / 3 trên **valid** bằng `retune.py`, tự lấy tổ hợp `METEOR_loose` cao nhất rồi chấm trên **test**. Không train lại. top_k 3 giảm việc lặp một câu.
  - Ghi chú: với 10 trận (train 6), model bình luận bị sập về một câu. Nên có tối thiểu khoảng 30 trận.
- `colab_video2npy_v3.7.ipynb`, `colab_run_v3.7.ipynb`, `kaggle_run_v3.7.ipynb`: chỉ đổi số phiên bản.

## v3.6 (2026-11-09)
- `colab_video2caption_v3.6.ipynb` (mới): nối **video → npy 8576 chiều** với **train model bình luận**, 13 cell chạy lần lượt.
  - Cell 6: video → npy TimeSformer 768 chiều. Dùng lại các hiệp đã trích trên Drive (`timesformer768/`).
  - Cell 7: học phép ép 768 → 8576. Bỏ qua nếu `sn-models/mapper_timesformer.pt` đã có, trừ khi `RETRAIN_MAPPER = True`.
  - Cell 8: `feature_mapper.py apply` cho cả train, valid và test, ra `1_/2_baidu_from_timesformer.npy`.
  - Cell 11: `main.py --features baidu_from_timesformer.npy` (classifying → captioning → spotting → dvc). Model bình luận chỉ thấy feature tạo từ video, không dùng npy Baidu gốc. Lưu ở `sn-models/gpt2-video10`, không ghi đè `gpt2-30games`.
  - `FEATURES = "timesformer768.npy"` để train thẳng trên npy 768 chiều, không qua phép ép (code tự nhận số chiều).
  - `SN_LOCAL_SUBSET=1` và `SN_FEATURES=FEATURES`: chỉ dùng các trận có video (train 6, valid 2, test 2).
  - Cell nào lỗi thì dừng tại cell đó (hàm `run()`).
- `colab_video2npy_v3.6.ipynb`, `colab_run_v3.6.ipynb`, `kaggle_run_v3.6.ipynb`: chỉ đổi số phiên bản.

## v3.5 (2026-11-06)
- `colab_video2npy_v3.5.ipynb`: **cell nào lỗi thì dừng ngay tại cell đó** và hiện log lỗi thật. Trước đây cell 6 và cell 7 chạy bằng `!python`, nên khi script lỗi notebook vẫn chạy tiếp, và lỗi chỉ lộ ra ở cell 8 dưới dạng `FileNotFoundError: mapper_timesformer_report.json`.
  - Cell 6: chạy `timesformer_extract.py` qua `run()`, in log trực tiếp, báo lỗi khi exit code ≠ 0. Vẫn lưu các hiệp đã xong lên Drive dù bị lỗi giữa chừng. Kiểm tra đủ npy 768 chiều cho mọi hiệp, nếu thiếu thì liệt kê hiệp còn thiếu.
  - Cell 7: in bảng ✅/❌ (TimeSformer 1/2, Baidu 1/2) cho từng trận, rồi chạy `feature_mapper.py` qua `run()`.
  - Cell 8: nếu chưa có file report thì báo rõ là cell 7 chưa chạy xong.
- `colab_run_v3.5.ipynb`, `kaggle_run_v3.5.ipynb`: chỉ đổi số phiên bản.

## v3.4 (2026-11-06)
- `colab_video2npy_v3.4.ipynb` (mới): notebook Colab gọn, chỉ có 9 cell **chạy lần lượt từ trên xuống**:
  1. GPU
  2. Cấu hình (`DRIVE_ROOT`)
  3. Mount Drive, kiểm tra video zip và weights
  4. Lấy code và cài thư viện
  5. Giải nén video, tải npy Baidu gốc
  6. Video → npy TimeSformer 768 chiều, sao lưu lên Drive
  7. Ép 768 → 8576
  8. Bảng độ giống với npy Baidu gốc
  9. Xem thử npy vừa tạo

  Không còn các cell train / chấm caption xen giữa.
- `colab_run_v3.4.ipynb` (luồng caption đầy đủ, kèm mục 12) và `kaggle_run_v3.4.ipynb` chỉ đổi số phiên bản.

## v3.3 (2026-11-06)
- `kaggle_run_v3.3.ipynb` (mới): chạy phần video → npy TimeSformer 768 chiều → ép thành 8576 → đo độ giống với npy Baidu gốc trên **Kaggle**.
  - **Input:** video và weights `.pdparams` lấy từ Kaggle Dataset (`/kaggle/input`), dù dataset đã giải nén hay còn là file `.zip`. Bỏ qua các file rác `__MACOSX`.
  - **Dữ liệu tải về:** npy Baidu gốc và nhãn tải từ HuggingFace vào `/kaggle/tmp`.
  - **2 GPU T4 chạy song song:** các trận được chia cho 2 GPU, mỗi GPU một tiến trình. Notebook in tiến độ mỗi phút và lưu log riêng cho từng GPU.
  - **Kết quả:** lưu ở `/kaggle/working/outputs`, gồm npy TimeSformer, phép ép đã học và bảng độ giống. Khi thêm output của lần chạy trước làm Input, notebook dùng lại npy đã trích, không trích lại.
  - **Bảng độ giống:** hiển thị cho valid và test, kèm hai mốc so sánh.
- Notebook Colab đổi tên thành `colab_run_v3.3.ipynb`, nội dung không đổi.

## v3.2 (2026-11-06)
Mục 12 chạy độc lập: video → npy TimeSformer 768 chiều → ép thành 8576 → đo độ giống với npy Baidu gốc. Không cần train, không cần cell 5–11.
- Cell 12a tự cài `SoccerNet` và `av`. Trước đây `av` (đọc video) chưa được cài nếu bỏ qua cell 5.
- Bộ chuyển đổi và file `_report.json` (bảng độ giống) được lưu thẳng vào `sn-models` trên Drive.
- Ghi rõ thứ tự chạy (cell 1–4 rồi 12a–12d). 12e–12f (chấm caption bằng model cũ) đánh dấu là tùy chọn.

## v3.1 (2026-11-06)
Notebook chạy được trên tài khoản Google khác.
- Mọi đường dẫn Drive giờ tính từ một biến `DRIVE_ROOT` ở cell 2, mặc định `/content/drive/MyDrive/soccer_project`. Các đường dẫn đó gồm `sn-models`, `dataset/Dataset.zip`, weights `.pdparams` và `timesformer768`.
- Cell 3: nếu không thấy `DRIVE_ROOT`, tự tìm thư mục `soccer_project` trong `MyDrive` (kể cả lối tắt tới thư mục được chia sẻ) và trong `Shared drives`, rồi in nội dung thư mục tìm được.
- Cell 12a: báo lỗi rõ ràng nếu thiếu `Dataset.zip`.

## v3.0 (2026-11-06)
Cách B: dùng model đã train trên feature Baidu (8576 chiều) với feature trích từ **video**, không train lại model caption/spotting.
- `timesformer_extract.py` (mới): bản PyTorch của TimeSformer mà Baidu fine-tune trên SoccerNet (repo `baidu-research/Soccernet-features`, PaddlePaddle).
  - **Kiến trúc:** ViT-Base, attention chia không gian / thời gian, 16 khung 224×224.
  - **Luồng xử lý giống bản gốc:** lấy khung theo lưới 5 fps, mỗi giây một đoạn 5 giây, chia 255, resize cạnh ngắn về 224, cắt giữa. Feature là token CLS sau LayerNorm cuối, 768 chiều.
  - **Đã kiểm tra:** với cùng weights, kết quả trùng bản Paddle gốc (sai lệch tối đa 2e-6, cosine 1,0000). File `.pdparams` đọc được mà không cần cài Paddle.
  - **Khác bản gốc, có chủ đích:**
    - Mỗi giây video cho 1 dòng, đoạn 5 giây có tâm ở giây đó (`--center_offset 2`), nên file có cùng số dòng với npy Baidu.
    - Chạy batch trên GPU với fp16, thay vì batch 1, fp32 và 2–3 giờ mỗi hiệp như bản gốc.
  - **Video:** chạy được với video 224p của SoccerNet và mp4 bất kỳ. Video lớn được thu về cạnh ngắn 256 trước, như Baidu làm. Đọc 1 hiệp 224p mất khoảng 16 giây.
- `feature_mapper.py` (mới): học bộ chuyển đổi TimeSformer 768 → Baidu 8576 từ các trận có cả video lẫn npy Baidu.
  - `train`:
    - Tự tìm độ lệch thời gian giữa hai file.
    - Ridge regression trên 5 giây quanh giây t (`--context 2`). Có thể thêm MLP (`--mlp`), chỉ giữ nếu tốt hơn trên valid.
    - Báo cosine (tổng và theo 5 khối TPN/GTA/VTN/irCSN/I3D-Slow), tỉ lệ số giây đạt cosine ≥ 0,95, Pearson r và R². Kèm hai mốc so sánh: Baidu so với giây kế tiếp (khoảng 0,94) và hai giây ngẫu nhiên (khoảng 0,67).
  - `apply`: ghi `1_/2_baidu_from_timesformer.npy`. `--ref_name` tạo bản sao npy thật của cùng các trận để so sánh công bằng.
  - Đã thử với dữ liệu giả có độ lệch +2 giây: tìm đúng độ lệch.
- `utils.py`: biến môi trường `SN_FEATURES` chọn file feature dùng để liệt kê các trận khi chấm điểm. Mặc định vẫn là Baidu. `commentary_timeline.py` dùng chung biến này.
- Notebook mục 12:
  - Giải nén video từ `Dataset.zip` trên Drive, tải nhãn và npy của đúng các trận đó.
  - Trích TimeSformer, sao lưu lên Drive.
  - Train bộ chuyển đổi (train / valid / test theo split SoccerNet).
  - Chạy model cũ trên npy thật và npy giả của cùng các trận test, so METEOR / a_mAP.
  - Weights `.pdparams` phải tải bằng trình duyệt từ OneDrive, vì link chặn tải tự động, rồi đặt vào `MyDrive/soccer_project/weights/`.

## v2.2 (2026-11-04)
Đối chiếu dữ liệu crawl (football-data.co.uk) với SoccerNet trên toàn bộ 405 trận của 5 giải (bỏ 108 trận Champions League): **405/405 trận ghép được, 404/405 trùng tỉ số**. Trận lệch duy nhất là Real Madrid - Rayo ngày 20/12/2015: tên thư mục SoccerNet ghi "1 - 0", thực tế là 10-2. Trên 9 trận có nhãn trên máy: trọng tài trùng 9/9.
- `match_facts.py`: `lineup.facts` của SoccerNet **thiếu bàn thắng từ phạt đền**: Cazorla trong trận Crystal Palace 1-2 Arsenal, và một bàn của Swansea trong trận Chelsea 2-2 Swansea. Nếu số bàn trong `facts` không khớp tỉ số chung cuộc, timeline không đọc tỉ số đang diễn ra nữa, chỉ báo cầu thủ ghi bàn. Tỉ số hiệp 1 khi đó lấy từ CSV (`HTHG`/`HTAG`).
- `football_data.py`: thêm alias `Internazionale` → Inter, `1. FSV Mainz 05` → Mainz, `Borussia` → M'gladbach. Đọc thêm tỉ số hiệp 1. `find_match()` tìm trận theo mùa và hai đội, vì mỗi cặp đội nhà - đội khách chỉ gặp nhau 1 lần mỗi mùa.
- Một số trận challenge có ngày sai trong tên thư mục SoccerNet (Empoli - Inter, Juventus - Inter). Bảng xếp hạng, phong độ và đối đầu giờ tính theo ngày trong lịch thi đấu thật.

## v2.1 (2026-11-03)
- `retune.py` (mới): chạy lại spotting và DVC từ checkpoint đã train, không train lại. Thử nhiều `NMS_threshold` × `top_k` trên một split, in METEOR, CIDEr, a_mAP, số lần báo sự kiện và số câu khác nhau, lưu `retune_<split>.csv`, và để lại `outputs/<split>` của tổ hợp tốt nhất.
- Timeline, luồng NO:
  - Bàn thắng, thẻ phạt và thay người được nói **ngay khi biết** (`live`), không chờ khung 60 giây. Đo trên trận Man Utd - Arsenal: trễ còn +2 đến +30 giây (trước đây +24 đến +172 giây).
  - Gộp các lần thay người trong cùng một phút thành một câu.
  - Chuyện ngoài lề nhỏ (quốc tịch, dự bị, số bàn mùa giải) chỉ nói khi khoảng im lặng ≥ `--long_gap` (120 giây), và không nói trong `--goal_cooldown` (120 giây) sau bàn thắng.
  - Cầu thủ đã bị thay ra thì không được giới thiệu nữa.
  - `--spacing` mặc định tăng từ 60 lên 90 giây. Thêm `--min_info_gap`, `--long_gap`, `--low_priority`, `--goal_cooldown`.
- Notebook: bước 10 chạy retune (10a trên valid, 10b áp dụng lên test), bước 11 tạo timeline.

## v2.0 (2026-11-03)
Bình luận theo 2 luồng: YES khi có sự kiện, NO khi không có sự kiện.
- `commentary_timeline.py` (mới): ghép lời bình sự kiện của model (`results_dense_captioning.json`, luồng YES) với bình luận ngoài lề ở các khoảng im lặng từ 45 giây trở lên (luồng NO), rồi ghi ra `commentary_timeline.json/.txt` cho từng trận. Dùng `--events_from_labels` để thử với lời bình thật, không cần model.
- `match_facts.py` (mới): tạo các mẩu thông tin có mốc thời gian, mỗi mẩu chỉ được nói sau khi đã xảy ra:
  - metadata SoccerNet: giới thiệu trận, trọng tài, khán giả, HLV, sơ đồ, đội hình, đội trưởng, dự bị, quốc tịch cầu thủ;
  - diễn biến tới thời điểm hiện tại (từ `lineup.facts`): tỉ số (nhắc lại mỗi 10 phút), tỉ số hiệp 1, thẻ phạt, thay người. Không dùng trường `score` (tỉ số chung cuộc).
- `football_data.py` (mới): tải và cache CSV của football-data.co.uk cho 5 giải VĐQG. Tính bảng xếp hạng, phong độ 5 trận và lịch sử đối đầu tính đến **trước ngày thi đấu**. Ghép tên đội SoccerNet sang football-data, đã kiểm tra khớp cả 19 đội của 30 trận.
- Notebook: thêm bước 10 tạo và xem timeline.
- `.gitignore`: bỏ qua `metadata/` (cache CSV) và `timelines/`.

## v1.9 (2026-11-03)
- `download_subset.py`: thêm `--list_only` để in danh sách trận sẽ dùng (split, giải, mùa, ngày giờ, tỉ số) mà không tải.
- Notebook: cell 6a xem danh sách trận trước, cell 6b mới tải dữ liệu.

## v1.8 (2026-11-03)
- Giảm RAM: feature được mở bằng `np.load(mmap_mode="r")` (hàm `load_feats` trong `dataset.py`) thay vì đọc cả trận vào RAM. Mỗi mẫu chỉ đọc đúng 30 dòng cần dùng.
- `SoccerNetVideoProcessor`: bỏ bản sao `np.pad(..., "edge")` của từng hiệp, thay bằng giới hạn chỉ số. Áp dụng cho `SoccerNetCaptions`, `SoccerNetClassification` và `PredictionCaptions`.
- `SoccerNetClips`: chỉ lưu vị trí bắt đầu của mỗi đoạn, không còn tạo sẵn và `np.concatenate` mọi đoạn.
- Đã kiểm tra trên 9 trận: mọi mẫu giống hệt bản v1.7. RAM khi tạo dataset giảm từ 1,07 GB xuống 0,03 GB (caption, 5 trận train), và từ 0,97 GB xuống ~0 (spotting, 5 trận train).
- Notebook: mặc định 30 trận (20/5/5), `MAX_EPOCHS = 10`, `EVAL_FREQ = 5`, `MODEL_NAME = "gpt2-30games"`.

## v1.7 (2026-11-03)
- Sửa lỗi hết RAM ở bước test spotting (`DataLoader worker ... is killed by signal: Killed`). `SoccerNetClipsTesting` trước đây cắt sẵn cả hiệp thành các đoạn 30 giây, tốn khoảng 2,8 GB RAM mỗi hiệp. Giờ dataset chỉ trả về feature gốc (khoảng 93 MB), và `test_spotting` dùng `LazyClips` (`dataset.py`) để cắt từng nhóm 256 đoạn trên GPU. Đã kiểm tra: kết quả giống hệt `feats2clip`.

## v1.6 (2026-11-03)
- Notebook: tách bước mount Drive thành cell riêng (cell 3), có `force_remount=True`. Nếu `mount failed` thì vẫn chạy tiếp và lưu `models/` trên ổ Colab.
- Notebook: thêm cell nén và tải kết quả về máy khi không dùng Drive.
- Notebook: đánh số lại các cell: lấy code là cell 4, train là cell 8.

## v1.5 (2026-11-03)
- Notebook: clone code từ repo `https://github.com/ThuLinh3009/soccer_project`.

## v1.4 (2026-11-03)
- Notebook: lấy code bằng `git clone` từ GitHub thay vì giải nén file zip trên Drive. Chạy lại cell 3 để `git pull` bản mới, dữ liệu đã tải vẫn giữ nguyên.
- `.gitignore`: bỏ qua `dataset/`, `videos/`, `.venv/` và `download.log`.

## v1.3 (2026-11-03)
- Notebook: đặt `JAVA_TOOL_OPTIONS="-XX:-UseContainerSupport -Xlog:disable"` để Java trên Colab không in cảnh báo `Cgroup` vào stdout. Cảnh báo này làm METEOR lỗi `ValueError: could not convert string to float`.
- Notebook: thêm cell kiểm tra METEOR ngay sau bước cài thư viện.
- Notebook: thêm `NUM_WORKERS = 2` (truyền vào `--max_num_worker`) vì Colab chỉ có 2 CPU.
- Notebook: đổi tên thành `colab_run_v1.3.ipynb` và ghi số phiên bản ở đầu notebook.
- Notebook: tự chọn file zip `soccernet-caption-deltalab*.zip` mới nhất trong `MyDrive/soccer_project/`, nên file zip có thể đặt tên theo phiên bản.

## v1.2 (2026-11-03)
- Notebook: đọc code từ file zip `MyDrive/soccer_project/soccernet-caption-deltalab.zip` và lưu model vào `MyDrive/soccer_project/sn-models`.
- `train.py`: tắt chỉ số SPICE, vì code không dùng và nó cần Stanford CoreNLP.
- `train.py`: khi bật `SN_LOCAL_SUBSET=1`, hàm chấm điểm DVC của SoccerNet chỉ đọc các trận đã tải.

## v1.1 (2026-11-03)
- Thêm `download_subset.py` để tải N trận mỗi split từ HuggingFace.
- `dataset.py`: chỉ import `torchtext` khi dùng `--model_type lstm`.
- Thêm notebook Colab đầu tiên.

## v1.0 (2026-11-03)
- `utils.py`: thêm `get_list_games()`. Khi bật `SN_LOCAL_SUBSET=1`, hàm chỉ trả về các trận đã có trên máy.
- `dataset.py`: dùng `get_list_games()` và bỏ qua bước tự tải dataset khi bật `SN_LOCAL_SUBSET=1`.
