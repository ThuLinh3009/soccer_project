# Chạy YES + NO local cho trận Newcastle Utd 2-2 Chelsea (v8.51)

> Trận `2015-09-26 - 19-30 Newcastle Utd 2 - 2 Chelsea` nằm trong 45 trận test của SoccerNet, có nhãn để chấm.
> Nhãn (`Labels-v2.json`, `Labels-caption.json`) **chỉ** được đọc ở bước chấm, không bao giờ đưa cho pipeline:
> script tự dừng nếu thấy nhãn trong thư mục metadata / video / .vtt.

## 1. Chạy gì, model nào

| Luồng | Model | Ghi chú |
|---|---|---|
| YES | SoccerNarrate-7B | **Chạy lại từ đầu** trên video 2 hiệp (RunPod: `scripts/fpt_yes_run.sh`, ~80 phút trên L40S; Colab: `pipeline.yes_run`, khoảng 2 giờ mỗi hiệp trên L4). Không dùng `.vtt` của lần chạy cũ |
| NO | `Qwen/Qwen3-4B-Instruct-2507` qua vLLM | Server vLLM bật lên, viết xong kho câu NO thì tắt, trả GPU cho bước giọng |
| Giọng | `Qwen/Qwen3-TTS-12Hz-1.7B-CustomVoice`, giọng Ryan | Lệnh phong cách giống bản API: bàn thắng "bùng nổ", câu thường "hào hứng" |
| Lịch, ghép video | code cũ (`pipeline/test_pipeline_fill.py`, `voice/tts_v2.py`) | Không sửa: chỉ thay 2 bước (viết kho câu NO, làm clip giọng) lúc chạy |

Ba model chạy **lần lượt**, mỗi lúc một model trên GPU: SoccerNarrate xong → Qwen3-4B viết kho câu NO rồi tắt → Qwen3-TTS đọc.
Không dùng gì của lần chạy cũ (không `.vtt`, không kho câu NO, không clip giọng). Thư mục kết quả đã có dữ liệu thì
script dừng, trừ khi đặt `RESUME=1` (Colab: `RESUME = True`) để chạy tiếp lần bị dừng.

Không cần key nào. Lần đầu tải từ HuggingFace: SoccerNarrate-7B 16,6 GB, Qwen3-4B ~8 GB, Qwen3-TTS ~4,5 GB.

## 2. Hai phiên bản chạy

| | Colab L4 | RunPod L40S |
|---|---|---|
| File | `no_flow_local/notebooks/colab_local_newcastle_v8.58.ipynb` | `no_flow_local/runpod_newcastle.sh` |
| Lõi chung | `no_flow_local/run_local.sh` → `python -m no_flow_local.run_fill_local` | như bên trái |
| GPU | L4 24 GB: vLLM dùng 80% GPU, giọng làm 8 câu một lượt | L40S 48 GB: vLLM 85%, giọng 16 câu một lượt |
| Dữ liệu | Google Drive `MyDrive/soccer_project/video_test/...` (notebook chép sang ổ Colab, không chép nhãn) | `/workspace/data/...` (chép từ PC bằng scp / runpodctl) |
| Môi trường | `/content/envs` (mất khi hết phiên: cài lại 5-15 phút) | `/workspace/data/envs` (giữ khi tắt pod) |
| Chấm | Cell 7 của notebook | Trên PC |

### Colab L4

1. Push code v8.51 lên GitHub (notebook `git clone` repo).
2. Trên Drive, trong `MyDrive/soccer_project/video_test/`, cần có:
   - `metadata/<trận>/` (cả thư mục, có `prekickoff/`);
   - `england_epl/2015-2016/<trận>/1_720p.mkv`, `2_720p.mkv`.
3. Mở notebook trên Colab, Runtime → **L4 GPU**, chạy lần lượt cell 1 → 7. Cell 3 chạy SoccerNarrate, cell 4 chạy
   NO + giọng.
4. Notebook v8.55 mặc định thử ngắn: `HALVES = [1]`, `DURATION = 600` (10 phút đầu). Đầu ra là video có lời bình
   `video/1_demo.mp4` (cả trận: `match_commentary.mp4`). `YES_FROM` = thư mục có sẵn `.vtt` của SoccerNarrate để
   khỏi chạy lại phần YES.
   Video cả 1 hiệp: `no_flow_local/notebooks/colab_local_newcastle_half_v8.58.ipynb` (`HALF = 1` hoặc `2`, đầu ra
   `video/<hiệp>_commentary.mp4`). Cả trận trên L4 mất nhiều giờ
   (cần Colab Pro); cả trận nên chạy trên RunPod L40S.
5. Mất kết nối giữa chừng: `.vtt` được ghi thẳng lên Drive, đặt `RESUME = True` rồi chạy lại từ cell 1.

### RunPod L40S

```bash
# trên PC: chép video, metadata, .vtt (KHÔNG chép Labels-*.json)
G="2015-09-26 - 19-30 Newcastle Utd 2 - 2 Chelsea"
scp -P <port> "video_test/england_epl/2015-2016/$G/"{1,2}_720p.mkv root@<ip>:"/workspace/data/video/$G/"
scp -P <port> -r "video_test/metadata/$G" root@<ip>:"/workspace/data/metadata/"

# trên pod
tmux new -s local
cd /workspace/soccer_project && git pull
HALVES=1 DURATION=600 bash no_flow_local/runpod_newcastle.sh   # thử: 10 phút đầu hiệp 1
bash no_flow_local/runpod_newcastle.sh                         # cả trận, từ đầu (thư mục kết quả phải trống)
RESUME=1 bash no_flow_local/runpod_newcastle.sh                # chạy tiếp sau khi bị dừng
```

Chép về PC `/workspace/data/output/fill_local_v8.51/local_output.tgz` (và `video/match_commentary.mp4` nếu cần), giải nén
vào `video_test/output_local_v8.51/<trận>/`, rồi chấm:

```bash
python -m evaluation.eval_sn_match --metadata "../video_test/metadata/$G" \
    --labels_dir "../video_test/england_epl/2015-2016/$G" --fill "../video_test/output_local_v8.51/$G" --label local-v8.51
```

(v8.57) Chấm **từng hiệp**, kể cả khi trận chưa chạy xong, và đo tốc độ từng model (cell 8 của notebook):

```bash
python -m no_flow_local.eval_half --out "../video_test/output_local_v8.51/$G" --metadata "../video_test/metadata/$G" \
    --labels_dir "../video_test/england_epl/2015-2016/$G" --yes_dir "<thư mục 1_720p.vtt + timing.json>" \
    --halves 1 [--duration 600] [--bench_tts 40] [--bench_llm 20 --vllm_python <env vLLM>/bin/python]
```

- `--duration N`: chỉ N giây đầu mỗi hiệp; nhãn, câu nói, clip và kho câu NO cắt cùng mốc (phần chưa chạy không bị tính là bỏ sót / im lặng). Bản nhãn đã cắt nằm trong thư mục tạm, xoá ngay sau khi chấm.
- Tốc độ: SoccerNarrate từ `timing.json` + "Infer Time" từng giây trong `.vtt`; Qwen3-4B từ `local_report.json` / `no_local.log`; Qwen3-TTS từ `local_report.json` / `video/tts.log`. Model nào không chạy trong lần đó (clip lấy từ cache, kho câu dùng lại) thì đo lại bằng `--bench_tts N` / `--bench_llm N`.
- Kết quả: `<out>/eval_h1[_600s]/KET_QUA.md` (tốc độ + điểm), `speed.json`, `BAO_CAO.md`.
- (v8.58) Trên Colab, chỉ đo một lần chạy đã có trên Drive (vd v8.56): `ONLY_EVAL = True` ở cell 1, chạy cell 1, 2, 8 (không chép video, không chạy model, máy ảo mới cũng được). Báo cáo ghi phiên bản của lần chạy được chấm.

## 3. Tuỳ chọn (biến môi trường của `run_local.sh`; trong notebook là các biến ở cell 1)

| Biến | Mặc định | Ý nghĩa |
|---|---|---|
| `HALVES` / `DURATION` | `1 2` / `0` | Hiệp chạy / N giây đầu mỗi hiệp |
| `TTS_START`, `TTS_END` | trống | Chỉ đọc giọng đoạn này (thử nhanh) |
| `VOICE` | `Ryan` | Hoặc `Aiden` |
| `WPS` | trống (= 2,45) | Tốc độ nói (từ/giây) cho bộ xếp lịch. `LOCAL.md` in tốc độ đo được của Qwen3-TTS: nếu khác nhiều, chạy lại với số đó |
| `VIDEO` | `1` | `0` = không ghép mp4 (vẫn đủ để chấm) |
| `OVERWRITE` | `0` | `1` = viết lại kho câu NO |
| `RUN_YES` | `1` | Chạy SoccerNarrate. `0` = không chạy (chỉ khi `.vtt` đã được làm trước, như cell 3 của notebook) |
| `RESUME` | `0` | `1` = chạy tiếp lần bị dừng (RunPod). Mặc định thư mục kết quả phải trống |
| `FLASH_ATTN` | `0` | `1` = cài flash-attn cho Qwen3-TTS (nhanh hơn, có thể build lâu) |
| `LLM_BACKEND` | `vllm` | `hf` = transformers, không cần vLLM (chậm hơn) |
| `LOCAL_TTS` | `qwen` | `fake` = tiếng bíp (thử chuỗi xử lý) |

Chạy bị dừng giữa chừng thì chạy lại với `RESUME=1`: hiệp SoccerNarrate đã xong được giữ, hiệp đang dở chạy tiếp
từ giây cuối; kho câu NO và clip giọng đã làm được dùng lại.

## 4. Kết quả

| File | Nội dung |
|---|---|
| `LOCAL.md`, `local_report.json` | Model, GPU, thời gian. NO: số câu, LLM viết bao nhiêu câu, giây/câu. Giọng: số clip, lỗi, từ/giây đo được, nhanh hơn thời gian thực bao nhiêu lần |
| `summary.md`, `report.json` | Như pipeline cũ: tỉ lệ nói, khoảng lặng, câu NO bị cắt… |
| `no/<trận>/commentary_timeline.json` | Kho câu NO do Qwen3-4B viết (`"llm": "local-vllm"`) |
| `yes_local_v8.51/<trận>/1_720p.vtt`, `2_720p.vtt`, `run_*.log` | Lời SoccerNarrate của lần chạy này |
| `no_local.log`, `vllm.log`, `run.log` | Log từng bước |
| `timeline/commentary_timeline.txt` | Những gì được nói, lúc nào, luồng nào |
| `video/match_commentary.mp4`, `audio_timeline.json` | Video có lời bình, thời điểm thật của từng clip |
| `eval/BAO_CAO.md` | Sau khi chấm: YES recall / precision, câu NO đúng / sai (WRONG, UNSUPPORTED), lộ kết quả |
| `eval_h1[_600s]/KET_QUA.md`, `speed.json` | (v8.57) Điểm + tốc độ từng model của một hiệp (`no_flow_local.eval_half`) |

So với bản API (gpt-4o-mini + Gemini TTS) của cùng trận: `video_test/output_v8.47/<trận>/eval/BAO_CAO.md`
(0 WRONG + 1 UNSUPPORTED trên 470 câu NO nghe được, sau bản sửa v8.49).

## 5. Đã kiểm tra / chưa kiểm tra

- **Đã chạy trên PC (không GPU, v8.51):** `python -m no_flow_local.tests.test_local`, 5 phút đầu hiệp 1. SoccerNarrate
  không chạy được trên PC, nên bài test dùng `.vtt` v8.47 có sẵn thay cho bước YES, và một server LLM giả trả lại đúng
  FACT (không model). Toàn bộ chuỗi chạy hết: kho câu NO 623 câu được viết qua client
  local; 57 clip do bước giọng mới làm (tiếng bíp); `voice/tts_v2.py` tìm thấy đủ clip trong cache, không gọi API nào;
  bộ chặn nhãn hoạt động; `evaluation.eval_sn_match` chạy được trên kết quả.
- **Chưa chạy trên GPU:** chuỗi SoccerNarrate → vLLM + Qwen3-4B → Qwen3-TTS trong cùng một lần chạy, cài môi trường
  trên Colab / RunPod. (Riêng bước SoccerNarrate dùng lại script đã chạy được ở v8.47 trên L40S và notebook Colab cũ.)
  Lần chạy đầu là lần thử thật đầu tiên: nên chạy bản ngắn (`HALVES=1 DURATION=600`) trước.
- Chưa có số đo tốc độ của Qwen3-TTS. Thời gian ở trên là ước lượng.
