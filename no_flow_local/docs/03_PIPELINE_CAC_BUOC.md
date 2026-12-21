# Pipeline làm từ đầu: luồng NO local, tiếng Anh trước

> Viết ngày 2026-12-21, dựa trên code v8.50. **Bản kế hoạch để kiểm tra, chưa có code.**
> Đã chốt: làm `--language en` trước. Viết câu: `Qwen/Qwen3-4B-Instruct-2507`. Đọc giọng: Qwen3-TTS
> (`Qwen/Qwen3-TTS-12Hz-1.7B-CustomVoice`). Mọi code mới nằm trong `no_flow_local/`, không sửa file cũ.

---

## 0. Trả lời nhanh

| Câu hỏi | Trả lời |
|---|---|
| Có cần tải code Qwen trên GitHub không? | **Tuỳ, hai cách như nhau.** `pip install -U qwen-tts` chính là code của repo `github.com/QwenLM/Qwen3-TTS` đã đóng gói; hoặc `git clone` repo đó rồi `pip install -e .`. LLM chạy bằng `transformers` hoặc `vllm` (pip). Cách gọi cụ thể: mục 8 |
| Có cần key HuggingFace không? | **Không.** Hai model là open weights, giấy phép Apache-2.0, theo những gì tôi thấy thì không bị khoá (gated). Lần đầu tải về không cần đăng nhập. Nếu bị chặn vì tải nhiều (rate limit) thì tạo token loại *read* và đặt vào biến môi trường `HF_TOKEN` (Colab: Secrets), không ghi vào file |
| Có cần key API (OpenRouter / OpenAI) không? | **Không.** Đây chính là mục tiêu của hướng local |
| Code của project lấy ở đâu? | Repo của bạn `github.com/ThuLinh3009/soccer_project`: code mới viết trên PC, commit + push, rồi trên máy GPU `git clone` / `git pull` |
| T4 hay L4? | Viết code và test chuỗi xử lý: **PC, không cần GPU**. Thử nhanh: **T4** (Colab miễn phí) được, nhưng TTS có rủi ro (mục 4). Chạy cả trận: **L4** (hoặc L40S trên RunPod đang dùng) |

---

## 1. Toàn cảnh

```
                   ┌──────────────── PC (không GPU) ────────────────┐
 Giai đoạn 1       │ viết code no_flow_local/, test bằng khuôn câu   │
                   │ (--llm template) và giọng giả (tiếng bíp)       │
                   └────────────────────────┬───────────────────────┘
                                            │ commit "push code new" + push
                   ┌────────────────────────▼───────────────────────┐
 Giai đoạn 2       │ GPU T4/L4: cài môi trường, tải 2 model,         │
                   │ thử 5 phút LLM + 20 câu TTS, đo tốc độ, nghe    │
                   └────────────────────────┬───────────────────────┘
                   ┌────────────────────────▼───────────────────────┐
 Giai đoạn 3       │ GPU L4: cả trận                                  │
                   │  3a. Qwen3-4B → commentary_timeline.json (NO)   │
                   │  3b. tắt LLM → Qwen3-TTS đọc → clip → video     │
                   │  3c. (tuỳ chọn) YES + NO: pipeline fill cũ      │
                   └────────────────────────┬───────────────────────┘
                   ┌────────────────────────▼───────────────────────┐
 Giai đoạn 4       │ đánh giá, so với bản API v8.50, bạn nghe thử    │
                   └─────────────────────────────────────────────────┘
```

Trận test: **Brazil 1-2 Norway** (trận chính) và **Newcastle Utd 2-2 Chelsea** (có nhãn để chấm). Chỉ trận nam.

---

## 2. Cần tải những gì

| Thứ | Lấy ở đâu | Dung lượng (ước) | Cần key? | Dùng ở |
|---|---|---|---|---|
| Code project | GitHub repo của bạn (`git clone` / `git pull`) | nhỏ | quyền truy cập repo của bạn (như các lần chạy RunPod trước) | PC + máy GPU |
| `Qwen/Qwen3-4B-Instruct-2507` | HuggingFace (vLLM tự tải khi chạy lần đầu, hoặc `huggingface-cli download`) | ~8 GB | không | máy GPU |
| `Qwen/Qwen3-TTS-12Hz-1.7B-CustomVoice` (+ tokenizer âm thanh đi kèm) | HuggingFace (tự tải khi nạp model) | ~4,5 GB + tokenizer | không | máy GPU |
| Gói `vllm` | pip | vài GB (kèm PyTorch) | không | môi trường A |
| Gói `qwen-tts` | pip | vài GB (kèm PyTorch) | không | môi trường B |
| Dữ liệu trận: `video_test/metadata/<match>`, fact trước trận, 2 video 720p, `.vtt` của YES (nếu chạy 3c) | PC của bạn → Google Drive (Colab) hoặc `scp` (RunPod) | video vài GB | không | máy GPU |

**Hai môi trường Python riêng** (A: vLLM, B: qwen-tts, cộng môi trường của project). vLLM và qwen-tts có thể đòi
các phiên bản PyTorch / transformers khác nhau. Để chung dễ hỏng cả hai. Project đã làm kiểu này với
`$DATA/envs/no-tts` trong `scripts/runpod_fill_run.sh`.

---

## 3. Các bước chi tiết

### Giai đoạn 1: viết code trên PC (không GPU, không key)

| Bước | Việc | File (trong `no_flow_local/`) | Xong khi |
|---|---|---|---|
| 1.1 | Language pack tiếng Anh: import khuôn câu, hàm số, bộ kiểm tra, prompt, `spoken_text` từ code cũ | `lang/__init__.py`, `lang/en.py` | `get_pack("en")` trả đủ các khoá; `get_pack("vi")` báo "chưa có" |
| 1.2 | Client LLM local: lớp con của `OpenAIChat`, đổi địa chỉ sang `http://127.0.0.1:8000/v1`, hàm kiểm tra server sống (`GET /v1/models`) | `llm_local.py` | Test với server giả trên PC: trả lời được; server tắt thì dừng ngay với lỗi rõ ràng |
| 1.3 | Script tạo timeline NO: dùng lại logic của `commentary/no_flow_v2.py` (import, không sửa), thêm `--language en`, `--llm local / template / openrouter`, `--llm_url`, `--local_model`, ghi vào thư mục riêng `outputs/no_flow_local/en/<match>/` | `run_no.py` | `--llm template --seed 0` trên Brazil–Norway ra timeline **giống hệt** `no_flow_v2.py` v8.50 |
| 1.4 | Engine TTS Qwen3-TTS: hàm `speech(text, voice, style) -> (pcm, 24000)`, giọng YES / NO, lệnh phong cách (bàn thắng: hào hứng; câu nền: bình tĩnh) lấy từ `OPENAI_STYLE` cũ; thử lại khi lỗi | `tts_local.py` | Code chạy được với `--engine fake` (tiếng bíp) trên PC |
| 1.5 | Script đọc timeline thành giọng (chỉ NO): đọc `commentary_timeline.json` → `spoken_text` → clip → dùng lại `time_stretch`, `mux`… của `voice/tts_v2.py` → `1_commentary.wav/.mp4`, `2_…` | `tts_local.py` | `--engine fake` ra video có tiếng bíp đúng chỗ |
| 1.6 | Nối với pipeline YES + NO cũ (cho bước 3c, xem mục 5) | `run_fill_local.py` | `--engine fake`: ra `match_commentary.mp4` như `test_pipeline_fill --tts fake` |
| 1.7 | Test chạy trên PC | `tests/` | Đạt hết (danh sách ở mục 6) |
| 1.8 | Tăng phiên bản (v8.51), ghi CHANGELOG, notebook Colab mới `colab_no_local_v8.51.ipynb`, commit "push code new", push | — | Có trên GitHub |

### Giai đoạn 2: thử nhanh trên GPU (T4 hoặc L4)

| Bước | Việc | Lệnh (mẫu) | Xong khi |
|---|---|---|---|
| 2.1 | Lấy code + dữ liệu | `git clone` repo; chép metadata + video Brazil–Norway | Có `metadata/<match>/lineups.csv` và `1_720p.mp4` |
| 2.2 | Môi trường A + bật LLM | `pip install vllm`<br>`vllm serve Qwen/Qwen3-4B-Instruct-2507 --port 8000 --max-model-len 4096` (T4 thêm `--dtype half`) | `curl http://127.0.0.1:8000/v1/models` thấy tên model |
| 2.3 | Tạo câu NO cho 5 phút | `python -m no_flow_local.run_no --language en --llm local --llm_half 1 --llm_start 10:00 --llm_end 15:00 ...` | In ra: tỉ lệ câu LLM qua kiểm tra, lý do bị loại, số giây mỗi câu |
| 2.4 | Tắt LLM (giải phóng GPU) | dừng tiến trình `vllm serve` | `nvidia-smi` trống |
| 2.5 | Môi trường B + thử TTS | `pip install qwen-tts`; đọc 20 câu mẫu (chào, bàn thắng, câu nền, tên khó: Haaland, Ødegaard, Solbakken) | 20 file wav; ghi số giây / câu, bộ nhớ GPU cao nhất |
| 2.6 | **Bạn nghe và quyết định** | — | Giọng dùng được? Chọn giọng YES / NO, câu lệnh phong cách |

### Giai đoạn 3: chạy cả trận (L4 khuyên dùng)

| Bước | Việc | Xong khi |
|---|---|---|
| 3a | Bật LLM → `run_no --language en --llm local` cho **cả trận** (2 hiệp, `--live --continuous` như pool hiện tại) → tắt LLM | `outputs/no_flow_local/en/<match>/commentary_timeline.json`; leak check live = 0 |
| 3b | `tts_local` đọc timeline NO → clip → video 2 hiệp | `1_commentary.mp4`, `2_commentary.mp4`, `audio_timeline.json` |
| 3c | (tuỳ chọn) YES + NO: `run_fill_local` dùng `.vtt` SoccerNarrate có sẵn + timeline NO của 3a + giọng Qwen3-TTS | `match_commentary.mp4`, `summary.md` |
| 3d | Đồng bộ kết quả về PC trong lúc chạy (máy GPU thuê có thể bị tắt khi hết tiền) | Bản sao trên PC |

### Giai đoạn 4: đánh giá

| So sánh | Cách đo | Đạt khi (đề xuất, bạn chỉnh) |
|---|---|---|
| Câu LLM local vs gpt-4o-mini (API v8.50) | Tỉ lệ câu qua kiểm tra, lý do bị loại, số câu lặp | Tỉ lệ qua kiểm tra không thấp hơn API quá 10 điểm % |
| Câu NO có đúng không | `evaluation/eval_sn_match.py` trên Newcastle–Chelsea (WRONG / UNSUPPORTED) | WRONG = 0 như v8.49 |
| Lộ kết quả | leak check live | 0 |
| Giọng | % clip phải tăng tốc, tốc độ tăng lớn nhất, số clip lỗi | Không clip lỗi; tăng tốc ít |
| Thời gian / chi phí | phút GPU cho LLM, cho TTS | Ghi vào báo cáo |
| Nghe | Bạn nghe 5 phút mỗi hiệp | Bạn chấp nhận |

---

## 4. Chọn GPU

| | PC (không GPU) | T4 (16 GB, Colab miễn phí) | L4 (24 GB) | L40S (48 GB, RunPod đang dùng) |
|---|---|---|---|---|
| Viết code, test khuôn câu + tiếng bíp | ✅ | — | — | — |
| Qwen3-4B-Instruct-2507 (~8 GB) | ❌ | ✅ fp16 (`--dtype half`) | ✅ bf16 | ✅ |
| Qwen3-TTS 1.7B (~4,5 GB, hướng dẫn không chính thức nói nên có 16 GB) | ❌ | ⚠️ Model card nạp bằng bf16; T4 không có bf16 ở phần cứng: phải thử fp16 / fp32 (có thể chậm hoặc lỗi số) | ✅ bf16 | ✅ |
| Phù hợp cho | giai đoạn 1 | giai đoạn 2 (thử) | giai đoạn 2 + 3 | giai đoạn 3 nếu đã có sẵn |

Hai model **chạy lần lượt**, không cùng lúc: luồng NO live chỉ dùng dữ liệu trước trận, nên timeline NO làm xong trước rồi mới đọc giọng.

**Thời gian:** chưa có số đo. LLM ước 1,5–3 s / câu → khoảng 1500 câu cả trận ≈ 40–75 phút nếu chạy tuần tự.
TTS: Qwen chưa công bố tốc độ đọc trọn câu, giai đoạn 2 sẽ đo.

---

## 5. Nối với pipeline YES + NO cũ mà không sửa nó (bước 1.6 / 3c)

`pipeline/test_pipeline_fill.py` đã có sẵn hai "cửa" cho phép cắm đồ local vào từ bên ngoài:

1. **Pool NO:** nếu `<out>/no/<match>/commentary_timeline.json` đã có (và không `--overwrite`), nó **dùng lại**, không
   gọi LLM. → Bước 3a ghi pool vào đúng chỗ đó. Pool phải làm với **cùng độ dài hiệp** (`half_lengths`); nếu
   khác, pipeline sẽ tự làm lại pool bằng khuôn câu (nó có in cảnh báo).
2. **Clip giọng:** trước khi gọi `voice/tts_v2.py`, nó tạo trước mọi clip vào thư mục cache (`make_clips`). Chế độ
   `--tts fake` cũng làm đúng như vậy: ghi tiếng bíp vào cache, rồi `tts_v2` thấy đủ clip nên không gọi API.
   → `run_fill_local.py` import module này và **thay hàm `make_clips` lúc chạy** bằng hàm dùng Qwen3-TTS. File gốc
   không đổi.

Rủi ro cần xử lý: nếu thiếu dù một clip trong cache, `tts_v2` sẽ thử gọi API và dừng (không có key). Vì vậy
`run_fill_local.py` phải kiểm tra đủ clip trước khi gọi `tts_v2`. Clip nào vẫn lỗi sau khi thử lại thì ghi một
đoạn im lặng ngắn, và ghi tên clip đó vào báo cáo.

Phần ghi tên model trong `report.json` / `summary.md` của pipeline cũ sẽ ghi sai (ví dụ "template", "openai").
`run_fill_local.py` ghi thêm báo cáo riêng của mình với đúng tên model local.

---

## 6. Test trên PC (giai đoạn 1.7)

1. `run_no --llm template --seed 0` = `no_flow_v2 --llm template --seed 0` (so từng dòng timeline).
2. `LocalChat` với một server giả: trả lời đúng; server tắt → lỗi ngay; câu có `<think>` hay lời dẫn
   "Here's the line:" → được làm sạch hoặc bị loại.
3. Bộ kiểm tra câu (dùng lại `check` cũ) với câu trả lời giả: đúng / thêm số / tên lạ / quá dài / từ cấm / từ live.
4. `tts_local --engine fake`: đủ clip, đúng thời điểm, video ghép được.
5. `run_fill_local --engine fake` trên Brazil–Norway: kết quả giống `test_pipeline_fill --tts fake`.

---

## 7. Bạn cần kiểm tra / chốt trước khi code

- [ ] Thứ tự 4 giai đoạn như trên có đúng ý không?
- [ ] Giai đoạn 2 chạy ở đâu: Colab T4 miễn phí (rủi ro TTS ở mục 4), hay đi thẳng lên L4 / RunPod L40S?
- [ ] Có cần bước 3c (YES + NO, video hoàn chỉnh) ngay không, hay trước mắt chỉ cần NO (3a + 3b)?
- [ ] Giọng: một giọng cho cả YES và NO (như v8.41) hay hai giọng?
- [ ] Ngưỡng "đạt" ở giai đoạn 4 có đúng không?
- [ ] Phiên bản: code hướng local bắt đầu từ v8.51, chung CHANGELOG với project. Hay muốn đánh số riêng cho folder này?

---

## 8. Cách gọi 2 model (theo README / model card chính thức, chưa chạy thử)

Mỗi model gồm 3 phần: **code chạy model** (gói pip, chính là code trên GitHub), **file trọng số** (tải từ
HuggingFace, tự động khi gọi `from_pretrained`), và **máy chạy** (GPU của mình). Không có phần nào gọi API.
("Gọi trên HuggingFace" qua Inference API / Inference Endpoints lại là API: máy của HuggingFace chạy, cần token,
tính tiền. Không phải hướng local.)

### 8.1. Qwen3-4B-Instruct-2507 (viết câu)

```bash
pip install -U transformers accelerate        # cách 1: đơn giản, chậm hơn
pip install -U vllm                           # cách 2: nhanh, chạy thành server (dùng cho cả trận)
huggingface-cli download Qwen/Qwen3-4B-Instruct-2507 --local-dir models/Qwen3-4B-Instruct-2507   # tuỳ chọn: tải trước
```

```python
# cách 1: transformers, nạp thẳng trong Python
from transformers import AutoModelForCausalLM, AutoTokenizer
name = "Qwen/Qwen3-4B-Instruct-2507"           # hoặc thư mục models/... đã tải
tok = AutoTokenizer.from_pretrained(name)
model = AutoModelForCausalLM.from_pretrained(name, torch_dtype="auto", device_map="cuda")
msgs = [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": message}]
ids = tok.apply_chat_template(msgs, add_generation_prompt=True, return_tensors="pt").to("cuda")
out = model.generate(ids, max_new_tokens=200, do_sample=True, temperature=0.7)
line = tok.decode(out[0, ids.shape[1]:], skip_special_tokens=True).strip()
```

```bash
# cách 2: vLLM server, code project gọi qua http://127.0.0.1:8000/v1 (LocalChat, bước 1.2)
vllm serve Qwen/Qwen3-4B-Instruct-2507 --port 8000 --max-model-len 4096     # T4: thêm --dtype half
```

### 8.2. Qwen3-TTS-12Hz-1.7B-CustomVoice (đọc giọng)

```bash
# môi trường riêng, README khuyên Python 3.12
conda create -n qwen3-tts python=3.12 -y && conda activate qwen3-tts
pip install -U qwen-tts                        # = code repo GitHub; hoặc: git clone ... && pip install -e .
pip install -U flash-attn --no-build-isolation # tuỳ chọn, CHỈ L4 / L40S (FlashAttention 2 không chạy trên T4)
```

```python
import torch, soundfile as sf
from qwen_tts import Qwen3TTSModel

model = Qwen3TTSModel.from_pretrained(
    "Qwen/Qwen3-TTS-12Hz-1.7B-CustomVoice",
    device_map="cuda:0",
    dtype=torch.bfloat16,                      # T4: torch.float16
    attn_implementation="flash_attention_2",   # T4: "sdpa"
)
wavs, sr = model.generate_custom_voice(
    text="Goal! Erling Haaland scores for Norway.",
    language="English",
    speaker="Ryan",                            # giọng tiếng Anh: Ryan hoặc Aiden
    instruct="Very excited, like a live football commentator after a goal.",   # câu nền: lệnh bình tĩnh
)
sf.write("goal.wav", wavs[0], sr)              # sr: kiểm tra, khác 24000 thì đổi về 24000 cho pipeline
```

- Nhiều câu một lần: `text`, `language`, `speaker`, `instruct` nhận danh sách → nhanh hơn cho ~1500 câu.
- `model.get_supported_speakers()` / `get_supported_languages()` liệt kê giọng và ngôn ngữ.
- **Lệnh phong cách (`instruct`) chỉ có ở bản 1.7B CustomVoice.** Bảng model trong README để trống cột này ở bản
  0.6B, nên bản 0.6B coi như không đổi được cảm xúc.
- vLLM có hỗ trợ Qwen3-TTS qua vLLM-Omni nhưng hiện chỉ chạy offline. Trước mắt dùng `qwen-tts` là đủ.
