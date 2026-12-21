# Hướng dẫn: từ gọi API sang chạy local (LLM viết câu + TTS đọc giọng)

> Viết ngày 2026-12-21, dựa trên code v8.50. Các đoạn code dưới đây là **mẫu minh hoạ, chưa chạy thử**.
> Tên model là ví dụ: cần đo / nghe thử rồi mới chọn (xem `01_CAC_CASE_XU_LY.md`, mục B1 và E3).

---

## 1. "Gọi API" đang làm gì

Gọi API = gửi chữ qua internet tới máy chủ của công ty khác; máy của họ chạy model rồi gửi kết quả về.
**Chạy local** = tải model (hoặc một model tương tự) về GPU của mình. Đầu vào và đầu ra giữ nguyên.

Luồng NO hiện gọi API ở đúng 2 chỗ:

| Việc | Đưa vào | Nhận về | Hàm trong code | Máy chủ đang dùng (v8.50) |
|---|---|---|---|---|
| **LLM viết câu** | system prompt + tin nhắn có FACT, ví dụ "Norway have won 4 of their last five games" | 1 câu bình luận (chữ) | `llm.text(model, system, message)`: `api/openai_client.py`, gọi từ `commentary/no_flow_v2.py` | OpenRouter, `openai/gpt-4o-mini` |
| **TTS đọc giọng** | câu chữ + tên giọng | âm thanh PCM 16-bit, 24 kHz, mono | `speech(text, voice)` trả `(pcm, rate)`: `voice/tts_v2.py` (`OpenRouterTTS`) | OpenRouter, `google/gemini-3.8-flash-tts` (giọng Puck) |

`api/gemini_client.py` là đường gọi thẳng Google của các bản cũ; từ v8.45 cả hai việc đi qua OpenRouter, nhưng nguyên lý giống hệt:
gửi một request HTTP có kèm key, nhận JSON (chữ) hoặc bytes (âm thanh).

**Điểm mấu chốt:** phần còn lại của pipeline (lịch câu, kiểm tra câu, khuôn dự phòng, ghép video) chỉ biết 2 hàm
`text(...) -> câu` và `speech(...) -> (pcm, rate)`. Làm local = viết lại **bên trong** 2 hàm đó, trong folder
`no_flow_local/`, không sửa file cũ.

---

## 2. LLM local

### Cách A (khuyên dùng): một server vLLM trên GPU

vLLM tải model rồi mở một địa chỉ trên chính máy đó, nhận request **đúng định dạng OpenAI**.

```bash
# trên RunPod / máy có GPU (một môi trường Python riêng cho vLLM)
pip install vllm
vllm serve Qwen/Qwen2.5-7B-Instruct --port 8000 --max-model-len 4096 --gpu-memory-utilization 0.85
# lần đầu tải ~15 GB từ HuggingFace; xong là chạy ở http://127.0.0.1:8000

# kiểm tra server đã sống:
curl http://127.0.0.1:8000/v1/models
```

Code đã có `OpenAIChat` (gửi request kiểu OpenAI, có sẵn retry). Chỉ cần lớp con, đặt trong `no_flow_local/`:

```python
# no_flow_local/llm_local.py
import json, urllib.request
from api.openai_client import OpenAIChat          # import, không sửa file gốc

class LocalChat(OpenAIChat):
    backend = "local"

    def __init__(self, base_url="http://127.0.0.1:8000/v1", **kw):
        super().__init__(api_key="none", **kw)    # vLLM không cần key
        self.base = base_url.rstrip("/")
        self.url = self.base + "/chat/completions"

    def check(self, model):
        """Case A3: server chưa bật hoặc không có model -> dừng ngay, không âm thầm dùng khuôn câu."""
        with urllib.request.urlopen(self.base + "/models", timeout=10) as r:
            names = [m["id"] for m in json.loads(r.read())["data"]]
        if model not in names:
            raise SystemExit(f"server không có model {model}: {names}")

# dùng:
llm = LocalChat()
llm.check("Qwen/Qwen2.5-7B-Instruct")
answer = llm.text("Qwen/Qwen2.5-7B-Instruct", system, message, temperature=0.7)
```

Thay cho vLLM có thể dùng llama.cpp server hoặc Ollama (cũng mở `/v1/chat/completions`), hợp với GPU nhỏ / CPU
khi dùng model nén GGUF. Code `LocalChat` giữ nguyên, chỉ đổi `base_url` (Ollama: `http://127.0.0.1:11434/v1`).

### Cách B: nạp model thẳng trong Python (không server)

Dễ hiểu hơn nhưng chậm hơn vLLM nhiều lần (một trận ~1500 câu). Dùng để thử nhanh vài câu.

```python
# no_flow_local/llm_hf.py
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

class HFChat:
    def __init__(self, name="Qwen/Qwen2.5-7B-Instruct"):
        self.tok = AutoTokenizer.from_pretrained(name)
        self.model = AutoModelForCausalLM.from_pretrained(name, torch_dtype=torch.bfloat16, device_map="cuda")

    def text(self, model, system, message, temperature=0.7, max_tokens=200):
        msgs = [{"role": "system", "content": system}, {"role": "user", "content": message}]
        ids = self.tok.apply_chat_template(msgs, add_generation_prompt=True, return_tensors="pt").to("cuda")
        out = self.model.generate(ids, max_new_tokens=max_tokens, do_sample=temperature > 0,
                                  temperature=temperature or None)
        return self.tok.decode(out[0, ids.shape[1]:], skip_special_tokens=True).strip()
```

Hai lớp có cùng hàm `text(...)` như `OpenAIChat`, nên script chạy luồng NO đổi qua lại được.

### Phần cứng

| Model | GPU cần (ước) |
|---|---|
| 7–8B, bf16 | ~16 GB (L40S 48 GB dư) |
| 7–8B nén 4-bit (AWQ / GGUF Q4) | ~6 GB |
| CPU | chạy được với GGUF nhưng rất chậm, chỉ để thử |

Luồng NO live chỉ dùng dữ liệu trước trận, nên **pool câu tạo xong trước khi chạy YES**: bật LLM → tạo pool → tắt LLM
→ chạy SoccerNarrate. Không cần hai model cùng nằm trên GPU.

---

## 3. TTS local: làm sao có giọng

Một model TTS làm 3 việc:

```
"Na Uy thắng 4 trận"
  → chuẩn hoá chữ:   "Na Uy thắng bốn trận"      (code mình làm: số → chữ, tên nước ngoài → cách đọc)
  → model âm học:    đoán phát âm, thanh điệu, ngữ điệu
  → vocoder:         sinh sóng âm = mảng số float trong [-1, 1], ví dụ 24 000 số mỗi giây
```

Mình chỉ cần lấy mảng đó, đổi sang PCM 16-bit và trả `(pcm, rate)`. Lưu wav, nối hiệp, tăng tốc cho vừa chỗ trống,
lồng vào video thì `voice/tts_v2.py` đã có hàm sẵn (`save_wav`, `time_stretch`, `mux`…): import lại mà dùng.

### Tiếng Anh: đã có sẵn Kokoro

`voice/tts_v2.py` có lớp `Kokoro` (`--engine kokoro`): chạy trên máy, không key. Cốt lõi:

```python
audio = kokoro_pipeline(text, voice="am_adam")                       # model chạy local -> mảng float
pcm = (np.clip(audio, -1, 1) * 32767).astype(np.int16).tobytes()
return pcm, 24000                                                    # đúng định dạng API trả về
```

Cài: Python 3.10–3.12, `pip install "kokoro>=0.9.4" soundfile`, `python -m spacy download en_core_web_sm`, espeak-ng.
Kokoro **không có tiếng Việt**.

### Tiếng Việt: thêm một lớp cùng kiểu

Ví dụ đơn giản nhất: MMS tiếng Việt của Meta (chạy qua `transformers`):

```python
# no_flow_local/tts_local.py
import numpy as np
import torch
from transformers import AutoTokenizer, VitsModel

class VietTTS:
    RATE = 24000                                      # pipeline cũ làm việc ở 24 kHz

    def __init__(self, name="facebook/mms-tts-vie"):
        self.dev = "cuda" if torch.cuda.is_available() else "cpu"
        self.tok = AutoTokenizer.from_pretrained(name)
        self.model = VitsModel.from_pretrained(name).to(self.dev).eval()

    def speech(self, text, voice=None, speed=1.0):
        inputs = self.tok(text, return_tensors="pt").to(self.dev)
        with torch.no_grad():
            wav = self.model(**inputs).waveform[0].cpu().numpy()
        rate = self.model.config.sampling_rate        # 16 000: phải đổi sang 24 000 (case E6)
        n = int(len(wav) * self.RATE / rate)
        wav = np.interp(np.linspace(0, len(wav) - 1, n), np.arange(len(wav)), wav)
        return (np.clip(wav, -1, 1) * 32767).astype(np.int16).tobytes(), self.RATE
```

Lưu ý:

- MMS dễ chạy nhưng giọng đều đều, không giống bình luận viên. Giọng tốt hơn, có cảm xúc: viXTTS, F5-TTS bản tiếng Việt,
  VieNeu-TTS. Các model này **bắt chước giọng từ một file mẫu ~10 giây**: một mẫu hào hứng cho bàn thắng, một mẫu bình
  tĩnh cho câu nền (case E5). Cách lắp giống hệt: chữ vào, mảng âm thanh ra, cùng hàm `speech(...)`.
  Piper (`vi_VN`) chạy nhanh trên CPU, hợp để thử chuỗi xử lý.
- Model TTS tiếng Việt thường đọc sai **chữ số** và **tên nước ngoài**: đổi số thành chữ trước ("21" → "hai mươi mốt",
  "phút 90+4" → "phút chín mươi, bù giờ bốn", "2-1" → "hai - một") và có từ điển phát âm tên ("Haaland" → "Ha-lan").
  Xem case E1, E4.
- Câu dài dễ làm model TTS đọc lặp / ngắt: chia theo câu rồi nối (case E7).
- Chạy được trên CPU nhưng một trận ~100 phút giọng nói thì nên dùng GPU.

---

## 4. So sánh

| | API (v8.50) | Local (`no_flow_local/`) |
|---|---|---|
| LLM | gửi chữ cho OpenRouter, nhận câu | vLLM chạy model trên GPU, `LocalChat` chỉ đổi địa chỉ |
| TTS | gửi chữ cho OpenRouter, nhận PCM | nạp model TTS trong Python, nhận mảng âm thanh → PCM |
| Key / chi phí | cần key, trả theo lượt | không key, chỉ tốn tiền thuê GPU |
| Ngôn ngữ | đổi dòng `Language` trong prompt | thêm language pack + model TTS biết ngôn ngữ đó |
| Phần còn lại | — | import lại code cũ, không sửa |

---

## 5. Thử nhanh (khi đã có code trong folder này)

```bash
# 1. LLM: server lên chưa, model trả lời được chưa
vllm serve Qwen/Qwen2.5-7B-Instruct --port 8000 &
curl http://127.0.0.1:8000/v1/models

# 2. TTS: đọc 1 câu ra wav để nghe
python -c "from no_flow_local.tts_local import VietTTS; from api.gemini_client import save_wav; \
pcm, r = VietTTS().speech('Xin chào quý vị và các bạn đến với trận đấu giữa Brazil và Na Uy.'); \
save_wav('test_vi.wav', pcm, r)"
```

Chạy từ thư mục `soccernet-caption-deltalab/` (để `import api…`, `voice…` tìm thấy code cũ).
