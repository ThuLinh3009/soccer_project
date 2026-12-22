# no_flow_local: luồng NO chạy local, nhiều ngôn ngữ (hướng thử nghiệm)

Hướng thử nghiệm riêng: thay 2 lần gọi API của luồng NO (OpenRouter `gpt-4o-mini` viết câu, `gemini-3.8-flash-tts`
đọc giọng) bằng model chạy trên GPU của mình: **`Qwen/Qwen3-4B-Instruct-2507`** viết câu, **Qwen3-TTS**
(`Qwen/Qwen3-TTS-12Hz-1.7B-CustomVoice`) đọc giọng. Tiếng Anh trước; ngôn ngữ khác (`vi`, …) sau.

## Quy tắc của folder này

1. **Không sửa file nào ngoài folder này.** Code cũ (`commentary/`, `voice/`, `api/`, `pipeline/`, `yes_flow/`,
   `scripts/`) chỉ được `import`. Cần đổi một bước của code cũ thì thay nó **lúc chạy** từ đây (như `run_fill_local.py`)
   hoặc chép sang đây rồi sửa bản chép.
2. **Đầu ra riêng:** YES + NO: `fill_local_v8.51/` (RunPod), `output_local_v8.51/` (Drive / PC); chỉ NO:
   `no_local_v8.52/` (RunPod), `output_no_local_v8.56/`, `output_local_v8.56/` (Drive). Không ghi đè các hướng khác.
3. **Không key API.**
4. Chạy lệnh từ thư mục `soccernet-caption-deltalab/`, ví dụ `python -m no_flow_local.run_fill_local ...`.

## Chạy

**Bước 1: chỉ luồng NO** (Qwen3-4B viết lời → Qwen3-TTS đọc, không SoccerNarrate), xem
[docs/05_CHAY_NO_TRUOC.md](docs/05_CHAY_NO_TRUOC.md):
- **Colab L4:** `notebooks/colab_local_newcastle_no_v8.58.ipynb`
- **RunPod L40S:** `bash no_flow_local/runpod_newcastle_no.sh`

**Bước 2: cả YES + NO**, chạy **từ đầu**: SoccerNarrate (YES) → Qwen3-4B (NO) → Qwen3-TTS (giọng), mỗi lúc một model
trên GPU, xem [docs/04_CHAY_NEWCASTLE.md](docs/04_CHAY_NEWCASTLE.md):
- **Colab L4:** `notebooks/colab_local_newcastle_v8.58.ipynb` (10 phút đầu); cả 1 hiệp: `notebooks/colab_local_newcastle_half_v8.58.ipynb`
- **RunPod L40S:** `bash no_flow_local/runpod_newcastle.sh`

**Test trên PC (không GPU):** `python -m no_flow_local.tests.test_local` (`--only no`: chỉ phần luồng NO).

## File

| File | Việc |
|---|---|
| `llm_local.py` | Client LLM local: `LocalChat` (server vLLM, chuẩn OpenAI), `HFChat` (transformers), chờ server sẵn sàng |
| `no_local.py` | Chạy `commentary/no_flow_v2.py` với client local (thay client OpenRouter trong tiến trình, file gốc không đổi) |
| `fill_rotation.py` | (v8.54) Cách chọn fact cho câu FILL: fact chưa nói đi trước, một fact chỉ nói lại sau `NO_REUSE` s trận (mặc định 90 phút), không để khoảng lặng |
| `tts_qwen.py` | Qwen3-TTS → PCM 24 kHz; `FakeTTS` (tiếng bíp); chạy riêng để nghe thử vài câu |
| `run_fill_local.py` | Pipeline YES + NO (`pipeline/test_pipeline_fill.py`) với 2 bước thay bằng local: kho câu NO và clip giọng |
| `run_no_local.py` | (v8.52) Chỉ luồng NO: cùng kho câu, Qwen3-TTS đọc, `voice/tts_v2.py` xếp thành âm thanh từng hiệp (+ video); báo cáo `NO_ONLY.md` |
| `run_local.sh` | Lõi chung Colab / RunPod: kiểm tra dữ liệu, SoccerNarrate (`scripts/fpt_yes_run.sh`), cài môi trường (vLLM riêng; pipeline + Qwen3-TTS), chạy, đóng gói. `NO_ONLY=1`: bỏ SoccerNarrate, chạy `run_no_local.py` |
| `eval_half.py` | (v8.57) Điểm theo nhãn + tốc độ từng model (SoccerNarrate, Qwen3-4B, Qwen3-TTS) của một hiệp, cả khi trận chưa xong (`--duration`); đo lại TTS / LLM (`--bench_tts`, `--bench_llm`) |
| `runpod_newcastle_no.sh` | (v8.52) Bản RunPod L40S chỉ luồng NO, mặc định 10 phút đầu hiệp 1 |
| `runpod_newcastle.sh` | Bản RunPod L40S cả YES + NO cho trận Newcastle–Chelsea, chạy từ đầu (`RESUME=1` để chạy tiếp) |
| `notebooks/colab_local_newcastle_no_v8.58.ipynb` | (v8.52–v8.55) Bản Colab L4 chỉ luồng NO, có ô nghe giọng (v8.54: ô 6 nghe thử Ryan / Aiden); tự tìm metadata trên Drive, không cần video |
| `notebooks/colab_local_newcastle_half_v8.58.ipynb` | (v8.56) Như bản YES + NO, nhưng ra video có lời bình của cả 1 hiệp (`HALF = 1` / `2`): `video/1_commentary.mp4`; dùng lại chữ SoccerNarrate có sẵn, chép lên Drive 10 phút một lần |
| `notebooks/colab_local_newcastle_v8.58.ipynb` | Bản Colab L4 cả YES + NO cho trận Newcastle–Chelsea: chữ SoccerNarrate + câu NO → Qwen3-TTS → video có lời bình; có ô chấm với nhãn |
| `fact_fix.py` | (v8.55) Sửa cách nói sai trong câu NO ("have met N times", "(1)", "with International", câu thiếu chủ ngữ); kiểm tra câu LLM: cầu thủ gán sai đội, số liệu không có trong fact |
| `event_fix.py` | (v8.56) Sự kiện YES chỉ được nói khi xảy ra lúc đó ("their goal is to win", "many penalty shots", "going to shoot", "penalty area" bị cắt không còn là sự kiện); cầu thủ dự bị chưa vào sân thì câu nền nhắc tới anh ta được thay bằng câu NO |
| `repack.py` | (v8.55) Sau khi có clip giọng, xếp lại câu NO theo độ dài thật của clip; câu YES, câu gọi sự kiện giữ đúng thời điểm |
| `tts_place.py` | (v8.55) Chạy `voice/tts_v2.py` (không sửa) với khoảng nghỉ làm tròn 0,05 s thay vì lên giây chẵn |
| `oldmain.py` | (v8.55) Lấy tham số của một script cũ để gọi `main` của nó trong cùng tiến trình (giữ các bản vá) |
| `tests/test_local.py`, `tests/fake_llm_server.py` | Test cả chuỗi trên PC: server LLM giả, giọng giả |

## Tài liệu

| File | Nội dung |
|---|---|
| [docs/01_CAC_CASE_XU_LY.md](docs/01_CAC_CASE_XU_LY.md) | Các case cần xử lý (cả đa ngôn ngữ), thứ tự làm, bộ test, việc cần chốt |
| [docs/02_HUONG_DAN_LLM_TTS_LOCAL.md](docs/02_HUONG_DAN_LLM_TTS_LOCAL.md) | Giải thích phần gọi API và cách làm LLM / TTS local |
| [docs/03_PIPELINE_CAC_BUOC.md](docs/03_PIPELINE_CAC_BUOC.md) | Kế hoạch từ đầu: tải gì, key, GPU, đánh giá; cách gọi 2 model Qwen |
| [docs/04_CHAY_NEWCASTLE.md](docs/04_CHAY_NEWCASTLE.md) | **Chạy YES + NO local trận Newcastle–Chelsea** trên Colab L4 / RunPod L40S, chấm với nhãn |
| [docs/05_CHAY_NO_TRUOC.md](docs/05_CHAY_NO_TRUOC.md) | **Chạy riêng luồng NO trước** (Qwen3-4B + Qwen3-TTS), kiểm tra gì trước khi chạy cả YES + NO |

## Trạng thái

- 2026-12-21: tài liệu 01–03.
- v8.51 (2026-12-21): code chạy YES + NO local (tiếng Anh), Colab L4 + RunPod L40S. Đã test cả chuỗi trên PC (không
  GPU, model giả). Chưa chạy trên GPU.
- v8.52 (2026-12-21): chế độ chỉ luồng NO (`run_no_local.py`, `NO_ONLY=1`, notebook / script RunPod riêng) để test
  luồng NO trước. Đã test trên PC (không GPU). Chưa chạy trên GPU.
