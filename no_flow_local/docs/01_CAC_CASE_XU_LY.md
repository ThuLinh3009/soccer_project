# Luồng NO chạy local, bình luận nhiều ngôn ngữ: các case cần xử lý

> Viết ngày 2026-12-21, dựa trên code v8.50. Đây là bản thiết kế để tự code, chưa có code nào thay đổi.
> **Toàn bộ hướng này nằm trong folder `no_flow_local/`** (xem `../README.md`): code mới chỉ `import` các file cũ
> (`commentary/`, `voice/`, `api/`…), **không sửa** chúng, để các hướng thử nghiệm khác không bị ảnh hưởng.
> Các tham số như `--llm local`, `--language` dưới đây là tham số của script mới trong `no_flow_local/`, không phải
> của `commentary/no_flow_v2.py`.
> Mục tiêu: (1) bỏ API trả phí (OpenRouter gpt-4o-mini viết câu, gemini-3.8-flash-tts đọc), chạy mọi thứ trên GPU của mình;
> (2) chọn ngôn ngữ bình luận bằng một tham số, ví dụ `--language en` hoặc `--language vi`, sau này thêm được ngôn ngữ khác.

---

## 0. Hiện trạng: chỗ nào đang gọi API, chỗ nào đang "cứng" tiếng Anh

| Bước | File | Đang dùng | Phụ thuộc tiếng Anh |
|---|---|---|---|
| Biến + khuôn câu (A1…G4, B2, tuỳ chọn) | `commentary/script_v2.py` (`TEMPLATES`, `num_word`, `ordinal`, `form_words`, `minute_words`, `month_year`, `next_stage`) | không gọi API | **Toàn bộ**: khuôn câu, số viết bằng chữ, "1st", "W D L", tên vòng |
| Câu FILL (lấp khoảng lặng) | `script_v2.Filler` | không gọi API (trừ `--fill_llm`) | Khuôn câu tiếng Anh |
| Fact Wikipedia trước trận | `crawler/prekickoff_facts.py`, `prekickoff_club.py` | Wikipedia (crawl, có cache) | Câu fact là câu tiếng Anh cắt từ Wikipedia |
| LLM viết lại câu | `commentary/no_flow_v2.py` + `api/openai_client.py` | **API**: OpenRouter `openai/gpt-4o-mini` | `SYSTEM_PROMPT`, `LIVE_RULES`, dòng `Language: {language}` |
| Kiểm tra câu LLM | `no_flow_v2.check`, `no_flow_llm.numbers_ok` | không | `BANNED`, `LIVE_WORDS`, `LAST_MEETING`, `CAPITAL_OK`, đếm từ bằng `split()`, số chỉ nhận chữ số |
| Kiểm tra lộ kết quả | `no_flow_v2.leak_check` | không | Regex "scores", "came on", "card"… |
| Độ dài theo thời gian | `script_v2.WORDS_PER_SECOND = 2.6` | không | Tốc độ nói tiếng Anh |
| Chuẩn hoá chữ để đọc | `voice/tts_v2.spoken_text` | không | "85th minute", "one nil", "United" |
| Đọc thành giọng | `voice/tts_v2.py --engine openrouter` | **API**: `google/gemini-3.8-flash-tts` (Puck) | Kokoro (local) chỉ có tiếng Anh trong code hiện tại |
| Câu sự kiện của YES | `yes_flow/event_lines.py`, `pipeline/fill_check.py` | không | SoccerNarrate-7B ra tiếng Anh; câu sự kiện là khuôn tiếng Anh |
| Chấm câu NO | `evaluation/eval_sn_match.py` | không | Regex tiếng Anh, "'s", số bằng chữ số |

Kết luận: **chỉ 2 chỗ gọi API** (LLM viết câu và TTS). Nhưng **đa ngôn ngữ đụng tới gần như mọi file**, vì chữ tiếng Anh nằm trong khuôn câu, bộ kiểm tra, bộ chuẩn hoá chữ và cả luồng YES.

---

## 1. Kiến trúc đề xuất

```
metadata (pre-kickoff)  ──►  script_v2 (biến, lịch)  ──►  LanguagePack[lang].TEMPLATES  ──►  FACT (đúng ngôn ngữ)
                                                                                                  │
                         Local LLM server (vLLM / llama.cpp / Ollama, chuẩn OpenAI /v1/chat/completions)
                                                                                                  │
                    check() dùng luật của LanguagePack[lang]  ──► đạt: câu LLM │ trượt: khuôn đã điền (cùng ngôn ngữ)
                                                                                                  │
                    LanguagePack[lang].spoken_text()  ──►  Local TTS[lang]  ──►  clip  ──►  mux video
```

Hai ý chính:

1. **LLM local qua server chuẩn OpenAI.** vLLM, llama.cpp server và Ollama đều mở `/v1/chat/completions`, giống hệt OpenAI. Vậy `api/openai_client.OpenAIChat` dùng lại được gần như nguyên: chỉ đổi `url` sang `http://127.0.0.1:8000/v1/chat/completions` và bỏ khoá. Không phải viết lại vòng retry / check.
2. **Mọi thứ phụ thuộc ngôn ngữ gom vào một "language pack"** mỗi ngôn ngữ một file, cùng một bộ khoá:

```
no_flow_local/lang/__init__.py   get_pack("en" | "vi")
no_flow_local/lang/en.py         lấy lại phần tiếng Anh hiện có bằng import (script_v2.TEMPLATES, no_flow_v2.BANNED…),
                                 không sửa file gốc, không đổi hành vi
no_flow_local/lang/vi.py         bản tiếng Việt
```

Mỗi pack có: `TEMPLATES` (cùng mã A1…G4, B2, FILL…, cùng tên biến `{…}`), `num_word`, `ordinal`, `form_words`, `minute_text`, `score_text`, `stage_name`, `team_alias`, `SYSTEM_PROMPT`, `LIVE_RULES`, `BANNED`, `LIVE_WORDS`, `LAST_MEETING`, `CAPITAL_OK`, `ALLOWED_LOANWORDS`, `count_units`, `units_per_second`, `spoken_text`, `leak_patterns`, `is_language(text)`.

Bước đầu tiên luôn là: **làm `no_flow_local/lang/en.py` rồi chạy script mới trên Brazil–Norway, kết quả phải giống hệt `commentary/no_flow_v2.py`** (cùng seed, `--llm template`). Có vậy mới chắc phần tách không làm hỏng gì.

Chỗ nào code cũ "cứng" tiếng Anh bên trong một hàm (ví dụ `MatchContext` gọi `num_word`, `form_words`), đừng sửa file gốc: **chép hàm đó sang `no_flow_local/`** rồi sửa bản chép, hoặc tạo lớp con. Ghi rõ trong đầu file bản chép là chép từ file nào, phiên bản nào, để sau này dễ gộp lại.

**Nối với pipeline cũ mà không sửa nó:** `pipeline/test_pipeline_fill.py` dùng lại pool NO có sẵn ở `<out>/no/<match>/commentary_timeline.json` (khi không có `--overwrite`). Vậy script mới chỉ cần ghi pool **cùng định dạng** vào đúng chỗ đó (trong một thư mục `--out` riêng của hướng local), rồi chạy `test_pipeline_fill` như cũ là có YES + NO local. Phần giọng tiếng Việt thì cần engine TTS mới: viết trong `no_flow_local/` và dùng lại các hàm của `voice/tts_v2.py` (`time_stretch`, `mux`, `save_wav`…) bằng import.

---

## 2. Các case xử lý

Mỗi case: tình huống → cách xử lý → cách kiểm tra. Mã case dùng để ghi vào CHANGELOG / test.

### 2.A. Cấu hình và khởi động

| Mã | Tình huống | Xử lý | Kiểm tra |
|---|---|---|---|
| A1 | Chọn ngôn ngữ | Tham số `--language` nhận mã ISO (`en`, `vi`), không nhận chữ tự do như "English". Giữ tương thích: "English" → `en`. Mã lạ → dừng ngay, in danh sách mã có pack | `--language fr` khi chưa có pack → báo lỗi, không chạy |
| A2 | Chọn LLM | Script mới nhận `--llm local` (và vẫn nhận `openrouter`, `template` để so sánh), kèm `--llm_url` (mặc định `http://127.0.0.1:8000/v1`) và `--local_model` (tên model server đang phục vụ). Giữ các lựa chọn API cũ để so sánh | Chạy `--llm local` và `--llm openrouter` trên cùng trận, so bảng ở mục 2.J |
| A3 | Server LLM chưa bật / sai cổng | Trước vòng lặp: gọi `GET /v1/models`, kiểm tra `--local_model` có trong danh sách. Không có → **dừng ngay**, không âm thầm dùng khuôn câu cho cả trận | Tắt server rồi chạy → lỗi rõ ràng ở giây đầu |
| A4 | Chọn TTS | Script giọng mới `no_flow_local/tts_local.py` nhận `--engine` local theo ngôn ngữ (ví dụ `kokoro` cho en, một engine vi). Engine không hỗ trợ ngôn ngữ đã chọn → dừng ngay (ví dụ `--engine kokoro --language vi`) | Thử tổ hợp sai → lỗi trước khi tạo clip nào |
| A5 | Một trận chỉ một ngôn ngữ | `language` ghi vào `commentary_timeline.json` và `audio_timeline.json`. `tts_local.py` đọc timeline có `language` khác `--language` → dừng | Đọc timeline `vi` bằng lệnh `--language en` → lỗi |
| A6 | Không còn khoá API | `--llm local` và TTS local không được đọc `OPENROUTER_API_KEY` / `OPENAI_API_KEY`; script chạy RunPod của hướng local là file riêng `no_flow_local/runpod_local.sh` (không sửa `scripts/runpod_fill_run.sh`) và không đòi khoá nào | Chạy với môi trường không có khoá nào → vẫn chạy hết |

### 2.B. LLM local

| Mã | Tình huống | Xử lý | Kiểm tra |
|---|---|---|---|
| B1 | Chọn model | Cần model instruct ~7–9B viết tốt cả Anh lẫn Việt. Ứng viên để đo (không chốt trước khi đo): họ Qwen (Qwen2.5-7B-Instruct, Qwen3-8B), Llama-3.1-8B-Instruct, SeaLLMs / Vistral cho tiếng Việt. Chọn theo bảng đo ở 2.J, không theo cảm tính | Mỗi ứng viên chạy cùng 1 hiệp Brazil–Norway, ghi tỉ lệ câu LLM đạt check, lý do bị loại, thời gian |
| B2 | Chung GPU với SoccerNarrate-7B | Luồng NO live chỉ dùng dữ liệu trước trận (`--live --no_events --continuous`), nên **pool câu NO tạo xong trước giờ bóng lăn**, không cần chạy cùng lúc YES. Thứ tự: bật LLM → tạo pool → tắt LLM → chạy YES → TTS. Nếu muốn chạy song song trên L40S 48 GB: vLLM `--gpu-memory-utilization 0.35` và `--max-model-len 4096` | `nvidia-smi` trong lúc chạy; không OOM |
| B3 | GPU nhỏ / chỉ CPU | Model lượng tử (AWQ / GPTQ cho vLLM, GGUF Q4_K_M cho llama.cpp). CPU chạy được nhưng chậm: ~1500 câu một trận có thể mất hàng giờ, chỉ để thử | Ghi thời gian / câu vào `report.json` |
| B4 | Model "suy nghĩ" (thẻ `<think>`) | Tắt chế độ suy nghĩ khi gọi (Qwen3: `chat_template_kwargs: {"enable_thinking": false}`), và `clean_answer` vẫn xoá `<think>…</think>` nếu lọt ra | Câu trả lời có `<think>` → được xoá, không bị đọc thành giọng |
| B5 | Model trả thêm lời dẫn | "Here's the line:", "Câu bình luận:", ngoặc kép, ghi chú "(Translation: …)", nhiều phương án đánh số. `clean_answer` xoá tiền tố theo pack; còn ghi chú trong ngoặc hoặc nhiều dòng → loại, hỏi lại | Bộ câu trả lời giả có các mẫu trên |
| B6 | Lẫn chữ của ngôn ngữ khác | Model đa ngôn ngữ đôi khi chèn chữ Hán / chữ Nga / câu tiếng Anh. Loại câu có ký tự ngoài bảng chữ của ngôn ngữ (vi: Latin + dấu tiếng Việt; en: Latin), trừ tên riêng có trong tin nhắn | "Brazil 对 Na Uy" → loại |
| B7 | Tốc độ | Vòng lặp hiện tại tuần tự vì `ALREADY SAID` phụ thuộc câu trước. vLLM 7B trên L40S ~0.3–0.6 s / câu ngắn: 1500 câu ≈ 10–15 phút, chấp nhận được. Nếu cần nhanh hơn: chia trận thành 2–4 đoạn chạy song song, mỗi đoạn một `said` riêng, rồi lọc câu trùng ở chỗ nối | So thời gian tuần tự / song song, số câu trùng |
| B8 | Server chết giữa chừng / timeout | `OpenAIChat` đã retry lỗi mạng và 5xx. Thêm: ghi pool dần ra file (mỗi N câu) và `--resume` bỏ qua câu đã có. Không còn khái niệm "hết quota" (402) với local, nhưng giữ `--min_llm_share` để không âm thầm rơi về khuôn câu | Kill server ở giữa → chạy lại với `--resume`, pool đủ và không trùng |
| B9 | Tái lập kết quả (cho paper) | `temperature` cố định, gửi `seed` trong request (vLLM nhận), ghi tên model + revision + bản lượng tử vào timeline | Chạy 2 lần cùng seed → cùng câu |
| B10 | Prompt dài vượt context | Tin nhắn mỗi lượt ngắn, nhưng `ALREADY SAID` (`--history`) + fact dài có thể vượt `--max-model-len` của server nhỏ. Cắt `ALREADY SAID` trước, không cắt FACT | Fact dài nhất của Newcastle–Chelsea vẫn gửi được |

### 2.C. Khuôn câu và dữ liệu theo ngôn ngữ

| Mã | Tình huống | Xử lý | Kiểm tra |
|---|---|---|---|
| C1 | Câu dự phòng phải cùng ngôn ngữ | Khi LLM trượt, code dùng khuôn đã điền. Khuôn tiếng Anh trong bình luận tiếng Việt = trộn ngôn ngữ. Vì vậy **mỗi pack phải có đủ bộ khuôn**, không dịch lúc chạy | Test: mọi mã trong `en.TEMPLATES` đều có trong `vi.TEMPLATES`, cùng điều kiện, cùng tên biến |
| C2 | Biến thiếu → bỏ khuôn | Giữ nguyên quy tắc `fill()`: biến trống thì bỏ khuôn đó, chọn biến thể khác. Pack vi phải có biến thể không cần `{city}`, không cần HLV… như bản en | Trận thiếu `city` → vẫn có câu chào |
| C3 | Số viết bằng chữ | `num_word`, `ordinal_word`, `ordinal` theo pack. vi: 1 một, 10 mười, 15 mười lăm, 21 hai mươi mốt, 24 hai mươi tư, 25 hai mươi lăm, 105 một trăm linh năm, 2026 hai nghìn không trăm hai mươi sáu; thứ tự: thứ nhất, thứ hai, thứ tư (không "thứ bốn") | Bảng test 0–120 và vài năm |
| C4 | Phút, tỉ số, sơ đồ | Hàm theo pack: en "79'", "1-0"; vi "phút 79", "phút 90+4", "1-0" (đọc "một - không" ở bước TTS); sơ đồ "4-3-3" giữ chữ số | `minute_text(2, 4)`, `score_text(1, 0)` mỗi ngôn ngữ |
| C5 | Phong độ | `form_words`: en "W D L"; vi "thắng, hoà, thua". `result_text` (câu kết quả trận trước) theo pack | Câu phong độ Norway ở vi |
| C6 | Dấu phân cách nghìn, ngày tháng | en "14,182", "September 2015"; vi "14.182", "tháng 9 năm 2015". `numbers_ok` phải bỏ cả "," lẫn "." giữa chữ số trước khi so | Khán giả 80.663 qua được check ở vi |
| C7 | Tên đội tuyển và giải đấu | Không dịch tên CLB và tên người. Đội tuyển, giải, vòng thì dịch theo bảng `team_alias` / `stage_name` của pack: Norway → Na Uy, Spain → Tây Ban Nha, Germany → Đức; Round of 16 → vòng 1/8, quarter-finals → tứ kết, semi-finals → bán kết, Final → chung kết; Premier League → Ngoại hạng Anh. Không có trong bảng → giữ nguyên tiếng Anh | "Brazil 1-2 Na Uy", "Newcastle Utd" giữ nguyên |
| C8 | Fact Wikipedia là câu tiếng Anh | Fact trong `prekickoff/` là nguyên câu tiếng Anh. Ở `--language vi`, FACT gửi cho LLM vẫn là câu tiếng Anh, LLM vừa dịch vừa nói lại. **Không có khuôn vi để dự phòng** → LLM trượt thì **bỏ câu đó** (đánh dấu `dropped_no_template`), lịch tự lấy câu FILL khác. Không bao giờ đọc câu fact tiếng Anh trong bình luận tiếng Việt | Đếm số fact bị bỏ ở vi; không có câu `source=fact_en` nào trong timeline vi |
| C9 | Đại từ theo giới tính | en he/she (đã có). vi: "anh ấy" / "cô ấy", hoặc tránh đại từ, gọi tên. Dù chỉ test trận nam, giữ biến `pronoun` trong pack | Khuôn `B1 Second yellow` ở vi |
| C10 | Từ mượn được phép | Bình luận tiếng Việt hay giữ "VAR", "penalty", "hat-trick", "World Cup". Pack có `ALLOWED_LOANWORDS`; các từ này không bị coi là "sai ngôn ngữ" hay "tên lạ" | "Trọng tài xem lại VAR" qua được check |

### 2.D. Kiểm tra câu LLM theo ngôn ngữ (`check`)

| Mã | Tình huống | Xử lý | Kiểm tra |
|---|---|---|---|
| D1 | Câu sai ngôn ngữ | Thêm bước đầu tiên của `check`: `pack.is_language(answer)`. vi: sau khi bỏ tên riêng có trong tin nhắn và từ mượn, ≥ 60% âm tiết là tiếng Việt (có dấu tiếng Việt hoặc thuộc danh sách từ thường gặp không dấu: "và", "của", "đội", "trận", "phút"…). en: không có ký tự dấu tiếng Việt ngoài tên riêng | LLM trả câu tiếng Anh ở chế độ vi → `wrong language` |
| D2 | Đếm độ dài | `split()` đếm từ tiếng Anh; tiếng Việt mỗi âm tiết cách nhau dấu cách nên `split()` ra **âm tiết**. Giới hạn "30 từ / 45 từ" phải đổi theo pack (vi ví dụ 45 / 65 âm tiết) và đi cùng `units_per_second` (C-mục 2.F) | Câu vi 50 âm tiết, phase background → `too long` |
| D3 | Số trong câu trả lời | `numbers_ok` chỉ bắt chữ số. LLM tiếng Việt có thể viết "hai bàn", "năm trận". Trước khi so: đổi số viết bằng chữ của pack về chữ số (cả câu trả lời lẫn tin nhắn), rồi mới so | "thắng bốn trong năm trận" khi fact là "4 of their last five" → đạt; "thắng sáu trận" → loại |
| D4 | Từ cấm | `BANNED` theo pack. vi gồm: buổi sáng/chiều/tối, đêm nay, thời tiết, trời mưa, trẻ, kỳ cựu, xứng đáng, xuất sắc, tuyệt vời, tệ, huyền thoại, then chốt, ngôi sao, đẳng cấp… Regex trên chữ đã chuẩn hoá (D7) | Bộ câu chứa từng từ cấm |
| D5 | "Trận gặp nhau gần nhất" | `LAST_MEETING` theo pack. vi: "lần gặp nhau gần nhất", "lần đối đầu trước", "trận gần nhất giữa hai đội" | Câu vi có cụm này khi fact không có → loại |
| D6 | Tên lạ | Bộ kiểm tra hiện bắt chữ viết hoa sau chữ đầu câu. Ở vi, "Na Uy", "Tây Ban Nha", "Ngoại hạng Anh" viết hoa nhưng không có trong FACT tiếng Anh → bị loại oan. Xử lý: đưa **cả tên gốc lẫn tên dịch** (C7) vào dòng `MATCH` của tin nhắn và vào tập `known`; thêm `CAPITAL_OK` của pack | "Na Uy" qua, "Real Madrid" (không có trong trận) bị loại |
| D7 | Dấu tiếng Việt nhiều kiểu | Cùng chữ có thể là NFC hay NFD, "hoà" hay "hòa", "thuỷ" hay "thủy". Chuẩn hoá NFC + một kiểu đặt dấu trước mọi regex và so sánh. Không dùng `plain()` (bỏ dấu) cho từ tiếng Việt thường, vì "bàn" / "bán" / "bạn" thành một | Regex "hoà" bắt được cả "hòa" |
| D8 | Từ về diễn biến khi live | `LIVE_WORDS` theo pack. vi: dẫn trước, bị dẫn, vượt lên, gỡ hoà, san bằng, cân bằng, hoà, ghi bàn, lập công, mở tỉ số, chưa có bàn, không bàn thắng, đang thắng, đang thua… Lưu ý "hoà" còn trong "hoà nhạc" hiếm gặp, chấp nhận | Ở `--live`, câu "Na Uy đang dẫn trước" → loại |
| D9 | Hỏi lại khi quá dài | Giữ cơ chế `--retries`; câu nhắc rút ngắn ("Say it in at most n words") phải theo pack ("Nói lại, tối đa n âm tiết") | Log `n_retry` ở vi |

### 2.E. Chuẩn hoá chữ để đọc và TTS local

| Mã | Tình huống | Xử lý | Kiểm tra |
|---|---|---|---|
| E1 | `spoken_text` theo ngôn ngữ | Chuyển hàm hiện có sang `en.spoken_text`. vi: "phút 90+4" → "phút chín mươi, bù giờ bốn"; "2-1" → "hai - một"; "1-0" → "một - không"; "14.182" → chữ; "Utd" → "United"; chữ in hoa hết ("BRIGHT") → viết thường hoá như bản en; ngoặc → dấu phẩy | Bảng câu mẫu vào → câu đọc ra |
| E2 | TTS local tiếng Anh | Kokoro-82M đã có trong `tts_v2.py` (`--engine kokoro`). Đây là đường local cho `en`, không phải viết mới | Clip en Brazil–Norway bằng Kokoro |
| E3 | TTS local tiếng Việt | Kokoro không có tiếng Việt. Ứng viên để đo: viXTTS (XTTS-v2 tinh chỉnh tiếng Việt, nhân bản giọng từ file mẫu), F5-TTS bản tiếng Việt, VieNeu-TTS, Piper `vi_VN` (nhanh, chạy CPU, giọng đơn điệu), `facebook/mms-tts-vie` (dễ chạy, chất lượng thấp). Viết một lớp `speech(text, voice, speed) -> (pcm_bytes, rate)` giống `Kokoro.speech` để `tts_v2` không phải đổi gì khác | Nghe 20 câu mẫu (chào, bàn thắng, câu FILL có tên nước ngoài), chấm thủ công |
| E4 | Tên nước ngoài đọc sai | TTS tiếng Việt đọc "Haaland", "Ødegaard", "Solbakken" theo âm tiếng Việt. Pack có `pronunciation` (từ điển tên → cách đọc, ví dụ "Haaland" → "Ha-lan"), chỉ áp ở bước TTS, không đổi chữ trong timeline. Bắt đầu với tên của 2 trận test, bổ sung dần | Nghe lại các tên có trong từ điển |
| E5 | Cảm xúc (bàn thắng / bình thường) | Engine API nhận `instructions`; TTS local thường không. Thay bằng: giọng mẫu khác nhau (engine nhân bản giọng: một file mẫu hào hứng cho bàn thắng, một file mẫu bình tĩnh cho câu nền) hoặc tăng `speed` / âm lượng cho bàn thắng. Khoá cache clip phải gồm engine + model + giọng mẫu + ngôn ngữ | Clip bàn thắng và clip câu nền nghe khác nhau |
| E6 | Tần số mẫu khác 24 kHz | `tts_v2` giả định `RATE = 24000`. Engine trả 16 kHz / 22.05 kHz / 44.1 kHz → resample về 24 kHz trong lớp engine | Ghép hiệp không bị nhanh / chậm giọng |
| E7 | Câu dài làm TTS lỗi | Nhiều model TTS hỏng với câu dài (lặp, ngắt, ảo âm). Chia theo câu (`.!?`), đọc từng câu, nối lại có khoảng nghỉ ngắn | Câu chào 45 từ đọc trọn |
| E8 | TTS lỗi một câu | Retry 1–2 lần; vẫn lỗi → bỏ clip đó (khoảng lặng sẽ được `fill_gaps` lấp), ghi vào báo cáo. Không bao giờ đổi sang engine ngôn ngữ khác | Ép lỗi một câu → video vẫn ra, báo cáo ghi 1 câu bỏ |
| E9 | Clip quá dài so với chỗ trống | Giữ `time_stretch` hiện có (tăng tốc nhẹ). Tốc độ tối đa theo pack (tiếng Việt tăng tốc nhiều nghe rất "méo" dấu thanh, nên giới hạn thấp hơn, ví dụ 1.15) | Đếm số clip phải tăng tốc và mức tăng |

### 2.F. Lịch và độ dài theo thời gian

| Mã | Tình huống | Xử lý | Kiểm tra |
|---|---|---|---|
| F1 | Tốc độ nói khác nhau | `WORDS_PER_SECOND = 2.6` là của tiếng Anh. Mỗi pack có `units_per_second` (vi tính theo âm tiết, khởi đầu khoảng 4–5 âm tiết/s, **phải đo lại** trên engine TTS đã chọn: đọc 50 câu, chia tổng âm tiết cho tổng giây). Đơn vị đếm (từ / âm tiết) do `pack.count_units` quyết định, dùng chung cho `max_words`, `speech_len`, `check` | Sau khi đo: tỉ lệ clip vượt slot ở vi ≈ ở en |
| F2 | Câu bắt buộc dài hơn ở ngôn ngữ khác | Câu chào / hết trận tiếng Việt thường dài hơn. Nếu không vừa slot: giữ thứ tự A1 → A2 → A3, cho lùi câu sau (quy tắc lịch hiện có), không cắt câu giữa chừng | Không câu bắt buộc nào bị bỏ ở vi |
| F3 | Câu FILL sinh theo khoảng lặng | `fill_continuous` ước độ dài bằng `speech_len`: dùng `pack` (F1) để không chọn câu quá dài cho khoảng lặng | Số câu NO bị cắt (đã có trong `compare_versions`) ở vi không cao hơn en |

### 2.G. Tương tác với luồng YES (SoccerNarrate ra tiếng Anh)

Luồng NO đổi ngôn ngữ mà YES vẫn nói tiếng Anh thì video sẽ trộn hai thứ tiếng. Phải quyết định cho YES:

| Mã | Tình huống | Xử lý | Kiểm tra |
|---|---|---|---|
| G1 | Câu sự kiện của YES (bàn thắng, thẻ, phạt góc…) | `yes_flow/event_lines.py` sinh câu từ khuôn, nên làm khuôn theo pack giống mục C (cần thêm khuôn vi cho mọi loại sự kiện). Câu không tên (`neutral_caption`: "the player", "the team") cũng theo pack ("cầu thủ", "đội bóng") | Mọi loại sự kiện trong `event_lines` có khuôn vi |
| G2 | Câu nền của SoccerNarrate (KEEP) | Hai lựa chọn: **(a)** ở ngôn ngữ ≠ en, bỏ hết câu nền của SoccerNarrate, để NO nói thay (giống `pipeline/test_pipeline.py` v8.30); **(b)** dịch câu KEEP bằng LLM local, rồi chạy check D1–D7 (tên, số phải giữ nguyên). Đề xuất làm (a) trước vì đơn giản và không thêm lỗi dịch; (b) sau, nếu thiếu câu | Ở vi, `background_live.csv` không có câu tiếng Anh nào được đọc |
| G3 | `fill_check` chạy trên tiếng Anh | Kiểm tra KEEP / REPLACE của `pipeline/fill_check.py` luôn chạy trên câu gốc tiếng Anh, **trước** khi dịch (nếu chọn G2b) | Kết quả KEEP / REPLACE giống bản en |
| G4 | Một giọng cho cả hai luồng | Cùng ngôn ngữ → cùng engine TTS local; giọng YES và NO có thể khác nhau (`VOICE_YES`, `VOICE_NO`) nhưng cùng pack chuẩn hoá chữ | Không clip nào đọc bằng engine của ngôn ngữ khác |

### 2.H. Live và chống lộ kết quả

| Mã | Tình huống | Xử lý | Kiểm tra |
|---|---|---|---|
| H1 | `LIVE_RULES` theo ngôn ngữ | Prompt live viết lại trong pack (có thể giữ prompt tiếng Anh và chỉ đổi dòng ngôn ngữ, nhưng model 7B tuân luật tốt hơn khi luật và câu cần viết cùng ngôn ngữ: đo cả hai) | So tỉ lệ câu bị loại vì `live word` giữa hai cách |
| H2 | `leak_check` | Regex người ghi bàn / vào sân / thẻ theo pack. vi: "ghi bàn", "lập công", "đưa bóng vào lưới", "từ chấm phạt đền", "vào sân thay", "rời sân", "thẻ vàng", "thẻ đỏ", "nhận thẻ". Số khán giả: chữ số sau khi bỏ "." và "," | Chèn tay câu "Haaland ghi bàn" vào timeline vi → leak_check bắt được |
| H3 | Fact "đã ghi X bàn tại World Cup này" | Như bản en (v8.42): câu về bàn thắng **trước trận** không phải lộ kết quả. Pack vi thêm ngoại lệ tương ứng ("trước đó", "tính đến nay", "tại World Cup này") | Fact phong độ ghi bàn trước trận không bị báo lộ |

### 2.I. Cache, đầu ra, tái lập

| Mã | Tình huống | Xử lý | Kiểm tra |
|---|---|---|---|
| I1 | Pool NO theo ngôn ngữ | Đường dẫn pool gồm ngôn ngữ: `no/<match>/<lang>/commentary_timeline.json`. Hướng local luôn dùng một `--out` riêng (ví dụ `outputs/no_flow_local/<lang>/`), nên không ghi đè pool của các hướng khác; script mới kiểm tra `language` của pool trước khi dùng lại | Chạy en rồi vi rồi en → lần en thứ hai dùng lại pool cũ |
| I2 | Cache clip giọng | Clip của hướng local nằm trong thư mục riêng. Khoá cache (như `clip_path` của `tts_v2`) gồm giọng, style, câu chữ. Thêm engine, model, ngôn ngữ, phiên bản `spoken_text` / từ điển phát âm (E4), để sửa cách đọc thì clip cũ không bị dùng lại | Sửa từ điển "Haaland" → chỉ clip có "Haaland" được làm lại |
| I3 | Ghi thông tin để tái lập | Timeline ghi `language`, `llm_backend=local`, tên model, revision, lượng tử, `seed`, `temperature`, engine TTS + model + giọng | `report.json` đủ thông tin để chạy lại |
| I4 | Lưu dữ liệu khi chạy trên VM thuê | Pool và clip được ghi dần ra đĩa và đồng bộ về máy (VM GPU có thể bị xoá khi hết tiền) | Tắt VM giữa chừng → phần đã làm còn trên PC |

### 2.J. Đánh giá

| Mã | Tình huống | Xử lý | Kiểm tra |
|---|---|---|---|
| J1 | So local và API (cùng tiếng Anh) | Trên Brazil–Norway (trận chính) và Newcastle–Chelsea (trận có nhãn): tỉ lệ câu LLM đạt check, lý do loại, `eval_sn_match` (WRONG / UNSUPPORTED), số câu lặp, thời gian chạy, chi phí (= 0) | Bảng so `openrouter gpt-4o-mini` vs từng model local |
| J2 | Chấm câu NO tiếng Việt | `eval_sn_match` so tên, số với fact nguồn. Không sửa file đó: viết `no_flow_local/eval_local.py` thêm chuẩn hoá của pack (số bằng chữ → chữ số D3, tên dịch → tên gốc C7, NFC D7) trước khi so. Giữ trường `fact` (nguồn) trong timeline để chấm | Câu vi "Na Uy thắng 4 trong 5 trận gần nhất" khớp fact tiếng Anh → SOURCED |
| J3 | Độ tự nhiên | Máy không chấm được. Một người nói tiếng Việt nghe 5 phút mỗi hiệp, ghi câu dịch ngượng / sai thuật ngữ bóng đá → bổ sung vào khuôn, `team_alias`, từ điển phát âm | Danh sách lỗi theo từng lần nghe |
| J4 | Chỉ test trận nam | Theo quy ước của dự án: Brazil–Norway, Newcastle–Chelsea; không dùng trận WSL Chelsea–Man City | — |

---

## 3. Thứ tự làm đề xuất

| Bước | Việc | Xong khi |
|---|---|---|
| 1 | `no_flow_local/lang/en.py` (import khuôn, số, check, prompt, `spoken_text` từ code cũ) + script chạy mới `no_flow_local/run_no.py --language en` | Brazil–Norway `--llm template --seed 0`: timeline giống hệt `commentary/no_flow_v2.py` v8.50 |
| 2 | `--llm local` (A2, A3, B4–B9) với server vLLM, vẫn tiếng Anh | Bảng J1: model local có tỉ lệ đạt check và WRONG / UNSUPPORTED gần gpt-4o-mini |
| 3 | `lang/vi.py`: khuôn đủ mã (C1–C10), `--llm template --language vi` | Đọc được timeline vi hoàn chỉnh không cần LLM |
| 4 | Check tiếng Việt (D1–D9, H1–H3) + LLM local viết câu vi | Không câu tiếng Anh / chữ Hán nào lọt; `leak_check` vi = 0 |
| 5 | TTS local vi (E1, E3–E9), đo `units_per_second` (F1) | Nghe được cả trận, tỉ lệ clip vượt slot tương đương en |
| 6 | Luồng YES theo ngôn ngữ (G1, G2a) | Video vi không còn câu tiếng Anh |
| 7 | Chấm vi (J2, J3) | `eval_sn_match` chạy được với timeline vi |

Mỗi bước là một phiên bản mới (tăng vX.Y, ghi CHANGELOG, đổi tên notebook), test trên máy trước rồi mới chạy Colab / RunPod. Bước 6 (luồng YES theo ngôn ngữ) cũng làm trong `no_flow_local/`: chép `yes_flow/event_lines.py` sang rồi thêm khuôn vi, không sửa bản gốc.

---

## 4. Bộ test tối thiểu (chạy trên PC, không cần GPU)

1. **Pack đủ khoá:** mọi pack có cùng tập mã khuôn, cùng tên biến trong từng khuôn, đủ các hàm ở mục 1.
2. **Số:** `vi.num_word` 0–120 + các năm 1877, 2015, 2026; `vi.ordinal_word` 1–10.
3. **Check:** một file các cặp (tin nhắn, câu trả lời, kết quả mong đợi) cho mỗi ngôn ngữ, gồm: câu đúng; sai ngôn ngữ; chữ Hán; thêm số; số viết bằng chữ đúng / sai; tên lạ; tên dịch ("Na Uy"); từ cấm; từ live; quá dài; có `<think>`; có lời dẫn "Here's the line".
4. **spoken_text:** bảng câu vào → câu đọc ra cho mỗi ngôn ngữ.
5. **Khuôn đủ cho 2 trận test:** render mọi mã khuôn cho Brazil–Norway và Newcastle–Chelsea ở en và vi, không câu nào còn `{…}` hoặc trống.
6. **LLM giả:** một server giả trả câu cố định (hoặc lớp `FakeChat`), chạy cả `no_flow_v2` ở vi để kiểm tra luồng xử lý mà không cần GPU.

---

## 5. Cần chốt trước khi code

1. **Model LLM local**: đo 2–3 ứng viên ở bước 2 rồi chọn; có cần chạy được trên GPU nhỏ hơn L40S không (quyết định có phải lượng tử)?
2. **Engine TTS tiếng Việt**: chọn sau khi nghe thử (E3). Có muốn nhân bản giọng một bình luận viên cụ thể không? Nếu có, cần file giọng mẫu được phép dùng.
3. **Tên đội tuyển**: dịch sang tiếng Việt (Na Uy, Tây Ban Nha) như truyền hình VN, hay giữ nguyên tiếng Anh?
4. **Câu nền của SoccerNarrate khi bình luận tiếng Việt**: bỏ (G2a, đề xuất) hay dịch (G2b)?
5. **Phạm vi paper**: đa ngôn ngữ có vào paper (hạn 24/12) không, hay chỉ là việc của pipeline test sau hạn? Nếu không vào paper, nên làm bước 1–2 (local, tiếng Anh) trước.
