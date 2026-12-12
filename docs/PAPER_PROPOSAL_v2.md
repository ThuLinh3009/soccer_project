# Đề xuất bài báo hội thảo (bản 2): Bình luận bóng đá trực tiếp có giọng nói, biết đội hình và biết lúc nào được chen ngang

> Bản nháp 2, ngày 2026-12-04. Bản 1 ([PAPER_PROPOSAL.md](PAPER_PROPOSAL.md)) vẫn giữ nguyên để đối chiếu.
> Hệ thống nền: repo `soccernet-caption-deltalab` v8.6. Luồng NO chế độ trực tiếp đã chạy được; luồng YES chuyển sang **SoccerNarrate-7B** (NeurIPS 2026).
> Các dòng có dấu ⚠️ cần kiểm tra lại trước khi viết bài: số liệu, công trình liên quan, giấy phép, hạn nộp.

**Tên tạm:** *Know the Squad, Know When to Speak: Roster-Grounded Streaming Football Commentary with Leak-Free Background Talk and Priority-Aware Speech Scheduling*

**Mục lục**
0. Thay đổi so với bản 1
1. Tóm tắt
2. Bối cảnh và vấn đề
3. Câu hỏi nghiên cứu
4. Đóng góp
5. Công trình liên quan và vị trí của bài
6. Dữ liệu và tiền xử lý
7. Phương pháp
8. Pipeline thực hiện
9. Cách đánh giá
10. Kết quả sơ bộ đã có
11. Hạn chế và rủi ro
12. Kế hoạch thời gian và nơi nộp
13. Checklist trước khi nộp

---

## 0. Thay đổi so với bản 1

| Phần | Bản 1 | Bản 2 |
|---|---|---|
| **Luồng YES** | DeLTA (QFormer + GPT-2) trên đặc trưng Baidu 8576 chiều, 1 khung/giây, spotting rồi caption | **SoccerNarrate-7B**: video-LLM theo luồng, đọc thẳng video 720p ở 2 khung/giây, nói theo từng giây, không nhìn tương lai. Dùng checkpoint công bố, không train lại |
| **Đầu vào video** | npy (TimeSformer → phép ép 768 → 8576) | Video 720p gốc, không cần npy |
| **RQ1–RQ3 cũ** | Phân tích số giây tương lai f, chính sách cam kết, Call-then-Elaborate | **Bỏ phân tích f**: SoccerNarrate đã chạy nhân quả. **Thay bằng 2 cải tiến:** neo tên vào đội hình (7.3) và bộ xếp lịch theo mức ưu tiên (7.6). Ý "câu gọi đọc sẵn" của Call-then-Elaborate được giữ, chỉ dùng cho sự kiện P1 (7.6.4) |
| **Luồng NO** | Kịch bản 2.0 + LLM + `check()`, chế độ trực tiếp | Giữ nguyên. Thêm: chạy theo từng giây (không nhìn trước lúc YES sẽ nói), đọc trạng thái trận từ chữ của SoccerNarrate, adapter metadata SoccerNet |
| **Benchmark chính** | 471 trận SoccerNet-Caption, thước đo Recall@δ, LA-METEOR | **45 trận test của SoccerNarrate-Eval**, dùng đúng thước đo của họ. Thêm thước đo tên cầu thủ, độ trễ âm thanh, thước đo cho bộ xếp lịch |
| **Đánh giá NO, người chấm** | 3 lớp, S1–S4 | Giữ nguyên; S1 nay là SoccerNarrate gốc |

---

## 1. Tóm tắt

Các hệ thống bình luận bóng đá bằng video-LLM theo luồng, mới nhất là SoccerNarrate (NeurIPS 2026), đã nói được theo từng giây mà không nhìn tương lai, và nhắc sự kiện khá đúng lúc. Tuy vậy, để thành một **buổi phát sóng có giọng nói**, vẫn còn ba khoảng trống:

1. **Tên cầu thủ.** Model không được biết đội hình của trận. Tên nó nói ra là đoán, nhất là với các trận ngoài dữ liệu train. Bài gốc chỉ làm sạch tên trong dữ liệu train, không đo tên trong lời model sinh ra.
2. **Khoảng lặng và thông tin bên lề.** Model im lặng (" ...") ở rất nhiều giây. Bình luận viên thật dùng các khoảng đó để kể đội hình, phong độ, đối đầu. Nhưng nếu thêm thông tin vào, rất dễ **lộ kết quả** hoặc **nói sai trạng thái trận**.
3. **Từ chữ sang giọng nói.** Khi hai luồng cùng nói trên một kênh âm thanh thì có **chen ngang**: bàn thắng xảy ra lúc đang kể đội hình. Hơn nữa, độ trễ mà khán giả cảm nhận là độ trễ **âm thanh**, không phải độ trễ sinh chữ.

Bài đề xuất một hệ thống bình luận có giọng nói gồm bốn phần:

- **(i) Neo tên cầu thủ vào đội hình công bố trước trận** cho SoccerNarrate. Không cần train lại: đội hình được đưa vào phần ngữ cảnh không bị bỏ khỏi KV cache, và tên được kiểm tra khi sinh.
- **(ii) Luồng NO không lộ tương lai:** LLM chỉ diễn đạt lại dữ kiện có trước giờ bóng lăn; trạng thái trận chỉ cập nhật từ những gì luồng YES đã nói.
- **(iii) Bộ xếp lịch giọng nói theo mức ưu tiên sự kiện:** bàn thắng được cắt ngang ngay, bóng ra biên thì chờ hoặc bỏ.
- **(iv) Giao thức đánh giá:** thước đo tên cầu thủ, độ trễ đến âm thanh, đánh giá luồng NO không cần câu đáp án, và người nghe chấm.

---

## 2. Bối cảnh và vấn đề

### 2.1 Hệ thống hiện có (v8.6)

| Thành phần | Vai trò | Code / nguồn |
|---|---|---|
| **Luồng YES** | SoccerNarrate-7B: mỗi giây nhận 2 khung hình 720p + lời đã nói, sinh vài từ hoặc " ..." | [MCG-NJU/SoccerNarrate](https://github.com/MCG-NJU/SoccerNarrate), checkpoint `JiaZihan1/SoccerNarrate-7B` |
| **Luồng NO** | Kịch bản câu khuôn 2.0, LLM `gpt-4o-mini` viết lại, bộ kiểm tra `check()`, chế độ trực tiếp `--live` | `commentary/script_v2.py`, `commentary/no_flow_v2.py` |
| **Thu thập metadata** | Crawl FIFA + Wikipedia, lọc thông tin sau trận | `crawler/` |
| **Giọng đọc** | `gpt-4o-mini-tts` (2 giọng) hoặc Kokoro chạy tại chỗ, ghép vào video | `voice/tts_v2.py` |
| **Đánh giá** | Score card, kiểm tra lộ thông tin, đo độ trễ | `evaluation/` |

### 2.2 Ba vấn đề cần giải

1. **Tên cầu thủ không được neo.** Prompt của SoccerNarrate khi chạy chỉ có `Time=…`, một câu lệnh ("Commentate on this match.") và lời đã nói, không có đội hình. Với trận ngoài dữ liệu train (ví dụ Brazil–Norway 2026), model chưa từng thấy cầu thủ, nên gần như chắc chắn sẽ bịa tên.
2. **Ghép hai luồng trên một kênh âm thanh.**
   - Code hiện tại xếp câu offline và không cắt ngang: câu đến sau phải chờ câu trước nói xong.
   - Theo số liệu sơ bộ, khoảng 38% số giây rơi vào lúc một câu NO đang phát, và sự kiện phải chờ p50 3,7 giây, p90 8,2 giây (mục 10.2).
   - Luồng NO hiện còn **nhìn trước** thời điểm YES sẽ nói, vì nó xếp lịch cả trận một lần, sau khi đã có toàn bộ đầu ra YES.
3. **Luồng NO chưa có cách đánh giá.** Không có câu đáp án, vì nhiều câu khác nhau đều đúng.

---

## 3. Câu hỏi nghiên cứu

| Mã | Câu hỏi | Trả lời bằng |
|---|---|---|
| **RQ1** | Neo tên vào đội hình trước trận (không train lại) giảm bịa tên và tăng tỷ lệ nêu đúng người ghi bàn / nhận thẻ được bao nhiêu, **mà không làm giảm** chỉ số sự kiện của SoccerNarrate? | Ablation R0–R4 × kiểm tên (mục 7.3, 9.1) |
| **RQ2** | Độ trễ từ lúc sự kiện xảy ra đến lúc **âm thanh** nhắc nó gồm những phần nào? Phần nào là nút thắt? | Chia độ trễ thành từng phần (mục 9.1.3) |
| **RQ3** | Bộ xếp lịch theo mức ưu tiên giảm được thời gian chờ của sự kiện quan trọng bao nhiêu, và làm vụn câu NO ít hơn bao nhiêu, so với không cắt ngang và cắt ngang mọi sự kiện? | So 3 chính sách + ablation (mục 7.6, 9.3) |
| **RQ4** | Luồng NO, chỉ dùng thông tin trước trận và trạng thái do YES phát hiện, có lấp khoảng lặng đúng sự thật, đúng thời điểm và không nói đè sự kiện không? | Đánh giá không cần đáp án, 3 lớp (mục 9.2) |
| **RQ5** | Toàn bộ hệ thống được người nghe đánh giá thế nào so với SoccerNarrate gốc và so với lời bình luận viên thật? | Người chấm (mục 9.4) |

---

## 4. Đóng góp

- **C1. Neo tên cầu thủ cho video-LLM bình luận theo luồng, không cần train:**
  - đội hình trước trận được viết thành đoạn giới thiệu và đặt trong phần ngữ cảnh không bị bỏ (attention sink);
  - kiểm tra tên ngay khi sinh, theo phát âm, với đội hình;
  - thước đo mới: tỷ lệ bịa tên, tên đúng cầu thủ đang trên sân, nêu đúng người ghi bàn / nhận thẻ.
- **C2. Luồng NO không lộ tương lai:**
  - kiến thức đóng băng tại giờ bóng lăn;
  - trạng thái trận Ŝₜ chỉ cập nhật từ chữ của luồng YES;
  - chạy theo từng giây, không biết trước lúc YES sẽ nói;
  - bộ kiểm tra chặn câu lộ thông tin và câu lỗi thời.
- **C3. Bộ xếp lịch giọng nói theo mức ưu tiên sự kiện:**
  - 4 mức P1–P4 cho 17 lớp sự kiện;
  - cắt ngang tại ranh giới cụm từ;
  - hạn sử dụng cho từng câu, khoảng im cho NO sau sự kiện lớn;
  - câu gọi đọc sẵn cho P1.
- **C4. Đo độ trễ đến âm thanh** cho bình luận theo luồng, chia thành từng phần.
- **C5. Giao thức đánh giá bình luận liên tục không cần câu đáp án**, có tính đến thời gian, kèm người nghe chấm.

**Ranh giới với SoccerNarrate:** bài này **không** đề xuất model mới. SoccerNarrate là luồng YES nền, dùng nguyên checkpoint. Phần mới nằm ở: tên cầu thủ (C1), luồng NO (C2), ghép thành giọng nói (C3, C4) và đánh giá (C5).

---

## 5. Công trình liên quan và vị trí của bài ⚠️

| Nhóm | Công trình | Khác biệt của bài này |
|---|---|---|
| **Bình luận bóng đá theo luồng** | **SoccerNarrate** (Jia et al., NeurIPS 2026, arXiv 2611.32153): SFT trên lời bình thật + MWPA (DPO theo cửa sổ 15 giây quanh sự kiện) | **Nền của bài.** Họ tập trung vào nhắc đúng sự kiện; bài này thêm tên cầu thủ, thông tin bên lề, giọng nói và chen ngang |
| Video-LLM theo luồng | StreamingVLM (mit-han-lab), VideoLLM-online (CVPR 2024), LiveCC (CVPR 2025) | Không có kiến thức trước trận, không xử lý giọng nói |
| Caption bóng đá | SoccerNet-Caption (CVPRW 2023), MatchTime (EMNLP 2024) | Chấm offline, caption đã ẩn tên |
| Lời bình luận viên thật | SoccerNet-Echoes ⚠️ | Dùng làm chuẩn ở mức phân bố |
| Neo thực thể / giải mã có ràng buộc | ⚠️ cần tra: entity linking cho ASR / sinh văn bản, constrained decoding theo danh sách tên | Áp dụng cho video-LLM chạy theo luồng, với đội hình có trước trận |
| Sinh văn bản bám dữ kiện | FactScore, G-Eval, data-to-text thể thao | Đánh giá có thời gian: đúng tại giây *t*, không chỉ đúng nói chung |
| Hội thoại song công / chen lượt nói | ⚠️ cần tra: full-duplex spoken dialogue, turn-taking | Áp dụng cho hai giọng bình luận có mức ưu tiên sự kiện |
| Giảm token hình (phụ lục) | FastV, DyCoke, ToMe ⚠️ | Chỉ dùng nếu làm phần tốc độ (mục 7.8) |

---

## 6. Dữ liệu và tiền xử lý

### 6.1 Tổng quan dữ liệu

| Thành phần | Nội dung | Dùng cho |
|---|---|---|
| **Video** | SoccerNet, mỗi hiệp một file `{1,2}_720p.mkv`, từ HuggingFace `SoccerNet/SoccerNet_raw_HQ`, nhánh `videos-720p`. Repo chính có 500 trận, khoảng 995 GB (challenge 50 trận cần quyền riêng, không dùng). Đã tải lên Google Drive | Đầu vào YES |
| **SoccerNarrate-Data** | **436 trận (872 hiệp):** 391 trận train (690 hiệp train + 92 hiệp valid), **45 trận test** (90 hiệp). SFT: 52.302 mẫu train, 6.115 mẫu test. DPO: 13.683 cặp | Benchmark YES |
| **Lời bình thật** | ASR WhisperX có mốc theo từng từ, đã làm sạch và sửa tên (pipeline 3 block của SoccerNarrate) | Chuẩn của YES; S4 khi người chấm; phân bố nhịp nói |
| **Labels-v2.json** | 17 lớp sự kiện với giờ chính xác ~1 giây | Giờ chuẩn khi đo độ trễ; nhãn mức ưu tiên; Sₜ thật |
| **Labels-caption.json** | Metadata: đội, đội hình (tên, số áo, đá chính / dự bị, đội trưởng, sơ đồ), trọng tài, sân, ngày, vòng; phút ghi bàn / thẻ / thay người của từng cầu thủ | Đầu vào NO và cải tiến C1 (phần trước trận); Sₜ thật và thước đo tên khi chấm. Đã kiểm tra (2026-12-04): cả 45 trận test đều có file này và đủ video 720p trên Drive |
| **football-data.co.uk** | Phong độ, đối đầu, bảng xếp hạng **trước ngày thi đấu** (không có Champions League) | Đầu vào NO cho trận SoccerNet |
| **API FIFA + Wikipedia** | 10+ file CSV cho trận mới | Đầu vào NO cho Brazil–Norway |
| **Brazil 1-2 Norway** (World Cup 2026, vòng 1/8), video 720p | Ví dụ ngoài miền dữ liệu, chỉ đánh giá định tính. Chỉ test trận nam | Hình minh họa, người chấm |

**Chia tập:** dùng đúng split của SoccerNet / SoccerNarrate. **Không xem 45 trận test** khi chọn ngưỡng. Các ngưỡng của phần hậu xử lý (kiểm tên, mức ưu tiên, hạn sử dụng) chọn trên các hiệp valid. ⚠️ SoccerNarrate đã gộp hiệp valid vào dữ liệu train, nên model đã thấy các hiệp này; điều này cần ghi trong phần Hạn chế. Kiểm định thống kê bằng bootstrap theo trận, có ghép cặp.

### 6.2 Tiền xử lý cho luồng YES

**Khi chạy (cách dùng chính):** gần như không cần xử lý trước.
- Video 720p được đọc bằng decord ở **2 khung/giây**, mỗi bước 1 giây.
- Resize theo giới hạn pixel của Qwen2.5-VL (mặc định trong code: tối đa 1280×720 mỗi khung).
- Model chỉ giữ hình của **16 giây gần nhất**; phần chữ giữ 512 token đầu (sink) và 512 token gần nhất.
- **Không dùng âm thanh.** Âm thanh gốc có lời bình luận viên; model không nghe thấy phần này.
- **Thêm cho C1:** đoạn đội hình được đưa vào qua `--previous_text` (mục 7.3).

**Khi train (chỉ cần nếu làm LoRA, mục 7.3.4):** dùng pipeline của SoccerNarrate.
- **Block A:** lọc nhiễu → ASR có mốc từng từ → gộp và lọc đoạn (`clean_soccernet_asr.py`).
- **Block B:** tách người nói → LLM bỏ phiếu KEEP/REMOVE (`llm_clean_soccernet_asr.py`).
- **Block C:** sửa chữ → sửa tên theo đội hình (`phonetic_roster_linker.py`, `llm_correct_names.py`).
- Cắt thành clip 16–48 giây; chia mốc thời gian đều cho các từ trong đoạn; ghi jsonl kèm dòng vị trí byte ("seeks").

### 6.3 Tiền xử lý cho luồng NO

| Block | Việc | Code |
|---|---|---|
| **A. Thu thập** | Crawl API FIFA + Wikipedia → CSV; gom về `metadata/<trận>/`. Với trận SoccerNet: đọc `Labels-caption.json` + football-data ⚠️ (adapter chưa viết) | `crawler/fifa_crawl.py`, `crawler/prepare_metadata.py` |
| **B. Lọc chống lộ tương lai** | Lớp 1: không chép file sau trận. Lớp 2: `MatchContext(live=True)` xóa tỷ số, khán giả, thống kê; không đọc `events.csv`; phong độ và đối đầu chỉ giữ dòng có ngày < ngày thi đấu | `MatchContext` |
| **C. Chuẩn hóa và làm giàu** | Ghép vị trí cầu thủ theo số áo (kiểm tra theo sơ đồ); đổi số, phút, mã thành chữ; loại trận, vòng tiếp theo → **K₀** | `script_v2.py` |
| **D. Trạng thái trận từ YES** | Đọc sự kiện trong chữ của SoccerNarrate → **Ŝₜ**; ngừng đọc đội hình sau thay người | ⚠️ cần viết lại cho SoccerNarrate (mục 7.4) |
| **E. Kịch bản và prompt** | Xếp lịch câu (bắt buộc / tùy chọn / FILL) → điền câu khuôn thành **FACT** → ngân sách số từ → ghép tin nhắn | `build_schedule`, `render`, `build_message` |

**Dữ liệu đưa vào LLM** là **text** (bọc trong request JSON của API chat), gồm 2 tin nhắn:
- `system`: vai trò + 12 luật cứng + luật theo giai đoạn + `LIVE_RULES`;
- `user`: các dòng `KHÓA: giá trị`. Ví dụ thật của câu chào trận Brazil–Norway:

```
PHASE: welcome
GENDER: men
MATCH: Brazil v Norway, FIFA World Cup, Round of 16, New York/New Jersey Stadium, New Jersey
MINUTE: 1'
TIME: 11.7 seconds, at most 29 words
FACT: Welcome to New York/New Jersey Stadium, New Jersey: it's Brazil against Norway in the Round of 16 of the FIFA World Cup.
LAST EVENT: none
ALREADY SAID: none
YOUR LINE:
```

---

## 7. Phương pháp

### 7.1 Đặt bài toán

- **Đầu vào tại giây *t*:**
  - khung hình video **x**₁:ₜ (2 khung/giây);
  - kiến thức trước trận **K**₀ (đội, đội hình, trọng tài, sân, vòng, phong độ và đối đầu trước ngày thi đấu);
  - trạng thái trận Ŝₜ, cập nhật **chỉ từ những gì luồng YES đã nói** đến *t*.
- **Đầu ra:** chuỗi câu nói *u* = (τᵤ, flowᵤ, textᵤ), trong đó τᵤ là lúc **âm thanh** bắt đầu phát và flowᵤ ∈ {YES, NO}.
- **Ràng buộc nhân quả:** textᵤ và quyết định nói tại τᵤ chỉ phụ thuộc **x**₁:τᵤ, **K**₀, Ŝ_τᵤ.
- **Ràng buộc âm thanh:** một kênh, không phát chồng; độ dài câu tính bằng audio thật.

### 7.2 Luồng YES nền: SoccerNarrate-7B

- **Model:** Qwen2.5-VL-7B → StreamingVLM → SFT trên lời bình thật theo từng giây → MWPA (DPO trên cửa sổ 15 giây quanh sự kiện; mẫu âm tính là lời bình của một sự kiện khác loại trong cùng trận).
- **Cách dùng:** checkpoint công bố, **không train lại**. Theo paper, train từ đầu tốn khoảng 136 H100-ngày ⚠️.
- **Mỗi bước 1 giây:** nhận `Time=…` + 2 khung + lời đã nói; sinh tối đa 20 token hoặc " ..."; ghi ra file `.vtt` mỗi giây một mục.
- **Lưu ý kỹ thuật:**
  - code đặt `flash_attention_2` mặc định, không chạy trên T4, nên dùng L4 / A100 / H100;
  - `process_past_kv` có `breakpoint()`, cần gỡ trước khi chạy không tương tác;
  - môi trường: python 3.11, torch 2.7.1, transformers 4.51.3, qwen_vl_utils 0.0.11.

### 7.3 Cải tiến 1 (C1): neo tên cầu thủ vào đội hình trước trận

#### 7.3.1 Đưa đội hình vào ngữ cảnh

- Đội hình được viết thành đoạn văn **giống bình luận viên đọc đội hình đầu trận**. Lúc train, phần "previous text" là lời bình thật, nên một đoạn văn kiểu bình luận gần với dữ liệu model đã quen hơn là một bảng.
  ```
  Chelsea line up with Courtois in goal; Ivanović, Cahill, Terry and Azpilicueta at the back; ...
  On the bench: ... Burnley, managed by Sean Dyche: Heaton; Trippier, ...
  ```
- Đưa vào qua `--previous_text`. Phần chữ đầu tiên nằm trong 512 token sink, **không bị bỏ suốt trận**. ⚠️ Cần đọc `compute_middle_truncation` để xác nhận.
- **Mức thông tin:**

  | Mức | Nội dung | Token ước tính |
  |---|---|---|
  | R0 | không có (SoccerNarrate gốc) | 0 |
  | R1 | tên hai đội | ~10 |
  | R2 | + 11 cầu thủ đá chính theo tuyến | ~120 |
  | R3 | + dự bị, HLV | ~220 |
  | R4 | + số áo | ~260 |

- **Nguồn:** `lineup` trong `Labels-caption.json` (trận SoccerNet), `lineups.csv` của crawler FIFA (trận mới). Chỉ dùng thông tin công bố trước giờ bóng lăn.

#### 7.3.2 Kiểm tên khi sinh

```
chữ mỗi giây ─► bộ đệm cụm từ (2–3 s) ─► tìm tên riêng ─► khớp với đội hình ─► sửa / thay / giữ ─► TTS
```
1. **Tìm tên:** cụm từ viết hoa + NER loại nhẹ (spaCy). Không dùng LLM ở bước này vì quá chậm cho từng giây.
2. **Khớp với đội hình:** công thức của `phonetic_roster_linker` (Jaro-Winkler + khoảng cách phát âm), ngưỡng điểm tối thiểu và khoảng cách tối thiểu giữa hai ứng viên đầu chọn trên valid.
3. **Quyết định:**
   - khớp chắc → sửa thành tên đúng;
   - không khớp ai → thay bằng cách gọi trung tính ("the Burnley defender") hoặc bỏ tên;
   - tên đội, HLV, trọng tài → khớp với danh sách riêng.
4. **(Tùy chọn) Sửa lịch sử của model:** tính lại KV cho đoạn chữ đã sửa, để model không lặp lại tên sai về sau.

Bước 2 chỉ đổi tên, không đụng nội dung sự kiện, nên chỉ số sự kiện gần như không đổi.

#### 7.3.3 Cập nhật đội hình trên sân (mở rộng)

Khi YES nói có thay người, đánh dấu cầu thủ ra / vào sân. Danh sách ưu tiên khi khớp tên là cầu thủ đang trên sân.

#### 7.3.4 LoRA (chỉ khi 7.3.1 không hiệu quả)

- Dùng khi model phớt lờ đội hình hoặc bị cuốn theo đội hình (đọc lại danh sách tên).
- **Dữ liệu:** mẫu SFT của SoccerNarrate, thêm đoạn đội hình vào `previous`. `lineup` đã có trong file ASR của họ, không cần gán nhãn thêm. Vài nghìn mẫu là đủ.
- **Cấu hình:** LoRA trên checkpoint SoccerNarrate-7B (đã qua DPO), learning rate nhỏ, gradient checkpointing, A100 80 GB. Mỗi mẫu có tối đa khoảng 18–19 nghìn token hình (ngân sách khoảng 29,5 triệu pixel mỗi clip).
- **Bắt buộc:** chấm lại chỉ số sự kiện sau LoRA.

### 7.4 Bộ chuyển đầu ra YES → sự kiện và khoảng lặng

SoccerNarrate chỉ trả chữ theo từng giây, không có nhãn sự kiện. Bộ chuyển làm 4 việc:

1. **Gom chữ thành cụm / câu** cho TTS (bộ đệm 2–3 giây, ngắt ở dấu câu hoặc khi có " ...").
2. **Khoảng lặng:** chuỗi giây liên tiếp chỉ có " ..." → chỗ luồng NO được phép nói.
3. **Nhận loại sự kiện và mức ưu tiên** bằng từ khóa (mở rộng `REACT_PATTERNS`):

   | Mức | Từ khóa (ví dụ) |
   |---|---|
   | P1 | `scores`, `goal`, `in the net`, `penalty`, `red card`, `sent off` |
   | P2 | `shot`, `strike`, `saves`, `wide`, `over the bar`, `booked`, `yellow` |
   | P3 | `foul`, `corner`, `free kick`, `offside`, `substitution`, `comes on` |
   | P4 | `throw-in`, `out of play`, `goes out`, `clears` |

4. **Cập nhật Ŝₜ:** bàn thắng tăng tỷ số; thẻ đỏ giảm người trên sân; thay người đổi đội hình.

**Mở rộng:** spotter 17 lớp chạy song song trên hình. Spotter phát hiện sớm hơn và chắc hơn bộ từ khóa, nhưng cần train.

### 7.5 Luồng NO không lộ tương lai (C2)

**Có sẵn (v8.0–v8.6):**
- `MatchContext(live=True)`;
- kịch bản 2.0: câu bắt buộc A1–H1, câu tùy chọn, FILL xoay vòng chủ đề;
- LLM `gpt-4o-mini` viết lại FACT kèm `LIVE_RULES`;
- `check()`: loại câu có từ lộ diễn biến, quá dài, có số hoặc tên lạ, có từ nhận xét; câu quá dài thì hỏi lại ngắn hơn, sai vì lý do khác thì đọc câu khuôn;
- `leak_check` cuối lượt chạy.

**Cần thêm cho bài:**
- **Chạy theo từng giây:** NO chỉ đọc trạng thái chung đến giây *t*. Không còn chừa trống trước câu YES tương lai; độ dài câu chọn theo tình hình hiện tại (ví dụ câu ngắn khi trận đang sôi động).
- **Adapter metadata SoccerNet:** `MatchContext` đọc `Labels-caption.json` + football-data.
- **Đọc Ŝₜ, khoảng lặng, `LAST EVENT`** từ bộ chuyển 7.4.
- **So với LLM tự do** (không câu khuôn, không `check()`) để đo đóng góp từng phần.

### 7.6 Cải tiến 2 (C3): bộ xếp lịch giọng nói theo mức ưu tiên

#### 7.6.1 Bảng ưu tiên

| Mức | Sự kiện (Labels-v2) | Khi NO đang nói | Chờ tối đa |
|---|---|---|---|
| **P1 – Khẩn** | Goal, Penalty, Red card, Yellow->red card | **Cắt ngang ngay** tại ranh giới cụm (≤ 0,5 s) | không chờ |
| **P2 – Cao** | Shots on target, Shots off target (cơ hội lớn), Yellow card | Cắt câu FILL / tùy chọn; **chờ** câu bắt buộc | ~2 s |
| **P3 – Thường** | Foul, Corner, Direct free-kick, Offside, Substitution, Kick-off | Chờ hết câu NO | ~6 s, quá hạn thì bỏ hoặc gộp |
| **P4 – Thấp** | Ball out of play, Throw-in, Clearance, Indirect free-kick | Không chen ngang; chỉ nói khi kênh trống | ~3 s, quá hạn thì bỏ |

Bảng này là điểm xuất phát; các mốc thời gian chọn trên valid.

**Quyết định theo cặp:**

| Câu đang phát | P1 | P2 | P3 | P4 |
|---|---|---|---|---|
| NO FILL / tùy chọn | cắt | cắt | chờ | chờ, có thể bỏ |
| NO bắt buộc (chào, hết hiệp, hết trận) | cắt | chờ | chờ | chờ, có thể bỏ |
| YES mức thấp hơn | cắt | chờ | chờ | chờ |
| Kênh trống | nói ngay | nói ngay | nói ngay | nói ngay |

#### 7.6.2 Cắt ở ranh giới cụm

- Mỗi câu NO được chia thành cụm 1–2 giây, tách theo dấu phẩy, "and", "while"…; **mỗi cụm là một clip TTS**.
- Khi cắt: phát hết clip đang chạy, bỏ các clip còn lại, fade-out ~100 ms.
- Không cần mốc thời gian từng từ từ TTS. Theo hiểu biết hiện tại, `gpt-4o-mini-tts` không trả mốc này ⚠️.

#### 7.6.3 Sau khi cắt ngang

| Trường hợp | Xử lý |
|---|---|
| Câu NO FILL / tùy chọn bị cắt | Bỏ hẳn; đánh dấu chủ đề chưa nói xong |
| Câu NO bắt buộc bị cắt | Xếp lại vào khoảng trống kế tiếp |
| Câu NO đang chờ trong hàng | Bỏ câu lỗi thời: đội hình sau thay người, tỷ số sau bàn thắng |
| Sau P1 | Khoảng im cho NO: ~20–30 s sau bàn thắng, ~10–15 s sau thẻ đỏ / phạt đền |

#### 7.6.4 Câu gọi đọc sẵn cho P1

Giữ ý "Gọi" của Call-then-Elaborate ở bản 1: với P1, phát ngay một câu hô ngắn đã đọc sẵn thành audio ("It's in the net!"), trong lúc TTS đang tạo audio cho câu của SoccerNarrate. Như vậy độ trễ TTS không còn nằm trên đường găng của sự kiện quan trọng nhất.

#### 7.6.5 Thuật toán (chạy mỗi 0,1–0,2 s)

```
mỗi nhịp:
  1. nhận câu YES mới (kèm mức P), câu NO mới; bỏ mục quá hạn
  2. không phát gì   → phát mục ưu tiên cao nhất (YES trước NO)
     đang phát NO    → nếu có YES mức P được phép cắt loại câu này:
                         hết clip hiện tại thì dừng, bỏ phần còn lại, phát YES (P1: câu gọi đọc sẵn trước)
     đang phát YES   → chỉ P1 mới cắt YES mức thấp hơn
  3. sau P1: bật khoảng im cho NO, cập nhật Ŝₜ, bỏ câu NO lỗi thời
```

### 7.7 Giọng đọc và âm thanh

- **TTS:** `gpt-4o-mini-tts`, 2 giọng (YES sôi nổi, NO điềm tĩnh); Kokoro-82M chạy tại chỗ để so độ trễ.
- **Độ dài câu:** dùng độ dài audio thật, không dùng ước lượng 2,6 từ/giây.
- **Âm thanh gốc:** tắt (`--original_volume 0`) hoặc tách nguồn (ví dụ Demucs) để bỏ giọng bình luận gốc và giữ tiếng khán giả ⚠️ (chưa có code).

### 7.8 Phần phụ (phụ lục, nếu còn thời gian): tốc độ suy luận

- **Giảm độ phân giải:** 720p / 540p / 480p / 360p, tương ứng khoảng 1.200 / 650 / 510 / 300 token hình mỗi giây (ước tính).
- **Lượng tử hóa LLM:** AWQ 4-bit / INT8 / FP8; giữ vision encoder ở fp16.
- **Mục tiêu:** RTF < 1 trên L4 24 GB, chỉ số sự kiện giảm không quá một mức cho trước; báo đường Pareto tốc độ – chất lượng.

---

## 8. Pipeline thực hiện

```
Video 720p (Drive) ─► SoccerNarrate-7B (+ đội hình trong sink, C1a) ─► .vtt: chữ mỗi giây
                                                                          │
                                               Bộ chuyển (7.4): cụm từ, khoảng lặng, P1–P4, Ŝₜ
                                                                          │ + kiểm tên (C1b)
Labels-caption / FIFA CSV ─► K₀ (lọc trước trận) ─► Luồng NO theo từng giây (FACT → LLM → check)
                                                                          │
                                               Bộ xếp lịch theo ưu tiên (C3)
                                                                          │
                                               TTS 2 giọng (+ câu gọi đọc sẵn cho P1)
                                                                          ▼
                                   audio từng hiệp + video có lời bình + timeline JSON để chấm
```

| Bước | Việc | Code sẵn có / cần viết | Đầu ra | Thời gian ước |
|---|---|---|---|---|
| **0** | Cài môi trường SoccerNarrate trên Colab (L4 / A100); gỡ `breakpoint()`; **tái lập kết quả gốc** trên ~3 trận test | **Viết** notebook | Bảng 1 (kiểm tra khớp số liệu) | 3–5 ngày |
| **1** | Chạy SoccerNarrate gốc (R0) trên 45 trận test | Code của họ | `.vtt` cho 90 hiệp | ~30–40 giờ GPU ⚠️ ước tính |
| **2** | Bộ đo tên + Sₜ thật từ `Labels-caption.json` | **Viết** `evaluation/name_eval.py` | Thước đo tên cho R0 | 1 tuần |
| **3** | C1: đội hình trong ngữ cảnh (R1–R4) + kiểm tên; ablation trên ~10 trận, rồi cấu hình cuối trên 45 trận | **Viết** `commentary/roster_grounding.py` | Bảng 2 | 2 tuần |
| **4** | Bộ chuyển `.vtt` → sự kiện, khoảng lặng, Ŝₜ | **Viết** `commentary/yes_stream.py` | Timeline YES | 1 tuần |
| **5** | Luồng NO theo từng giây + adapter metadata SoccerNet | **Sửa** `commentary/no_flow_v2.py`, `script_v2.py` | `commentary_timeline.json` | 1–2 tuần |
| **6** | Bộ xếp lịch theo ưu tiên + chia cụm TTS + câu gọi đọc sẵn | **Viết** `voice/live_scheduler.py` | Audio + `audio_timeline.json` | 2 tuần |
| **7** | Đo độ trễ đến âm thanh (RQ2), thước đo bộ xếp lịch (RQ3) | Mở rộng `evaluation/latency_bench.py` | Bảng 3, Hình 2 | 1 tuần |
| **8** | Đánh giá NO 3 lớp (RQ4) | **Viết** `evaluation/no_flow_eval.py` | Bảng 4 | 1–2 tuần |
| **9** | Người chấm (RQ5) + ví dụ Brazil–Norway | Video demo có sẵn | Bảng 5, Hình 3 | 1–2 tuần |
| **10** | Viết bài, phụ lục, công bố code | — | Bản nộp | 2 tuần |

**Chi phí GPU ⚠️ (ước tính):** 45 trận = 90 hiệp ≈ 243 nghìn bước 1 giây. Với khoảng 0,5 s mỗi bước trên A100, mỗi cấu hình mất khoảng 30–40 giờ GPU. Vì vậy ablation làm trên ~10 trận; chỉ chạy đủ 45 trận cho R0 và cấu hình cuối.

---

## 9. Cách đánh giá

### 9.1 Luồng YES

#### 9.1.1 Benchmark giống bài gốc (để so sánh trực tiếp)
- **SoccerNarrate-Eval**, 45 trận test, chạy bằng **code đánh giá của họ**.
- Chỉ số chính: **event coverage** (có nhắc sự kiện thật không) và **event-aligned precision** (nói về sự kiện có đúng lúc không), cùng các chỉ số còn lại trong thư mục `eval/` của họ. ⚠️ Cần đọc code để ghi đúng công thức.
- **Yêu cầu:** mọi cấu hình của C1 phải **≥ R0** ở các chỉ số này (hoặc giảm không có ý nghĩa thống kê).

#### 9.1.2 Thước đo tên cầu thủ (mới, C1)

| Chỉ số | Cách tính | Dữ liệu chuẩn |
|---|---|---|
| **Name precision** | số tên nằm trong đội hình / tổng số tên nói ra | đội hình |
| **Hallucinated-name rate** | % tên không thuộc trận | đội hình |
| **On-pitch precision** | % tên là cầu thủ đang trên sân lúc đó | đội hình + phút thay người (chỉ dùng khi chấm) |
| **Scorer / card attribution** | trong ±N giây quanh bàn thắng / thẻ (giờ Labels-v2), nếu model nêu tên thì có đúng người không | phút ghi bàn, nhận thẻ theo cầu thủ trong `Labels-caption.json` |
| **Scorer naming recall** | quanh bàn thắng, model có nêu tên người ghi bàn không | như trên |

Báo **tách** theo nhóm: đội xuất hiện nhiều trong dữ liệu train, đội ít xuất hiện, và trận ngoài miền (Brazil–Norway, định tính).

#### 9.1.3 Độ trễ (RQ2)

Ký hiệu: sự kiện *e* có giờ *t*ₑ (Labels-v2). Câu *u* nhắc *e* (theo bộ nhận loại 7.4, hoặc theo cách khớp của SoccerNarrate-Eval).

| Phần | Cách đo |
|---|---|
| Model nhìn và quyết định nói | giây đầu tiên mà chữ của SoccerNarrate nhắc *e*, trừ *t*ₑ |
| Tính toán mỗi bước | thời gian prefill + decode mỗi bước (p50 / p95) trên L4 / A100 / H100 |
| Gom chữ thành cụm | thời gian chờ đủ cụm trước khi gửi TTS |
| TTS | thời gian đến byte âm thanh đầu tiên; với câu gọi đọc sẵn thì bằng 0 |
| Chờ kênh âm thanh | từ timeline thật, với độ dài audio thật |
| **Tổng: độ trễ đến âm thanh** | τᵤ − *t*ₑ, báo p50 / p90 theo lớp và **Recall@δ** (δ ∈ {2, 3, 5, 8, 10} s) |

### 9.2 Luồng NO: không có câu đáp án, đánh giá theo ràng buộc

**Nguyên tắc:** không so câu NO với lời bình luận viên thật ở cùng thời điểm.

#### 9.2.1 Lớp 1 (chính): chấm từng câu, tự động

| Trục | Câu hỏi | Cách đo |
|---|---|---|
| **Đúng sự thật** | Câu có khớp nguồn dữ kiện không? | Tách câu thành khẳng định, đối chiếu **K**₀ (kiểu FactScore). Kiểm tra tay ~200 câu để đo độ tin cậy của bộ chấm |
| **Đúng thời điểm** | Câu có đúng trạng thái **thật** của trận tại τ không? | Dựng Sₜ từ nhãn; xếp mỗi khẳng định: **hợp lệ / lộ tương lai / lỗi thời** |
| **Lỗi lan truyền** | Câu sai do YES hay do NO? | Câu lỗi thời chia theo Ŝₜ ≠ Sₜ (lỗi do YES) và Ŝₜ = Sₜ (lỗi do NO) |
| **Đúng lúc nói** | NO có nói đè sự kiện quan trọng không? | % sự kiện P1 có câu NO đang phát trong [*t*ₑ − 2, *t*ₑ + k] giây |
| **Hợp ngữ cảnh** | Nội dung hợp giai đoạn trận không? | LLM chấm 1–5 (G-Eval); báo độ khớp với người chấm |
| **Không lặp** | Có lặp dữ kiện trong 90 phút không? | distinct-1/2, self-BLEU, số lần nhắc lại cùng dữ kiện, khoảng cách giữa hai lần nhắc |

**Ví dụ chấm:** câu phút 70' "Still goalless here" khi đã có bàn ở phút 55' → **lỗi thời**. Câu phút 30' "Pedro will come on later" → **lộ tương lai**.

#### 9.2.2 Lớp 2 (phụ): so với bình luận viên thật ở mức phân bố
- **Nguồn:** chữ ASR của SoccerNarrate cho 45 trận test (và SoccerNet-Echoes nếu cần ⚠️).
- **Nhịp nói:** tỷ lệ thời gian có lời theo phút; phân bố độ dài khoảng lặng, độ dài câu (Wasserstein-1) giữa YES + NO và người thật.
- **Loại nội dung** theo giai đoạn (0–15', 15–45', 45–75', 75–90+'), khoảng cách Jensen–Shannon.
- **Loại dữ kiện được nhắc** (trọng tài, sân, sơ đồ, đội trưởng…): precision / recall theo loại.

### 9.3 Bộ xếp lịch (RQ3)

| Chỉ số | Mục tiêu |
|---|---|
| Thời gian chờ theo mức P1–P4 (p50 / p95) | P1 p95 < 1 s; P2 p95 < 2,5 s |
| % câu NO bị cắt; % từ NO bị bỏ dở | càng thấp càng tốt, ở cùng mức chờ P1 |
| Số câu YES bị bỏ do quá hạn (P3, P4) | báo kèm, xem có mất sự kiện quan trọng không |
| % sự kiện P1 bị nói đè | ≈ 0 |

**So sánh 3 chính sách:** (a) không cắt ngang (như `tts_v2.py` hiện nay); (b) cắt ngang mọi sự kiện; (c) **theo mức ưu tiên** (đề xuất).

### 9.4 Người chấm (RQ5)
- **Hệ thống so sánh:**
  - **S1:** SoccerNarrate gốc, chỉ YES;
  - **S2:** S1 + C1 + NO câu khuôn + bộ xếp lịch;
  - **S3:** hệ thống đầy đủ (C1 + NO có LLM + bộ xếp lịch theo ưu tiên);
  - **S4:** lời bình luận viên thật (chữ ASR), **đọc lại bằng cùng giọng TTS**: mức trần của con người, dùng chung giọng để người chấm chỉ so nội dung.
- **Đoạn chấm:** khoảng 20 đoạn, mỗi đoạn 2–3 phút: đầu trận, giữa hiệp ít sự kiện, quanh bàn thắng, cuối trận.
- **Tiêu chí, thang 1–5:** tự nhiên; có thông tin; đúng lúc; đúng dữ kiện (người chấm xem bảng dữ kiện); "giống bình luận truyền hình thật". Thêm so cặp S3–S1 và S3–S4.
- **Quy mô:** ≥ 10 người chấm; Krippendorff's α; Wilcoxon có ghép cặp.

### 9.5 Phương án so sánh và ablation

| Nhóm | Cấu hình |
|---|---|
| **Luồng YES** | R0 (gốc) · R1–R4 · chỉ kiểm tên · R* + kiểm tên · (+ LoRA nếu cần) |
| **Bộ xếp lịch** | không cắt ngang · cắt mọi sự kiện · theo ưu tiên · − câu gọi đọc sẵn · − khoảng im sau P1 · − hạn sử dụng |
| **Luồng NO** | chỉ câu khuôn · LLM tự do (không khuôn, không `check()`) · LLM + khuôn · LLM + khuôn + `check()` · Ŝₜ từ YES so với Sₜ thật (mức trần khi YES hoàn hảo) |
| **Nhận loại sự kiện** | từ khóa · spotter 17 lớp (nếu làm) · nhãn thật (mức trần) |

### 9.6 Bảng và hình dự kiến
- **Bảng 1:** tái lập SoccerNarrate (R0) so với số liệu đã công bố.
- **Bảng 2:** C1: chỉ số sự kiện + thước đo tên cho R0–R4 và kiểm tên (RQ1).
- **Hình 1:** tỷ lệ bịa tên theo nhóm đội (đã gặp / ít gặp lúc train).
- **Hình 2:** cột chồng chia độ trễ đến âm thanh thành từng phần (RQ2).
- **Bảng 3:** 3 chính sách xếp lịch + ablation (RQ3).
- **Bảng 4:** đánh giá luồng NO, lớp 1 và lớp 2 (RQ4).
- **Bảng 5:** điểm người chấm S1–S4 (RQ5).
- **Hình 3:** ví dụ timeline một đoạn trận có cắt ngang; Brazil–Norway làm ví dụ ngoài miền.

---

## 10. Kết quả sơ bộ đã có

### 10.1 Luồng NO chế độ trực tiếp, Brazil–Norway (v8.5, chạy local, chỉ câu khuôn)
- Luồng YES giả lập từ loại sự kiện FIFA (không có tên): 45 sự kiện, 6 khoảnh khắc bàn thắng / phạt đền / thẻ.
- **371 câu NO:** 17 bắt buộc, 13 tùy chọn, 341 FILL.
- Tỷ lệ thời gian có lời: hiệp 1 là 41%, hiệp 2 là 35%. Khoảng lặng dài nhất: 77 s và 186 s.
- **Kiểm tra lộ thông tin: 0 câu** (dò bằng regex, chưa kiểm chứng tay).
- Còn lặp dữ kiện sau khoảng phút 20 (quan sát từ v8.0).

### 10.2 Chờ câu đang phát (động lực cho C3)
Timeline NO giả lập v8.0 của Brazil–Norway:
- 38% số giây rơi vào lúc một câu NO đang phát;
- sự kiện rơi vào lúc đó phải chờ p50 3,7 s, p90 8,2 s;
- con số còn ước lượng theo số từ, chưa dùng độ dài audio thật.

### 10.3 Luồng YES cũ trên trận ngoài miền (động lực chuyển sang SoccerNarrate)
DeLTA YES v7.8 trên Brazil–Norway:
- 103 phát hiện, mọi nhãn là "comments";
- bắt 0/3 bàn thắng, báo nhầm 1 thẻ, bắt 3/8 lần thay người;
- 46 caption về phạt góc trong khi trận có 10 quả.

### 10.4 SoccerNarrate
⚠️ Chưa chạy. Bước 0 của mục 8.

---

## 11. Hạn chế và rủi ro

| Hạn chế / rủi ro | Mức | Cách xử lý / cách viết trong bài |
|---|---|---|
| Đóng góp chồng lên SoccerNarrate | Rủi ro | Nêu rõ ranh giới (mục 4): không đề xuất model mới; phần mới là tên, luồng NO, giọng nói, chen ngang, đánh giá |
| Không tái lập được số liệu SoccerNarrate | Rủi ro | Bước 0 bắt buộc; nếu lệch thì báo số tự đo và so mọi cấu hình với R0 tự đo |
| Chi phí GPU (~30–40 giờ cho mỗi cấu hình trên 45 trận, ước tính) | Rủi ro | Ablation trên ~10 trận; đủ 45 trận chỉ cho R0 và cấu hình cuối |
| Đoạn đội hình làm lệch phân bố đầu vào, model đọc lại danh sách tên, chỉ số sự kiện giảm | Rủi ro | Thử nhiều mức R1–R4; giữ kiểm tên (chỉ đổi tên); LoRA nếu cần |
| Hiệp valid đã nằm trong dữ liệu train của SoccerNarrate | Cố hữu | Chỉ dùng để chọn ngưỡng của phần hậu xử lý; ghi trong Limitations |
| Bộ nhận sự kiện bằng từ khóa bỏ sót / gọi nhầm | Rủi ro | Báo độ chính xác so với Labels-v2; ablation với nhãn thật (mức trần) |
| Lỗi lan truyền: YES bỏ sót bàn thắng → NO nói sai tỷ số | Cố hữu | Đo riêng (9.2.1) |
| LLM có thể đã biết kết quả các trận 2014–2017 | Rủi ro | Trục "đúng thời điểm" bắt câu lộ; so LLM tự do với LLM có khuôn |
| Tách giọng bình luận gốc khỏi tiếng khán giả | Rủi ro ⚠️ | Mặc định tắt tiếng gốc; tách nguồn là phần mở rộng |
| TTS và LLM phụ thuộc mạng | Cố hữu | Đo nhiều lần, nhiều thời điểm; báo kèm Kokoro chạy tại chỗ |
| Giấy phép checkpoint / dữ liệu SoccerNarrate | ⚠️ | Kiểm tra trước khi công bố kết quả và code |
| Video SoccerNet thuộc NDA | Cố hữu | Không công bố video; công bố code, ID trận, timeline chữ |
| Đạo đức: máy có thể nói sai tên, sai sự kiện | — | Có bộ kiểm tra; ghi rõ đây là bình luận do máy tạo |

---

## 12. Kế hoạch thời gian và nơi nộp ⚠️

| Tuần | Việc |
|---|---|
| 1 | Bước 0: môi trường SoccerNarrate, tái lập kết quả |
| 2–3 | Bước 1–2: chạy R0 trên 45 trận; bộ đo tên |
| 4–5 | Bước 3: C1 (ablation trên ~10 trận, cấu hình cuối trên 45 trận) |
| 6 | Bước 4: bộ chuyển `.vtt` → sự kiện, khoảng lặng, Ŝₜ |
| 7–8 | Bước 5–6: luồng NO theo từng giây; bộ xếp lịch theo ưu tiên |
| 9–10 | Bước 7–8: độ trễ, bộ xếp lịch, đánh giá NO |
| 11–12 | Bước 9: người chấm, ví dụ Brazil–Norway |
| 13 | Viết bài |

**Nơi nộp (kiểm tra lại hạn chính xác):**
- **ACM MM 2027 main track:** bản đầy đủ, hạn thường khoảng tháng 4.
- **CVsports @ CVPR 2027:** bản ngắn, hạn thường khoảng tháng 3.
- **Phần luồng NO và đánh giá** có thể tách thành bài cho ACL / EMNLP qua ARR.

---

## 13. Checklist trước khi nộp
- [ ] Tái lập SoccerNarrate (R0) và so với số liệu đã công bố
- [ ] Kiểm tra cả 45 trận test có `Labels-caption.json` (metadata, đội hình)
- [ ] Chọn mọi ngưỡng trên valid; chỉ chạy test một lần cho cấu hình cuối
- [ ] Mọi cấu hình C1 có chỉ số sự kiện ≥ R0 (hoặc giảm không có ý nghĩa thống kê)
- [ ] Bootstrap theo trận cho mọi con số chính; kiểm định có ghép cặp
- [ ] Đo độ trễ với độ dài audio thật, có cả thời gian tính toán của SoccerNarrate
- [ ] Luồng NO chạy theo từng giây, không đọc đầu ra YES trong tương lai
- [ ] Kiểm tra tay bộ chấm tự động: ~200 câu NO, báo độ chính xác
- [ ] Người chấm: ≥ 10 người, có S4, báo độ đồng thuận
- [ ] Tra công trình liên quan 2025–2026 (streaming commentary, entity grounding, turn-taking)
- [ ] Kiểm tra giấy phép SoccerNarrate
- [ ] Không đưa key, dữ liệu NDA hay video vào bản công bố
