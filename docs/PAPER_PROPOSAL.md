# Đề xuất bài báo hội thảo: Bình luận bóng đá trực tiếp, không nhìn trước tương lai

> Bản nháp ý tưởng, 2026-12-03. Hệ thống nền: repo `soccernet-caption-deltalab` v8.1 (luồng YES, luồng NO chế độ trực tiếp, script đo độ trễ).
> Các dòng có dấu ⚠️ cần kiểm tra lại trước khi viết bài: số liệu, công trình liên quan, hạn nộp.

**Tên tạm:** *Commentate Without Seeing the Future: Latency-Aware, Leak-Free Live Football Commentary with Call-then-Elaborate*

**Mục lục**
1. Tóm tắt
2. Bối cảnh và vấn đề
3. Câu hỏi nghiên cứu đã chốt
4. Đóng góp (contributions)
5. Công trình liên quan và vị trí của bài
6. Dữ liệu
7. Phương pháp
8. Pipeline thực hiện
9. Cách đánh giá
10. Kết quả sơ bộ đã có
11. Hạn chế và rủi ro
12. Kế hoạch thời gian và nơi nộp
13. Checklist trước khi nộp

---

## 1. Tóm tắt

Các hệ thống tạo bình luận bóng đá hiện nay được huấn luyện và chấm điểm như trên trận **đã quay xong**. Model được nhìn hình ảnh *sau* sự kiện, bước lọc kết quả chạy trên cả hiệp, và không ai đo câu bình luận đến **muộn bao nhiêu giây**. Nhãn caption của SoccerNet lại rất thưa (khoảng 78 câu/trận), không có câu mở đầu, kết thúc hay chuyện bên lề. Vì vậy bình luận sinh ra từ nhãn đó không liên tục như truyền hình thật.

Bài này đặt bài toán **bình luận trực tiếp**: tại giây *t*, hệ thống chỉ được dùng hình ảnh đến *t* và thông tin có trước giờ bóng lăn. Bài gồm bốn phần:

1. **Giao thức benchmark có tính đến độ trễ** trên SoccerNet-Caption, với giờ sự kiện chính xác lấy từ Labels-v2.
2. **Phân tích model cần bao nhiêu giây tương lai** để bắt và mô tả từng loại sự kiện.
3. **Phương pháp hai nhịp "Gọi rồi nói tiếp" (Call-then-Elaborate):**
   - Luồng **YES** gọi sự kiện ngay bằng câu ngắn đã đọc sẵn thành audio, rồi mô tả chi tiết khi có thêm hình ảnh.
   - Luồng **NO** (LLM) lấp khoảng trống bằng thông tin trước trận, có bộ kiểm tra chặn câu lộ thông tin tương lai.
4. **Giao thức đánh giá luồng NO không cần câu đáp án**, theo bốn trục: đúng sự thật, đúng thời điểm, đúng lúc nói, chất lượng. Lời bình luận viên thật chỉ dùng làm chuẩn ở mức phân bố.

---

## 2. Bối cảnh và vấn đề

### 2.1 Hệ thống hiện có

| Thành phần | Vai trò | Code |
|---|---|---|
| **Luồng YES** | Từ video: bắt sự kiện (spotting) rồi sinh caption cho mỗi sự kiện. Model QFormer + GPT-2 trên đặc trưng 8576 chiều, 1 khung hình/giây. | `deltalab/` (`model.py`, `model_gpt.py`, `infer_match.py`) |
| **Luồng NO** | Từ metadata: kịch bản câu khuôn 2.0, LLM `gpt-4o-mini` viết lại, bộ kiểm tra `check()`. Chế độ trực tiếp (`--live`) chỉ dùng dữ liệu có trước giờ bóng lăn. | `commentary/script_v2.py`, `commentary/no_flow_v2.py` |
| **Giọng đọc** | `gpt-4o-mini-tts` (hoặc Kokoro chạy tại chỗ), xếp lịch câu YES và NO theo thời gian | `voice/` |
| **Đánh giá** | So với FIFA theo phút, score card (tỷ lệ có lời, khoảng lặng, lặp lại), đo độ trễ | `evaluation/eval_vs_fifa.py`, `evaluation/latency_bench.py` |

### 2.2 Ba vấn đề cần giải

1. **Nhìn trước tương lai.**
   - Đoạn hình của model YES lấy 15 giây trước và 15 giây sau khung hình đang xét (`window_size = 30`, `LazyClips`), nên điểm của giây *i* chỉ có ở giây *i* + 14.
   - Bước lọc trùng lặp (NMS) chạy trên cả hiệp.
   - Luồng NO cũ dùng dữ liệu FIFA crawl sau trận (tỷ số, người ghi bàn, người vào sân).
2. **Không đo độ trễ.** Thước đo chuẩn của SoccerNet-Caption chấm offline với cửa sổ khoan dung rộng, nên nói muộn 20 giây vẫn được tính đúng.
3. **Nhãn thưa, không liên tục.** Caption chỉ có ở các khoảnh khắc có chuyện. Bình luận viên thật nói liên tục: chào mở đầu, kể bối cảnh, giới thiệu cầu thủ, tổng kết. Luồng NO được thêm vào để lấp khoảng trống đó, nhưng **chưa có cách đánh giá** vì không có câu đáp án.

---

## 3. Câu hỏi nghiên cứu đã chốt

| Mã | Câu hỏi | Trả lời bằng |
|---|---|---|
| **RQ1** | Khi bắt buộc chạy nhân quả (không nhìn tương lai), chất lượng bắt sự kiện và caption giảm bao nhiêu? Mỗi loại sự kiện cần bao nhiêu giây tương lai? | Train lại với cửa sổ lệch f ∈ {0, 3, 5, 10, 15} giây (mục 7.2) |
| **RQ2** | Độ trễ đầu-cuối (từ lúc sự kiện xảy ra đến lúc âm thanh bắt đầu phát) gồm những phần nào? Phần nào là nút thắt? | Chia độ trễ thành từng phần bằng `latency_bench` (mục 9.1.3) |
| **RQ3** | Cam kết sớm, nói hai nhịp, audio đọc sẵn và cắt ngang câu đang phát giảm độ trễ được bao nhiêu khi giữ cùng tỷ lệ gọi sai? | So Call-then-Elaborate với các phương án khác và ablation (mục 9.4) |
| **RQ4** | Luồng NO, chỉ dùng thông tin trước trận và hình ảnh đến *t*, có lấp khoảng trống đúng sự thật, đúng thời điểm và không nói đè sự kiện không? | Đánh giá không cần đáp án, 3 lớp (mục 9.2) |
| **RQ5** | Toàn bộ hệ thống (YES + NO) được người nghe đánh giá thế nào so với chỉ có YES và so với lời bình luận viên thật? | Người chấm (mục 9.3) |

---

## 4. Đóng góp (contributions)

- **C1. Benchmark SN-Caption-Live:**
  - giao thức nhân quả;
  - caption sự kiện được căn lại giờ theo Labels-v2;
  - thước đo có tính đến độ trễ (Recall@δ, LA-METEOR@δ, tỷ lệ gọi sai, độ trễ đầu-cuối đến âm thanh).
- **C2. Phân tích nhu cầu nhìn tương lai** theo từng loại sự kiện, kèm bảng chia độ trễ. Giả thuyết: nút thắt nằm ở việc chờ nhìn thêm và chờ quyết định, không ở thời gian tính toán.
- **C3. Phương pháp Call-then-Elaborate:**
  - model nhân quả có đầu phân loại 17 lớp;
  - chính sách cam kết sớm;
  - câu gọi đọc sẵn thành audio;
  - nói tiếp bằng caption và thông tin trước trận;
  - bộ xếp lịch có cắt ngang câu đang phát.
- **C4. Luồng NO không lộ thông tin tương lai:**
  - kiến thức đóng băng tại giờ bóng lăn;
  - trạng thái trận chỉ cập nhật từ những gì luồng YES phát hiện;
  - bộ kiểm tra chặn câu lộ thông tin và câu lỗi thời.
- **C5. Giao thức đánh giá bình luận liên tục không cần câu đáp án**, có tính đến thời gian:
  - kiểm tra từng câu theo nguồn dữ kiện và theo trạng thái trận tại *t*;
  - đo việc nói đè sự kiện;
  - so phân bố với bình luận viên thật;
  - người nghe chấm.

---

## 5. Công trình liên quan và vị trí của bài ⚠️

| Nhóm | Công trình | Khác biệt của bài này |
|---|---|---|
| Caption bóng đá | SoccerNet-Caption (Mkhallati et al., CVPRW 2023); MatchTime / SN-Caption-test-align (EMNLP 2024) | Họ chấm offline. MatchTime căn giờ caption bằng model, bài này căn bằng Labels-v2 cho caption có loại sự kiện và đo độ trễ. |
| Caption video theo luồng | Streaming Dense Video Captioning (Zhou et al., CVPR 2024) | **Đối thủ gần nhất.** Họ làm video chung (ActivityNet, YouCook2), tập trung vào bộ nhớ cho video dài, không đo độ trễ từng sự kiện bằng nhãn chính xác, không có lời nói. |
| Video-LLM bình luận trực tiếp | VideoLLM-online (CVPR 2024), LiveCC (CVPR 2025) | Họ đánh giá chất lượng câu, không có giờ sự kiện chính xác để đo độ trễ, không có thông tin ngoài video. |
| Phát hiện hành động trực tuyến và đoán trước | LSTR, TeSTra; SoccerNet action anticipation (2024) | Chỉ phát hiện hành động, không sinh lời. Dùng làm phương án so sánh cho nhịp "Gọi". |
| Thước đo có tính độ trễ | Streaming perception, sAP (Li et al., ECCV 2020) | Bài này mượn ý tưởng, áp dụng cho bình luận và caption. |
| Sinh văn bản bám dữ kiện | FactScore, G-Eval, data-to-text cho thể thao | Bài này đánh giá có tính đến thời gian: đúng tại giây *t*, không chỉ đúng nói chung. |

⚠️ Cần tra thêm các bài 2025–2026 về streaming video captioning, sports commentary LLM (ví dụ MatchVision/UniSoccer, GOAL), và nhóm bài dùng SoccerNet-Echoes.

---

## 6. Dữ liệu

### 6.1 Bộ dữ liệu chính: SoccerNet-Caption (caption-2024), có đầy đủ nhãn

| Mục | Giá trị (đã kiểm tra bằng `SoccerNet.utils.getListGames`) |
|---|---|
| Số trận có nhãn | **471**: train 281, valid 92, test 98 (challenge 42 trận không công bố nhãn) |
| Giải đấu, mùa | 6 giải lớn châu Âu (EPL, LaLiga, Serie A, Bundesliga, Ligue 1, UCL), 2014–2017 |
| Đặc trưng video | `1_/2_baidu_soccer_embeddings.npy`, 8576 chiều, **1 khung hình/giây** |
| Nhãn caption | `Labels-caption.json`: mỗi câu có `gameTime`, `position` (ms), `label`, `description`, `identified` (có mã cầu thủ `[PLAYER_hash]`), `anonymized` (đã ẩn tên) |
| Loại caption | `soccer-ball`, `soccer-ball-own`, `penalty`, `penalty-missed`, `y-card`, `r-card`, `yr-card`, `corner`, `substitution`, `injury`, `whistle`, `time`, `funfact`, `attendance`, `""` (bình luận chung) |
| Mật độ | Ví dụ Chelsea 1-1 Burnley: 78 câu cả trận, trong đó 46 câu không gắn loại sự kiện |

### 6.2 Labels-v2: giờ sự kiện chính xác
- **Cả 471 trận caption đều có `Labels-v2.json`** (bộ action spotting), chính xác khoảng 1 giây.
- 17 lớp: Penalty, Kick-off, Goal, Substitution, Offside, Shots on target, Shots off target, Clearance, Ball out of play, Throw-in, Foul, Indirect free-kick, Direct free-kick, Corner, Yellow card, Red card, Yellow->red card.
- Dùng làm **giờ chuẩn của sự kiện** để đo độ trễ, và làm nhãn cho đầu phân loại 17 lớp.
- Cần tải thêm, vì repo hiện mới tải `Labels-caption.json`.

### 6.3 Metadata trước trận và sau trận (có sẵn trong `Labels-caption.json`)

| Có trước giờ bóng lăn: **được dùng** | Chỉ có sau trận: **cấm dùng khi sinh câu** |
|---|---|
| `teams`, `gameDate`, `round`, `venue`, `referee` | `score` (tỷ số cuối) |
| `lineup.home/away.tactic` (sơ đồ) | `attendance` (số khán giả) |
| `lineup.*.players`: tên, số áo, quốc tịch, `starting`, `captain` | Danh sách cầu thủ vào sân, người ghi bàn, thẻ (suy ra từ caption) |

Nhờ vậy luồng NO chế độ trực tiếp **chạy được trên cả 471 trận**, không chỉ Brazil–Norway. Có thể bổ sung kiến thức nền như đối đầu, phong độ, hồ sơ cầu thủ từ nguồn công khai, với điều kiện lọc theo ngày trước trận (`MatchContext.before()` đã có).

### 6.4 Lời bình luận viên thật: SoccerNet-Echoes ⚠️
- Bản ghi lời bình luận (ASR bằng Whisper) từ audio gốc các trận SoccerNet, có mốc thời gian. Theo hiểu biết hiện tại có kèm bản dịch tiếng Anh.
- **Cần xác minh:** độ phủ trên 471 trận, ngôn ngữ, giấy phép.
- **Chỉ dùng làm chuẩn ở mức phân bố** (nhịp nói, loại nội dung, loại dữ kiện được chọn), không so từng câu (xem mục 9.2.2).

### 6.5 Dữ liệu phụ
- **Video tự có (khoảng 60 trận):** đặc trưng TimeSformer 768 chiều, ép sang 8576 bằng MLP (`features/feature_mapper.py`). Dùng làm thí nghiệm phụ về thay backbone. **Không công bố được (NDA).**
- **Brazil 1-2 Norway (World Cup 2026, vòng 1/8):** ví dụ minh họa ngoài miền dữ liệu, chỉ đánh giá định tính, vì FIFA chỉ ghi phút và đây là 1 trận.

### 6.6 Căn lại giờ caption theo Labels-v2 (bước tiền xử lý của C1)

Giờ trong `Labels-caption.json` lấy từ bình luận chữ trực tiếp, có thể lệch hàng chục giây.

| Loại caption | Lớp Labels-v2 |
|---|---|
| `soccer-ball`, `soccer-ball-own` | Goal |
| `penalty`, `penalty-missed` | Penalty |
| `y-card` / `r-card` / `yr-card` | Yellow card / Red card / Yellow->red card |
| `corner` | Corner |
| `substitution` | Substitution |

**Quy tắc:**
- Mỗi caption có loại sự kiện được khớp với sự kiện v2 cùng lớp, cùng hiệp, gần nhất trong cửa sổ ±60 giây; khớp một-một theo thuật toán Hungarian.
- Caption không khớp được thì giữ giờ cũ và gắn cờ.
- Caption không có loại sự kiện (`""`, `funfact`…) không căn giờ. Đó là phần "chuyện bên lề", dùng để phân tích luồng NO.

**Báo cáo:** phân bố độ lệch giữa giờ caption và giờ v2 theo từng lớp, và tỷ lệ khớp được. Bản thân phân bố này là một phát hiện, vì nó cho thấy thước đo offline cũ khoan dung tới mức nào.

### 6.7 Chia tập dữ liệu
- **Giữ đúng split của SoccerNet:** train 281, valid 92, test 98.
- **Không xem tập test** khi chọn ngưỡng hoặc siêu tham số; chọn trên valid.
- **Kiểm định thống kê** bằng bootstrap theo trận (lấy mẫu lại trận), có ghép cặp giữa các hệ thống.

---

## 7. Phương pháp

### 7.1 Đặt bài toán

- **Đầu vào tại giây *t*:**
  - chuỗi đặc trưng video **x**₁:ₜ;
  - kiến thức trước trận **K**₀ (đội, đội hình, trọng tài, sân, vòng đấu, đối đầu trước ngày thi đấu);
  - trạng thái trận Ŝₜ, cập nhật **chỉ từ những gì hệ thống đã phát hiện** đến *t*.
- **Đầu ra:** chuỗi câu nói *u* = (τᵤ, pᵤ, textᵤ), trong đó:
  - τᵤ là lúc âm thanh bắt đầu phát;
  - pᵤ là vị trí sự kiện mà câu đề cập (nếu có).
- **Ràng buộc nhân quả:** textᵤ và quyết định nói tại τᵤ chỉ phụ thuộc **x**₁:τᵤ, **K**₀ và Ŝ_τᵤ.
- **Ràng buộc âm thanh:** hai câu không phát chồng nhau. Độ dài câu phải vừa khoảng trống (ước bằng số từ/giây hoặc đo từ audio thật).

### 7.2 Luồng YES nhân quả: cửa sổ lệch (trả lời RQ1)

- **Hiện tại** (`deltalab/dataset.py`):
  - `LazyClips` lấy các khung [*i* − 15, *i* + 14];
  - `SoccerNetVideoProcessor` (caption) cũng đặt cửa sổ ở giữa.
- **Thay đổi:** thêm tham số `--future_s f`. Cửa sổ của giây *i* thành [*i* − (W − 1 − f), *i* + f], với W = 30 khung. Phải sửa đồng bộ ở 3 chỗ:
  1. `LazyClips` (suy luận spotting);
  2. `SoccerNetClips` / `SoccerNetClipsTesting` (gán nhãn lúc train spotting);
  3. `SoccerNetVideoProcessor` (caption).
- **Lưới thí nghiệm:** f ∈ {0, 3, 5, 10, 15}. f = 15 tương đương model hiện tại. Mỗi f train 2 model (spotting, caption).
- **Đầu phân loại 17 lớp:** model spotting của bài toán caption không phân biệt loại sự kiện (1 lớp "comments"). Thêm một đầu 17 lớp train bằng Labels-v2, để nhịp "Gọi" biết đó là bàn thắng, thẻ hay phạt góc mà không phải chờ caption.

### 7.3 Chính sách cam kết sớm (thay cho NMS cả hiệp)

Có sẵn trong `evaluation/latency_bench.py`:
- `first`: nói ngay khi điểm ≥ ngưỡng, sau đó im trong NMS_window/2 giây;
- `peak<d>`: nói khi một điểm ≥ ngưỡng là cao nhất trong [*i* − d, *i* + d], tức chờ thêm d giây;
- `offline`: NMS cả hiệp như hiện tại, chỉ dùng làm mức trần độ chính xác.

Cần thêm:
- **Ngưỡng riêng cho từng lớp:** ví dụ bàn thắng cần chắc hơn phạt góc. Chọn trên valid.
- **Chính sách học được:** tại mỗi giây chọn "nói" hoặc "chờ".
  - Đặc trưng đầu vào: *k* điểm gần nhất, độ dốc của điểm, xác suất 17 lớp, thời gian từ lần nói trước.
  - Chi phí: λ · độ trễ + c_FA · gọi sai + c_miss · bỏ sót.
  - Học có giám sát như một mô hình hazard trên valid. Nếu kịp, thử thêm học tăng cường đơn giản.

### 7.4 Call-then-Elaborate (trả lời RQ3)

| Nhịp | Khi nào | Nội dung | Độ trễ sinh câu và đọc |
|---|---|---|---|
| **Gọi** | Ngay khi chính sách cam kết | Câu ngắn theo lớp, không tên, chọn từ kho câu đã **đọc sẵn thành audio**, ví dụ "It's in the net!", "The referee shows a card." (phát triển từ `REACT_TEXT`) | Khoảng 0 (phát file sẵn) |
| **Nói tiếp** | Sau thêm f_e giây hình ảnh, hoặc khi độ tin cậy đủ cao | Caption chi tiết từ model caption (f_e lớn hơn f của nhịp Gọi), có thể được LLM viết lại với thông tin trước trận | Thời gian sinh câu + TTS, nhưng không còn nằm trên đường găng |
| **Chữa** | Khi nhịp Gọi bị bác bỏ (điểm tụt, lớp khác) | Câu chữa ngắn, ví dụ "No, play goes on." | Khoảng 0 |

**Bộ xếp lịch:**
- Sự kiện ưu tiên cao (bàn thắng, phạt đền, thẻ đỏ) được **cắt ngang** câu NO đang phát, tại ranh giới cụm từ gần nhất (lấy từ mốc thời gian từng từ của TTS).
- Sự kiện ưu tiên thấp thì chờ hết câu.

### 7.5 Luồng NO không lộ tương lai (C4, trả lời RQ4)

Có sẵn ở v8.0:
- `MatchContext(live=True)` bỏ các trường chỉ có sau trận và chỉ lấy phong độ, đối đầu trước ngày thi đấu;
- kịch bản câu khuôn 2.0 theo mã (mở đầu, giới thiệu đội hình, hết hiệp, đầu hiệp 2, 10 phút cuối, bù giờ, hết trận…);
- LLM viết lại kèm `LIVE_RULES`;
- `check()` loại câu sai số, sai tên, quá dài, có từ lộ diễn biến (`LIVE_WORDS`);
- không nói đội hình hay dự bị sau giờ nghỉ hoặc sau khi YES thấy thay người.

Cần thêm cho bài:
- **Adapter metadata SoccerNet:** `MatchContext` đọc `teams`, `lineup`, `referee`, `venue`, `round`, `gameDate` từ `Labels-caption.json`.
- **Trạng thái trận Ŝₜ do hệ thống tự theo dõi:**
  - tỷ số cập nhật theo các bàn thắng **mà YES đã phát hiện**;
  - số người trên sân cập nhật theo các lần thay người và thẻ đỏ mà YES đã phát hiện.
  
  Luồng NO chỉ được nói về tỷ số khi Ŝₜ chắc chắn. Nếu YES bỏ sót bàn thắng, NO sẽ nói sai: đây là lỗi lan truyền, được đo riêng ở mục 9.2.1.
- **So với LLM tự do:** cùng prompt nhưng không có câu khuôn và bộ kiểm tra, để đo đóng góp của từng phần.

### 7.6 Giọng đọc và đo âm thanh
- **TTS:** `gpt-4o-mini-tts`, giọng `ash`, tốc độ ×1.1 (bản đang dùng); Kokoro-82M chạy tại chỗ để so độ trễ.
- **Độ dài câu:** dùng độ dài audio thật, không dùng ước lượng 2,3 từ/giây, khi tính chồng câu và thời gian chờ.

---

## 8. Pipeline thực hiện

```
                       ┌──────────────────────────────────────────────────────────┐
 Video 1 fps ─► đặc trưng (Baidu 8576) ─► Spotter nhân quả (f giây) ─► điểm/giây + 17 lớp
                       │                                              │
                       │                                    Chính sách cam kết sớm
                       │                                              │
                       │                    ┌─────────────── GỌI: audio đọc sẵn ──┐
                       │                    │                                     ▼
                       │          Caption (f_e giây) ─► NÓI TIẾP ─► TTS ─►  Bộ xếp lịch ─► audio
                       │                                                    ▲ (cắt ngang)
 Labels-caption.json ─► K₀ trước trận ─► Luồng NO (khuôn + LLM + check) ─► TTS ┘
                       │        ▲
                       │        └── Ŝₜ: trạng thái trận từ các phát hiện của YES
                       └──────────────────────────────────────────────────────────┘
 Đánh giá: Labels-v2 (giờ chuẩn) · caption căn lại giờ · trạng thái thật Sₜ từ nhãn · Echoes (phân bố) · người chấm
```

| Bước | Việc | Code sẵn có / cần viết | Đầu ra | Thời gian ước |
|---|---|---|---|---|
| **0** | Tải nhãn và đặc trưng caption-2024 cho 471 trận (`python -m features.download_subset dataset/caption-2024 --train -1 --valid -1 --test -1`), tải `Labels-v2.json` bằng SoccerNet downloader | Có sẵn; viết thêm phần tải Labels-v2 | `dataset/caption-2024/**` | 1–2 ngày |
| **1** | Căn lại giờ caption theo v2 (mục 6.6) | **Viết mới** `evaluation/retime_captions.py` | `Labels-caption-live.json`, thống kê độ lệch | 2–3 ngày |
| **2** | Phương án offline: model hiện tại, thước đo chuẩn SoccerNet-Caption | `deltalab.retune` có sẵn | Bảng 1 | 1–2 ngày |
| **3** | Cửa sổ lệch: thêm `--future_s`, train f ∈ {0, 3, 5, 10, 15}, thêm đầu 17 lớp | **Sửa** `deltalab/dataset.py`, `deltalab/model.py`, `deltalab/main.py` | 10 checkpoint, Bảng 2 | 2–3 tuần (GPU Colab) |
| **4** | Chính sách cam kết: các chính sách có sẵn, ngưỡng theo lớp, chính sách học được | Mở rộng `evaluation/latency_bench.py` | Hình 1, đường Pareto | 1 tuần |
| **5** | Call-then-Elaborate: kho câu gọi đọc sẵn, nhịp nói tiếp, bộ xếp lịch có cắt ngang | Phần lớn có trong `commentary/`, `voice/`; **viết** bộ xếp lịch trực tiếp | Timeline + audio | 2 tuần |
| **6** | Luồng NO trên SoccerNet: adapter metadata, Ŝₜ từ YES | **Viết** adapter trong `commentary/script_v2.py` | `commentary_timeline.json` cho mỗi trận test | 1 tuần |
| **7** | Đánh giá YES và độ trễ (mục 9.1) | `latency_bench` + phần thêm | Bảng 3, Hình 2 | 1 tuần |
| **8** | Đánh giá NO (mục 9.2): trạng thái thật Sₜ, kiểm tra từng câu, so với Echoes | **Viết mới** `evaluation/no_flow_eval.py` | Bảng 4 | 1–2 tuần |
| **9** | Người chấm (mục 9.3) và ví dụ Brazil–Norway | Video demo có sẵn (cell 12) | Bảng 5, hình minh họa | 1–2 tuần |
| **10** | Viết bài, phụ lục, công bố code | — | Bản nộp | 2 tuần |

---

## 9. Cách đánh giá

### 9.1 Luồng YES: có nhãn, đánh giá trực tiếp

#### 9.1.1 Thước đo offline (để chứng minh model nền ở mức hợp lý)
- **Spotting:** mAP tight/loose (chuẩn SoccerNet).
- **Dense captioning:** SODA_c, METEOR / BLEU / CIDEr với cửa sổ khoan dung chuẩn của SoccerNet-Caption.
- So với kết quả đã công bố ⚠️.

#### 9.1.2 Thước đo trực tiếp (mới, C1)
Ký hiệu:
- sự kiện chuẩn *e* có giờ *t*ₑ (từ Labels-v2) và lớp *c*ₑ;
- câu nói *u* có lúc phát τᵤ, vị trí pᵤ và lớp ĉᵤ.

Câu *u* **khớp** sự kiện *e* khi |pᵤ − *t*ₑ| ≤ tol (mặc định 5 giây với v2), ĉᵤ = *c*ₑ (hoặc bỏ điều kiện lớp với model không phân loại), và khớp theo kiểu một-một.

- **Độ trễ:** Lₑ = τ_u* − *t*ₑ, trong đó *u*\* là câu khớp **sớm nhất**.
- **Recall@δ** = (1/|E|) · Σₑ 1[∃ *u* khớp *e* và Lₑ ≤ δ], với δ ∈ {2, 3, 5, 8, 10, 15, 20, 30} giây.
- **LA-METEOR@δ** = (1/|G|) · Σ_g METEOR(text_u\*, *g*) · 1[L_g ≤ δ], trên các caption *g* đã căn lại giờ.
- **AUC** của Recall@δ và LA-METEOR@δ trên δ ∈ [0, 30] giây: một con số tóm tắt.
- **Chất lượng câu:**
  - tỷ lệ gọi sai: câu không khớp sự kiện nào, tính theo trận;
  - tỷ lệ phải chữa: câu Gọi bị bác bỏ.
- **Độ trễ p50 / p90** theo từng lớp sự kiện.

#### 9.1.3 Chia độ trễ thành từng phần (RQ2)
Đo bằng `evaluation/latency_bench.py`, bổ sung các phần còn thiếu:

| Phần | Cách đo |
|---|---|
| Chờ nhìn thêm | (W − 1 − f) / framerate, theo hình học cửa sổ |
| Chờ quyết định | Theo chính sách: d giây với `peak<d>` |
| Trích đặc trưng | **Cần thêm:** thời gian trích TimeSformer hoặc Baidu cho 1 giây video trên GPU |
| Model spotting và caption | Batch 1, GPU và CPU, p50 / p90 |
| LLM | Thời gian đến token đầu tiên, `--api_trials`, nhiều lần, nhiều giờ trong ngày |
| TTS | Thời gian đến byte âm thanh đầu tiên; với Gọi đọc sẵn thì bằng 0 |
| Chờ câu đang phát | Từ timeline thật với độ dài audio thật, kịch bản trực tiếp (sự kiện rơi vào giây bất kỳ) |

### 9.2 Luồng NO: không có đáp án, đánh giá theo ràng buộc

**Nguyên tắc:** luồng NO là bài toán sinh mở, nhiều câu khác nhau đều đúng. **Không so câu NO với lời bình luận viên thật ở cùng thời điểm.** Đánh giá có 3 lớp.

#### 9.2.1 Lớp 1 (chính): chấm từng câu, không cần audio gốc

| Trục | Câu hỏi | Cách đo | Tự động? |
|---|---|---|---|
| **Đúng sự thật** | Câu có khớp nguồn dữ kiện không? | Tách câu thành các khẳng định (LLM hoặc theo dòng FACT của câu khuôn), đối chiếu **K**₀. Ra tỷ lệ khẳng định đúng và tỷ lệ câu bịa (kiểu FactScore). | Có; kiểm tra tay khoảng 200 câu để đo độ chính xác của bộ chấm |
| **Đúng thời điểm** | Câu có đúng với trạng thái trận *thật* tại τ không? | Dựng **trạng thái thật Sₜ** từ nhãn: tỷ số (Goal), cầu thủ trên sân (đội hình + Substitution, khớp mã cầu thủ trong caption `identified`), thẻ, phút, hiệp. Mỗi khẳng định được xếp loại: **hợp lệ / lộ tương lai** (dùng thông tin chỉ có sau τ) **/ lỗi thời** (trái với Sₜ, ví dụ "still goalless" khi đã có bàn). | Có |
| **Lỗi lan truyền** | Câu sai vì YES bỏ sót hoặc báo nhầm? | Câu lỗi thời được chia hai nhóm: Ŝₜ ≠ Sₜ (lỗi do YES) và Ŝₜ = Sₜ (lỗi do NO) | Có |
| **Đúng lúc nói** | NO có nói đè sự kiện quan trọng không? | **Tỷ lệ nói đè:** % sự kiện quan trọng (Goal, Penalty, cards) có câu NO đang phát trong [*t*ₑ − 2, *t*ₑ + k] giây | Có |
| **Hợp ngữ cảnh** | Nội dung có hợp giai đoạn trận không? | LLM chấm theo thang 1–5 (G-Eval) với đầu vào là phút, Ŝₜ, sự kiện gần nhất. Báo độ khớp với người chấm. | Bán tự động |
| **Đa dạng, không lặp** | Có lặp dữ kiện trong 90 phút không? | distinct-1/2, self-BLEU, số dữ kiện nhắc lại, khoảng cách trung bình giữa hai lần nhắc cùng một dữ kiện | Có |

**Ví dụ chấm:**

| Phút | Câu NO | Đúng sự thật | Đúng thời điểm | Đúng lúc nói |
|---|---|---|---|---|
| 3' | "Anthony Taylor is the man in the middle tonight." | Khớp `referee` | Hợp lệ | Không có sự kiện gần |
| 30' | "Pedro will come on later." | — | **Lộ tương lai** (vào sân phút 60) | — |
| 70' | "Still goalless here at Stamford Bridge." | — | **Lỗi thời** (có bàn phút 55) | — |
| 55' | (kể chuyện đối đầu đúng lúc có bàn thắng phút 55) | Đúng | Hợp lệ | **Nói đè** |

#### 9.2.2 Lớp 2 (phụ): so với bình luận viên thật **ở mức phân bố trên cả trận**
Dữ liệu: SoccerNet-Echoes ⚠️. Không ghép từng câu.

| So sánh | Cách đo |
|---|---|
| **Nhịp nói** | Tỷ lệ thời gian có lời theo phút; phân bố độ dài khoảng lặng và độ dài câu. Khoảng cách Wasserstein-1 giữa NO + YES và người thật. |
| **Loại nội dung** | LLM gán loại cho mỗi câu (diễn biến / bối cảnh đội / cầu thủ / đối đầu / giải đấu / chiến thuật / chỉ số / tán gẫu). So phân bố theo giai đoạn (0–15', 15–45', 45–75', 75–90+') bằng khoảng cách Jensen–Shannon. |
| **Loại dữ kiện được chọn** | Trên cả trận, người thật nhắc những loại dữ kiện nào (trọng tài, sân, sơ đồ, đội trưởng…)? NO có nhắc các loại đó không? Ra precision / recall theo **loại dữ kiện**, không theo thời điểm. |
| **Mở đầu và kết thúc** | Video SoccerNet được cắt gần lúc bóng lăn, nên Echoes ít câu mở đầu. Phần này chấm bằng **danh sách kiểm tra** (giải đấu, hai đội, sân, ý nghĩa trận, đội hình) cộng người chấm. |

So nghĩa với câu thật trong cùng cửa sổ thời gian (BERTScore) chỉ báo trong phụ lục, kèm giải thích vì sao chỉ số này yếu.

#### 9.2.3 Lớp 3 (quyết định): người nghe chấm (xem 9.3)

### 9.3 Người chấm (RQ5)
- **Hệ thống so sánh:**
  - **S1:** chỉ YES (thưa);
  - **S2:** YES + NO câu khuôn;
  - **S3:** YES + NO có LLM (hệ thống đầy đủ, Call-then-Elaborate);
  - **S4:** bản ghi lời bình luận viên thật, **đọc lại bằng cùng giọng TTS**. Đây là mức trần của con người; dùng chung giọng để người chấm chỉ so nội dung.
- **Đoạn chấm:** khoảng 20 đoạn, mỗi đoạn 2–3 phút, từ tập test. Chia đều: đầu trận, giữa hiệp ít sự kiện, quanh bàn thắng, cuối trận.
- **Tiêu chí, thang 1–5:**
  - tự nhiên;
  - có thông tin;
  - đúng lúc;
  - đúng dữ kiện (người chấm được xem bảng dữ kiện);
  - "giống bình luận truyền hình thật".
  
  Thêm phần so cặp S3 với S2 và S3 với S4.
- **Quy mô:** ít nhất 10 người chấm. Đo độ đồng thuận bằng Krippendorff's α. Kiểm định Wilcoxon có ghép cặp.

### 9.4 Phương án so sánh và ablation

| Nhóm | Cấu hình |
|---|---|
| **Phương án so sánh** | B1: model hiện tại (f = 15) chạy theo luồng, `peak3` · B2: model nhân quả (f = 0), nói một nhịp · B3: phát hiện hành động trực tuyến (spotter 17 lớp, không caption) + câu khuôn · B4 (tùy chọn, nếu có video gốc và GPU): video-LLM theo luồng (LiveCC / VideoLLM-online) |
| **Ablation Call-then-Elaborate** | − audio đọc sẵn · − cắt ngang · − chính sách học được (thay bằng ngưỡng cố định) · − đầu 17 lớp |
| **Ablation luồng NO** | Chỉ câu khuôn · LLM tự do (không khuôn, không `check()`) · LLM + khuôn · LLM + khuôn + `check()` · Ŝₜ từ YES so với Sₜ thật (mức trần khi YES hoàn hảo) |
| **Bộ phát hiện hoàn hảo** | Điểm giả lập trên nhãn: đo mức độ trễ thấp nhất do riêng việc chờ nhìn thêm và chờ quyết định gây ra |

### 9.5 Bảng và hình dự kiến
- **Bảng 1:** kết quả offline của model nền so với kết quả đã công bố.
- **Bảng 2:** mAP và METEOR theo f, từng lớp sự kiện (RQ1).
- **Hình 1:** đường Recall@δ của các chính sách; đường Pareto giữa độ trễ p50, recall và tỷ lệ gọi sai.
- **Hình 2:** cột chồng chia độ trễ thành từng phần, cho B1, B2 và Call-then-Elaborate (RQ2).
- **Bảng 3:** Call-then-Elaborate so với các phương án và ablation (RQ3).
- **Bảng 4:** đánh giá luồng NO, lớp 1 và lớp 2 (RQ4).
- **Bảng 5:** điểm người chấm (RQ5).
- **Hình 3:** ví dụ timeline một đoạn trận (YES, NO, cắt ngang); Brazil–Norway làm ví dụ ngoài miền dữ liệu.
- **Phụ lục:** độ lệch giờ caption so với v2; ví dụ lỗi; prompt; thang chấm.

---

## 10. Kết quả sơ bộ đã có

### 10.1 Độ trễ với bộ phát hiện hoàn hảo
`latency_bench`, 10 trận caption-2024 local, ngưỡng 0.4, khoan dung ±15 giây, nhãn caption:

| Chính sách | Chờ nhìn thêm 14 giây (như hiện tại): độ trễ p50 | Nhân quả (`--lookahead 0`): độ trễ p50 | Recall |
|---|---|---|---|
| peak1 | 15 giây | 1 giây | 0,98 |
| peak3 | 17 giây | 3 giây | 0,98 |
| peak5 | 19 giây | 5 giây | 0,98 |

**Nhận xét:** kể cả khi model không sai lần nào, kiến trúc hiện tại vẫn trễ ≥ 15 giây chỉ vì hình học cửa sổ. Kết quả này ủng hộ giả thuyết của RQ2.

### 10.2 Chờ câu đang phát
Timeline NO giả lập v8.0 của Brazil–Norway:
- 38% số giây rơi vào lúc một câu NO đang phát;
- khi đó sự kiện chờ p50 3,7 giây, p90 8,2 giây;
- con số này còn là ước lượng theo số từ.

### 10.3 Luồng YES trên trận ngoài miền (Brazil–Norway, YES v7.8)
- 103 phát hiện, mọi nhãn là "comments", độ tin cậy cố định 0,8;
- bắt 0/3 bàn thắng, báo nhầm 1 thẻ, bắt 3/8 lần thay người;
- 46 caption về phạt góc trong khi trận có 10 quả.

Đây là động lực cho đầu 17 lớp và cho việc báo cáo kết quả trên SoccerNet trước.

### 10.4 Luồng NO chế độ trực tiếp (v8.0)
- 0 câu lộ thông tin theo `leak_check` (dò bằng regex, chưa kiểm chứng tay);
- tỷ lệ có lời khoảng 40%;
- vẫn lặp dữ kiện sau khoảng phút 20.

---

## 11. Hạn chế và rủi ro

| Hạn chế / rủi ro | Mức | Cách xử lý / cách viết trong bài |
|---|---|---|
| Đặc trưng 1 khung hình/giây, không nhận diện được cầu thủ: câu Gọi không có tên | Cố hữu | Ghi vào Limitations; tên chỉ đến từ **K**₀ khi chắc chắn (ví dụ thay người đã biết) |
| Chỉ có giải châu Âu 2014–2017, tiếng Anh | Cố hữu | Brazil–Norway làm ví dụ ngoài miền dữ liệu, chỉ định tính |
| LLM có thể đã biết kết quả các trận 2014–2017 | Rủi ro | Trục "đúng thời điểm" bắt được câu lộ; báo riêng LLM tự do và LLM có khuôn |
| Chạy nhân quả làm chất lượng giảm mạnh | Rủi ro, nhưng cũng là phát hiện | Báo đường cong theo f; Call-then-Elaborate giữ được chất lượng nhờ nhịp nói tiếp |
| Echoes không phủ hết, nhiều ngôn ngữ | Rủi ro ⚠️ | Dùng tập con có bản tiếng Anh hoặc bản dịch; lớp 2 chỉ là phụ |
| Thước đo "hợp ngữ cảnh" do LLM chấm | Rủi ro | Kiểm chứng với người chấm, báo độ tương quan |
| Đo LLM và TTS phụ thuộc mạng | Cố hữu | Nhiều lần, nhiều thời điểm; báo kèm Kokoro chạy tại chỗ |
| Chưa mô hình hóa độ trễ luồng phát sóng (ingest, giải mã) | Cố hữu | Ghi rõ; chỉ đo độ trễ từ lúc có khung hình |
| Không công bố được video (NDA) | Cố hữu | Chỉ dùng đặc trưng và nhãn SoccerNet công khai; công bố code, ID trận và giờ đã căn lại |
| Đạo đức: bình luận máy có thể sai, đọc sai tên | — | Có bộ kiểm tra; ghi rõ cho người xem đây là bình luận do máy tạo |

---

## 12. Kế hoạch thời gian và nơi nộp ⚠️

| Tuần | Việc |
|---|---|
| 1 | Bước 0–2: dữ liệu, căn lại giờ, phương án offline |
| 2–4 | Bước 3: cửa sổ lệch, đầu 17 lớp (train trên Colab) |
| 5 | Bước 4: chính sách cam kết |
| 6–7 | Bước 5–6: Call-then-Elaborate, luồng NO trên SoccerNet |
| 8–9 | Bước 7–8: đánh giá YES, độ trễ, NO |
| 10–11 | Bước 9: người chấm, ví dụ minh họa |
| 12 | Viết bài |

**Nơi nộp (kiểm tra lại hạn chính xác):**
- **ACM MM 2027 main track:** bản đầy đủ, hạn thường khoảng tháng 4.
- **CVsports @ CVPR 2027:** bản ngắn, hạn thường khoảng tháng 3.
- **Phần luồng NO và đánh giá** có thể tách thành bài cho ACL/EMNLP qua ARR.

---

## 13. Checklist trước khi nộp
- [ ] Tải đủ 471 trận và Labels-v2; công bố danh sách trận và giờ đã căn lại
- [ ] Chọn mọi ngưỡng và siêu tham số trên valid; chỉ chạy test một lần
- [ ] Bootstrap theo trận cho mọi con số chính; kiểm định có ghép cặp
- [ ] Khớp một-một và tol nhỏ (5 giây với v2) cho thước đo độ trễ
- [ ] Đo độ trễ có cả trích đặc trưng và độ dài audio thật
- [ ] Kiểm tra tay bộ chấm tự động: khoảng 200 câu NO, báo độ chính xác
- [ ] Người chấm: ít nhất 10 người, có S4 (lời thật đọc lại bằng cùng giọng), báo độ đồng thuận
- [ ] Tra công trình liên quan 2025–2026 (streaming captioning, sports commentary LLM, Echoes)
- [ ] Không đưa key, dữ liệu NDA hay video vào bản công bố
