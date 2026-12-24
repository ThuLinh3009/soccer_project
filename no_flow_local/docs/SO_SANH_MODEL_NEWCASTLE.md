# So sánh 4 model của hệ thống bình luận: SoccerNarrate, E2E-Spot offline, Qwen3-4B, Qwen3-TTS

Trận đo: EPL 2015-09-26 **Newcastle Utd 2-2 Chelsea**, thuộc tập test của SoccerNet-v2. Không model nào được huấn luyện trên trận này.

## Nguồn số liệu

| Model | Lần đo | GPU | Phạm vi |
|---|---|---|---|
| SoccerNarrate-7B | `eval_half` v8.58 (lần chạy local-v8.56) | A100-SXM4-40GB (Colab) | Hiệp 1 |
| SoccerNarrate-7B | `check_yes` trên file `.vtt` v8.47, `timing.json` | L40S (RunPod) | Cả trận |
| E2E-Spot offline (`soccer_rny008gsm_gru_rgb`) | `yes_spot/run_match.py` v8.61 | GPU Colab (báo cáo không ghi loại) | Hiệp 1, hiệp 2, cả trận |
| Qwen3-4B-Instruct-2507 (vLLM) | `eval_half` v8.58 | A100-SXM4-40GB (Colab) | Hiệp 1 |
| Qwen3-TTS-12Hz-1.7B-CustomVoice (giọng Ryan) | `eval_half` v8.58 | A100-SXM4-40GB (Colab) | Hiệp 1 |

## 1. Bảng so sánh

| Tiêu chí | SoccerNarrate-7B | E2E-Spot offline | Qwen3-4B-Instruct-2507 | Qwen3-TTS 1.7B (Ryan) |
|---|---|---|---|---|
| **Luồng / vai trò** | YES: viết câu bình luận từ video | YES: bắt sự kiện | NO: viết câu lấp khoảng trống từ thông tin trước trận | Đọc thành giọng câu của cả YES và NO |
| **Số tham số** | 7B | 12,6M | 4B | 1,7B |
| **Đầu vào** | Video 720p | Ảnh 398×224, khoảng 2 ảnh/giây, mỗi lần 100 ảnh | Prompt + 1 thông tin trước trận | Câu chữ + giọng Ryan |
| **Đầu ra** | Câu chữ có giờ (`.vtt`), mỗi giây video một lần | Nhãn (17 loại Labels-v2) + giây + điểm tin cậy, không có câu chữ | 1 câu bình luận | File âm thanh `.wav` |
| **GPU đo** | A100-40GB (hiệp 1); L40S (cả trận) | GPU Colab | A100-40GB | A100-40GB |
| **Tốc độ** | **0,98 s tính cho 1 s video** trên A100 (nhanh hơn thời gian thực 1,02 lần); 0,77 s trên L40S | **0,02 s cho 1 s video** (khoảng 1 phút cho 45 phút video); cộng tách ảnh khoảng 1 phút mỗi hiệp | **0,24 s mỗi câu** (445 câu mất 4,5 phút, kể cả bật server) | **0,52 s cho 1 s lời nói** (nhanh hơn thời gian thực 1,93 lần) |
| **Độ ổn định** | Mỗi giây video: p50 1,0 s, **p90 2,2 s, max 4,0 s** (A100); p50 0,76 s, p90 0,91 s, max 1,8 s (L40S) | 0,52–0,58 s mỗi đoạn 100 ảnh | – | Câu khoảng 7 s mất khoảng 3,6 s mới có tiếng |
| **Thời gian nạp model** | 6 s | Vài giây | Bật vLLM 160 s | 22,6 s |
| **Recall** | Hiệp 1: 19,9%; cả trận: **22,7%** | Hiệp 1: 81,0%; cả trận: **77,2%** | – | – |
| **Precision** | Hiệp 1: 33,8%; cả trận: **34,5%** | Hiệp 1: 99,1%; cả trận: **97,1%** | – | – |
| **Recall ±5 s** | Hiệp 1: 8,1%; cả trận: 7,6% | Hiệp 1: 78,1%; cả trận: 75,4% | – | – |
| **Độ trễ so với sự kiện (p50)** | **+6,1 đến +6,7 s** | **−0,2 s** | Viết sẵn trước được | Cộng thêm khoảng 3–4 s mỗi câu |
| **Độ đúng của câu chữ** | Câu nền sai 37,2%. 42,3% tên cầu thủ được nhắc không có trong trận. Câu "bàn thắng" có thật 1/6 | Không có câu chữ | 269 câu được đọc: đúng **97,8%** (OK 88,5% + SOURCED 9,3%), sai 0,7%, không có nguồn 1,5%; lộ tương lai 0, lặp 0 | Chưa đo chất lượng giọng. Đọc 2,15–2,29 từ/giây; 2% câu phải đọc nhanh lên mức tối đa 1,25 lần |
| **Chạy live được không** | Vừa đủ thời gian thực trên A100, nhưng **p90 và max vượt 1 s nên bị dồn việc** | **Không**: nhìn trước khoảng 24 s. Chế độ live (0,1): recall 24,6%, precision 86,1%, 0,58 s cho 1 s video | Được: kho câu viết sẵn trước giờ bóng lăn | Được: nhanh hơn thời gian thực khoảng 2 lần |
| **Tải GPU ước tính khi live** | khoảng 0,98 | – (offline). Live (0,1): khoảng 0,58 | Không đáng kể | khoảng 0,43 (lời nói chiếm 83% thời lượng, chia cho 1,93) |
| **Đánh giá** | **Nút thắt cả về tốc độ lẫn độ đúng** | Bắt sự kiện tốt nhất, rất nhanh, nhưng chỉ dùng cho video đã quay xong | Nhanh và đúng | Đủ nhanh, nhưng làm tăng độ trễ và tốn GPU |

## 2. Bắt sự kiện theo hiệp: SoccerNarrate và E2E-Spot

Cửa sổ khớp chung: nhãn ở giây v được tính là bắt được nếu model báo trong [v − 10 s, v + 20 s].

| Phạm vi | Model | Số nhãn | Bắt được | Recall | Recall ±5 s | Số lần báo | Đúng / Sai | Precision | Độ trễ p50 |
|---|---|---|---|---|---|---|---|---|---|
| Hiệp 1 | SoccerNarrate | 136 | 26 | 19,1% | 3,7% | 75 | 21 / 48 (+6 cần xem video) | 30,4% | +7,5 s |
| Hiệp 1 | E2E-Spot offline | 137 | 111 | 81,0% | 78,1% | 108 | 107 / 1 | 99,1% | −0,2 s |
| Hiệp 1 | E2E-Spot live (0,1) | 137 | 32 | 23,4% | 19,0% | 36 | 30 / 6 | 83,3% | −0,5 s |
| Hiệp 2 | SoccerNarrate | 128 | 34 | 26,6% | 11,7% | 107 | 36 / 60 (+11) | 37,5% | +4,9 s |
| Hiệp 2 | E2E-Spot offline | 131 | 96 | 73,3% | 72,5% | 102 | 97 / 5 | 95,1% | −0,2 s |
| Hiệp 2 | E2E-Spot live (0,1) | 131 | 34 | 26,0% | 21,4% | 36 | 32 / 4 | 88,9% | −0,4 s |
| Cả trận | SoccerNarrate | 264 | 60 | 22,7% | 7,6% | 182 | 57 / 108 (+17) | 34,5% | +6,1 s |
| Cả trận | E2E-Spot offline | 268 | 207 | 77,2% | 75,4% | 210 | 204 / 6 | 97,1% | −0,2 s |
| Cả trận | E2E-Spot live (0,1) | 268 | 66 | 24,6% | 20,1% | 72 | 62 / 10 | 86,1% | −0,4 s |

Số SoccerNarrate hiệp 1 ở bảng này (19,1% / 30,4%) đo trên file `.vtt` v8.47. Số ở mục 1 (19,9% / 33,8%) đo trên file `.vtt` của lần chạy v8.56. Hai lần chạy là hai file khác nhau nên số hơi lệch.

## 3. Bắt sự kiện theo từng loại nhãn: cả trận (bắt được / số nhãn)

| Nhãn | SoccerNarrate | E2E-Spot offline | E2E-Spot live (0,1) |
|---|---|---|---|
| Goal | 3/4 | **4/4** | 1/4 |
| Yellow card | **3/3** | **3/3** | 1/3 |
| Offside | 1/4 | **4/4** | 0/4 |
| Substitution | 0/6 | **2/6** | 0/6 |
| Corner | **10/10** | 8/10 | 4/10 |
| Shots on target | 8/12 | **10/16** | 1/16 |
| Shots off target | **7/10** | 6/10 | 0/10 |
| Foul | 14/26 | **22/26** | 0/26 |
| Direct free-kick | 0/3 | **3/3** | **3/3** |
| Indirect free-kick | 8/27 | **11/27** | 4/27 |
| Kick-off | 0/6 | **2/6** | 0/6 |
| Clearance | 2/16 | **12/16** | 7/16 |
| Throw-in | 2/55 | **49/55** | 19/55 |
| Ball out of play | 2/82 | **71/82** | 26/82 |

SoccerNarrate nói sai sự kiện quan trọng trên cả trận: 15 lần báo bàn thắng sai, 6 penalty không có thật, 10 thẻ vàng không có thật.

## 4. Lưu ý khi đọc

- **Tốc độ chưa đo trên cùng một GPU.** E2E-Spot đo trên GPU Colab khác với A100. SoccerNarrate trên A100 (0,98) lại chậm hơn trên L40S (0,77). Muốn so chính xác cần đo cả 4 model trên một máy.
- **Các model được đo bằng thước khác nhau vì làm việc khác nhau:**
  - SoccerNarrate và E2E-Spot: recall và precision so với nhãn Labels-v2 của trận. SoccerNarrate được chấm theo nhóm loại (ví dụ "cú sút" khớp cả sút trúng lẫn sút trượt), nên dễ hơn; E2E-Spot phải đúng tên nhãn. `check_yes` gộp 4 cú sút trúng đích trùng thời điểm với 4 bàn thắng, nên SoccerNarrate có 264 nhãn còn E2E-Spot có 268.
  - Qwen3-4B: kiểm tra từng thông tin trong câu (OK, SOURCED, WRONG, UNSUPPORTED).
  - Qwen3-TTS: chỉ đo tốc độ, chưa có điểm chất lượng giọng.
- **Metric gốc của E2E-Spot trong paper là average-mAP** (tight 61,82, loose 74,05, trung bình trên các trận test). Ở đây không dùng mAP, vì SoccerNarrate không có điểm tin cậy nên không tính được mAP, và bình luận thật chỉ dùng một ngưỡng.
- **E2E-Spot offline nhìn trước khoảng 24 s**, nên chỉ là mức trần, dùng cho video đã quay xong. Chạy live không nhìn trước là chế độ (0,1).
- **Các model đang chạy lần lượt, không cùng lúc.** Cột tải GPU khi live chỉ là ước tính bằng cách cộng các số đo riêng lẻ. Tổng ước tính khi live trên một GPU: SoccerNarrate 0,98 + TTS 0,43 + E2E-Spot live 0,58 ≈ 2,0, tức không kịp thời gian thực nếu chưa tối ưu.
