# yes_spot (v8.59 – v8.63): model bắt sự kiện cho luồng YES

Luồng YES dùng **2 model**:
- **spotter** E2E-Spot quyết định *có sự kiện gì, lúc nào* (17 loại của SoccerNet Labels-v2);
- **SoccerNarrate-7B** lo *lời bình*.

Thư mục này mới **đo spotter**, chưa ghép vào pipeline.

- **Model:** E2E-Spot (Hong và cộng sự, ECCV 2022). Code BSD-3: https://github.com/jhong93/spot.
- **Checkpoint:** `soccer_rny008gsm_gru_rgb` từ https://github.com/jhong93/e2e-spot-models.
  - Chỉ học tập **train** của SoccerNet-v2; valid chỉ dùng để chọn epoch.
  - Các trận test (Newcastle Utd 2-2 Chelsea là một) chưa từng được thấy.
  - **Không** dùng `soccer_challenge_*` khi chấm trên trận test: bản đó học cả train + valid + test.
- **Code của tác giả:** clone vào `../third_party/spot`, chỉ import, không sửa. Hai chỗ chỉnh khi chạy nằm trong `spot.py`:
  - GSM dùng `torch.cuda.FloatTensor` (cách cũ) → thay bằng `torch.zeros` trên đúng thiết bị;
  - không tải weight ImageNet.

  Cần `timm==0.6.13`.

| File | Việc |
|---|---|
| `frames.py` | Tách ảnh như script của tác giả: 1 ảnh mỗi `int(fps/2)` khung hình (25 fps → 2,083 ảnh/giây), 398×224, jpg |
| `spot.py` | Nạp model. **Live, không nhìn trước** (v8.60): `lookahead 0, live_step 1` → mỗi ảnh chấm bằng đoạn kết thúc ở chính nó; `events_online` nói ngay khi vượt ngưỡng, không rút lại. Offline như `test_e2e.py` (đoạn 100 ảnh chồng 50, NMS trên cả hiệp) nhìn trước ~24 s: chỉ tham khảo |
| `run_test.py` | Chấm với Labels-v2 (cửa sổ [-10, +20] s như bộ chấm YES, và ±5 s), cách B, cột SoccerNarrate cùng hiệp → `KET_QUA_SPOT_h<hiệp>.md` |
| `run_match.py` | (v8.61) Cả trận (2 hiệp), chế độ offline hoặc live: so **từng loại nhãn Labels-v2** của trận (recall, ±5 s, precision), theo hiệp, độ trễ; tuỳ chọn so với SoccerNarrate theo nhóm → `KET_QUA_TRAN_<chế độ>.md`, `nhan_<chế độ>.csv`, `du_doan_<chế độ>.csv` |
| `notebooks/colab_spot_newcastle_v8.61.ipynb` | 1 hiệp trên Colab GPU |
| `notebooks/colab_spot_match_newcastle_v8.61.ipynb` | Cả trận, offline + live, so với nhãn của trận, trên Colab GPU |
| `live_multi.py` | (v8.62) Một lượt live cho nhiều độ trễ L (khung chờ trước khi quyết định) + offline → `spot_events_h<hiệp>_<chế độ>.json` (t, t_said, nhãn, điểm; không có nhãn của trận) |
| `fuse.py` | (v8.62) **Ghép SoccerNarrate + E2E-Spot bằng luật**: E2E-Spot quyết định sự kiện và lúc nói; câu SoccerNarrate cùng loại đến kịp thì đọc câu đó, không thì câu mẫu của nhãn; bàn thắng / penalty / thẻ của SoccerNarrate phải được E2E-Spot xác nhận; P4 của E2E-Spot không đọc. Đầu ra cùng dạng `event_lines.build()` |
| `run_fused.py` | (v8.62) Pipeline local (Qwen3-4B NO + Qwen3-TTS, **không đổi**) với câu sự kiện đã ghép; `FUSE.md`, `fuse_report.json`, `yes/fuse_decisions.json` |
| `compare_fused.py` | (v8.62) Bảng so sánh các cấu hình (chỉ SoccerNarrate / ghép live L / offline / chỉ E2E-Spot) theo nhóm sự kiện, trên phần nghe được |
| `tests/test_fuse.py` | (v8.62) Test trên PC: live_multi = spot.infer, các luật ghép, cả chuỗi 5 phút (LLM giả, giọng giả) |
| `notebooks/colab_fuse_v8.64.ipynb` | (v8.64, thay `colab_fuse_newcastle_v8.63.ipynb`) Cả trận trên Colab GPU, **chỉ chạy bản ghép**: E2E-Spot **offline** (như paper) + chữ SoccerNarrate đã có → `fuse_offline` (Qwen3-4B NO + Qwen3-TTS + video) → chấm `KET_QUA_GHEP_v8.64.md`. `GAME` mặc định Brazil 1-2 Norway (chấm bằng timeline FIFA); Newcastle–Chelsea chấm bằng Labels-v2 như v8.63 |

Trên PC (CPU, khoảng 7,5 s mỗi đoạn 100 ảnh):

```bash
python -m yes_spot.run_test --video "<trận>/1_720p.mkv" --labels_dir "<trận>" --half 1 --out <out> \
    [--audio_timeline <lần chạy>/video/audio_timeline.json] [--sn_check <thư mục check_yes>] [--lookahead 0 --live_step 1]
```
