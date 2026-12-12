# Checklist media và dữ liệu cho báo cáo

> Mục đích: không quên thu thập hình ảnh, video, bảng, dữ liệu thô trong lúc làm thí nghiệm; đủ bộ để viết báo cáo.
> Quy tắc: **thu ngay cái không tái tạo được**; biểu đồ/bảng sinh sau từ raw.

## 0. Quy tắc chung

- **Raw vs final:**
  - Raw: `assets/images_raw/`, `assets/videos_raw/`, `experiments/*/logs/`, `data/*/raw/`.
  - Final: `report/figures/`, `report/videos/`, `report/tables/md/`.
- **Tên file:**
  - `fig_01_kien_truc.svg`
  - `bang_01_ket_qua_sim.md`
  - `demo_01_pick_place.mp4`
  - `run_YYYYMMDD_<arm>_<seed>_<gpu>/`
- **Định dạng:**
  - Sơ đồ: SVG + PNG 300 dpi (hoặc PDF vector).
  - Biểu đồ: PNG 300 dpi hoặc SVG.
  - Ảnh: JPG/PNG gốc.
  - Video: MP4 H.264, 720p, < 50 MB.
  - Bảng: CSV/JSON raw + Markdown sinh tự động.
- **Metadata mọi lần chụp/quay:** ngày, người làm, thiết bị, điều kiện.
- **Không tái tạo được:** lắp ráp, đấu dây, calib, teleop, thu data, lỗi thực tế → thu ngay.

---

## A. Phần cứng — thu ngay khi lắp

| # | Nội dung | Định dạng | Nơi lưu | Trạng thái |
|---|---|---|---|---|
| A1 | Ảnh bộ kit trước khi lắp | JPG | `hardware/photos/` | [ ] |
| A2 | Ảnh từng bước lắp (5–10 ảnh) | JPG | `hardware/photos/` | [ ] |
| A3 | Ảnh 2 tay leader/follower hoàn chỉnh, 4 góc | JPG | `hardware/photos/` | [ ] |
| A4 | Ảnh servo, bus, nguồn, e-stop | JPG | `hardware/photos/` | [ ] |
| A5 | Ảnh mount camera trên cao + cổ tay | JPG | `hardware/camera/` | [ ] |
| A6 | Ảnh góc nhìn thực tế của 2 camera | PNG | `hardware/camera/` | [ ] |
| A7 | Ảnh bàn làm việc, vật, hộp đích | JPG | `hardware/photos/` | [ ] |
| A8 | Ảnh màn hình calib zero | PNG | `hardware/calib/` | [ ] |
| A9 | File calib JSON | JSON | `hardware/calib/` | [ ] |
| A10 | BOM, STL, thông số servo | PDF/CSV | `hardware/soarm101/` | [ ] |
| A11 | Sơ đồ đấu dây (vẽ lại) | SVG | `assets/diagrams/` | [ ] |
| A12 | Video timelapse lắp ráp (tuỳ chọn) | MP4 | `assets/videos_raw/` | [ ] |

---

## B. Sơ đồ / SVG — vẽ trước khi viết

| # | Nội dung | Định dạng | Nơi lưu | Trạng thái |
|---|---|---|---|---|
| B1 | Sơ đồ JEPA tổng quát | SVG | `report/figures/01_kien_truc/` | [ ] |
| B2 | Sơ đồ AR baseline (Attention + MLP) | SVG | `01_kien_truc/` | [ ] |
| B3 | Sơ đồ block Hybrid Attention + Mamba-2 | SVG | `01_kien_truc/` | [ ] |
| B4 | Sơ đồ trạng thái dài: chunk 3, mask, carry | SVG | `01_kien_truc/` | [ ] |
| B5 | Sơ đồ Fast-LeWM (nếu dùng) | SVG | `01_kien_truc/` | [ ] |
| B6 | Sơ đồ data pipeline sim + robot | SVG | `02_he_thong/` | [ ] |
| B7 | Sơ đồ train → deploy | SVG | `02_he_thong/` | [ ] |
| B8 | Sơ đồ CEM planning | SVG | `02_he_thong/` | [ ] |
| B9 | Sơ đồ hệ thống camera + robot | SVG | `02_he_thong/` | [ ] |
| B10 | Timeline/Gantt (tuỳ chọn) | SVG | `02_he_thong/` | [ ] |

---

## C. Mô phỏng — thu khi chạy

| # | Nội dung | Định dạng | Nơi lưu | Trạng thái |
|---|---|---|---|---|
| C1 | Ảnh môi trường Push-T, TwoRoom | PNG | `assets/images_raw/sim/` | [ ] |
| C2 | Ảnh trajectory thành công | PNG | `assets/images_raw/sim/` | [ ] |
| C3 | Ảnh trajectory thất bại | PNG | `assets/images_raw/sim/` | [ ] |
| C4 | Training curve (loss, val) | PNG/SVG | `report/figures/03_ket_qua_sim/` | [ ] |
| C5 | Success rate A/B/C + CI | PNG/SVG | `03_ket_qua_sim/` | [ ] |
| C6 | Error growth vs horizon | PNG/SVG | `03_ket_qua_sim/` | [ ] |
| C7 | Timing per plan/episode | PNG/SVG | `03_ket_qua_sim/` | [ ] |
| C8 | State probe ON/OFF | PNG/SVG | `03_ket_qua_sim/` | [ ] |
| C9 | Ablation encoder/SIGReg | PNG/SVG | `03_ket_qua_sim/` | [ ] |
| C10 | Raw metrics JSON/CSV | JSON/CSV | `experiments/sim/results/` | [ ] |
| C11 | Config + seed + commit | YAML/TXT | `experiments/sim/configs/` | [ ] |
| C12 | Log huấn luyện/eval | LOG | `experiments/sim/logs/` | [ ] |

---

## D. Robot và dữ liệu — thu ngay

| # | Nội dung | Định dạng | Nơi lưu | Trạng thái |
|---|---|---|---|---|
| D1 | Ảnh camera overhead 5–10 cảnh | PNG | `assets/images_raw/robot/` | [ ] |
| D2 | Ảnh camera cổ tay 5–10 cảnh | PNG | `assets/images_raw/robot/` | [ ] |
| D3 | Video teleop 1–2 phút | MP4 | `assets/videos_raw/` | [ ] |
| D4 | Video thu data 3–5 đoạn | MP4 | `assets/videos_raw/` | [ ] |
| D5 | Ảnh vật ở 3 vị trí | JPG | `hardware/photos/` | [ ] |
| D6 | Ảnh hộp đích | JPG | `hardware/photos/` | [ ] |
| D7 | Ảnh 2 điều kiện ánh sáng | JPG | `hardware/photos/` | [ ] |
| D8 | Ảnh màn hình LeRobot dataset | PNG | `assets/images_raw/robot/` | [ ] |
| D9 | Metadata từng đoạn | CSV/JSON | `data/robot/metadata/` | [ ] |
| D10 | Split train/val/test | JSON | `data/robot/metadata/` | [ ] |
| D11 | Thống kê dataset | CSV/JSON | `data/robot/metadata/` | [ ] |
| D12 | Ảnh lỗi: rơi vật, kẹp trượt, va chạm | JPG/PNG | `assets/images_raw/robot/` | [ ] |

---

## E. Triển khai — thu khi eval robot

| # | Nội dung | Định dạng | Nơi lưu | Trạng thái |
|---|---|---|---|---|
| E1 | Video 5–10 lần thành công | MP4 | `report/videos/` | [ ] |
| E2 | Video 5 lần thất bại | MP4 | `report/videos/` | [ ] |
| E3 | Ảnh before/after | JPG | `assets/images_raw/robot/` | [ ] |
| E4 | Log CEM: cost, action, latency | JSONL/CSV | `experiments/robot/logs/` | [ ] |
| E5 | Ảnh giao diện API/cloud (nếu dùng) | PNG | `assets/images_raw/` | [ ] |
| E6 | Ảnh robot đang chạy | JPG | `hardware/photos/` | [ ] |
| E7 | Bảng 20–30 lần thử | CSV | `experiments/robot/results/` | [ ] |
| E8 | Ảnh lỗi domain shift | PNG | `assets/images_raw/robot/` | [ ] |

---

## F. Bảng — mẫu cần điền

| # | Bảng | Cột tối thiểu | Nơi lưu | Trạng thái |
|---|---|---|---|---|
| F1 | Cấu hình mô hình | depth, heads, dim_head, d_state, expand, params | `report/tables/raw/` | [ ] |
| F2 | Dataset | số đoạn, số frame, fps, split, điều kiện | `report/tables/raw/` | [ ] |
| F3 | Kết quả sim A/B/C | arm, seed, success, CI, thời gian | `report/tables/raw/` | [ ] |
| F4 | Kết quả robot | model, số lần, success, lỗi | `report/tables/raw/` | [ ] |
| F5 | Timing | GPU, per plan, per episode, median/p95 | `report/tables/raw/` | [ ] |
| F6 | Ablation | encoder, SIGReg, state, prefix | `report/tables/raw/` | [ ] |
| F7 | So sánh paper | LeWM, Fast-LeWM, báo cáo | `report/tables/raw/` | [ ] |
| F8 | Phân tích lỗi | loại lỗi, số lần, nguyên nhân | `report/tables/raw/` | [ ] |
| F9 | Phần cứng/BOM | linh kiện, số lượng, giá | `report/tables/raw/` | [ ] |
| F10 | Thuật ngữ | Việt – Anh | `report/glossary.md` | [ ] |

Tất cả bảng: `report/tables/raw/*.csv` + `report/tables/md/*.md`.

---

## G. Video

| # | Video | Mục đích | Nơi lưu | Trạng thái |
|---|---|---|---|---|
| G1 | Lắp ráp timelapse | Phụ lục | `assets/videos_raw/` | [ ] |
| G2 | Teleop | Minh họa thu data | `assets/videos_raw/` | [ ] |
| G3 | Thu data | Minh họa pipeline | `assets/videos_raw/` | [ ] |
| G4 | Deploy thành công | Kết quả chính | `report/videos/` | [ ] |
| G5 | Deploy thất bại | Phân tích lỗi | `report/videos/` | [ ] |
| G6 | CEM planning visualization | Giải thích phương pháp | `report/videos/` | [ ] |
| G7 | So sánh AR vs Hybrid side-by-side | Kết quả | `report/videos/` | [ ] |

Phụ đề tiếng Việt; MP4 H.264; < 50 MB.

---

## H. Paper và tài liệu

| # | Nội dung | Nơi lưu | Trạng thái |
|---|---|---|---|
| H1 | PDF 10 paper | `papers/pdf/` | [ ] |
| H2 | Tóm tắt từng paper | `papers/notes/` | [ ] |
| H3 | Link arXiv/GitHub | `papers/links.md` | [x] |
| H4 | Hình từ paper (có cite) | `report/figures/` | [ ] |
| H5 | Bảng so sánh với paper | `report/tables/raw/` | [ ] |

---

## I. Metadata và tái lập

| # | Nội dung | Nơi lưu | Trạng thái |
|---|---|---|---|
| I1 | Commit hash | `experiments/*/commit.txt` | [ ] |
| I2 | Config YAML | `experiments/*/configs/` | [ ] |
| I3 | Seed, GPU, driver, CUDA, PyTorch, mamba_ssm | `experiments/*/env.txt` | [ ] |
| I4 | `pip freeze` | `experiments/*/requirements.txt` | [ ] |
| I5 | Ngày, người làm | metadata | [ ] |
| I6 | Calib file | `hardware/calib/` | [ ] |
| I7 | Split file | `data/robot/metadata/` | [ ] |
| I8 | Log lỗi | `notes/bugs.md` + `experiments/*/logs/` | [ ] |

---

## J. Báo cáo

| # | Nội dung | Nơi lưu | Trạng thái |
|---|---|---|---|
| J1 | Bìa, logo trường | `report/template/` | [x] |
| J2 | Mục lục, danh mục hình/bảng | sinh tự động | [ ] |
| J3 | QR code link video/repo | `report/figures/` | [ ] |
| J4 | Bảng thuật ngữ | `report/glossary.md` | [x] |
| J5 | Tài liệu tham khảo | `report/references.md` | [x] |
| J6 | Phụ lục cấu hình | `report/baocao.md` | [ ] |

---

## Ưu tiên "thu ngay" — không tái tạo được

1. Ảnh/video lắp ráp.
2. Ảnh đấu dây, nguồn, e-stop.
3. Ảnh mount camera + góc nhìn thật.
4. Màn hình calib + file calib.
5. Video teleop đầu tiên.
6. Video thu data 3–5 đoạn.
7. Ảnh vật 3 vị trí + hộp đích + 2 ánh sáng.
8. Ảnh lỗi thực tế.
9. Log CEM + video deploy.
10. Metadata từng buổi.
