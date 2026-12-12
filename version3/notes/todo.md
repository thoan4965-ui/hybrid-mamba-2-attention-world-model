# Việc cần làm

## Phase 0 — Nền

- [x] Tạo cấu trúc `version3`.
- [x] Copy code, baseline, form, báo cáo cũ.
- [x] Tạo khung báo cáo, glossary, references.
- [ ] Copy PDF paper vào `papers/pdf/`.
- [ ] Tạo `.gitignore` (đã có).
- [ ] Kiểm tra code chạy `py_compile`.

## Phase 1 — Sửa lỗi

- [x] B1: bỏ LayerNorm nội bộ Attention/FeedForward.
- [x] B2: cờ `mamba_rmsnorm`.
- [x] B3: norm trước output_proj.
- [x] B4: trạng thái dài + attention mask.
- [x] B5: history_size từ config.
- [x] B6: `pop("action", None)`.
- [x] B7: split theo episode.
- [x] B8: normalizer train-only + lưu stats.
- [x] repo_id từ env.
- [ ] Chạy test T1–T8 trên GPU (local thiếu torch/mamba).

## Phase 2 — Mô phỏng

- [ ] Train A/B/C, 3 hạt giống.
- [ ] Eval 50 đoạn, paired test.
- [ ] State probe.
- [ ] Đo lại timing.

## Phase 3 — Robot

- [ ] Lắp, calib, teleop.
- [ ] Gắn 2 camera.
- [ ] Thu 70–100 đoạn.
- [ ] Split + metadata.

## Phase 4 — Train robot

- [ ] DINOv2 frozen + cache.
- [ ] Train predictor.
- [ ] Progressive unfreezing.
- [ ] Chọn model.

## Phase 5 — Triển khai

- [ ] Tích hợp policy + CEM.
- [ ] An toàn, giới hạn.
- [ ] 20–30 lần thử.

## Phase 6 — Báo cáo

- [ ] Điền số.
- [ ] Vẽ hình tiếng Việt.
- [ ] Build PDF/DOCX.
- [ ] Soát ngôn ngữ.
