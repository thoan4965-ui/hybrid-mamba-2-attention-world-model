# version3 — Mô hình thế giới JEPA cho tay máy SO-ARM101

## Mục đích

Kho lưu trữ **tất cả** cho dự án mới: mã nguồn, báo cáo, paper, dữ liệu, hình ảnh, video, hướng dẫn và kết quả thí nghiệm.

Hướng nghiên cứu:

1. **Mô phỏng (phương pháp):** so sánh có kiểm soát A / B / C trên Push-T.
2. **Robot thật (triển khai):** SO-ARM101 tay dẫn – tay bám, 2 camera, thu dữ liệu, huấn luyện, triển khai.
3. **Báo cáo mới:** tiếng Việt, form khoa học kỹ thuật, không dùng lại số cũ chưa kiểm chứng.

## Cấu trúc

```
version3/
├─ code/          # le-wm-v3 + baseline
├─ report/        # bản thảo, hình, bảng, build, output
├─ papers/        # PDF, link, tóm tắt paper
├─ docs/          # kế hoạch, hướng dẫn, phần cứng, giao thức, biên bản
├─ data/          # dữ liệu mô phỏng và robot
├─ hardware/      # ảnh, calib, camera, BOM
├─ experiments/   # config, log, kết quả, checkpoint
├─ assets/        # media thô
├─ notes/         # todo, ý tưởng, lỗi
└─ archive/       # báo cáo/code/data cũ
```

Chi tiết từng thư mục xem trong `README.md` của thư mục đó (nếu có) hoặc kế hoạch:

`C:\Users\duong\.opencode\plan\2026-12-12-KE-HOACH-v3-sim-robot-baocao.md`

## Quy ước

- **Code:** `code/le-wm-v3` là nơi sửa; `code/baselines` chỉ đọc.
- **Báo cáo:** chỉ viết trong `report/baocao.md`; hình đã chọn đặt trong `report/figures`; bảng sinh từ `report/tables/raw`.
- **Dữ liệu:** dữ liệu thô không sửa tay; mọi xử lý ghi vào `data/robot/processed` và metadata.
- **Ngôn ngữ báo cáo:** tiếng Việt; thuật ngữ lần đầu ghi `Việt (English/acronym)`.
- **Số liệu:** không dùng số cũ chưa kiểm chứng; mọi bảng phải có nguồn trong `experiments/` hoặc `report/tables/raw`.

## Trạng thái

- [x] Tạo cấu trúc `version3`
- [x] Copy `le-wm-v2.1` → `code/le-wm-v3`
- [x] Copy `le-wm-paper` → `code/baselines/le-wm-paper`
- [x] Clone Fast-LeWM → `code/baselines/fast-lewm` (commit `2fc3bca`, shallow)
- [x] Copy form cũ + báo cáo cũ vào `archive/old_report`
- [x] Tạo khung báo cáo, bảng thuật ngữ, tài liệu tham khảo
- [x] Tạo checklist media: `docs/01_ke_hoach/checklist_media.md`
- [x] Phase 1a: sửa code B1–B8 + test skeleton
- [x] Phase 1b: 10 unit tests pass trên Colab
- [x] Smoke A (AR) pass trên Colab T4; xem `code/le-wm-v3/SMOKE_REPORT.md`
- [ ] Smoke B/C: chờ môi trường có `mamba_ssm` (Vast/RunPod)
- [ ] Phase 2: mô phỏng A/B/C
- [ ] Phase 3: robot + dữ liệu
- [ ] Phase 4: huấn luyện trên robot
- [ ] Phase 5: triển khai
- [ ] Phase 6: hoàn thiện báo cáo

## Ghi chú

- Không commit dữ liệu lớn, checkpoint, video thô (xem `.gitignore`).
- Báo cáo cũ trong `archive/old_report` chỉ để tham khảo form; **không dùng số cũ**.
