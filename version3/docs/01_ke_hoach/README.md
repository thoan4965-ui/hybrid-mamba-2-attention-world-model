# Kế hoạch

Kế hoạch chính:

`C:\Users\duong\.opencode\plan\2026-12-12-KE-HOACH-v3-sim-robot-baocao.md`

## Trạng thái

- [x] Chốt hướng: mô phỏng (phương pháp) → robot thật (triển khai) → báo cáo mới.
- [x] Chốt thư mục `D:\ai_training\version3`.
- [x] Chốt form: file cũ trong `report/template/`.
- [x] Bỏ tay bionic V0.
- [x] Không deadline cứng; ưu tiên chất lượng.
- [x] Phần cứng: 1 tay dẫn + 1 tay bám SO-ARM101; 2 camera.

## Mốc nội bộ

| Phase | Nội dung | Đầu ra |
|---|---|---|
| 0 | Tạo nền, copy code, archive | Thư mục + README |
| 1 | Sửa B1–B8 + test | Code + test pass |
| 2 | Mô phỏng A/B/C | Bảng kết quả + CI |
| 3 | Robot + dữ liệu | Calib + 70–100 đoạn |
| 4 | Huấn luyện robot | Model + log |
| 5 | Triển khai | 20–30 lần thử |
| 6 | Báo cáo | PDF/DOCX |
