# Dữ liệu

## Nguồn

| Loại | Vị trí | Ghi chú |
|---|---|---|
| Mô phỏng | `data/sim/` | Push-T, TwoRoom; tải theo hướng dẫn LeWM |
| Robot thô | `data/robot/raw/` | Định dạng LeRobot; không sửa tay |
| Robot xử lý | `data/robot/processed/` | Feature cache, chuẩn hóa |
| Metadata | `data/robot/metadata/` | Danh sách đoạn, split, thống kê |

## Quy tắc

- Không sửa dữ liệu thô.
- Mỗi lần xử lý ghi script + ngày + commit.
- Split theo episode, lưu `split.json`.
- Không commit dữ liệu lớn; xem `.gitignore`.

## Metadata tối thiểu

- `episode_id`, `ngày thu`, `người thu`, `ánh sáng`, `vị trí vật`.
- `num_steps`, `fps`, `camera`, `success`.
- `split`: train/val/test.
