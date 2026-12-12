# Giao thức dữ liệu và đánh giá

## Task robot

- **Task:** pick-and-place: gắp khối vuông bỏ vào hộp.
- **Vật:** 3–4 cm; 3 vị trí ngẫu nhiên.
- **Đích:** hộp cố định.
- **Thời lượng:** 10–15 giây/đoạn; 10–20 Hz.
- **Thành công:** vật nằm trong hộp sau khi thả; timeout 60 giây.

## Thu dữ liệu

| Thông số | Giá trị |
|---|---|
| Số đoạn | 70–100 |
| Độ dài | 100–200 bước |
| Tần số | 10–20 Hz |
| Camera | trên cao + cổ tay |
| Đa dạng | 3 vị trí vật, 2 điều kiện ánh sáng, 2 người teleop |
| Split | 70% train / 15% val / 15% test theo episode |

## Kiểm tra chất lượng

- [ ] Xem lại 10% video.
- [ ] Loại đoạn lỗi: mất vật, camera rung, action bất thường.
- [ ] Ghi metadata: ngày, người thu, ánh sáng, vị trí vật.

## Đánh giá

- 20–30 lần thử/model, cùng điều kiện.
- Cùng vị trí vật, cùng ánh sáng, cùng người vận hành.
- Ghi video, log lỗi.
- Báo cáo: tỉ lệ thành công, khoảng tin cậy, thời gian.

## Quy tắc

- Không train trên test episode.
- Không sửa tay số liệu.
- Mọi bảng phải sinh từ `report/tables/raw`.
