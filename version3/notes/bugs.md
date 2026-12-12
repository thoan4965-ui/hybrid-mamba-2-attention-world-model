# Lỗi đã biết

| Mã | Vị trí | Mô tả | Trạng thái |
|---|---|---|---|
| B1 | `module.py` | LayerNorm nội bộ trong Attention/FeedForward → AdaLN bị chuẩn hóa lần 2 | Đã sửa code — chờ test |
| B2 | `module.py` | Nhánh Mamba-2 có RMSNorm nội tại; nhánh Attention bị double pre-norm → bất đối xứng | Đã sửa code — chờ test |
| B3 | `module.py` | `Mamba2Transformer` làm `norm(output_proj(x))` | Đã sửa code — chờ test |
| B4 | `jepa.py` | Rollout chỉ 3 khung, reset trạng thái mỗi bước | Đã sửa code — chờ test |
| B5 | `jepa.py` | `history_size=3` hardcode | Đã sửa code — chờ test |
| B6 | `jepa.py` | `goal.pop("action")` vô điều kiện | Đã sửa code — chờ test |
| B7 | `train.py` | Split theo cửa sổ, lẫn episode | Đã sửa code — chờ test |
| B8 | `utils.py`, `train.py`, `eval.py` | Normalizer fit toàn dataset; eval ddof=0 | Đã sửa code — chờ test |
| — | `utils.py` | `repo_id` hardcode | Đã sửa code — chờ test |

## Ghi chú

- Chi tiết sửa: `docs/01_ke_hoach/` và kế hoạch chính.
- Không xóa lỗi khỏi bảng khi chưa có test xác nhận.
