# CHANGELOG V3 — sửa B1–B8

| Mã | Nội dung | Trạng thái |
|---|---|---|
| B1 | Bỏ LayerNorm nội bộ trong `Attention`/`FeedForward`; pre-norm chỉ ở block | Đã sửa |
| B2 | Giữ `RMSNormGated` của Mamba-2; thêm cờ `mamba_rmsnorm` | Đã sửa |
| B3 | `Mamba2Transformer`: `output_proj(norm(x))` | Đã sửa |
| B4 | `JEPA.rollout`: prefix + attention mask cục bộ; `Mamba2Predictor` `chunk_size` | Đã sửa |
| B5 | `history_size` lấy từ `predictor.num_frames` | Đã sửa |
| B6 | `goal.pop("action", None)` | Đã sửa |
| B7 | `train.py`: split theo episode | Đã sửa |
| B8 | Normalizer train-only + `normalizer_stats.json`; eval load lại | Đã sửa |
| — | `HF_REPO_ID` env; không hardcode repo | Đã sửa |

## Test

- T1–T8 skeleton trong `tests/`.
- `py_compile`/`compileall` OK.
- **Chưa chạy pytest** vì môi trường local thiếu `torch`, `mamba_ssm`, `stable_pretraining`.
- Cần chạy trên Colab/Vast:
  ```bash
  pip install pytest
  pytest -q tests
  ```

## Lưu ý checkpoint

- B1 làm đổi key `FeedForward.net`: checkpoint cũ không load strict.
- Giữ tag `v2.1-asrun-2026-12` cho bản cũ.
