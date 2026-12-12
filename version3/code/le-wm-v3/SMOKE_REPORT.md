# Smoke test report — 12/12/2026

## Môi trường

- Google Colab, Tesla T4 15 GB.
- Python 3.13.18, PyTorch 2.14.1+cu130, CUDA 13.0.
- `stable-pretraining` 0.1.8, `stable-worldmodel` (bản mới), `hdf5plugin`.
- Dataset: `pusht_expert_train.h5` (44 GB sau giải nén).

## Unit tests

| File | Kết quả |
|---|---|
| `tests/test_module.py` | pass |
| `tests/test_jepa.py` | pass |
| `tests/test_utils.py` | pass |
| **Tổng** | **10 passed** |

## Smoke A — AR baseline

Lệnh:

```bash
python train.py data=pusht model=lewm seed=3072 img_size=112 \
  trainer.max_epochs=1 trainer.devices=1 trainer.precision=32 \
  +trainer.limit_train_batches=2 +trainer.limit_val_batches=1 \
  loader.batch_size=2 loader.num_workers=2 \
  output_model_name=smoke_ar subdir=smoke_ar
```

Kết quả:

- Exit code 0.
- `fit/loss ≈ 0.272`, `validate/loss ≈ 0.141`.
- Checkpoint `weights_epoch_1.pt` đã ghi.
- `normalizer_stats.json` đã ghi.

## Lỗi phát hiện và sửa trong smoke

| # | Lỗi | Sửa |
|---|---|---|
| 1 | `get_column_stats` trả float64, test/normalizer lệch dtype | cast `.float()` |
| 2 | `stable_worldmodel` mới đăng ký format tên `hdf5`, không phải `h5` | `format="hdf5"` |
| 3 | `SaveCkptCallback` copy file khi `src == dst` → `SameFileError` | bỏ qua nếu cùng file |

## Smoke B/C — chưa chạy

- `mamba-ssm` build từ source **thất bại** trên Colab (Python 3.13 + torch 2.14 + CUDA 13.0).
- Cần môi trường pin đúng: Python 3.12, torch 2.10, wheel `mamba_ssm` cp312 (Vast/RunPod).
- Hoặc dùng custom image có sẵn mamba-ssm.

## Ghi chú dataset

- `download_data.py` cần `zstd` CLI; Colab thiếu → `apt-get install zstd`.
- File H5 44 GB; kiểm tra disk trước khi chạy full.
