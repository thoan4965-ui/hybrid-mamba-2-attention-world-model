# Test

## Chạy

```bash
pip install pytest
pytest -q tests
```

## Yêu cầu môi trường

- `torch`
- `einops`
- `stable_pretraining` (cho `test_utils.py`)
- `mamba_ssm` (cho test liên quan Mamba-2; hiện test module chỉ dùng Attention/FF)

## Ghi chú

- Local Windows hiện thiếu `torch`/`mamba_ssm`/`stable_pretraining`; test chưa chạy được.
- Chạy trên Colab/Vast trước khi train.
- T1–T8 tương ứng kế hoạch:
  - T1: không còn LN nội bộ.
  - T2: AdaLN nhạy với shift/scale.
  - T3: B3 thứ tự norm (chưa có test runtime; kiểm tra code).
  - T4: rollout/prefix/mask.
  - T5: `get_cost` không có action.
  - T6: normalizer train-only + clamp.
  - T7: repo env (kiểm tra thủ công).
  - T8: smoke train step (chưa có).
