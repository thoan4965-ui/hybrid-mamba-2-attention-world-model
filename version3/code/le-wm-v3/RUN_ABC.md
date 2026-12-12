# Lệnh chạy A/B/C (mô phỏng)

## A — AR baseline

```bash
python train.py data=pusht model=lewm seed=3072 output_model_name=lewm_ar
```

## B — Lai 3 khung (state ngắn, reset)

```bash
python train.py data=pusht model=mamba2_hybrid seed=3072 output_model_name=lewm_hybrid
```

## C — Lai trạng thái dài

```bash
python train.py --config-name=lewm_stateful seed=3072 output_model_name=lewm_stateful
```

Lưu ý:

- C dùng `config/train/data/pusht_stateful.yaml` (`num_steps=16`).
- Kiểm tra `num_steps * frameskip <= episode length` trước khi tăng.
- C cần `stateful: true` và `chunk_size: 3` (đã đặt trong `lewm_stateful.yaml`).
- B dùng `chunk_size: null` trong `mamba2_hybrid.yaml`.
- A/B/C phải dùng cùng seed, cùng split, cùng CEM config.

## Đánh giá

```bash
python eval.py --config-name=pusht policy=/path/to/weights.pt seed=3072
```

Eval sẽ đọc `normalizer_stats.json` cùng thư mục checkpoint.
