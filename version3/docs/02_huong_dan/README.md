# Hướng dẫn

## Cài đặt

- [ ] Môi trường Python, PyTorch, CUDA.
- [ ] `mamba_ssm` v2.3.1 + `causal_conv1d`.
- [ ] `stable-worldmodel`, `stable-pretraining`.
- [ ] `lerobot`, `mujoco<3.12`.
- [ ] DINOv2 (HF/timm).

## Huấn luyện

- [ ] Mô phỏng: `python train.py data=pusht model=...`.
- [ ] Robot: chuẩn bị feature cache, train predictor.
- [ ] Ghi log: commit, config, seed, GPU.

## Đánh giá

- [ ] Eval mô phỏng: 50 đoạn, 3 hạt giống.
- [ ] Eval robot: 20–30 lần thử/model.
- [ ] Đo thời gian: tách compile, tắt video.

## Build báo cáo

Xem `report/build/README.md`.

## Quy ước

- Mỗi lệnh dài ghi vào script, không chạy tay.
- Kết quả lưu vào `experiments/`.
- Không sửa số trong báo cáo bằng tay; sinh từ `report/tables/raw`.
