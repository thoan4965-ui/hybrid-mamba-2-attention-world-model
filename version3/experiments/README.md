# Thí nghiệm

```
experiments/
├─ sim/
│  ├─ configs/   # config đã dùng
│  ├─ logs/      # log huấn luyện, eval
│  └─ results/   # bảng, json tổng hợp
├─ robot/
│  ├─ configs/
│  ├─ logs/
│  └─ results/
└─ checkpoints/  # không commit; xem .gitignore
```

## Quy tắc

- Mỗi run một thư mục: `YYYY-MM-DD_<arm>_<seed>_<gpu>`.
- Lưu `config.yaml`, `commit.txt`, `metrics.json`, `stdout.log`.
- Không ghi đè run cũ; tạo run mới.
- Kết quả trong `report/tables/raw` phải trỏ về run tương ứng.
