# [TÊN ĐỀ TÀI]

> **Bản thảo khung.** Chưa điền số. Không dùng số cũ chưa kiểm chứng.
> Form tham khảo: `report/template/`.
> Kế hoạch: `C:\Users\duong\.opencode\plan\2026-12-12-KE-HOACH-v3-sim-robot-baocao.md`

## Tóm tắt

[Viết sau khi có kết quả: bài toán, phương pháp, kết quả chính, kết luận.]

## Mục lục

[AUTO_TOC]

---

## PHẦN 1: ĐẶT VẤN ĐỀ

### 1.1. Lí do chọn đề tài

[Trình bày bài toán lập kế hoạch hành động từ ảnh; hạn chế cuộn tự hồi quy; nhu cầu bộ dự đoán có trạng thái.]

### 1.2. Mục tiêu nghiên cứu

1. [Mục tiêu 1]
2. [Mục tiêu 2]
3. [Mục tiêu 3]

### 1.3. Đối tượng và phạm vi nghiên cứu

- **Đối tượng:** [mô hình thế giới JEPA, bộ dự đoán, tay máy SO-ARM101]
- **Phạm vi:** [mô phỏng Push-T; robot thật pick-and-place; 2 camera]
- **Không thuộc phạm vi:** [các nội dung cắt]

### 1.4. Giả thuyết khoa học

- **H1:** [trạng thái dài giúp giảm sai số khi tầm nhìn tăng]
- **H2:** [kiến trúc lai vượt AR trong cùng điều kiện]
- **H3:** [dự đoán tiền tố hành động giảm thời gian lập kế hoạch]

### 1.5. Phương pháp nghiên cứu

- Nghiên cứu lý thuyết: [JEPA, LeWM, Mamba-2, Fast-LeWM]
- Nghiên cứu thực nghiệm: [mô phỏng có kiểm soát; robot thật]
- Phân tích số liệu: [trung bình, độ lệch chuẩn, khoảng tin cậy, kiểm định]

---

## PHẦN 2: CƠ SỞ LÝ THUYẾT

### 2.1. Mô hình thế giới và JEPA

[Định nghĩa, kiến trúc, vì sao dự đoán trong không gian tiềm ẩn.]

### 2.2. LeWM và hạn chế của cuộn tự hồi quy

[LeWM, SIGReg, sai số tích lũy, chi phí lập kế hoạch.]

### 2.3. Mamba-2 và trạng thái rời rạc

[SSM, trạng thái, SSD, so sánh với trạng thái liên tục.]

### 2.4. Fast-LeWM và dự đoán tiền tố hành động

[Tiền tố hành động, giám sát dày, dự đoán song song.]

### 2.5. So sánh ba hướng

[Bảng so sánh: tự hồi quy / trạng thái / tiền tố.]

---

## PHẦN 3: PHƯƠNG PHÁP ĐỀ XUẤT

### 3.1. Mốc so sánh AR

[Kiến trúc, huấn luyện, suy diễn.]

### 3.2. Phương án lai Attention + Mamba-2

[Kiến trúc block, AdaLN, sửa lỗi chuẩn hóa, cấu hình.]

### 3.3. Phương án lai có trạng thái

[Cách mang trạng thái, chia nhóm, attention mask, tiền tố khi suy diễn.]

### 3.4. Phương án kết hợp tiền tố hành động

[Chỉ viết nếu triển khai; nếu không, ghi "hướng mở".]

### 3.5. Bộ mã hóa nền và tinh chỉnh tăng dần

[DINOv2 đóng băng, cache đặc trưng, mở băng dần, LR phân tầng.]

### 3.6. Hàm mất mát và chống suy biến

[MSE, SIGReg, ablation λ.]

---

## PHẦN 4: HỆ THỐNG THỰC NGHIỆM

### 4.1. Mô phỏng

[Push-T, cấu hình, hạt giống, ngân sách CEM.]

### 4.2. Robot thật

[SO-ARM101, tay dẫn – tay bám, 6 khớp, servo, nguồn, an toàn.]

### 4.3. Camera

[Camera trên cao, camera cổ tay, mount, ánh sáng, đồng bộ.]

### 4.4. Thu dữ liệu

[Task pick-and-place, số đoạn, tần số, split theo episode.]

### 4.5. Quy trình huấn luyện và triển khai

[Data → encoder → predictor → CEM → robot; sơ đồ luồng.]

---

## PHẦN 5: GIAO THỨC ĐÁNH GIÁ

### 5.1. Chỉ số

[Tỉ lệ thành công, sai số, thời gian, số lần can thiệp.]

### 5.2. Cách tính và kiểm định

[Mean ± std, khoảng tin cậy Wilson, McNemar, số lần thử.]

### 5.3. Đo thời gian

[Tách compile, warm-up, per plan, per episode; profiler.]

### 5.4. Thí nghiệm loại bỏ thành phần

[Encoder frozen/unfreeze; SIGReg; state ON/OFF; prefix ON/OFF.]

---

## PHẦN 6: KẾT QUẢ

### 6.1. Mô phỏng A/B/C

[Bảng: tỉ lệ thành công, khoảng tin cậy, thời gian. Số điền sau.]

### 6.2. Robot thật

[Bảng: best vs AR; số lần thử; lỗi.]

### 6.3. Thời gian lập kế hoạch

[Bảng: per plan, per episode; T4/5090 nếu có.]

### 6.4. Phân tích lỗi

[Ca thất bại, nguyên nhân, video.]

---

## PHẦN 7: THẢO LUẬN

### 7.1. Trạng thái có giúp không?

[Trả lời H1 bằng số; nếu không, ghi rõ.]

### 7.2. Kiến trúc lai có vượt AR không?

[Trả lời H2; phân biệt gain do kiến trúc hay do sửa lỗi.]

### 7.3. Tiền tố hành động có giúp không?

[Trả lời H3 nếu có; nếu không, ghi hướng mở.]

### 7.4. Giới hạn

[Data nhỏ, lệch miền, latency, chưa đủ thử nghiệm.]

---

## PHẦN 8: KẾT LUẬN VÀ HƯỚNG PHÁT TRIỂN

### 8.1. Kết luận

[3–5 kết luận, mỗi kết luận có số hoặc ghi "chưa đủ dữ liệu".]

### 8.2. Hướng phát triển

[Thu thêm dữ liệu, mở rộng task, tối ưu latency, kết hợp tiền tố.]

---

## TÀI LIỆU THAM KHẢO

[Xem `references.md`.]

## PHỤ LỤC

- Phụ lục A: Cấu hình huấn luyện.
- Phụ lục B: Bảng thuật ngữ.
- Phụ lục C: Đường dẫn mã nguồn và dữ liệu.
