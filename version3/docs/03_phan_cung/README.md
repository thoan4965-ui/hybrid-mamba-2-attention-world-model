# Phần cứng

## SO-ARM101

- 1 tay dẫn (leader) + 1 tay bám (follower).
- Servo Feetech STS3215; bus servo.
- 6 khớp: 5 thân + 1 kẹp.
- Nguồn riêng cho servo; e-stop.

## Camera

- 1 camera trên cao: toàn cảnh bàn, vật, hộp đích.
- 1 camera cổ tay: nhìn gripper.
- USB 3.0, hub có nguồn; mount rigid.

## Checklist

- [ ] Lắp 2 tay, kiểm tra chiều từng khớp.
- [ ] Calib zero, lưu file vào `hardware/calib/`.
- [ ] Teleop mượt, không rung, không trễ.
- [ ] Gắn camera, kiểm tra sync và khung hình.
- [ ] Đo workspace, đặt giới hạn an toàn.
- [ ] Chạy thử 1 đoạn, xem video.

## Ảnh và tài liệu

- Ảnh lắp ráp: `hardware/photos/`.
- Ảnh camera/mount: `hardware/camera/`.
- BOM/STL: `hardware/soarm101/`.
