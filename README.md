# Weed benchmark VN • Trần Đức Thịnh
Python 3.11 hoặc 3.12, Git. Chạy từ thư mục đã giải nén. Dùng CPU.
```
python -m pip install -r requirements.txt
git clone https://github.com/ptdkhoa/Peanut-dataset
git -C Peanut-dataset checkout ec8e68d19b15487c56a6cff6f309f822861b05f9
git clone https://github.com/guhnb/SRD-YOLO
git -C SRD-YOLO checkout dfe72f08c8e6cd8b9b6caf9444af54c2a6676b97
python field.py
git clone https://github.com/zhangchuanyin/weed-datasets
git -C weed-datasets checkout 1aeb5e250f5795f37ebdd0cd1e4f311506f0f15b
python classify.py
```
field.log ghi số liệu chạy thật. results/pixels.csv đếm pixel gốc, pixel_test.csv lưu ma trận nhầm lẫn theo từng ảnh kiểm tra (hàng là nhãn thật, cột là dự đoán), points.csv là sai số từ tâm khung tới điểm nhãn. Ảnh PNG thu nhỏ và kết quả phái sinh từ Peanut Dataset © 2023 Thi Hoang Yen Tran và Tran Dang Khoa Phan, CC BY-SA 4.0 https://creativecommons.org/licenses/by-sa/4.0/ . Bài báo Dense Multi-Scale Convolutional Network for Plant Segmentation, IEEE Access 11 (2023). Dữ liệu Zhang dùng phi thương mại. Không kèm kho dữ liệu gốc.

## CWFID và báo cáo
```
git clone https://github.com/cwfid/dataset
git -C dataset checkout 36290d0912a032f0bd1a5678ed55457ddafde217
python carrot.py
python report.py
```
CWFID chỉ dùng nghiên cứu phi thương mại. Haug & Ostermann, A Crop/Weed Field Image Dataset for the Evaluation of Computer Vision Based Precision Agriculture Tasks, DOI 10.1007/978-3-319-16220-1_8. Ảnh 28 chỉ dùng huấn luyện. SRD-YOLO dùng nhãn công khai, chưa chạy YOLO. UAV https://data.mendeley.com/datasets/vt4s83pxx6/1 mới kiểm tra thông tin, tải ảnh bị HTTP 403.

## Kiểm tra nhanh
Mở BaoCaoCoDai.html ngoại tuyến hoặc sau khi cài requirements chạy python report.py trong thư mục gốc. Tệp báo cáo đọc các CSV đã lưu và 3 ảnh minh họa trong samples. Phần diễn giải theo phiên bản dữ liệu đã ghim. class.log, carrot.log và field.log là nhật ký gốc. predictions.csv ghi dự đoán theo từng ảnh thử. Trong phép thử chéo, nhãn lettuce được dùng cho mọi cây trồng. excluded.csv ghi đường dẫn ảnh bị loại và ảnh có cùng đầu vào. Phiên bản thử nghiệm Python 3.12.16.

## Xuất bản riêng tư
Giải nén vào thư mục mới. Cần Git và GitHub CLI. Chạy trong PowerShell:
```
powershell -ExecutionPolicy Bypass -File .\publish.ps1
```
Script xác minh tài khoản trdcthinh, tạo kho riêng tư mới weed-benchmark-vn. Nếu kho tồn tại, script dừng, không ghi đè. Không kèm các kho ảnh gốc.
