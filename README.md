# Nhận diện và định vị cỏ dại cho xe nông nghiệp và UAV

**Trần Đức Thịnh · Physical AI Lab**  
[So sánh dữ liệu](#so-sánh-dữ-liệu) · [Kết quả phân loại](#phân-loại-ảnh) · [Phân vùng](#phân-vùng-cỏ) · [Định vị](#định-vị-điểm-sinh-trưởng) · [Hướng dẫn chạy](#hướng-dẫn-chạy) · [Báo cáo HTML](BaoCaoCoDai.html)

Nếu đã nhận ra cỏ trong ảnh, liệu xe có thể nhắm vào tâm khung bao của cây? Trong **1.410 cặp khung và điểm sinh trưởng** của SRD-YOLO, có **329 cặp (23,3%)** lệch nhau hơn 10 pixel ngay cả khi dùng khung do người gán nhãn cung cấp. Để đánh giá một hệ thống diệt cỏ, cần đo cả khả năng phân biệt cây trồng với cỏ và sai số vị trí.

Dự án khảo sát ba loại đầu ra. **Phân loại** gán một nhãn cho ảnh đã cắt. **Phân vùng** xác định pixel nào thuộc về cỏ, giúp khoanh vùng trên ảnh đồng ruộng. **Định vị** đo khoảng cách đến một điểm cụ thể trên cây, phục vụ nghiên cứu xe xử lý từng cây.

> Đã huấn luyện ExtraTrees trên 5 bộ ảnh và phân tích nhãn của 1 bộ định vị. Bộ UAV lúa cỏ mới ở bước khảo sát. Chưa huấn luyện YOLO, U-Net hoặc thử nghiệm thiết bị ngoài ruộng.

## Mô phỏng vùng bảo vệ cây trồng

**Nếu bỏ qua các điểm nghi là cỏ nằm sát cây trồng, mô hình sẽ tránh được bao nhiêu lỗi và mất bao nhiêu cỏ thật?** Đây là phép lọc sau phân vùng trên ảnh, chưa thử nghiệm thiết bị. Các con số là số pixel, không phải số cây hoặc tỷ lệ cây bị tổn thương.

| Ảnh lạc 0033 | Không lọc | Bán kính 1 pixel | Bán kính 3 pixel |
|---|---|---|---|
| ![Ảnh đầu vào](samples/0033.png) | ![Chưa lọc](guard/0033_r0.png) | ![Vùng đệm 1 pixel](guard/0033_r1.png) | ![Vùng đệm 3 pixel](guard/0033_r3.png) |

**Chú giải riêng cho các bản đồ quyết định.** Xanh lá là cây trồng dự đoán, xanh dương là phần nền trong vùng bảo vệ, vàng là pixel cỏ được giữ lại và đỏ là dự đoán cỏ bị loại. Đỏ có thể là cỏ thật hoặc cây trồng bị nhận nhầm. Xem thêm [15 bản đồ của ba ảnh](guard/) và [nhãn thật ảnh 0033](results/0033_truth.png).

### Thiết kế thí nghiệm

[guard.py](guard.py) huấn luyện lại ExtraTrees với 18 đặc trưng, seed 42 và cách chia tập của hai thí nghiệm gốc. Chương trình kiểm tra từng ma trận nhầm lẫn trước khi lọc với CSV đã lưu. Cả 80 ảnh lạc và 20 ảnh cà rốt đều khớp.

Với mỗi pixel dự đoán là cỏ, tính khoảng cách Euclid đến pixel cây trồng dự đoán gần nhất trên ảnh 160 × 120. Chỉ giữ pixel có khoảng cách lớn hơn bán kính và điểm cỏ đạt ngưỡng. Nếu không phát hiện cây trồng thì không có vùng đệm. Nhãn thật chỉ dùng để chấm điểm. Bán kính 0, 1, 2, 3, 5 pixel kết hợp với ngưỡng 0, 0,5, 0,6, 0,7 tạo 20 cấu hình mỗi bộ. Đây là khảo sát mô tả trên tập thử đã dùng trước đó.

| Bộ ảnh | Bán kính (px) | Ngưỡng | Pixel cây chọn nhầm | Pixel cỏ chọn đúng | Recall cỏ | Giữ lại so với cỏ đúng ban đầu |
|---|---:|---:|---:|---:|---:|---:|
| Lạc | 0 | 0 | 2.128 | 14.617 | 26,00% | 100% |
| Lạc | 1 | 0 | 757 | 10.031 | 17,85% | 68,63% |
| Lạc | 2 | 0 | 483 | 7.601 | 13,52% | 52,00% |
| Lạc | 3 | 0 | 326 | 5.801 | 10,32% | 39,69% |
| Lạc | 5 | 0 | 157 | 3.894 | 6,93% | 26,64% |
| Lạc | 1 | 0,5 | 368 | 7.012 | 12,47% | 47,97% |
| Cà rốt | 0 | 0 | 3.787 | 18.829 | 87,92% | 100% |
| Cà rốt | 1 | 0 | 2.400 | 17.915 | 83,66% | 95,15% |
| Cà rốt | 3 | 0 | 1.121 | 16.284 | 76,04% | 86,48% |
| Cà rốt | 5 | 0 | 520 | 14.537 | 67,88% | 77,21% |

Bán kính 3 pixel giảm số pixel cây bị chọn nhầm **84,68% trên lạc** và **70,40% trên cà rốt** so với chưa lọc. Tuy nhiên trên lạc, bộ lọc loại cả 8.816 pixel cỏ đúng. Không thể suy ra khoảng cách an toàn thực địa từ bán kính pixel. Điểm mô hình chưa hiệu chuẩn. Chưa đánh giá độc lập trên ruộng mới.

### Chạy lại

Cài môi trường và tải Peanut cùng CWFID theo phần hướng dẫn bên dưới. Giữ nguyên hai CSV tham chiếu trong thư mục results. Từ thư mục gốc chạy:

```bash
python guard.py
```

- [Tổng hợp 40 cấu hình](guard/summary.csv) và [2.000 dòng theo từng ảnh](guard/per_image.csv). Tỷ lệ trong CSV nằm trong khoảng 0–1.
- `crop_error_reduction` đo mức giảm tương đối của số pixel cây bị chọn nhầm so với chưa lọc. `weed_retention` chia cho số pixel cỏ tìm đúng ban đầu, còn `recall` chia cho tổng pixel cỏ thật.
- Bản đồ PNG dùng ngưỡng 0. Thay đổi bán kính không làm mô hình học lại. Hình phái sinh từ Peanut theo CC BY-SA 4.0, nguồn ở cuối trang.
- Bước tiếp theo là chụp thử 100–200 ảnh bằng điện thoại hoặc máy ảnh ở ruộng, vườn địa phương, bổ sung dữ liệu công khai tương tự và giữ riêng một địa điểm để kiểm tra.

## Ảnh minh họa từ ruộng lạc gần Đà Nẵng

Trong hai cột bên phải, **đỏ là cỏ**, **xanh lá là lạc**, **đen là nền**. Nhấp vào từng ảnh để xem riêng. Mặt nạ có kích thước 160 × 120 pixel.

| Ảnh đầu vào | Nhãn tham chiếu | Dự đoán với 18 đặc trưng |
|:---:|:---:|:---:|
| ![Ảnh lạc 0030](samples/0030.png) | ![Nhãn 0030](results/0030_truth.png) | ![Dự đoán 0030](results/0030_pred.png) |
| ![Ảnh lạc 0025](samples/0025.png) | ![Nhãn 0025](results/0025_truth.png) | ![Dự đoán 0025](results/0025_pred.png) |
| ![Ảnh lạc 0033](samples/0033.png) | ![Nhãn 0033](results/0033_truth.png) | ![Dự đoán 0033](results/0033_pred.png) |

Ở ảnh **0030** (hàng đầu), nhãn có 286 pixel cỏ. Mô hình nhận đúng 111, gán 135 vào nền và nhầm 40 thành lạc. Ở ảnh **0025** (hàng giữa), mô hình lại gán 223 pixel lạc thành cỏ. Hai trường hợp cho thấy vì sao cần theo dõi cả cỏ bị bỏ sót và cây trồng bị nhận nhầm. Có thể kiểm tra từng số trong [ma trận theo ảnh](results/pixel_test.csv) với `dim=18`.

## So sánh dữ liệu

| Bộ dữ liệu | Quy mô | Nhãn và bối cảnh | Huấn luyện / kiểm tra | Mục đích |
|---|---:|---|---:|---|
| [Ngô](https://github.com/zhangchuanyin/weed-datasets) | 5.998 ảnh | Ngô và 4 nhóm cỏ | 4.798 / 1.200 | Phân loại 5 lớp |
| [Xà lách](https://github.com/zhangchuanyin/weed-datasets) | 795 ảnh | 500 xà lách và 295 cỏ, chụp ở Sơn Đông | 636 / 159 | Phân loại và thử chéo |
| [Củ cải](https://github.com/zhangchuanyin/weed-datasets) | 401 ảnh trước lọc | Ảnh cắt từ 39 cảnh gốc theo tác giả | 264 / 67 | Phân loại 2 lớp |
| [Peanut](https://github.com/ptdkhoa/Peanut-dataset) | 400 ảnh | Lạc, cỏ, nền ở Việt Nam, 960 × 720 pixel | 320 / 80 | Phân vùng |
| [CWFID](https://github.com/cwfid/dataset) | 60 ảnh | Cà rốt, cỏ và nền | 40 / 20 | Phân vùng |
| [SRD-YOLO](https://github.com/guhnb/SRD-YOLO) | 196 tệp JSON | Khung và điểm sinh trưởng trong ruộng ngô ngày và đêm | Toàn bộ nhãn | Đo sai số hình học |
| [WeedyRice-RGBMS-DB](https://data.mendeley.com/datasets/vt4s83pxx6/1) | 734 mẫu theo tác giả | UAV, RGB, 4 kênh đa phổ và mặt nạ lúa cỏ tại Đồng bằng sông Cửu Long | Chưa chạy | Đề xuất đánh giá theo vụ |

### Kiểm tra chất lượng dữ liệu

- **Số lượng thực tế.** Kho của Zhang mô tả 6.000 ảnh ngô, 800 ảnh xà lách và 400 ảnh củ cải. Phiên bản đã dùng có lần lượt 5.998, 795 và 401 tệp. Bảng trên dùng số đếm thực tế.
- **Ảnh trùng.** Mã so sánh mã băm SHA-256 của ma trận RGB sau khi thu về 48 × 48. Có [70 mẫu củ cải bị loại](results/excluded.csv), còn 181 ảnh cây và 150 ảnh cỏ. Hai đầu vào giống nhau sau thu nhỏ chưa chắc là hai tệp gốc giống từng byte.
- **Rò rỉ giữa hai tập.** Ảnh 28 của CWFID xuất hiện ở cả hai danh sách trong [tệp chia tập gốc](https://github.com/cwfid/dataset/blob/36290d0912a032f0bd1a5678ed55457ddafde217/train_test_split.yaml). Thử nghiệm giữ ảnh này ở tập học. Với ảnh củ cải, các mảnh cắt khác nhau từ cùng một cảnh vẫn có thể nằm ở hai tập.

### Những loài nào có thể đối chiếu với Việt Nam?

[Nghiên cứu trên ruộng diêm mạch tại Hà Nội và Hưng Yên](https://doi.org/10.12911/22998993/199731) cung cấp tên khoa học để đối chiếu. Số cặp dưới đây là số nhãn hợp lệ trong SRD-YOLO, không phản ánh độ phổ biến của loài tại Việt Nam.

| Nhãn | Số cặp | Đối chiếu | Mức xác nhận |
|---|---:|---|---|
| *Eleusine indica* | 113 | Cỏ mần trầu | Trùng tên khoa học |
| *Eclipta prostrata* | 65 | Cỏ nhọ nồi | Trùng tên khoa học |
| Purslane | 104 | Có thể là rau sam (*Portulaca oleracea*) | Cần xác minh loài |
| Sedge | 117 | Nhóm cói, lác | Chưa đủ để gán cho *Cyperus rotundus* |

Peanut có lợi thế là ảnh chụp tại Việt Nam. Tác giả đề cập goose grass và nut grass nhưng gộp tất cả cỏ vào cùng một lớp. Vì vậy, kết quả phân vùng trên Peanut chưa cho biết mô hình nhận ra từng loài tốt đến đâu.

## Phân loại ảnh

[Chương trình phân loại](classify.py) chia ngẫu nhiên theo tỷ lệ lớp với `random_state=42`. Mỗi ảnh sinh 264 đặc trưng gồm 48 giá trị biểu đồ màu RGB và 216 giá trị trung bình, độ lệch chuẩn trên lưới 6 × 6. ExtraTrees dùng 120 cây quyết định. Mốc so sánh luôn đoán lớp đông nhất trong tập học.

| Học → thử | Số ảnh đúng | Accuracy mốc đa số | Accuracy ExtraTrees | Macro F1 ExtraTrees |
|---|---:|---:|---:|---:|
| Ngô → ngô | 1.040 / 1.200 | 20,00% | 86,67% | 86,68% |
| Xà lách → xà lách | 159 / 159 | 62,89% | 100,00% | 100,00% |
| Củ cải → củ cải | 60 / 67 | 55,22% | 89,55% | 89,51% |
| Xà lách → củ cải | 28 / 67 | 55,22% | 41,79% | 29,47% |

**Accuracy** là tỷ lệ ảnh đúng. **Macro F1** lấy trung bình F1 của từng lớp với trọng số bằng nhau. Các chỉ số trên tính theo ảnh, không thể so trực tiếp với IoU theo pixel.

### Vì sao 100% trên xà lách vẫn chưa đủ?

Giữ nguyên mô hình học từ 636 ảnh xà lách và cỏ, sau đó thử trên 67 ảnh củ cải. Để so sánh, mã quy hai loại cây trồng về cùng nhãn `lettuce` và giữ nguyên nhãn `weed`.

| Nhãn thật trên bộ củ cải | Dự đoán cây trồng | Dự đoán cỏ |
|---|---:|---:|
| Cây trồng | 28 | 9 |
| Cỏ | 30 | 0 |

**Mô hình bỏ sót cả 30 ảnh cỏ.** Trong bộ xà lách, toàn bộ ảnh cây trồng là JPG và toàn bộ ảnh cỏ là PNG. Mô hình chỉ nhận dữ liệu pixel, nhưng quy trình chụp và xử lý ảnh có thể để lại dấu hiệu riêng. Thử nghiệm này chưa tách được ảnh hưởng của định dạng, nền đất và loại cây.

Với bộ ngô, số ảnh nhận đúng trên 240 ảnh thử mỗi lớp lần lượt là bluegrass 213, *Chenopodium album* 194, *Cirsium setosum* 217, ngô 207 và sedge 209. Xem [bảng chỉ số](results/classification.csv), [dự đoán theo ảnh](results/predictions.csv) và [ma trận nhầm lẫn](class.log).

## Phân vùng cỏ

[Thử nghiệm trên lạc](field.py) và [thử nghiệm trên cà rốt](carrot.py) huấn luyện mô hình riêng cho từng bộ. Trên ảnh gốc, cỏ chỉ chiếm 3,72% pixel của Peanut và 5,75% của CWFID. Nếu gán mọi pixel là nền, độ chính xác vẫn đạt 84,01% trên Peanut và 92,63% trên CWFID dù không tìm được cỏ nào.

Mã thu ảnh về 160 × 120 pixel, nội suy nhãn bằng láng giềng gần nhất và lấy ngẫu nhiên 400 pixel trên mỗi ảnh học. Mỗi cấu hình dùng 40 cây, tối thiểu 4 mẫu mỗi lá, seed 42. Mô hình dự đoán toàn bộ pixel của ảnh thử.

- **6 đặc trưng** gồm RGB gốc và RGB chuẩn hóa theo tổng ba kênh.
- **18 đặc trưng** bổ sung trung bình và phương sai từng kênh ở hai cửa sổ 5 × 5 và 15 × 15.

| Bộ ảnh | Đặc trưng | IoU cỏ | Precision cỏ | Recall cỏ | Pixel cây bị nhầm là cỏ |
|---|---:|---:|---:|---:|---:|
| Lạc | 6 | 12,50% | 52,37% | 14,10% | 2,60% |
| Lạc | 18 | 24,37% | 79,51% | 26,00% | 1,15% |
| Cà rốt | 6 | 65,49% | 72,78% | 86,73% | 76,13% |
| Cà rốt | 18 | 69,32% | 76,62% | 87,92% | 58,32% |

**IoU** là diện tích giao chia diện tích hợp giữa dự đoán và nhãn thật. **Precision** trả lời trong số pixel dự đoán là cỏ, bao nhiêu là cỏ thật. **Recall** trả lời trong số pixel cỏ thật, mô hình tìm thấy bao nhiêu. Cột cuối chia số pixel cây bị gán là cỏ cho tổng số pixel cây thật.

Trên lạc, thêm vùng lân cận làm IoU tăng **11,87 điểm phần trăm**, nhưng vẫn bỏ sót khoảng 74% pixel cỏ. Trên cà rốt, cấu hình 18 đặc trưng gán nhầm **3.787/6.494 pixel cây trồng** thành cỏ. Đây là tỷ lệ theo pixel, chưa thể suy ra số cây sẽ bị xử lý nhầm.

[Nhật ký lạc](field.log) · [Nhật ký cà rốt](carrot.log) · [Ma trận lạc](results/pixel_test.csv) · [Ma trận cà rốt](results/cw_pixel_test.csv)

## Định vị điểm sinh trưởng

Hàm `growth()` trong [field.py](field.py) bỏ qua khung ngô, ghép mỗi khung cỏ với điểm có nhãn `1` ngay sau nó khi điểm nằm trong khung có diện tích dương. Có 22 khung không đạt điều kiện. Với 1.410 cặp còn lại, mã đo khoảng cách Euclid từ tâm khung đến điểm nhãn. Đây là phép đo trên nhãn có sẵn, chưa bao gồm lỗi phát hiện của mô hình.

| Nhóm | Số cặp | Trung bình | Trung vị | P90 | Lệch trên 10 px |
|---|---:|---:|---:|---:|---:|
| Tất cả | 1.410 | 8,15 px | 4,64 px | 19,55 px | 329 (23,3%) |
| Ban ngày | 1.129 | 7,12 px | 4,37 px | 16,36 px | 239 (21,2%) |
| Ban đêm | 281 | 12,29 px | 5,95 px | 32,60 px | 90 (32,0%) |

P90 là mức mà 90% sai số không vượt quá. Riêng nhóm sedge có 94/117 cặp lệch trên 10 px. Ảnh có hai độ phân giải 556 × 436 và 640 × 480. Cột `relative` trong [points.csv](results/points.csv) chia khoảng cách cho đường chéo từng khung. Trung vị tương đối toàn bộ là 7,91%.

Mốc 10 px chỉ phục vụ mô tả. Muốn đặt ngưỡng cho xe cần hiệu chuẩn camera và đo khoảng cách thực theo milimét. Chênh lệch ngày đêm có thể còn phụ thuộc vào kích thước cây và thành phần loài.

## Hướng dẫn chạy

### 1. Xem nhanh kết quả đã lưu

Tải [BaoCaoCoDai.html](BaoCaoCoDai.html) về và mở bằng trình duyệt để xem ngoại tuyến. Tệp đã nhúng ảnh minh họa. Không cần Python hoặc tải bộ ảnh gốc nếu chỉ xem báo cáo.

### 2. Cài môi trường

Dùng Git và Python 3.12. Phiên bản thử nghiệm là 3.12.16 trên CPU. Không cần GPU. Nếu đã có bản sao dự án, mở terminal tại thư mục chứa `requirements.txt` và bỏ qua hai lệnh đầu.

**Windows PowerShell**

```powershell
git clone https://github.com/trdcthinh/weed-benchmark-vn.git
Set-Location weed-benchmark-vn
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe report.py
Start-Process .\BaoCaoCoDai.html
```

**Linux hoặc macOS**

```bash
git clone https://github.com/trdcthinh/weed-benchmark-vn.git
cd weed-benchmark-vn
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python report.py
```

[report.py](report.py) dựng lại HTML từ các CSV và ảnh đã lưu. Lệnh này không huấn luyện mô hình. Một số đoạn diễn giải dùng số liệu cố định của phiên bản hiện tại, nên cần kiểm tra lại nếu thay dữ liệu hoặc tham số.

### 3. Chạy lại từng thử nghiệm

Các lệnh dưới đây chạy từ **thư mục gốc dự án**. Trên PowerShell, thay `python` bằng `.\.venv\Scripts\python.exe` nếu chưa kích hoạt môi trường. Chỉ tải nhóm dữ liệu cần dùng. Nếu thư mục đã tồn tại, bỏ qua lệnh clone tương ứng. Các lệnh checkout ghim đúng phiên bản dữ liệu đã dùng.

> Các chương trình ghi lại tệp trong `results/`. Hãy sao lưu kết quả riêng trước khi chạy. Các tệp log trong kho là nhật ký lần chạy ban đầu, chương trình in kết quả mới ra terminal.

#### A. Phân loại ngô, xà lách và củ cải

```bash
git clone https://github.com/zhangchuanyin/weed-datasets.git
git -C weed-datasets checkout 1aeb5e250f5795f37ebdd0cd1e4f311506f0f15b
python classify.py
```

Kiểm tra [excluded.csv](results/excluded.csv) để biết ảnh nào bị loại. [classification.csv](results/classification.csv) có 8 dòng kết quả cho 4 phép thử và 2 phương pháp. Các tỷ lệ trong CSV nằm trong khoảng 0–1.

#### B. Phân vùng lạc và đo sai số trên SRD-YOLO

```bash
git clone https://github.com/ptdkhoa/Peanut-dataset.git
git -C Peanut-dataset checkout ec8e68d19b15487c56a6cff6f309f822861b05f9
git clone https://github.com/guhnb/SRD-YOLO.git
git -C SRD-YOLO checkout dfe72f08c8e6cd8b9b6caf9444af54c2a6676b97
python field.py
```

Lệnh trên chạy cả hai phần. Nếu chỉ tải một bộ, dùng `python -c "from field import growth; growth()"` cho SRD-YOLO hoặc `python -c "from field import pixels; pixels()"` cho Peanut. [pixels.csv](results/pixels.csv) đếm pixel trên ảnh gốc, còn [pixel_test.csv](results/pixel_test.csv) ghi 160 dòng cho 80 ảnh thử và 2 cấu hình.

#### C. Phân vùng cà rốt

```bash
git clone https://github.com/cwfid/dataset.git dataset
git -C dataset checkout 36290d0912a032f0bd1a5678ed55457ddafde217
python carrot.py
```

Giữ đúng tên thư mục `dataset`. [cw_pixels.csv](results/cw_pixels.csv) chứa số pixel gốc của 60 ảnh. [cw_pixel_test.csv](results/cw_pixel_test.csv) có 40 dòng kết quả. Trong cả hai tệp ma trận thử, tên cột có dạng `nhãn_thật_dự_đoán`. Ví dụ, `crop_weed` đếm pixel cây trồng bị đoán thành cỏ.

#### D. Dựng lại báo cáo sau khi chạy

```bash
python report.py
git status --short
```

Nếu chỉ chạy một phần, báo cáo sẽ kết hợp kết quả mới với các CSV cũ còn lại. Nếu gặp lỗi thiếu tệp, kiểm tra thư mục hiện tại, tên bốn thư mục dữ liệu và sự hiện diện của [samples](samples/) cùng [results](results/). Tệp `publish.ps1` dùng để tạo kho lần đầu, không cần chạy để tái lập thí nghiệm.

## Giới hạn và hướng nghiên cứu tiếp theo

Mỗi cấu hình mới chạy với một seed. Chưa đo độ biến thiên giữa các lần chia, giữa các thửa hoặc giữa các thiết bị. Các chỉ số trên dùng làm mốc so sánh cho nghiên cứu tiếp theo.

1. **Ruộng lạc Việt Nam.** Tách theo thửa và ngày chụp trước khi cắt ảnh. So sánh U-Net với ExtraTrees trên cùng tập thử, báo cáo đồng thời IoU cỏ và tỷ lệ nhầm lạc.
2. **Xe nông nghiệp.** Kiểm tra thủ công các cặp khung và điểm. So sánh tâm khung với mô hình dự đoán điểm sinh trưởng, rồi đo P90 theo mm sau hiệu chuẩn.
3. **UAV.** Máy chủ trả HTTP 403 khi tải WeedyRice nên chưa có kết quả thực nghiệm. Đề xuất giữ riêng một trong ba vụ để kiểm tra, so sánh RGB với RGB kết hợp bốn kênh đa phổ trên cùng thửa.

## Nguồn và điều kiện sử dụng

- [Peanut Dataset](https://github.com/ptdkhoa/Peanut-dataset) © 2023 Thi Hoang Yen Tran và Tran Dang Khoa Phan. *Dense Multi-Scale Convolutional Network for Plant Segmentation*, IEEE Access 11, 82640–82651. Ảnh thu nhỏ, nhãn và hình phái sinh từ Peanut trong kho dùng [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/).
- [CWFID](https://github.com/cwfid/dataset) — Haug và Ostermann (2015), [A Crop/Weed Field Image Dataset for the Evaluation of Computer Vision Based Precision Agriculture Tasks](https://doi.org/10.1007/978-3-319-16220-1_8). Chỉ dùng cho nghiên cứu phi thương mại.
- [Ba bộ ảnh phân loại](https://github.com/zhangchuanyin/weed-datasets) và [nguồn ảnh củ cải](https://github.com/lameski/rgbweeddetection) dành cho mục đích phi thương mại theo mô tả của tác giả.
- [SRD-YOLO](https://github.com/guhnb/SRD-YOLO) và [WeedyRice phiên bản 1](https://data.mendeley.com/datasets/vt4s83pxx6/1) có điều kiện sử dụng riêng. Kho này không phân phối lại toàn bộ các bộ dữ liệu gốc.
