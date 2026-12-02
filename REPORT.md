# Báo cáo Day 18

Giữ đúng bốn mục dưới đây. Mỗi mục cần ít nhất 80 ký tự văn xuôi. Bảng, tiêu đề và dòng gợi ý không được tính. Thay các dấu `…` ở chỗ cần điền.

- Mã số: 2A202603119
- Link fork GitHub: https://github.com/Tphong27/K5-L2-Day18-NguyenThanhPhong-2A202603119-DomainGap-Augmentation.git
- Nơi train và thiết bị (CPU/GPU): Máy cá nhân, AMD Ryzen 5 6600H, CPU (PyTorch 2.15.0+cpu).

## 1. Dữ liệu và rà nhãn

> Ghi số box giữ, chỉnh, thêm và xóa từ lệnh `labels`. Nêu lỗi gán nhãn và một trường hợp khó quyết định. Dẫn ít nhất hai tên ảnh.

Tôi đã kiểm tra lần lượt 24 ảnh test_real và 30 ảnh real_train trên bảng ảnh có khung gán sẵn, rồi soát thêm các trường hợp khó ở kích thước lớn. Tập test giữ 140 khung, chỉnh 1, thêm 0 và xóa 2; sau rà có 109 car và 32 person. Tập train giữ 148 khung, chỉnh 0, thêm 0 và xóa 29; sau rà có 137 car và 11 person. Lỗi nổi bật là YOLO26x nhận nắp capo của xe gắn camera thành nhiều ô tô: đã bỏ các khung ở r019.jpg, r030.jpg và nhiều ảnh train như r047.jpg. Ở r058.jpg, tôi bỏ thêm một khung car nhỏ trùng lên cùng vật thể. Trường hợp khó là r024.jpg: hai người đi bộ đứng sát và khung người bên phải chồng lên người bên trái; tôi chỉnh mép trái của khung bên phải theo phần nhìn thấy. Những vật quá nhỏ hoặc không xác định chắc ở ảnh 480×300 không được thêm nhãn bằng suy đoán.

## 2. Baseline và domain gap

> Lấy số liệu từ hàng `synth_only` trong `compare`. Điền AP50 synth trừ AP50 thật vào dòng dưới, làm tròn đến một chữ số thập phân. Dẫn tên ảnh có vật bị bỏ sót và nêu một khác biệt giữa ảnh thật với ảnh mô phỏng.

Domain gap (điểm AP50): 47.7

| Baseline   | AP50 thật | AP50 car (ảnh thật) | AP50 person (ảnh thật) | AP50 synth |
| ---------- | --------: | ------------------: | ---------------------: | ---------: |
| real_only  |      52.5 |                60.4 |                   44.6 |       83.9 |
| synth_only |      52.3 |                50.8 |                   53.9 |      100.0 |

Hai baseline cùng dùng 400 bước, seed 0, imgsz 480 và freeze 10 trên bộ nhãn đã rà. Với synth_only, AP50 trên 24 ảnh mô phỏng là 100,0 nhưng trên 24 ảnh thật chỉ 52,3, tạo gap 47,7 điểm. Ở r028.jpg trong results/synth_only_misses.jpg, nhiều xe nhỏ và xe đỗ bên trái bị bỏ sót (khung đỏ), dù xe lớn gần camera được tìm thấy (khung xanh); đây là quan sát trực tiếp, không khẳng định một nguyên nhân duy nhất. Batch synthetic chứa nhiều cảnh đêm, mưa hoặc sương với hình xe và phối cảnh khác ảnh thật ban ngày; khác biệt ánh sáng, bối cảnh và kích thước vật thể là các giả thuyết hợp lý cho gap. Điểm chung của synth_only gần real_only nhưng car giảm 9,6 điểm, person tăng 9,3 điểm, nên không thể nói một baseline thắng ở mọi lớp.

## 3. Quá trình thử nghiệm

> Với mỗi lượt, ghi giả thuyết, thay đổi, kết quả và quyết định cho lượt sau. Nêu cách lọc và số ảnh mô phỏng đã dùng. Dẫn ảnh để nhận xét vật thể và box sau biến đổi.

Tất cả lượt dùng seed 0, 400 bước, imgsz 480, freeze 10 và cùng XML đã rà. Ảnh synthetic được lấy theo thứ tự băm cố định từ data/synth.csv; danh sách cụ thể nằm ở datasets/<tên>/train.txt. `real=1` nghĩa là dùng 30 ảnh thật một lượt, không tạo thêm ảnh thật. Tôi xem ảnh batch và ảnh lỗi sau mỗi lượt; dưới đây là số AP50 trên cùng 24 ảnh thật.

**thu1 — 200 synthetic, không augmentation.** Giả thuyết thêm cảnh mô phỏng sẽ tăng độ đa dạng so với chỉ 30 ảnh thật. Điểm đạt 59,8, hơn real_only 7,3; car 66,2 và person 53,4 đều tăng. Batch ở results/thu1_batch.jpg cho thấy một batch có thể hầu hết là ảnh mô phỏng, còn results/thu1_misses.jpg vẫn có xe nhỏ bị bỏ sót ở r028.jpg. Vì số ảnh mô phỏng lớn có thể lấn át ảnh thật, lượt sau giảm còn 100 ảnh.

**thu2 — 100 synthetic, không augmentation.** Chỉ đổi synth.count từ 200 xuống 100; 100 ảnh này là tập con của thu1 khi giữ seed 0 và không lọc. AP50 đạt 59,5, thấp hơn thu1 0,3; car 66,7, person 52,3. Chênh lệch chung nhỏ nên chưa có bằng chứng rõ rằng 200 tốt hơn 100. Tôi giữ 100 ảnh và thử chọn ảnh giống điều kiện sáng của tập thật hơn.

**thu3 — 100 synthetic ban ngày.** Thêm synth.night=0, lấy 100 ảnh trong 224 ảnh synthetic ban ngày; các tham số khác giữ như thu2. AP50 đạt 58,9, thấp hơn thu2 0,6; car tăng lên 68,7 nhưng person giảm xuống 49,0. results/thu3_batch.jpg xác nhận ảnh mô phỏng được chọn là ban ngày và box vẫn nằm trên vật thể. Lọc ngày/đêm riêng lẻ chưa cải thiện điểm chung, nên tôi thử augmentation đơn giản trên chính tập ảnh này.

**thu4 — lật ngang.** Giữ nguyên ảnh của thu3 và thêm augment.fliplr=0.5. AP50 đạt 61,3, hơn thu3 2,4; car 70,6 và person 52,0. Trong results/thu4_batch.jpg, các ảnh lật ngang có box lật theo vật thể, không thấy box trôi ra nền; results/thu4_misses.jpg vẫn có xe nhỏ bị bỏ sót. Vì lượt đơn giản có ích, tôi giữ nó và thêm mosaic để đo augmentation nâng cao.

**thu5 — lật ngang và mosaic.** Giữ ảnh của thu4, thêm augment.mosaic=0.5. AP50 đạt 68,0, hơn thu4 6,7; car 70,4 gần như ngang thu4 còn person tăng mạnh lên 65,5. Trong results/thu5_batch.jpg, mosaic ghép nhiều vùng ảnh, có vật thể bị cắt bởi mép ghép nhưng các khung nhìn thấy vẫn bám phần vật thể tương ứng. results/thu5_misses.jpg cho thấy r028.jpg vẫn còn nhiều xe nhỏ không được tìm thấy. Tôi chọn thu5 theo AP50 chung trên tập so cấu hình, đồng thời không xem mosaic là có lợi chắc chắn cho mọi lớp hoặc mọi ảnh.

## 4. Kết quả và kết luận

> Dán bảng từ `python scripts/lab.py compare`. Ghi cấu hình đã chọn, chênh lệch AP50 so với `real_only` và một giới hạn của việc chọn cấu hình trên cùng 24 ảnh thật.

| Thử nghiệm | Thật+Synth+Aug | Bước | imgsz | freeze | AP50 thật |  car | person | Recall | Precision | AP50 synth |
| ---------- | -------------- | ---: | ----: | -----: | --------: | ---: | -----: | -----: | --------: | ---------: |
| real_only  | 30+0+0         |  400 |   480 |     10 |      52.5 | 60.4 |   44.6 |   50.4 |      74.7 |       83.9 |
| synth_only | 0+448+0        |  400 |   480 |     10 |      52.3 | 50.8 |   53.9 |   32.6 |      95.8 |      100.0 |
| thu5       | 30+100+0       |  400 |   480 |     10 |      68.0 | 70.4 |   65.5 |   58.9 |      81.4 |      100.0 |
| thu4       | 30+100+0       |  400 |   480 |     10 |      61.3 | 70.6 |   52.0 |   54.6 |      84.6 |       99.8 |
| thu1       | 30+200+0       |  400 |   480 |     10 |      59.8 | 66.2 |   53.4 |   54.6 |      78.6 |      100.0 |
| thu2       | 30+100+0       |  400 |   480 |     10 |      59.5 | 66.7 |   52.3 |   55.3 |      79.6 |       98.1 |
| thu3       | 30+100+0       |  400 |   480 |     10 |      58.9 | 68.7 |   49.0 |   52.5 |      82.2 |       99.8 |

Tôi chọn **thu5** theo AP50 chung trên 24 ảnh thật: 68,0, cao hơn real_only 15,5 điểm. Cấu hình dùng 30 ảnh thật, 100 ảnh synthetic ban ngày, lật ngang xác suất 0,5 và mosaic mức 0,5. Recall tăng từ 50,4 lên 58,9, còn precision từ 74,7 lên 81,4; các số này dùng ngưỡng tin cậy 0,25 của lab. Riêng car của thu5 thấp hơn thu4 0,2 điểm, nên kết luận là cải thiện AP50 chung và person trên tập so, không phải mọi chỉ số đều tăng. Chỉ có 24 ảnh thật để chọn giữa nhiều cấu hình; việc chọn theo chính tập này có thể quá khớp, và chênh lệch nhỏ có thể đổi nếu thay mẫu ảnh hoặc seed. Khi thay số ảnh nhưng giữ 400 bước, số lần mỗi ảnh được lặp cũng thay đổi. Cần tập ảnh thật độc lập của Coach để đánh giá khả năng khái quát; chưa có số trên tập đó nên không khẳng định mức tăng 15,5 sẽ lặp lại.
