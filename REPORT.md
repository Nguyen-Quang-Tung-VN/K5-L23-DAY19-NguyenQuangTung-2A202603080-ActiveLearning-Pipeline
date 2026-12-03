# Báo cáo Day 19 · Active learning

Giữ các đề mục và điền nội dung vào từng chỗ trống. Nếu chưa có dữ liệu, điền `N/A` và lý do. Giữ thông tin cá nhân ngoài báo cáo.

## 1. Dữ liệu

- **Weight khởi tạo:** `yolo26n.pt`
- **Số ảnh test và số box theo từng lớp** (`car`, `truck`, `pedestrian`): **30 ảnh** (tổng **91 box**: `car` **72**, `truck` **11**, `pedestrian` **8**).
- **Cách tôi chọn 20 ảnh vòng 0 và lý do:** Dùng lệnh `python tools/al.py init --seed 42` để chọn 20 ảnh trải đều trên cả 7 đoạn ghi của tập `pool` (`R01, R02, R03, R07, R08, R09` mỗi đoạn 3 ảnh, `R10` 2 ảnh) với khoảng cách tối thiểu 3 giây giữa các ảnh cùng đoạn ghi. Giữ nguyên danh sách này để tập huấn luyện khởi đầu bao phủ đa dạng bối cảnh đường phố, góc nắng và mật độ giao thông mà không bị trùng lặp khung hình liên tiếp.
- **Quy ước tôi tự thêm khi gán nhãn** (kèm ID ảnh nếu có): Bám sát nhất quán `docs/GUIDELINE.md` trên cả bộ `test` và các vòng train; với các xe đỗ nối đuôi ở xa mấp mé ngưỡng chiều cao `16 px` hoặc bị bóng cây che mờ (như ở `d19_145.jpg`, `d19_253.jpg` tập `test` hay `d19_165.jpg`, `d19_234.jpg` ở `round0`), tôi kiểm tra kích thước pixel trực tiếp trên công cụ gán nhãn: chỉ giữ và kéo khung sát phần nhìn thấy khi vật thể thực sự đạt từ `16.0 px` trở lên và nhận diện rõ hình dáng lớp, còn các xe ở quá xa thấp hơn `16 px` thì loại bỏ hoàn toàn để tránh tiêu chuẩn nhãn bị mâu thuẫn giữa train và test.

## 2. Kết quả từng phase

Dán bảng từ `results/summary.md` sau khi chạy `python3 tools/al.py summary`.

**AP50** đo chất lượng phát hiện của từng lớp ở ngưỡng [IoU](docs/GUIDELINE.md#2-cách-vẽ-box) 0,50. **mAP50** là trung bình AP50 của các lớp có nhãn trong bộ test. Dấu `–` nghĩa là chỉ số chưa xác định, chẳng hạn AP50 của một lớp không có nhãn test.

| Model | Ảnh train | mAP50 | Precision | Recall | F1 | AP50 car | AP50 truck | AP50 pedestrian |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| baseline | 0 | 0.824 | 0.786 | 0.846 | 0.815 | 0.910 | 0.816 | 0.746 |
| round0 | 20 | 0.743 | 0.765 | 0.824 | 0.794 | 0.910 | 0.617 | 0.702 |
| round1 | 35 | 0.803 | 0.806 | 0.824 | 0.815 | 0.895 | 0.765 | 0.749 |
| round2 | 50 | 0.820 | 0.806 | 0.868 | 0.836 | 0.914 | 0.816 | 0.729 |

## 3. Từng vòng active learning

Dùng số ảnh trong `selections/roundN.txt` làm mẫu số. Lấy số box từ `labels/roundN.edits.json`. Nếu còn ảnh chưa duyệt, ghi lý do.

| Vòng | Số ảnh đã duyệt / số ảnh được chọn | Số box giữ / chỉnh / đổi lớp / thêm / xóa | ID ảnh bất định tiêu biểu và vì sao model phân vân |
|---|---:|---|---|
| round1 | 15 / 15 | 42 / 14 / 5 / 12 / 9 | `d19_086.jpg` (`uncertainty = 0.9603`): ảnh ngược sáng chiều tà, dãy xe đỗ nối đuôi sát lề trái khiến chiếc xe thùng trắng ở `(75, 128) → (103, 155)` bị sedan phía trước che một phần, làm model dự đoán chồng cả hai khung `car` và `truck` với độ tin cậy lưng chừng quanh `0.5`. |
| round2 | 15 / 15 | 31 / 9 / 1 / 2 / 11 | `d19_193.jpg` (`uncertainty = 0.8098`): ánh sáng ngược nắng gắt xen bóng cây râm làm chiếc minivan ở làn trái `(19, 145) → (82, 179)` khó phân biệt cửa kính hông, khiến model tiếp tục phân vân sinh đồng thời hai khung `car` và `truck` đè lên nhau (ngoài ra model còn chọn 2 ảnh `0` box là `d19_057.jpg`, `d19_061.jpg` ở mức bất định `0.5` để kiểm tra nguy cơ bỏ sót). |

Nếu đã hoàn thành vòng 3, thêm một dòng vào bảng.

## 4. Phân tích

- **So sánh model sau train với baseline COCO** (dùng AP50 theo từng lớp nếu có): Ở `round0` (chỉ 20 ảnh train), `mAP50` tạm giảm từ `0.824` (`baseline`) xuống `0.743` do đầu phát hiện mới học lại trên số mẫu lớp hiếm rất ít (`4 truck`, `4 pedestrian`). Qua hai vòng Active Learning, `mAP50` tăng đều từ `0.743` (`round0`) lên `0.803` (`round1`) và đạt `0.820` ở `round2` (50 ảnh). Dù `mAP50` của `round2` sát nút `baseline` (`0.820` so với `0.824`), các chỉ số vận hành thực tế ở ngưỡng tin cậy `0.25` của `round2` đều đã **vượt `baseline` COCO**: `Precision` tăng từ `0.786` lên `0.806`, `Recall` tăng từ `0.846` lên `0.868` và `F1` tăng từ `0.815` lên `0.836`. Theo từng lớp, `car` đạt `0.914` (vượt `baseline` `0.910`), `truck` đạt `0.816` (bằng `baseline` `0.816`, nhưng giảm được lỗi từ `TP=8, FP=7, FN=3` xuống `TP=9, FP=5, FN=2`), còn `pedestrian` đạt `0.729` (thấp hơn nhẹ so với `0.746` của `baseline`, dù giảm `FP` từ `3` xuống `2`).
- **Lớp nào cải thiện nhiều nhất, lớp nào kém nhất và vì sao?** Tính xuyên suốt quá trình Active Learning từ `round0` đến `round2`, **`truck` cải thiện mạnh nhất** (`AP50` tăng vọt `+0.199`, từ `0.617` lên `0.765` rồi `0.816`) vì thuật toán chọn mẫu bất định đã liên tục tìm ra các ảnh có xe tải/van/pickup dễ nhầm lẫn (bổ sung thêm `11` mẫu `truck` ở `round1` và xóa các box dự đoán nhầm lớp), giúp model phân định ranh giới `car` – `truck` rõ hơn hẳn. Ngược lại, **`pedestrian` là lớp có điểm cuối thấp nhất (`0.729`)** do mất cân bằng lớp nghiêm trọng trong kho dữ liệu (tổng 50 ảnh train có `129` box `car` nhưng chỉ có `13` box `pedestrian`), kết hợp với kích thước người đi bộ ngoài thực tế rất nhỏ, mảnh và hay đứng khuất dưới bóng cây/cột đèn vỉa hè.
- **Lỗi theo ID ảnh** (một ví dụ bỏ sót và một ví dụ nhận nhầm nếu có, kèm giả thuyết cho từng lỗi):
  - **Ví dụ bỏ sót (`FN`, tổng `FN = 12` trên bộ test ở `round2`):** Ở ảnh `d19_035.jpg`, model bỏ sót chiếc `car` tối màu đỗ ở ngã tư phía xa (`x: 182 → 205, y: 149 → 166`, chiều cao `16.2 px`) nằm sát bên trái chiếc SUV màu trắng. *Giả thuyết:* Vật thể có chiều cao mấp mé ngưỡng tối thiểu `16 px`, lại bị che khuất một phần và chìm trong bóng râm tối của hàng cây phía sau nên độ tương phản biên rất thấp; khi đi qua backbone cố định (`freeze=23`), đặc trưng vật nhỏ bị suy hao làm điểm tin cậy tụt xuống dưới ngưỡng phát hiện.
  - **Ví dụ nhận nhầm (`FP`, tổng `FP = 19` trên bộ test ở `round2`):** Ở ảnh `d19_084.jpg`, model dự đoán nhầm chiếc xe buýt/coach cỡ lớn phía trước bên phải thành lớp `truck` với `conf = 0.559` (chiều cao `158.1 px`); bên cạnh đó ở `d19_212.jpg`, chiếc pickup tối màu ở giữa đường (`nhãn chuẩn là truck`) bị đoán nhầm thành `car` (`conf = 0.639`, `IoU = 0.92`). *Giả thuyết:* Theo `GUIDELINE.md`, xe buýt thuộc nhóm không gán nhãn (background), nhưng backbone pretrained COCO vốn nhạy với hình khối hộp chữ nhật lớn của xe thương mại, trong khi 50 ảnh train còn ít mẫu âm tính khó (ảnh có xe buýt không gắn box) để đầu phát hiện học cách triệt tiêu hoàn toàn phản ứng trên xe buýt.
- **Ảnh model chọn khác gì so với ảnh tôi tự chọn ở vòng 0?** Ở `round0`, 20 ảnh được lấy phân tầng ngẫu nhiên theo thời gian nên có nhiều khung hình đường thoáng, ánh sáng thuận và xe con rõ nét dễ nhận diện. Ngược lại, 30 ảnh do model chọn ở `round1` và `round2` tập trung rõ rệt vào các tình huống biên khó: cảnh ngược nắng/lóa kính lái, bóng cây râm gắt, dãy xe đỗ chồng lấp che khuất, các phương tiện giáp ranh giữa `car` và `truck` (sinh hai box đè nhau có `confidence ≈ 0.5`), cùng tối đa 2 ảnh trống box mỗi vòng để kiểm tra bỏ sót. Nhờ tập trung sửa đúng chỗ model bối rối, chất lượng pre-label tiến bộ rất rõ: số box bị bỏ sót phải vẽ thêm giảm mạnh từ `12` (`round1`) xuống chỉ còn `2` (`round2`), và số box phải đổi lớp giảm từ `5` xuống `1`.

Tìm dự đoán theo ID trong `results/roundN/test_predictions.csv`. Trong `preview.jpg`, box xanh là nhãn test và box đỏ là dự đoán. CSV và preview chỉ hiện dự đoán có độ tin cậy từ 0,25. AP50 còn tính dự đoán dưới ngưỡng này.

Nếu `fn = 0` (bỏ sót) hoặc `fp = 0` (nhận nhầm) trong `metrics.json`, ghi `N/A` cho loại lỗi tương ứng, ví dụ `N/A (FP = 0)`.

## 5. Giới hạn

- **Bộ test 30 ảnh từ ba đoạn ghi giới hạn cách tôi diễn giải kết quả như thế nào?** Bộ test chỉ gồm 30 ảnh trích từ 3 đoạn ghi (`R04, R05, R06`) ban ngày và số lượng vật thể ở các lớp thiểu số rất ít (`11 truck`, `8 pedestrian`). Với cỡ mẫu nhỏ như vậy, phương sai phép đo khá lớn: chỉ cần thay đổi thứ tự độ tin cậy của 1–2 dự đoán ở vùng confidence thấp cũng làm `AP50 pedestrian` dao động từ `0.749` (`round1`) xuống `0.729` (`round2`) dù số `TP = 5, FP = 2, FN = 3` ở ngưỡng `0.25` không hề giảm. Ngoài ra, kết quả này chỉ phản ánh hiệu năng trên miền đường phố ngoại ô ban ngày cùng góc camera hành trình đó, chưa thể khái quát cho điều kiện ban đêm, mưa lớn, sương mù hoặc góc lắp camera khác.
- **Tôi dừng ở vòng nào, vì sao và sẽ làm gì nếu có thêm hai giờ?** Tôi dừng sau **`round2`** (tổng 50 ảnh train) vì đã hoàn thành trọn vẹn hai vòng Active Learning cốt lõi, hiệu năng đã tăng ổn định qua từng vòng (`mAP50: 0.743 → 0.803 → 0.820`) và vượt `baseline` ở cả `Precision`, `Recall`, `F1` lẫn `AP50 car`. Nếu có thêm hai giờ, tôi sẽ: (1) thực hiện tiếp `round3` trên 15 ảnh bất định model đã chọn sẵn trong `selections/round3.txt` để bổ sung thêm mẫu khó cho lớp `pedestrian` và mẫu âm tính có xe buýt/rơ-moóc nhằm kéo giảm `FP`; (2) tách riêng một tập validation nhỏ từ phần còn lại của `pool` (giữ nguyên không đụng vào bộ `test`) để thử nghiệm mở khóa thêm vài tầng cuối của backbone (`freeze` nhỏ hơn 23) hoặc thử trọng số lớn hơn (`yolo26s.pt`) trong nhánh thí nghiệm độc lập.
