# Làm sạch dữ liệu: Apartments for Rent (10K)

Notebook `data_cleaning.ipynb` gộp phần làm sạch của 3 thành viên (Hien, Nhan, Huy) thành một quy trình duy nhất.
Đầu vào là `apartments_for_rent_classified_10K.csv`, đầu ra là `clean_data.csv` (ô cuối của notebook).

## Cách chạy

1. Đặt file CSV gốc cạnh notebook (notebook cũng tự tìm trong `data/`, thư mục cha và `../data/`).
2. Mở `data_cleaning.ipynb` và chạy **Run All** từ trên xuống. Không chạy lẻ từng ô theo thứ tự khác.
3. Cuối notebook, bảng nhật ký cho biết mỗi bước loại hoặc sửa bao nhiêu dòng; các lệnh `assert` báo lỗi nếu dữ liệu vi phạm quy tắc.
4. Dùng bản 100K: sửa `FILE_NAME` ở ô đầu rồi chạy lại toàn bộ.

## Thứ tự các bước

| # | Bước | Người làm |
|---|---|---|
| 1 | Đọc dữ liệu | Nhan, Hien |
| 2 | Loại dòng trùng lặp | Hien |
| 3 | Chuẩn hóa tên bang và thành phố | Hien |
| 4 | Làm sạch tọa độ | Hien |
| 5 | Kiểm tra và xử lý `bedrooms`, `bathrooms` | Nhan |
| 6 | Bỏ `fee`, tạo feature từ `amenities`, `has_photo`, `pets_allowed` | Huy |
| 7 | Thêm `city_n` | Hien |
| 8 | Chuyển `time` sang ngày giờ | Hien |
| 9 | Kiểm tra cuối và nhật ký | Cả nhóm |
| 10 | Xuất `clean_data.csv` | Cả nhóm |

Loại trùng đứng đầu vì các bước sau đều đếm hoặc điền theo nhóm. `city_n` đứng sau mọi bước loại dòng để số tin mỗi thành phố khớp với dữ liệu cuối.

## Những thay đổi trên dữ liệu và lý do

| Bước | Thay đổi | Lý do |
|---|---|---|
| 1. Đọc | Đọc với `keep_default_na=False, na_values=["", "null"]` | Giữ chuỗi `'None'` ở `pets_allowed` (không cho nuôi thú cưng) tách khỏi ô trống thật. Mặc định pandas gộp cả hai thành NaN. |
| 2. Trùng lặp | Loại dòng trùng hoàn toàn, rồi dòng trùng `id` (giữ tin có `time` mới nhất) | Mỗi tin chỉ được tính một lần. |
| 3. Tên bang, thành phố | Xóa khoảng trắng thừa, `cityname` viết hoa đầu từ, `state` viết hoa toàn bộ; chỉ giữ 50 bang + DC; loại dòng thiếu `state` hoặc `cityname` | Cùng một nơi không bị tách thành nhiều nhãn. Đề tài chỉ xét thị trường Mỹ, và dòng thiếu vị trí không dùng được cho câu hỏi về vị trí. |
| 4. Tọa độ | Tọa độ `(39.8163, -98.5576)` và tọa độ ngoài lãnh thổ Mỹ được coi là thiếu; điền bằng trung vị tọa độ của cùng (state, cityname) và đánh dấu `coord_imputed = True`; dòng vẫn thiếu thì loại | Điểm `(39.8163, -98.5576)` là tâm địa lý nước Mỹ, hệ thống rao vặt gán khi không tìm được địa chỉ nên không phải vị trí thật. Điền thay vì xóa để giữ dòng cho phần giá và diện tích. |
| 5. `bathrooms` | Loại dòng NaN và dòng có hơn 4.5 phòng tắm | Các tin từ 5 phòng tắm trở lên (14 tin trong 10K) đều là nhà lớn giá thuê rất cao, không đại diện cho căn hộ. `1.5`, `2.5`... là hợp lệ (có phòng tắm nửa) nên giữ. |
| 5. `bedrooms` | Loại dòng NaN, làm tròn xuống số lẻ rồi giữ tối đa 4 phòng ngủ, đổi sang số nguyên | 1.5 phòng ngủ không hợp lý. Có 110 tin từ 5 phòng ngủ trở lên, đa số là nhà lớn. `0` là studio, vẫn giữ. |
| 5. NaN của hai cột phòng | Loại thay vì điền trung bình | Chỉ chiếm 0.40% dữ liệu (7 NaN ở `bedrooms`, 34 ở `bathrooms`) và giá median hai nhóm gần nhau (1270 và 1200), nên NaN gần như ngẫu nhiên; điền trung bình chỉ làm giảm phương sai thật. |
| 5. `square_feet` | Giữ nguyên, không loại các căn rất nhỏ | Căn nhỏ (khoảng 100 sqft) đi kèm giá thuê thấp, phù hợp thực tế nên không coi là ngoại lai. |
| 6. `fee` | Bỏ cột | Cột chỉ có một giá trị duy nhất nên không mang thông tin phân biệt. Notebook in `value_counts()` trước khi bỏ để kiểm chứng. |
| 6. `amenities` | Thêm `num_amenities` (số lượng tiện nghi, NaN = 0) và `has_amenities` (0/1) | `amenities` thiếu 35.49% và là chuỗi dạng `A,B,C`, mô hình không dùng trực tiếp được. `num_amenities` giữ được số lượng thay vì chỉ có/không; `has_amenities` giữ thêm để phân biệt "có thông tin" với "không có". Cột gốc được giữ nguyên. |
| 6. `has_photo` | Mã hóa `No` = 0, `Thumbnail` = 1, `Yes` = 2 | Chuyển chữ thành số theo mức đầy đủ của ảnh: không có ảnh, ảnh thu nhỏ, ảnh đầy đủ. |
| 6. `pets_allowed` | Thêm `num_pets_allowed` = số loại thú cưng được phép (`Cats` = 1, `Dogs` = 1, `Cats,Dogs` = 2; `None` và NaN = 0). Cột gốc giữ nguyên | `pets_allowed` thiếu 17.48%. Bản gốc của Huy dùng `len(x)` nên đếm số ký tự (`Cats,Dogs` ra 9); đã sửa thành đếm số phần tử. Giữ cột gốc để vẫn phân biệt `'None'` với NaN. |
| 7. `city_n` | Thêm số tin của mỗi (state, cityname), không xóa dòng nào | Thành phố ít tin cho thống kê không ổn định; khi phân tích theo thành phố chỉ cần lọc `city_n >= 30`. |
| 8. Thời gian | Thêm `datetime`, `year`, `month` từ `time` (Unix timestamp, giờ UTC); giữ cột `time` gốc | Phân tích theo thời gian dễ hơn. |

## Cột mới và cột thay đổi

| Cột | Ý nghĩa |
|---|---|
| `coord_imputed` | `True` nếu tọa độ là trung vị của thành phố, không phải vị trí thật. Nên loại khi vẽ bản đồ hoặc tính khoảng cách. |
| `num_amenities`, `has_amenities` | Số tiện nghi; có hay không có thông tin tiện nghi. |
| `num_pets_allowed` | Số loại thú cưng được phép. |
| `city_n` | Số tin của thành phố trong dữ liệu sạch. |
| `datetime`, `year`, `month` | Thời gian đăng tin. |
| `has_photo` (đổi) | Chữ thành số 0/1/2. |
| `bedrooms` (đổi) | Từ số thực sang số nguyên. |
| `latitude`, `longitude` (đổi) | Đã điền các giá trị thiếu hoặc sai. |
| `fee` (bỏ) | Không còn trong dữ liệu. |

## Đọc lại `clean_data.csv`

File xuất ra dùng dấu phẩy và UTF-8. Đọc lại bằng đoạn sau để `'None'` ở `pets_allowed` không bị đổi thành NaN:

```python
df = pd.read_csv("clean_data.csv", keep_default_na=False, na_values=[""], parse_dates=["datetime"])
```

## Chưa xử lý (quyết định trước khi nhóm làm)

- **`price`:** mới chỉ kiểm tra. Theo quy tắc IQR hệ số 3 có 226 ngoại lai (2.26%), chưa loại dòng nào.
- **`amenities`:** toàn dataset có 27 loại tiện nghi. Đang xem xét one-hot encoding (mỗi loại một cột 0/1), chưa làm trong notebook; nếu làm nên chỉ giữ các loại đủ phổ biến để tránh nhiều cột thưa.
- **NaN còn lại có chủ đích:** `amenities`, `pets_allowed`, `address`.
- **Khi dự đoán giá:** bỏ `price_display` và `price_type` khỏi feature vì chúng chính là giá.
