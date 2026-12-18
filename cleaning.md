# Làm sạch dữ liệu (`data_cleaning.ipynb`)

Notebook đọc bộ dữ liệu gốc **Apartments for Rent Classified (10K)**, loại các dòng không dùng được, sửa lỗi nhập liệu, điền ô thiếu và bỏ các cột không cần. Kết quả là `clean_data.csv`: **9.762 dòng × 13 cột, không còn ô thiếu**.

- **Đầu vào:** `apartments_for_rent_classified_10K.csv` (10.000 dòng × 22 cột, phân tách bằng `;`, mã hóa `cp1252`)
- **Đầu ra:** `../data/clean_data.csv` (phân tách bằng `,`, mã hóa UTF-8)

Notebook không tạo đặc trưng mới. One-hot, log, đếm và tách thời gian đều nằm ở `feature_engineering.ipynb`. Ngoại lệ duy nhất là cột khóa `city_key`, được tạo để thay `cityname` (mục 11).

## Các bước và số dòng bị loại

| Mục | Bước | Loại thao tác | Số dòng thay đổi | Còn lại |
|---|---|---|---|---|
| 1 | Đọc dữ liệu | — | — | 10.000 |
| 2 | Loại dòng trùng hoàn toàn và trùng `id` | Xóa dòng | 0 | 10.000 |
| 3 | Chuẩn hóa tên bang, thành phố; loại dòng thiếu hoặc bang không hợp lệ | Xóa dòng | 77 | 9.923 |
| 4 | Đổi tọa độ giả hoặc ngoài lãnh thổ Mỹ thành thiếu | Đổi thành NaN | 0 | 9.923 |
| 5 | Chỉ giữ giá theo tháng | Xóa dòng | 2 | 9.921 |
| 6 | Chỉ giữ căn hộ | Xóa dòng | 4 | 9.917 |
| 7 | `bedrooms`, `bathrooms`: thiếu hoặc vượt ngưỡng | Xóa dòng | 151 | 9.766 |
| 8 | Sửa giá nhập sai (52.500 → 500 USD) | Sửa giá trị | 1 dòng được sửa | 9.766 |
| 9 | Xóa tin đăng lại | Xóa dòng | 4 | 9.762 |
| 10 | Điền khuyết | Điền giá trị | 5.125 ô được điền | 9.762 |
| 11 | Thay `cityname` bằng `city_key`; bỏ cột không dùng | Thay cột, xóa cột | 10 cột bị bỏ | 9.762 |
| 12 | Kiểm tra cuối và nhật ký số dòng | — | — | 9.762 |
| 13 | Xuất `clean_data.csv` | — | — | 9.762 |

**Thứ tự các bước:**
- Loại trùng làm đầu tiên, vì các bước sau đều đếm hoặc tính theo nhóm.
- Xóa tin đăng lại (mục 9) so sánh gần như mọi cột, kể cả `body` và `address`, nên phải làm trước khi bỏ các cột văn bản (mục 11).
- Điền khuyết (mục 10) làm sau khi đã loại hết dòng không dùng, để trung vị tọa độ chỉ tính trên các tin được giữ, và trước khi bỏ `cityname`, vì cần nhóm theo (bang, thành phố).

## Chi tiết từng bước

### 1. Đọc dữ liệu

Notebook tự tìm file gốc ở các vị trí nhóm hay đặt (cạnh notebook, trong `data/`, `../`, `../data/`). File được đọc với `keep_default_na=False, na_values=["", "null"]`. Nếu không, pandas sẽ đổi chuỗi `"None"` ở `pets_allowed` (nghĩa là không cho nuôi thú cưng) thành NaN, lẫn với ô thật sự thiếu, vốn được ghi là `null`.

### 2. Loại dòng trùng lặp

- Loại dòng trùng ở mọi cột.
- Loại dòng trùng `id`, giữ tin có `time` mới nhất.

Bộ 10K không có dòng nào thuộc hai trường hợp này.

### 3. Chuẩn hóa tên bang và thành phố

- `cityname`: xóa khoảng trắng thừa, viết hoa chữ đầu mỗi từ.
- `state`: xóa khoảng trắng, viết hoa toàn bộ.
- Chỉ giữ 50 bang và DC. Loại 77 dòng thiếu `state` hoặc `cityname`.

### 4. Tọa độ không hợp lệ

Hai loại tọa độ được đổi thành thiếu (NaN) để điền lại ở mục 10:
- **Tọa độ giả** `(39.8163, -98.5576)`: tâm địa lý nước Mỹ. Hệ thống rao vặt gán điểm này khi không tìm được địa chỉ.
- **Ngoài lãnh thổ Mỹ:** vĩ độ ngoài [18, 72] hoặc kinh độ ngoài [-180, -65]. Khung này gồm cả Alaska và Hawaii.

Bộ 10K không có trường hợp nào. Bước này để notebook chạy đúng trên bộ 100K.

### 5. Chỉ giữ giá theo tháng

Loại 2 tin có `price_type` là `Weekly` hoặc `Monthly|Weekly`, để mọi giá đều là USD/tháng.

### 6. Chỉ giữ căn hộ

Loại 4 tin có `category` là `housing/rent/home` hoặc `housing/rent/short_term`.

### 7. `bedrooms` và `bathrooms`

Ba ô đầu chỉ kiểm tra, không thay đổi dữ liệu:
- Tỉ lệ thiếu của từng cột.
- Ngoại lai của `price` theo quy tắc 3·IQR, kèm boxplot thang gốc và thang log.
- Phân phối số phòng, và danh sách các tin có từ 5 phòng tắm trở lên.

Ô cuối mới xử lý:

| Quy tắc | Số dòng bị loại | Lý do |
|---|---|---|
| Thiếu `bedrooms` hoặc `bathrooms` | 38 | Dưới 0,4% số tin. Giá trung vị của nhóm thiếu và nhóm đủ gần nhau, nên phần thiếu gần như ngẫu nhiên |
| `bathrooms` > 4,5 | 14 | Nhà lớn, giá rất cao, không đại diện cho căn hộ |
| `bedrooms` > 4 (sau khi làm tròn xuống) | 99 | Như trên. Studio (`bedrooms = 0`) vẫn được giữ |

`square_feet` không bị lọc: các căn rất nhỏ (khoảng 100 ft²) đi kèm giá thuê thấp, phù hợp với thực tế.

### 8. Giá nhập sai

Một tin ở Barstow, CA có giá 52.500 USD/tháng cho căn 1.418 ft², tức khoảng 37 USD/ft², gấp khoảng 25 lần trung vị. Đây được coi là lỗi nhập thừa hai chữ số 0 và được **sửa thành 500 USD** (khoảng 0,35 USD/ft²).

Lưu ý: 500 USD là giá trị suy đoán, không có nguồn xác nhận. Báo cáo nên nêu rõ điều này.

### 9. Xóa tin đăng lại

Cùng một căn có thể được đăng nhiều lần. Các tin này trùng mọi cột trừ `id`, `time`, `title` (nguồn RentDigs tự sinh tiêu đề mới) và `has_photo`. Trong mỗi nhóm, giữ bản có ảnh tốt nhất (`Yes` > `Thumbnail` > `No`), nếu bằng nhau thì giữ bản đăng sớm hơn. Có 8 tin thuộc các nhóm đăng lại, 4 tin bị loại.

### 10. Điền khuyết

| Cột | Ý nghĩa của ô thiếu | Cách xử lý | Số ô được điền |
|---|---|---|---|
| `latitude`, `longitude` | Tọa độ thiếu hoặc không hợp lệ (mục 4) | Điền trung vị tọa độ của cùng (bang, thành phố), vì trung vị ít bị ảnh hưởng bởi ngoại lai hơn trung bình. Dòng vẫn còn thiếu thì bị loại | 0 |
| `amenities` | Người đăng không liệt kê tiện ích | Điền chuỗi `"None"` (không liệt kê tiện ích nào) | 3.390 |
| `pets_allowed` | Người đăng không ghi chính sách thú cưng | Điền `"None"`, tức gộp với nhóm không cho nuôi (quyết định của nhóm) | 1.735 |
| `bedrooms`, `bathrooms` | Thiếu số phòng | Không điền, vì đã loại ở mục 7 | — |
| `address` | Không ghi địa chỉ | Không điền, vì cột bị bỏ ở mục 11 | — |

Muốn giữ riêng nhóm "không ghi" của `pets_allowed`, chỉ cần đổi `fillna("None")` thành `fillna("Unknown")`. Khi đó `feature_engineering.ipynb` sẽ tự tạo thêm cột `pets_Unknown`.

Sau bước này notebook vẽ bản đồ phân tán vị trí tin đăng để kiểm tra bằng mắt rằng mọi tọa độ đều nằm trong nước Mỹ.

### 11. Thay `cityname` bằng `city_key` và bỏ cột không dùng

**`city_key` = `cityname|state`**, ví dụ `Seattle|WA`. Nhiều thành phố trùng tên ở các bang khác nhau: dữ liệu có 1.560 tên thành phố nhưng 1.753 thành phố thật. Vì vậy chỉ `cityname` thì không xác định được một thành phố. `city_key` chứa đủ thông tin của `cityname` và là khóa duy nhất cho mỗi thành phố. `state` vẫn được giữ vì được dùng độc lập (hiệu ứng theo bang, EDA theo bang).

| Cột bị bỏ | Lý do |
|---|---|
| `cityname` | Đã thay bằng `city_key` |
| `id` | Định danh, không phải đặc trưng |
| `title`, `body`, `address` | Văn bản tự do; `address` thiếu khoảng 34% |
| `price_display` | Là `price` viết dạng chữ, gây rò rỉ biến mục tiêu |
| `currency`, `fee` | Chỉ có một giá trị (`USD`, `No`) |
| `category`, `price_type` | Chỉ còn một giá trị sau khi lọc ở mục 5 và 6 |

### 12. Kiểm tra cuối

Các lệnh `assert` dừng notebook nếu dữ liệu cuối vi phạm một quy tắc đã thống nhất:
- không còn ô thiếu;
- `state` thuộc 51 giá trị hợp lệ;
- tọa độ nằm trong khung lãnh thổ Mỹ;
- `bathrooms` ≤ 4,5 và `bedrooms` từ 0 đến 4;
- `has_photo` chỉ có `No`, `Thumbnail`, `Yes`;
- các cột đã bỏ không còn trong bảng.

Notebook in kèm **nhật ký số dòng** (biến `log`) ghi số dòng bị loại hoặc sửa ở từng bước.

### 13. Xuất file

Ghi `../data/clean_data.csv`. Khi đọc lại, cần giữ `"None"` là chuỗi:

```python
pd.read_csv("../data/clean_data.csv", keep_default_na=False, na_values=[""])
```

## Cấu trúc `clean_data.csv`

| Cột | Kiểu | Mô tả |
|---|---|---|
| `amenities` | chuỗi | Danh sách tiện ích, ngăn bằng dấu phẩy; `"None"` nếu không liệt kê |
| `bathrooms` | số thực | Số phòng tắm (0,5 = phòng tắm nửa), tối đa 4,5 |
| `bedrooms` | số nguyên | Số phòng ngủ, 0 = studio, tối đa 4 |
| `has_photo` | chuỗi | `No`, `Thumbnail`, `Yes` |
| `pets_allowed` | chuỗi | `Cats`, `Dogs`, `Cats,Dogs`, `None` (không cho nuôi hoặc không ghi) |
| `price` | số nguyên | Giá thuê, USD/tháng (biến mục tiêu) |
| `square_feet` | số nguyên | Diện tích, ft² |
| `state` | chuỗi | Mã bang (51 giá trị) |
| `latitude`, `longitude` | số thực | Tọa độ |
| `source` | chuỗi | Trang rao vặt nguồn |
| `time` | số nguyên | Thời điểm đăng, Unix timestamp (giây, UTC) |
| `city_key` | chuỗi | Khóa thành phố `cityname|state` (1.753 giá trị) |
