# Tạo đặc trưng (`feature_engineering.ipynb`)

Notebook đọc `clean_data.csv` và tạo các cột mới cho mô hình: thời gian, one-hot tiện ích, thú cưng, ảnh, giá trên ft² và log. Kết quả là `data_final.csv`: **9.762 dòng × 52 cột, không còn ô thiếu**.

- **Đầu vào:** `../data/clean_data.csv` (đầu ra của `data_cleaning.ipynb`, 9.762 × 13)
- **Đầu ra:** `../data/data_final.csv`

Mọi phép biến đổi đều tính **trên từng dòng** (one-hot, đếm, log, tỉ lệ, tách thời gian) và không học thống kê nào từ toàn bộ dữ liệu. Vì vậy chạy notebook này trước khi chia train/test không gây rò rỉ.

Các bước **cần học từ dữ liệu** được làm trong notebook mô hình, sau khi chia train/test:
- số tin mỗi thành phố `city_n`;
- mã hóa vị trí `loc_te`;
- chuẩn hóa.

Notebook này cũng không xử lý ô thiếu, vì `clean_data.csv` đã được điền đầy đủ, và `city_key` đã được tạo sẵn ở bước làm sạch.

## Các bước

| Mục | Cột gốc | Cột tạo mới | Cột gốc bị thay |
|---|---|---|---|
| 0 | — | Đọc dữ liệu, in số ô thiếu từng cột | — |
| 1 | `time` | `datetime`, `month` | — |
| 2 | `amenities` | `num_amenities`, `has_amenities`, 27 cột `am_*` | `amenities` |
| 3 | `pets_allowed` | `num_pets_allowed`, `pets_Cats`, `pets_Dogs`, `pets_Cats_Dogs`, `pets_None` | `pets_allowed` |
| 4 | `has_photo` | `photo_No`, `photo_Thumbnail`, `photo_Yes` | `has_photo` |
| 5 | `price`, `square_feet` | `price_per_sqft`, `log_price`, `log_sqft` | — |
| 6 | — | Kiểm tra và xuất `data_final.csv` | — |

## Chi tiết từng bước

### 0. Đọc dữ liệu

Đọc với `keep_default_na=False, na_values=[""]` để chuỗi `"None"` ở `amenities` và `pets_allowed` được giữ nguyên là chuỗi.

### 1. Thời gian: `datetime`, `month`

- `time` là Unix timestamp (số giây kể từ 1970-01-01, giờ UTC). Notebook chuyển nó sang `datetime`.
- `month` = tháng đăng tin.
- Không tạo `year`, vì mọi tin đều thuộc năm 2019 (từ 17/09 đến 26/12/2019).

| Tháng | 9 | 10 | 11 | 12 |
|---|---|---|---|---|
| Số tin | 2.712 | 14 | 25 | 7.011 |

### 2. Tiện ích

- `num_amenities`: số tiện ích được liệt kê trong tin.
- `has_amenities`: 1 nếu tin có liệt kê tiện ích (6.372 tin), 0 nếu không (3.390 tin). Cột này phân biệt "không có tiện ích" với "không liệt kê".
- 27 cột `am_<tên>`: tách chuỗi `amenities` theo dấu phẩy, mỗi tiện ích thành một cột (1 = có, 0 = không ghi). Giá trị `"None"` được bỏ qua, nên các tin không liệt kê nhận 0 ở cả 27 cột và không sinh ra cột `am_none`.
- Một lệnh `assert` kiểm tra tổng 27 cột bằng `num_amenities` ở mọi dòng.

| Tiện ích | Số tin | Tiện ích | Số tin | Tiện ích | Số tin |
|---|---|---|---|---|---|
| Parking | 3.682 | Internet Access | 1.425 | Tennis | 479 |
| Dishwasher | 3.224 | Clubhouse | 1.310 | Gated | 468 |
| Pool | 3.211 | Garbage Disposal | 1.194 | Wood Floors | 354 |
| Refrigerator | 3.075 | Washer Dryer | 1.072 | Hot Tub | 341 |
| Patio/Deck | 2.445 | Fireplace | 1.059 | Basketball | 315 |
| Cable or Satellite | 1.656 | Playground | 777 | TV | 205 |
| Storage | 1.517 | AC | 656 | View | 147 |
| Gym | 1.464 | Elevator | 635 | Doorman | 27 |
| | | | | Alarm, Golf | 23 |
| | | | | Luxury | 11 |

Bốn tiện ích Doorman, Alarm, Golf, Luxury có dưới 30 tin. Hệ số của chúng trong mô hình tuyến tính sẽ rất nhiễu.

### 3. Thú cưng

- `num_pets_allowed`: số loại thú cưng được phép. `Cats` = 1, `Dogs` = 1, `Cats,Dogs` = 2, `None` = 0.
- One-hot `pets_allowed` thành 4 cột. Nhóm `None` gồm cả tin không cho nuôi và tin không ghi (đã điền `"None"` ở bước làm sạch).

| Cột | Số tin |
|---|---|
| `pets_Cats_Dogs` | 5.130 |
| `pets_None` | 4.040 |
| `pets_Cats` | 476 |
| `pets_Dogs` | 116 |

### 4. Ảnh: one-hot `has_photo`

- Ba mức `No`, `Thumbnail`, `Yes` được one-hot thành `photo_No` (183), `photo_Thumbnail` (8.670), `photo_Yes` (909), để mô hình không coi đây là thứ tự.
- Giữ đủ 3 cột. Với mô hình tuyến tính có hệ số chặn, cần bỏ một cột khi đưa vào mô hình (thường là `photo_No`), và tương tự bỏ `pets_None` ở nhóm thú cưng.

### 5. Giá và diện tích

| Cột | Công thức | Mục đích |
|---|---|---|
| `price_per_sqft` | `price / square_feet` | Đơn giá USD/ft²/tháng, để so mức đắt rẻ giữa các căn khác diện tích. ⚠️ Chứa `price`, **chỉ dùng cho EDA, không đưa vào mô hình** vì rò rỉ biến mục tiêu |
| `log_price` | `log(price)` | **Biến mục tiêu** của mô hình. Khi đổi dự đoán về USD, dùng `exp(·)` nhân hệ số smearing |
| `log_sqft` | `log(square_feet)` | Đặc trưng diện tích cho mô hình tuyến tính. Với mục tiêu `log_price`, quan hệ log–log gần tuyến tính, và hệ số đọc là độ co giãn (diện tích tăng 1% thì giá tăng khoảng β%) |

Lấy log làm phân phối bớt lệch rõ rệt:

| | Độ lệch (skew) trước log | Sau log |
|---|---|---|
| `price` → `log_price` | 3,48 | 0,55 |
| `square_feet` → `log_sqft` | 2,09 | 0,09 |

### 6. Kiểm tra và xuất

- In kích thước bảng và xác nhận không còn ô thiếu.
- Một lệnh `assert` kiểm tra chỉ còn 3 cột dạng chữ: `state`, `source`, `city_key`. Mọi cột khác đều là số.
- Ghi `../data/data_final.csv` và in bảng kiểu dữ liệu, số giá trị khác nhau của từng cột.

## Cấu trúc `data_final.csv` (52 cột)

| Nhóm | Cột | Số cột |
|---|---|---|
| Biến mục tiêu | `log_price` (và `price` để đổi dự đoán về USD) | 2 |
| Kích thước | `square_feet`, `log_sqft`, `bedrooms`, `bathrooms` | 4 |
| Vị trí | `state`, `city_key`, `latitude`, `longitude` | 4 |
| Thời gian | `time`, `datetime`, `month` | 3 |
| Tiện ích | `num_amenities`, `has_amenities`, 27 cột `am_*` | 29 |
| Thú cưng | `num_pets_allowed`, `pets_Cats`, `pets_Dogs`, `pets_Cats_Dogs`, `pets_None` | 5 |
| Ảnh | `photo_No`, `photo_Thumbnail`, `photo_Yes` | 3 |
| Khác | `source`, `price_per_sqft` | 2 |

## Lưu ý khi dùng trong notebook mô hình

- **Không đưa vào mô hình như đặc trưng:**
  - `price` và `price_per_sqft` (chứa biến mục tiêu);
  - `time` và `datetime` (đã có `month`);
  - `city_key` (1.753 giá trị, chỉ dùng làm khóa để mã hóa vị trí hoặc nhóm).
- **Cột trùng thông tin, chọn một:**
  - `square_feet` hoặc `log_sqft`;
  - `num_amenities` hoặc 27 cột `am_*`;
  - `num_pets_allowed` hoặc các cột `pets_*`.
- **Bỏ một cột tham chiếu ở mỗi nhóm one-hot** (ví dụ `photo_No`, `pets_None`) khi dùng mô hình tuyến tính có hệ số chặn.
- **`city_n` và `loc_te`** phải tính trong notebook mô hình, sau khi chia train/test.
