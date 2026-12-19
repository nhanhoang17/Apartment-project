# Phân tích và dự đoán giá thuê căn hộ tại Mỹ

Đồ án phân tích dữ liệu trên bộ **Apartment for Rent Classified (10K)** của UCI: khoảng 10.000 tin rao cho thuê căn hộ tại Mỹ, thu thập năm 2019.

Đồ án trả lời ba câu hỏi:

1. **Dự đoán giá thuê** từ diện tích, số phòng, tiện nghi và vị trí.
2. **Tiện nghi và chính sách thú cưng** đi kèm giá cao hơn hoặc thấp hơn bao nhiêu phần trăm.
3. **Bang và thành phố nào cho thuê "đáng tiền" nhất**, tức diện tích và tiện nghi nhiều so với đơn giá thuê.

Nguồn dữ liệu: https://archive.ics.uci.edu/dataset/555/apartment+for+rent+classified

---

## Cấu trúc thư mục

```
Apartment-project/
├── data/
│   ├── apartments_for_rent_classified_10K.csv   # dữ liệu gốc (sep=";", encoding cp1252)
│   ├── clean_data.csv                           # đầu ra của data_cleaning.ipynb
│   └── data_final.csv                           # đầu ra của feature_engineering.ipynb
├── notebooks/
│   ├── eda.ipynb
│   ├── output/                                  # output của Phan_Tich_Tien_Nghi.ipynb
│   ├── data_cleaning.ipynb
│   ├── feature_engineering.ipynb
│   ├── visualization.ipynb
│   ├── Du_Doan_Hoi_Quy.ipynb
│   ├── Phan_Tich_Tien_Nghi.ipynb
│   └── Phan_Tich_Vi_Tri.ipynb
├── EDA_figures/                                 # hình và bảng của eda.ipynb
├── figure/                                      # hình của các notebook còn lại
└── README.md
```

Các notebook đọc và ghi bằng đường dẫn tương đối (`../data`, `../figure`, `../EDA_figures`), nên cần **chạy từ thư mục `notebooks/`**. Riêng `Phan_Tich_Tien_Nghi.ipynb` lưu bảng và hình vào thư mục `outputs/` nằm cạnh notebook.

---

## Luồng xử lý

```
apartments_for_rent_classified_10K.csv
        │
        ├──► eda.ipynb                     (khảo sát dữ liệu gốc)
        │
        ▼
data_cleaning.ipynb  ──►  clean_data.csv  ──►  visualization.ipynb
        │
        ▼
feature_engineering.ipynb  ──►  data_final.csv
                                     │
                                     ├──► Du_Doan_Hoi_Quy.ipynb       (câu hỏi 1)
                                     ├──► Phan_Tich_Tien_Nghi.ipynb   (câu hỏi 2, mô hình cây đối chứng)
                                     └──► Phan_Tich_Vi_Tri.ipynb      (câu hỏi 3)
```

Thứ tự chạy: `data_cleaning` → `feature_engineering` → các notebook phân tích, theo thứ tự bất kỳ. `eda.ipynb` chỉ đọc dữ liệu gốc nên chạy độc lập.

---

## Mô tả các notebook

### `eda.ipynb`: khảo sát dữ liệu gốc
- Tính số lượng và tỉ lệ ô thiếu của từng cột, số giá trị riêng biệt.
- Vẽ phân phối của từng cột trên toàn bộ dữ liệu, không cắt phân vị.
- Lưu `null_summary.csv`, `distinct_values.csv` và các hình `phan_phoi_*.png` vào `EDA_figures/`.

### `data_cleaning.ipynb`: làm sạch, từ 10.000 xuống 9.762 tin, 13 cột
Notebook này chỉ xóa dòng, xóa cột và điền khuyết.

| Bước | Thao tác | Số tin bị loại hoặc thay đổi |
|---|---|---|
| Loại trùng hoàn toàn và trùng `id` | Xóa dòng | 0 |
| Chuẩn hóa tên bang, thành phố; loại tin thiếu bang hoặc thành phố | Xóa dòng | 77 |
| Đánh dấu tọa độ giả hoặc ngoài lãnh thổ Mỹ là thiếu | Đổi thành NaN | 0 |
| Chỉ giữ giá theo tháng | Xóa dòng | 2 |
| Chỉ giữ căn hộ (`housing/rent/apartment`) | Xóa dòng | 4 |
| Thiếu số phòng; số phòng tắm > 4,5; số phòng ngủ > 4 | Xóa dòng | 38 + 14 + 99 |
| Giá nhập sai ở Barstow, CA: 52.500 → 500 USD | Sửa giá trị | 1 |
| Tin đăng lại (giữ bản có ảnh tốt nhất, rồi bản đăng sớm nhất) | Xóa dòng | 4 |
| Điền khuyết: tọa độ theo trung vị (bang, thành phố); `amenities`, `pets_allowed` thiếu → `"None"` | Điền giá trị | 3.390 và 1.735 |
| Thay `cityname` bằng `city_key` = `cityname\|state`; bỏ các cột văn bản, định danh và cột chỉ có một giá trị | Thay cột, xóa cột | — |

Đầu ra là `data/clean_data.csv`. Chi tiết từng bước có trong phần markdown của notebook.

### `feature_engineering.ipynb`: tạo đặc trưng, 9.762 tin, 52 cột
Notebook này chỉ tạo cột mới, tính trên từng dòng, nên chạy trước khi chia train/test không gây rò rỉ dữ liệu.

| Nhóm | Cột tạo mới |
|---|---|
| Thời gian | `datetime`, `month` |
| Tiện nghi | `num_amenities`, `has_amenities`, 27 cột `am_*` |
| Thú cưng | `num_pets_allowed`, `pets_Cats`, `pets_Dogs`, `pets_Cats_Dogs`, `pets_None` |
| Ảnh | `photo_No`, `photo_Thumbnail`, `photo_Yes` |
| Giá, diện tích | `price_per_sqft` (chỉ dùng cho EDA), `log_price` (biến mục tiêu), `log_sqft` |

Các biến phải học từ dữ liệu, gồm số tin mỗi thành phố `city_n`, mã hóa vị trí và chuẩn hóa, được tính trong notebook mô hình, **sau khi chia train/test**.

Đầu ra là `data/data_final.csv`.

### `visualization.ipynb`: trực quan hóa
- Số tin đăng và `price_per_sqft` (trung vị, trung bình) theo tiện nghi, số phòng ngủ, số phòng tắm, bang, chính sách thú cưng và loại ảnh.
- Phân phối `price_per_sqft`.
- Ma trận tương quan Pearson và Spearman.
- Mức độ xuất hiện cùng nhau của các tiện nghi (Jaccard, sắp xếp bằng phân cụm thứ bậc).

### `Du_Doan_Hoi_Quy.ipynb`: dự đoán giá thuê bằng hồi quy
- **Mô hình:** Ridge, Lasso, OLS và hồi quy đa thức bậc 3, học trên `log_price`.
- **Biến vị trí `loc_te`:** mã hóa log đơn giá theo thành phố.
  - Thành phố có ít nhất n tin trong train: lấy trung bình của chính thành phố, tính kiểu leave-one-out trên tập train.
  - Thành phố ít tin hơn hoặc chưa xuất hiện: lấy trung bình của k thành phố đạt chuẩn gần nhất, theo khoảng cách haversine.
- **Đánh giá bằng nested CV:**
  - Vòng ngoài: 5 fold test.
  - Vòng trong: 5-fold CV trên phần train, chọn (n, k) theo MSE.
  - Kết quả báo cáo là trung bình ± độ lệch chuẩn qua 5 fold.
- **Đổi dự đoán về USD:** `exp(dự đoán)` nhân hệ số smearing của Duan, tính trên phần train của từng fold.
- **Hình:** lưới MSE theo (n, k) và phân phối giá dự đoán out-of-fold so với giá thực tế.

### `Phan_Tich_Tien_Nghi.ipynb`: tiện nghi, thú cưng và mô hình đối chứng
- **Hồi quy tuyến tính trên `log(price)`** với hai đặc tả:
  - M1: hiệu ứng cố định theo bang.
  - M2: hiệu ứng cố định theo thành phố.
  - Sai số chuẩn cluster theo thành phố; p-value hiệu chỉnh Benjamini–Hochberg (FDR).
- **Bảng premium:** tiện nghi X đi kèm giá chênh bao nhiêu %, tính bằng `exp(γ) − 1` kèm khoảng tin cậy 95%.
- **So sánh khả năng dự báo trên 5 fold test:** mô hình ngây thơ, M1, M2.

### `Phan_Tich_Vi_Tri.ipynb`: xếp hạng bang và thành phố theo mức "đáng tiền"
- **Điểm T của mỗi tin**, tính theo phân vị trong cùng nhóm số phòng ngủ:
  `T = (pct_sqft + pct_amenities) / 2 − pct_price_per_sqft`.
- **Xếp hạng** bang (ít nhất 30 tin) và thành phố (ít nhất 20 tin) theo trung vị T, kèm khoảng tin cậy bootstrap.
- **Phân tích độ nhạy:** thử 6 bộ trọng số và các ngưỡng số tin 10, 20, 30. Đo độ ổn định bằng số bang còn trong top 10 và tương quan Spearman.
- **Hình:** top/bottom 10, heatmap thứ hạng, phân rã T thành ba thành phần, phân phối T.

---

## Kết quả chính

### Dự đoán giá thuê (5 fold test, trung bình qua các fold)

| Mô hình | Notebook | R² (log) | R² (USD) | MAE (USD) | RMSE (USD) |
|---|---|---|---|---|---|
| Ridge | Du_Doan_Hoi_Quy | 0,743 | 0,719 | 257,2 | 439,3 |
| Lasso | Du_Doan_Hoi_Quy | 0,742 | 0,720 | 257,3 | 438,9 |
| OLS | Du_Doan_Hoi_Quy | 0,743 | 0,719 | 257,5 | 439,2 |
| **Đa thức bậc 3** | Du_Doan_Hoi_Quy | **0,754** | **0,726** | **251,1** | **432,9** |
| M2 (FE thành phố) | Phan_Tich_Tien_Nghi | 0,727 | 0,689 | khoảng 266 | — |
| Random Forest | Phan_Tich_Tien_Nghi | 0,782 | 0,751 | khoảng 228 | — |
| Gradient Boosting | Phan_Tich_Tien_Nghi | 0,799 | 0,769 | khoảng 221 | khoảng 398 |

Hai notebook chia fold riêng, nên các con số chỉ so sánh tương đối. R² (USD) dao động giữa các fold nhiều hơn R² (log), vì vài căn rất đắt rơi vào fold nào thì kéo R² của fold đó xuống.

### Tiện nghi và giá thuê (M2: so với căn tương tự trong cùng thành phố)
- **Đi kèm giá cao hơn:** Elevator +12,9% (CI 95%: +8,3% đến +17,8%); Internet Access và Wood Floors khoảng +6,6%; Gym, Hot Tub khoảng +4%; Pool, Parking và cho nuôi cả chó lẫn mèo khoảng +2% đến +3%.
- **Đi kèm giá thấp hơn:** Playground −10,3%; AC, Tennis, Refrigerator, Garbage Disposal khoảng −4% đến −5%.
- Đây là **tương quan có kiểm soát**, không phải quan hệ nhân quả. Ví dụ Elevator còn phản ánh vị trí trung tâm mà hiệu ứng cố định theo thành phố chưa bắt hết.

---

## Cài đặt và chạy

Cần Python 3.10 trở lên và các thư viện:

```bash
pip install numpy pandas matplotlib scipy scikit-learn statsmodels
```

Chạy lần lượt từ thư mục `notebooks/`:

1. `data_cleaning.ipynb` tạo `data/clean_data.csv`.
2. `feature_engineering.ipynb` tạo `data/data_final.csv`.
3. Các notebook phân tích, thứ tự bất kỳ.

Thời gian chạy tham khảo trên CPU:
- `Du_Doan_Hoi_Quy.ipynb`: vài phút, vì nested CV lặp qua 16 cặp (n, k) × 25 lượt fit cho mỗi mô hình.
- `Phan_Tich_Tien_Nghi.ipynb`: khoảng 10–15 phút, phần lớn cho `GridSearchCV` của mô hình cây.

## Lưu ý khi đọc dữ liệu

- Trong dữ liệu gốc, chuỗi `None` ở `pets_allowed` nghĩa là **không cho nuôi thú cưng**, không phải ô thiếu. Ô thiếu thật được ghi là `null`.
- Khi đọc `clean_data.csv`, phải giữ chuỗi `None` bằng:
  ```python
  pd.read_csv("../data/clean_data.csv", keep_default_na=False, na_values=[""])
  ```
- Các cột `price`, `price_per_sqft`, `log_price` chứa biến mục tiêu, **không đưa vào mô hình làm biến đầu vào**.
- Dùng `city_key` (`cityname|state`) thay vì tên thành phố, vì nhiều thành phố trùng tên ở các bang khác nhau, ví dụ Portland, OR và Portland, ME.
