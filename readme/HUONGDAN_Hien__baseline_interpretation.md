# HƯỚNG DẪN đọc `02_baseline_interpretation.ipynb`

File này giải thích **ý nghĩa từng dòng code** trong notebook baseline và diễn giải giá thuê. Thứ tự các phần trùng với thứ tự trong notebook. Mỗi phần chép lại đoạn code, sau đó giải thích từng dòng hoặc từng cụm dòng liền nhau.

- Dữ liệu vào: `../data/data_final.csv` (9.762 dòng, 58 cột).
- Kết quả ra: thư mục `outputs/` nằm cạnh notebook.
- Chạy notebook từ thư mục `baseline_interpretation/` để các đường dẫn tương đối đúng. Thời gian chạy khoảng 3 đến 5 phút.

---

## 0. Thư viện và cấu hình

```python
import warnings
from pathlib import Path
```
- `warnings`: dùng để tắt bớt cảnh báo không quan trọng.
- `Path`: xử lý đường dẫn file theo kiểu đối tượng, chạy được trên cả Windows lẫn Linux.

```python
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import statsmodels.formula.api as smf
from statsmodels.stats.multitest import multipletests
```
- `numpy`: tính toán số học như `log`, `exp`, `where`, `select`.
- `pandas`: đọc và xử lý bảng dữ liệu (DataFrame).
- `matplotlib.pyplot`: vẽ hình.
- `statsmodels.formula.api` (viết tắt `smf`): chạy hồi quy OLS bằng công thức kiểu R, ví dụ `"y ~ x1 + C(x2)"`. Thư viện này cho ra p-value và khoảng tin cậy, điều mà sklearn không có.
- `multipletests`: hiệu chỉnh p-value khi kiểm định nhiều giả thuyết cùng lúc (ở đây dùng Benjamini–Hochberg).

```python
from sklearn.model_selection import train_test_split, GridSearchCV, KFold, cross_val_score
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor, HistGradientBoostingRegressor
from sklearn.dummy import DummyRegressor
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from sklearn.inspection import PartialDependenceDisplay, permutation_importance
```
- `train_test_split`: chia dữ liệu thành tập train và tập test.
- `GridSearchCV`: thử mọi tổ hợp siêu tham số trong một lưới và chọn tổ hợp tốt nhất bằng cross-validation.
- `KFold`: chia dữ liệu thành k phần (fold) để làm cross-validation.
- `cross_val_score`: tính điểm của mô hình trên từng fold.
- `ColumnTransformer`: áp dụng các phép biến đổi khác nhau cho từng nhóm cột.
- `OneHotEncoder`: biến cột phân loại thành nhiều cột 0/1.
- `Pipeline`: nối bước tiền xử lý với mô hình thành một khối, để `fit` và `predict` một lần là chạy cả hai.
- `LinearRegression`: hồi quy tuyến tính.
- `RandomForestRegressor`, `HistGradientBoostingRegressor`: hai mô hình cây dùng để đối chứng.
- `DummyRegressor`: mô hình "ngây thơ", luôn dự đoán một hằng số. Dùng làm mốc dưới để so sánh.
- `mean_squared_error`, `mean_absolute_error`, `r2_score`: các chỉ số RMSE (sau khi lấy căn), MAE và R².
- `PartialDependenceDisplay`: vẽ đồ thị PDP và ICE.
- `permutation_importance`: đo độ quan trọng của biến bằng cách xáo trộn biến đó.

```python
warnings.filterwarnings("ignore", category=FutureWarning)
pd.set_option("display.width", 160)
pd.set_option("display.max_columns", 40)
plt.rcParams["figure.dpi"] = 110
```
- Dòng 1: ẩn các cảnh báo kiểu "tính năng này sẽ thay đổi ở phiên bản sau".
- Dòng 2–3: cho pandas in bảng rộng hơn và hiển thị tới 40 cột, để bảng không bị cắt.
- Dòng 4: tăng độ phân giải hình vẽ lên 110 dpi.

```python
DATA_PATH = Path("../data/data_final.csv")
OUT_DIR = Path("outputs")
OUT_DIR.mkdir(exist_ok=True)
SEED = 42
```
- `DATA_PATH`: đường dẫn tới file dữ liệu. Nếu để file ở chỗ khác thì sửa dòng này.
- `OUT_DIR`: thư mục lưu kết quả.
- `mkdir(exist_ok=True)`: tạo thư mục `outputs` nếu chưa có, và không báo lỗi nếu đã có.
- `SEED = 42`: hạt giống ngẫu nhiên. Mọi bước có yếu tố ngẫu nhiên (chia train/test, Random Forest, ...) đều dùng số này để chạy lại ra đúng kết quả cũ.

---

## 1.1 Đọc dữ liệu và loại giá bất thường

```python
raw = pd.read_csv(DATA_PATH)
print("Ban đầu:", raw.shape)
df = raw.copy()
```
- Đọc CSV vào `raw` rồi in số dòng và số cột (9762, 58).
- `df = raw.copy()`: làm việc trên một bản sao, để `raw` luôn giữ nguyên dữ liệu gốc.

```python
lpps = np.log(df["price"] / df["square_feet"])
```
- Tính **log của giá trên mỗi ft²** cho từng tin. Lấy log để phân phối bớt lệch, khi đó quy tắc IQR mới hợp lý.

```python
q1, q3 = lpps.quantile([0.25, 0.75])
iqr = q3 - q1
mask = lpps.between(q1 - 3 * iqr, q3 + 3 * iqr)
```
- `q1`, `q3`: phân vị 25% và 75%.
- `iqr`: khoảng tứ phân vị.
- `mask`: cột True/False, True nếu tin nằm trong khoảng `[Q1 − 3·IQR, Q3 + 3·IQR]`. Hệ số 3 (thay vì 1,5 như thường lệ) rất rộng nên chỉ bắt những lỗi nhập rõ ràng.

```python
display(df.loc[~mask, ["group_id", "price", "square_feet", "bedrooms", "cityname", "state"]])
df = df[mask].reset_index(drop=True)
print("Sau khi loại giá/ft² bất thường:", df.shape)
```
- `~mask` nghĩa là "không thỏa". Dòng 1 hiển thị các tin bị loại để kiểm tra bằng mắt (ra 2 tin: Barstow giá 52.500 USD và Manhattan 130 ft²).
- Dòng 2: chỉ giữ tin thỏa điều kiện. `reset_index(drop=True)` đánh lại số thứ tự dòng từ 0.
- Dòng 3: in kích thước sau khi lọc (9760 dòng).

---

## 1.2 Tạo biến

```python
AMEN_LABEL_ALL = {
    "am_parking": "Parking", "am_dishwasher": "Dishwasher", ...
}
```
- Từ điển ánh xạ **tên cột** sang **tên hiển thị** của 27 tiện nghi, dùng cho bảng và hình.

```python
assert set(AMEN_LABEL_ALL) == {c for c in df.columns if c.startswith("am_")}, "cột am_* trong file đã thay đổi"
```
- Kiểm tra an toàn: tập cột `am_*` trong file phải khớp đúng với từ điển. Nếu nhóm sửa `data_final.csv`, thêm hoặc bớt tiện nghi, notebook sẽ dừng ngay tại đây với thông báo rõ ràng, không chạy tiếp với nhãn sai.

```python
amen_counts = df[list(AMEN_LABEL_ALL)].sum().sort_values(ascending=False)
display(amen_counts.rename(AMEN_LABEL_ALL).to_frame("số tin"))
```
- Cột `am_*` là 0/1, nên `.sum()` cho biết **số tin có tiện nghi đó**. Sắp xếp giảm dần.
- Dòng 2 hiển thị bảng số tin theo tên dễ đọc.

```python
MIN_AMEN = 100
AMEN_COLS = amen_counts[amen_counts >= MIN_AMEN].index.tolist()
AMEN_LABEL = {c: AMEN_LABEL_ALL[c] for c in AMEN_COLS}
```
- Chỉ giữ tiện nghi xuất hiện ở **ít nhất 100 tin** (ra 23 tiện nghi). Doorman, Alarm, Golf, Luxury có dưới 30 tin nên hệ số sẽ quá nhiễu và bị bỏ.
- `AMEN_COLS`: danh sách tên cột tiện nghi được dùng trong mô hình.
- `AMEN_LABEL`: từ điển nhãn, chỉ gồm 23 tiện nghi đó.

```python
df["pets"] = np.select(
    [df["pets_Cats_Dogs"] == 1, df["pets_Cats"] == 1, df["pets_Dogs"] == 1],
    ["cats_dogs", "cats_only", "dogs_only"], default="none")
```
- Gộp 4 cột one-hot `pets_*` thành **một cột phân loại** `pets`. `np.select` duyệt từng điều kiện theo thứ tự, điều kiện nào đúng thì lấy nhãn tương ứng, không điều kiện nào đúng thì lấy `"none"`.
- Lý do gộp: trong công thức hồi quy, một biến phân loại với mức gốc `none` dễ đọc hơn 4 cột rời.

```python
df["has_photo"] = np.select([df["photo_Yes"] == 1, df["photo_Thumbnail"] == 1], [2, 1], default=0)
```
- Gộp `photo_*` thành một cột mã số: 2 = có ảnh đầy đủ, 1 = chỉ có ảnh thu nhỏ, 0 = không có ảnh. Cách mã này giống `clean_data.csv` trước đây.

```python
city_n_all = df["city_key"].value_counts()
df["city_fe"] = np.where(df["city_key"].map(city_n_all) >= 10, df["city_key"], "other_" + df["state"])
```
- `city_n_all`: số tin của mỗi thành phố (`city_key` có dạng `"Seattle|WA"`).
- `city_fe`: nếu thành phố có từ 10 tin trở lên thì giữ tên thành phố, nếu không thì gộp vào nhóm `other_<bang>`. Biến này dùng làm **hiệu ứng cố định theo thành phố** trong mô hình M2. Thành phố quá ít tin sẽ có hệ số riêng rất nhiễu, nên phải gộp lại.

```python
df["src"] = df["source"].where(df["source"].isin(["RentLingo", "RentDigs.com"]), "Other")
```
- Giữ 2 nguồn tin lớn nhất, các nguồn còn lại gộp thành `"Other"`. `.where(điều_kiện, giá_trị_thay)` giữ giá trị cũ khi điều kiện đúng và thay bằng `"Other"` khi sai.

```python
print(f"{len(AMEN_COLS)} tiện nghi được dùng; {df['city_fe'].nunique()} nhóm thành phố; {df['state'].nunique()} bang")
df["pets"].value_counts()
```
- In tóm tắt: 23 tiện nghi, 231 nhóm thành phố, 51 bang.
- Dòng cuối hiển thị số tin theo từng mức thú cưng.

> `log_price`, `log_sqft`, `city_key` đã có sẵn trong `data_final.csv` nên không cần tạo lại.

---

## 1.3 Phân phối giá

```python
fig, ax = plt.subplots(1, 2, figsize=(11, 3.5))
```
- Tạo một hình gồm 1 hàng và 2 ô vẽ, kích thước 11×3,5 inch. `ax[0]` là ô trái, `ax[1]` là ô phải.

```python
ax[0].hist(df["price"], bins=80, color="#4C72B0")
ax[0].set(title="price (USD/tháng)", xlabel="USD")
ax[1].hist(df["log_price"], bins=80, color="#55A868")
ax[1].set(title="log(price)", xlabel="log USD")
```
- Ô trái vẽ histogram của giá gốc (lệch phải rõ). Ô phải vẽ histogram của log giá (gần đối xứng). Hai hình này là lý do mô hình tuyến tính dùng `log(price)`.

```python
plt.tight_layout()
plt.savefig(OUT_DIR / "price_distribution.png", bbox_inches="tight")
plt.show()
```
- `tight_layout`: tự căn lề để các nhãn không đè lên nhau.
- `savefig`: lưu hình vào `outputs/`. `bbox_inches="tight"` cắt bớt phần lề trắng thừa.
- `show`: hiển thị hình trong notebook.

(Ba dòng này lặp lại ở cuối mọi ô vẽ hình phía sau, với ý nghĩa giống hệt.)

---

## 2.1 Hồi quy tuyến tính M1 và M2

```python
amen_terms = " + ".join(AMEN_COLS)
```
- Nối 23 tên cột tiện nghi thành chuỗi `"am_parking + am_dishwasher + ..."` để chèn vào công thức hồi quy.

```python
BASE = (
    "log_price ~ log_sqft + C(bedrooms) + C(bathrooms) + C(has_photo) + has_amenities"
    ' + C(pets, Treatment("none")) + C(src) + C(month) + ' + amen_terms
)
```
- Công thức hồi quy viết theo cú pháp của statsmodels:
  - Vế trái `log_price` là biến mục tiêu. Vế phải là các biến giải thích.
  - `C(x)`: coi `x` là biến **phân loại**, statsmodels tự tạo các biến giả và bỏ mức đầu tiên làm mức gốc.
  - `C(pets, Treatment("none"))`: biến thú cưng, chọn mức gốc là `none`. Hệ số của các mức khác vì vậy đọc là "so với không cho nuôi hoặc không ghi".
  - `has_amenities`: tách nhóm "không liệt kê tiện nghi" ra khỏi nhóm "không có tiện nghi".

```python
clusters = pd.factorize(df["city_key"])[0]
fit_kw = dict(cov_type="cluster", cov_kwds={"groups": clusters})
```
- `pd.factorize` đổi tên thành phố thành mã số nguyên (0, 1, 2, ...).
- `fit_kw`: tham số để tính **sai số chuẩn cluster theo thành phố**. Các tin trong cùng thành phố không độc lập với nhau. Nếu dùng sai số OLS thường, khoảng tin cậy sẽ hẹp hơn thực tế.

```python
m1 = smf.ols(BASE + " + C(state)", data=df).fit(**fit_kw)
m2 = smf.ols(BASE + " + C(city_fe)", data=df).fit(**fit_kw)
```
- `m1`: công thức gốc cộng thêm hiệu ứng cố định theo **bang**.
- `m2`: công thức gốc cộng thêm hiệu ứng cố định theo **nhóm thành phố**. Đây là đặc tả chính.
- `**fit_kw`: truyền các tham số sai số cluster đã tạo ở trên vào hàm `fit`.

```python
print(f"M1 (FE bang): R² = {m1.rsquared:.3f}, R² hiệu chỉnh = {m1.rsquared_adj:.3f}, số tham số = {len(m1.params)}")
print(f"M2 (FE thành phố): ...")
```
- In R², R² hiệu chỉnh và số hệ số của mỗi mô hình. `:.3f` nghĩa là làm tròn 3 chữ số thập phân.

---

## 2.2 Hệ số của các biến cấu trúc

```python
def pct_table(model, terms):
    ci = model.conf_int().loc[terms]
    return pd.DataFrame({
        "coef": model.params[terms],
        "% thay đổi giá": (np.exp(model.params[terms]) - 1) * 100,
        "CI 95% thấp": (np.exp(ci[0]) - 1) * 100,
        "CI 95% cao": (np.exp(ci[1]) - 1) * 100,
        "p-value": model.pvalues[terms],
    })
```
- Hàm nhận một mô hình và danh sách tên hệ số, rồi trả về một bảng.
- `conf_int()`: khoảng tin cậy 95% của từng hệ số. Cột 0 là cận dưới, cột 1 là cận trên.
- `exp(β) − 1` nhân 100: đổi hệ số trên thang log thành **% thay đổi giá**. Cả hai cận CI cũng được đổi theo cách này.
- `pvalues`: p-value của từng hệ số.

```python
struct_terms = [t for t in m2.params.index
                if t.startswith(("log_sqft", "C(bedrooms)", "C(bathrooms)", "C(has_photo)", "C(src)", "C(month)"))]
display(pct_table(m2, struct_terms).round(3))
```
- Lọc ra tên các hệ số "cấu trúc" (diện tích, phòng ngủ, phòng tắm, ảnh, nguồn, tháng) trong M2. `startswith` nhận một tuple, nên tên hệ số bắt đầu bằng bất kỳ tiền tố nào trong tuple đều được giữ.
- Hiển thị bảng, làm tròn 3 chữ số.
- Riêng `log_sqft`, nên đọc trực tiếp cột `coef` (≈ 0,43) như **độ co giãn**, không đọc cột %.

---

## 3. Bảng premium tiện nghi và thú cưng

```python
PET_TERMS = [t for t in m2.params.index if t.startswith('C(pets')]
PREM_TERMS = AMEN_COLS + PET_TERMS
```
- `PET_TERMS`: tên 3 hệ số thú cưng, ví dụ `C(pets, Treatment("none"))[T.cats_dogs]`.
- `PREM_TERMS`: 23 tiện nghi cộng 3 mức thú cưng, tổng cộng 26 hệ số cần lập bảng.

```python
PET_LABEL = {t: "Thú cưng: " + t.split("[T.")[1].rstrip("]").replace("cats_dogs", "chó + mèo")
             .replace("cats_only", "chỉ mèo").replace("dogs_only", "chỉ chó") for t in PET_TERMS}
LABEL = {**AMEN_LABEL, **PET_LABEL}
```
- Lấy phần nằm sau `[T.` và bỏ dấu `]` để còn lại `cats_dogs`, rồi dịch sang tiếng Việt.
- `LABEL`: gộp nhãn tiện nghi và nhãn thú cưng vào chung một từ điển (`**` là toán tử mở từ điển).

```python
def premium(model, tag):
    t = pct_table(model, PREM_TERMS)
    t["p BH"] = multipletests(t["p-value"], method="fdr_bh")[1]
    return t.add_prefix(f"{tag} ")
```
- Lập bảng % cho 26 hệ số.
- `p BH`: p-value đã hiệu chỉnh theo Benjamini–Hochberg. Khi kiểm định 26 hệ số cùng lúc, kiểu gì cũng có vài hệ số "có ý nghĩa" do may rủi, và hiệu chỉnh này kiểm soát tỉ lệ phát hiện sai ở mức 5%. `[1]` lấy mảng p-value đã hiệu chỉnh trong kết quả trả về.
- `add_prefix`: thêm tiền tố `"M2 "` hoặc `"M1 "` vào tên cột để hai bảng ghép lại không bị trùng tên.

```python
prem = pd.concat([premium(m2, "M2"), premium(m1, "M1")], axis=1)
```
- Ghép bảng M2 và bảng M1 theo chiều ngang (`axis=1`).

```python
prem.insert(0, "số tin", [df[c].sum() if c in AMEN_COLS else
                          (df["pets"] == c.split("[T.")[1].rstrip("]")).sum() for c in PREM_TERMS])
prem.index = [LABEL[t] for t in prem.index]
```
- Chèn cột `số tin` vào vị trí đầu tiên. Với tiện nghi thì đếm số dòng có `am_* = 1`, với thú cưng thì đếm số dòng thuộc mức đó.
- Đổi chỉ số dòng từ tên kỹ thuật sang nhãn dễ đọc.

```python
def verdict(row):
    if row["M2 p BH"] >= 0.05:
        return "không rõ ràng"
    return "tăng giá" if row["M2 % thay đổi giá"] > 0 else "giảm giá"

prem["kết luận (M2, FDR 5%)"] = prem.apply(verdict, axis=1)
prem = prem.sort_values("M2 % thay đổi giá", ascending=False)
```
- `verdict`: nếu p đã hiệu chỉnh ≥ 0,05 thì kết luận "không rõ ràng", ngược lại thì xét dấu để ra "tăng giá" hoặc "giảm giá".
- `apply(..., axis=1)`: chạy hàm cho từng dòng.
- Sắp xếp bảng theo premium từ cao xuống thấp.

```python
show_cols = ["số tin", "M2 % thay đổi giá", "M2 CI 95% thấp", "M2 CI 95% cao", "M2 p BH",
             "kết luận (M2, FDR 5%)", "M1 % thay đổi giá", "M1 p BH"]
prem[show_cols].to_csv(OUT_DIR / "amenity_premium.csv", encoding="utf-8-sig")
```
- Chọn các cột cần báo cáo rồi lưu ra CSV. `utf-8-sig` giúp Excel đọc đúng tiếng Việt.

```python
prem[show_cols].style.format({...}).background_gradient(subset=["M2 % thay đổi giá"], cmap="RdBu", vmin=-15, vmax=15)
```
- Hiển thị bảng có định dạng: `{:+.1f}%` in kèm dấu +/− và 1 chữ số thập phân.
- `background_gradient`: tô màu cột premium, xanh là dương và đỏ là âm, thang màu từ −15% đến +15%.

### Hình premium

```python
p = prem.sort_values("M2 % thay đổi giá")
colors = np.where(p["kết luận (M2, FDR 5%)"] == "tăng giá", "#2a7ab0",
          np.where(p["kết luận (M2, FDR 5%)"] == "giảm giá", "#c0504d", "#9a9a9a"))
```
- Sắp xếp tăng dần để biến lớn nhất nằm trên cùng của hình.
- Chọn màu cho từng điểm: xanh nếu tăng giá, đỏ nếu giảm giá, xám nếu không rõ ràng. `np.where` lồng nhau tương đương if/elif/else.

```python
fig, ax = plt.subplots(figsize=(8, 8))
ax.errorbar(p["M2 % thay đổi giá"], range(len(p)),
            xerr=[p["M2 % thay đổi giá"] - p["M2 CI 95% thấp"], p["M2 CI 95% cao"] - p["M2 % thay đổi giá"]],
            fmt="none", ecolor="#bbbbbb", elinewidth=2)
```
- Vẽ thanh khoảng tin cậy nằm ngang cho từng biến. `xerr` nhận độ dài phía trái và độ dài phía phải tính từ điểm ước lượng. `fmt="none"` nghĩa là chỉ vẽ thanh, chưa vẽ điểm.

```python
ax.scatter(p["M2 % thay đổi giá"], range(len(p)), c=colors, zorder=3)
ax.scatter(p["M1 % thay đổi giá"], range(len(p)), marker="x", c="k", s=20, zorder=3, label="M1 (FE bang)")
ax.axvline(0, color="k", lw=0.8)
ax.set_yticks(range(len(p)), p.index)
ax.set_xlabel(...); ax.set_title(...); ax.legend(loc="lower right")
```
- Dòng 1: vẽ điểm premium của M2 theo màu đã chọn. `zorder=3` để điểm nằm đè lên thanh CI.
- Dòng 2: vẽ thêm dấu × đen là premium của M1, để so sánh xem premium thay đổi bao nhiêu khi kiểm soát vị trí chặt hơn.
- Dòng 3: vẽ đường dọc tại 0%.
- Dòng 4: ghi tên tiện nghi lên trục tung.
- Dòng cuối: đặt nhãn trục, tiêu đề và chú thích.

---

## 4.1 Chia train/test và chuẩn bị biến cho mô hình dự báo

```python
train, test = train_test_split(df, test_size=0.2, random_state=SEED)
train, test = train.copy(), test.copy()
```
- Chia ngẫu nhiên 80% train và 20% test.
- `.copy()` để khi thêm cột vào `train` hay `test` không gây cảnh báo `SettingWithCopyWarning`.

```python
ctr = train["city_key"].value_counts()
keep_cities = set(ctr[ctr >= 10].index)
for d in (train, test):
    d["city_fe_tr"] = np.where(d["city_key"].isin(keep_cities), d["city_key"], "other_" + d["state"])
```
- Tạo lại nhóm thành phố, nhưng lần này **chỉ đếm trên tập train**. Nếu dùng `city_fe` tạo từ toàn bộ dữ liệu thì thông tin của tập test sẽ rò sang lúc huấn luyện.

```python
y_tr, y_te = train["log_price"].values, test["log_price"].values
print(train.shape, test.shape)
```
- Lấy biến mục tiêu `log_price` của train và test dưới dạng mảng numpy.

```python
LIN_NUM = ["log_sqft", "has_amenities"] + AMEN_COLS
LIN_CAT = ["bedrooms", "bathrooms", "has_photo", "pets", "src", "month"]
```
- `LIN_NUM`: các biến được đưa thẳng vào mô hình tuyến tính.
- `LIN_CAT`: các biến phân loại cần one-hot, tương ứng với các `C(...)` trong công thức statsmodels.

```python
def linear_pipe(loc_col):
    pre = ColumnTransformer([
        ("num", "passthrough", LIN_NUM),
        ("cat", OneHotEncoder(drop="first", handle_unknown="ignore", sparse_output=False), LIN_CAT),
        ("loc", OneHotEncoder(handle_unknown="ignore", sparse_output=False), [loc_col]),
    ])
    return Pipeline([("pre", pre), ("lr", LinearRegression())])
```
- Hàm tạo pipeline hồi quy tuyến tính, với tham số là cột vị trí (`state` cho M1, `city_fe_tr` cho M2).
- `"passthrough"`: giữ nguyên các cột số.
- `drop="first"`: bỏ một mức của mỗi biến phân loại để tránh đa cộng tuyến, giống mức gốc trong statsmodels.
- `handle_unknown="ignore"`: nếu tập test có mức chưa gặp trong train (ví dụ một tháng lạ) thì gán toàn 0, không báo lỗi.
- `sparse_output=False`: trả về ma trận đặc (numpy) thay vì ma trận thưa.
- Cột vị trí không dùng `drop="first"`, vì `LinearRegression` đã có hệ số chặn và hệ số vẫn ước lượng được.

```python
TREE_FEATS = (["square_feet", "bedrooms", "bathrooms", "latitude", "longitude", "city_n",
               "has_photo", "has_amenities", "num_amenities", "month",
               "pet_cats", "pet_dogs", "src_code", "state_code"] + AMEN_COLS)
```
- Danh sách biến cho mô hình cây. Cây không cần log hay one-hot, và dùng **tọa độ** thay cho hiệu ứng cố định theo thành phố.

```python
state_codes = {s: i for i, s in enumerate(sorted(df["state"].unique()))}
src_codes = {s: i for i, s in enumerate(sorted(df["src"].unique()))}
```
- Đánh mã số cho từng bang và từng nguồn tin (AK → 0, AL → 1, ...). Gradient Boosting sẽ coi hai cột mã này là biến phân loại.

```python
for d in (train, test):
    d["pet_cats"] = d["pets"].isin(["cats_dogs", "cats_only"]).astype(int)
    d["pet_dogs"] = d["pets"].isin(["cats_dogs", "dogs_only"]).astype(int)
    d["state_code"] = d["state"].map(state_codes)
    d["src_code"] = d["src"].map(src_codes)
X_tr_tree, X_te_tree = train[TREE_FEATS].astype(float), test[TREE_FEATS].astype(float)
```
- Tách biến thú cưng thành 2 cột 0/1: "cho nuôi mèo" và "cho nuôi chó". Mức `cats_dogs` sẽ là (1, 1).
- Đổi tên bang và nguồn tin sang mã số.
- Tạo ma trận đặc trưng số thực cho cây, ở cả train và test.

---

## 4.2 Tinh chỉnh siêu tham số

```python
cv = KFold(5, shuffle=True, random_state=SEED)
```
- Chia 5 fold có xáo trộn, cố định theo SEED. Mọi bước CV phía sau đều dùng chung `cv` này.

```python
rf_grid = GridSearchCV(
    RandomForestRegressor(n_estimators=400, random_state=SEED, n_jobs=-1),
    {"max_features": [0.33, 0.6], "min_samples_leaf": [1, 3]},
    cv=cv, scoring="neg_root_mean_squared_error", n_jobs=1,
).fit(X_tr_tree, y_tr)
```
- Random Forest gồm 400 cây. `n_jobs=-1` dùng mọi nhân CPU để huấn luyện các cây song song.
- Lưới thử: tỉ lệ biến xét ở mỗi lần tách (33% hoặc 60%) và số mẫu tối thiểu ở lá (1 hoặc 3), tổng cộng 4 tổ hợp × 5 fold.
- `scoring="neg_root_mean_squared_error"`: sklearn luôn chọn điểm lớn nhất, nên dùng RMSE âm.
- `n_jobs=1` ở GridSearch để không song song hai tầng cùng lúc.

```python
gb_grid = GridSearchCV(
    HistGradientBoostingRegressor(max_iter=1500, early_stopping=True, validation_fraction=0.1,
                                  n_iter_no_change=50, random_state=SEED,
                                  categorical_features=[TREE_FEATS.index("state_code"), TREE_FEATS.index("src_code")]),
    {"learning_rate": [0.03, 0.1], "max_leaf_nodes": [15, 31, 63], "l2_regularization": [0.0, 1.0]},
    cv=cv, scoring="neg_root_mean_squared_error", n_jobs=-1,
).fit(X_tr_tree, y_tr)
```
- Gradient Boosting chạy tối đa 1.500 vòng. `early_stopping` tách ra 10% dữ liệu làm tập kiểm định và dừng khi 50 vòng liên tiếp không cải thiện.
- `categorical_features`: báo cho mô hình biết vị trí của hai cột `state_code` và `src_code` là biến phân loại.
- Lưới thử gồm tốc độ học, số lá tối đa của mỗi cây và mức phạt L2, tổng cộng 12 tổ hợp.

```python
print("RF tốt nhất:", rf_grid.best_params_, f"CV RMSE(log) = {-rf_grid.best_score_:.4f}")
print("GB tốt nhất:", ...)
rf, gb = rf_grid.best_estimator_, gb_grid.best_estimator_
```
- In bộ tham số tốt nhất và RMSE CV tương ứng (thêm dấu `-` để đổi lại thành số dương).
- `best_estimator_`: mô hình đã được huấn luyện lại trên toàn bộ train với tham số tốt nhất.

---

## 4.3 Bảng so sánh mô hình

```python
lin_m1 = linear_pipe("state").fit(train, y_tr)
lin_m2 = linear_pipe("city_fe_tr").fit(train, y_tr)
naive = DummyRegressor(strategy="median").fit(train[["log_sqft"]], y_tr)
```
- Huấn luyện hai mô hình tuyến tính và mô hình ngây thơ. Mô hình ngây thơ luôn dự đoán trung vị của `log_price` trên train. Cột `log_sqft` truyền vào chỉ để đúng cú pháp, mô hình không dùng tới.

```python
MODELS = {
    "Ngây thơ (trung vị)": (naive, ["log_sqft"]),
    "Tuyến tính M1 (FE bang)": (lin_m1, None),
    ...
}
```
- Từ điển dạng `tên → (mô hình, danh sách cột)`. Giá trị `None` nghĩa là truyền cả DataFrame vào, vì pipeline tự chọn cột.

```python
rows, preds = [], {}
for name, (model, cols) in MODELS.items():
    Xtr = train if cols is None else train[cols].astype(float)
    Xte = test if cols is None else test[cols].astype(float)
```
- Duyệt qua từng mô hình và lấy đúng ma trận đầu vào cho train và test.

```python
    if name == "Random Forest":
        from sklearn.model_selection import cross_val_predict
        res_tr = y_tr - cross_val_predict(model, Xtr, y_tr, cv=cv)
    else:
        res_tr = y_tr - model.predict(Xtr)
    smear = np.mean(np.exp(res_tr))
```
- Tính phần dư trên train để lấy **hệ số smearing của Duan**: `smear = trung bình exp(phần dư)`.
- Lý do cần hệ số này: mô hình dự đoán `log(giá)`, nhưng `exp(trung bình của log)` luôn nhỏ hơn trung bình giá thật, nên phải nhân thêm hệ số để đổi về USD cho đúng.
- Random Forest gần như học thuộc tập train nên phần dư trên train ≈ 0, khiến smearing bị sai. Vì vậy với RF, phần dư được lấy từ dự đoán out-of-fold (`cross_val_predict`).

```python
    p_log = model.predict(Xte)
    p_usd = np.exp(p_log) * smear
    preds[name] = p_usd
```
- Dự đoán trên test ở thang log, đổi về USD, rồi lưu lại để vẽ hình.

```python
    cv_scores = -cross_val_score(model, Xtr, y_tr, cv=cv, scoring="neg_root_mean_squared_error")
```
- RMSE(log) trên 5 fold của train, dùng để xem mô hình có ổn định hay không.

```python
    rows.append({
        "mô hình": name,
        "CV RMSE (log)": f"{cv_scores.mean():.4f} ± {cv_scores.std():.4f}",
        "RMSE (log)": mean_squared_error(y_te, p_log) ** 0.5,
        "R² (log)": r2_score(y_te, p_log),
        "RMSE (USD)": mean_squared_error(test["price"], p_usd) ** 0.5,
        "MAE (USD)": mean_absolute_error(test["price"], p_usd),
        "MAPE (%)": np.mean(np.abs(p_usd / test["price"] - 1)) * 100,
        "R² (USD)": r2_score(test["price"], p_usd),
    })
```
- Ghi một dòng kết quả cho mỗi mô hình:
  - `** 0.5`: lấy căn bậc hai của MSE để ra RMSE.
  - MAPE: sai số tương đối trung bình theo %.
  - Các chỉ số được tính trên cả thang log và thang USD.

```python
cmp = pd.DataFrame(rows).set_index("mô hình")
cmp.to_csv(OUT_DIR / "model_comparison.csv", encoding="utf-8-sig")
cmp.style.format({...})
```
- Đổi danh sách kết quả thành bảng, lưu ra CSV và hiển thị có định dạng số.

### Hình dự đoán và thực tế

```python
fig, axes = plt.subplots(1, 3, figsize=(14, 4.2), sharex=True, sharey=True)
lim = [test["price"].min(), test["price"].quantile(0.995)]
for ax, name in zip(axes, ["Tuyến tính M2 (FE thành phố)", "Random Forest", "Gradient Boosting"]):
    ax.scatter(test["price"], preds[name], s=4, alpha=0.35)
    ax.plot(lim, lim, "k--", lw=0.8)
    ax.set(xlim=lim, ylim=lim, title=name, xlabel="giá thật (USD)")
axes[0].set_ylabel("giá dự đoán (USD)")
```
- Tạo 3 ô vẽ dùng chung trục.
- `lim`: giới hạn trục từ giá nhỏ nhất tới phân vị 99,5%, bỏ vài căn quá đắt để phần còn lại không bị nén.
- Mỗi ô vẽ điểm (giá thật, giá dự đoán) và đường chéo `y = x` nét đứt. Điểm càng sát đường chéo thì dự đoán càng đúng.

---

## 4.3b Kiểm tra rò rỉ theo `group_id`

```python
from sklearn.model_selection import GroupKFold
gkf = GroupKFold(5)
groups_tr = train["group_id"].values
```
- `GroupKFold`: chia fold sao cho mọi tin cùng `group_id` (các tin gần như trùng nhau) luôn nằm chung một fold.

```python
leak = []
for name, (model, cols) in MODELS.items():
    Xtr = train if cols is None else train[cols].astype(float)
    r_rand = -cross_val_score(model, Xtr, y_tr, cv=cv, scoring="neg_root_mean_squared_error")
    r_grp = -cross_val_score(model, Xtr, y_tr, cv=gkf, groups=groups_tr, scoring="neg_root_mean_squared_error")
    leak.append({...})
```
- Với mỗi mô hình, tính RMSE CV hai cách: chia ngẫu nhiên và chia theo nhóm.
- Nếu chia theo nhóm cho RMSE lớn hơn hẳn thì nghĩa là chia ngẫu nhiên đã bị rò rỉ: mô hình "nhìn thấy" bản sao của tin test trong train. Kết quả thực tế chênh nhau ≤ 0,0013, tức là không có rò rỉ đáng kể.

```python
leak = pd.DataFrame(leak).set_index("mô hình")
leak.to_csv(OUT_DIR / "cv_group_leakage.csv", encoding="utf-8-sig")
leak.style.format("{:.4f}")
```
- Lưu và hiển thị bảng.

---

## 5.1 Permutation importance

```python
pi = permutation_importance(gb, X_te_tree, y_te, n_repeats=10, random_state=SEED,
                            scoring="neg_root_mean_squared_error", n_jobs=-1)
```
- Trên tập test, lần lượt xáo trộn từng biến 10 lần và đo RMSE tăng thêm bao nhiêu. Biến nào khiến RMSE tăng càng nhiều thì càng quan trọng.

```python
imp = pd.Series(pi.importances_mean, index=TREE_FEATS).sort_values()
imp.index = [AMEN_LABEL.get(i, i) for i in imp.index]
```
- Lấy mức tăng trung bình của mỗi biến và sắp xếp tăng dần.
- Đổi tên cột tiện nghi sang nhãn đẹp. `.get(i, i)` giữ nguyên tên nếu biến không phải tiện nghi.

```python
fig, ax = plt.subplots(figsize=(7, 7))
imp.tail(20).plot.barh(ax=ax, color="#4C72B0")
ax.set(title=..., xlabel=...)
```
- Vẽ biểu đồ thanh ngang cho 20 biến quan trọng nhất (`tail(20)` vì dãy đang sắp tăng dần).

---

## 5.2 Partial dependence (PDP) và ICE

```python
pdp_feats = ["square_feet", "bedrooms", "bathrooms", "city_n", "latitude", "longitude"]
fig, ax = plt.subplots(2, 3, figsize=(14, 7.5))
```
- Chọn 6 biến số để vẽ PDP và tạo lưới 2×3 ô.

```python
PartialDependenceDisplay.from_estimator(
    gb, X_tr_tree, pdp_feats, kind="both", subsample=300, random_state=SEED,
    ice_lines_kw={"alpha": 0.08, "color": "#4C72B0"}, pd_line_kw={"color": "#c0504d", "lw": 2.5},
    ax=ax.ravel(), grid_resolution=40,
)
```
- `kind="both"`: vẽ cả đường PDP (trung bình) và các đường ICE (từng căn).
- `subsample=300`: chỉ vẽ ICE cho 300 căn ngẫu nhiên để hình không bị rối.
- `ice_lines_kw` và `pd_line_kw`: ICE màu xanh mờ, PDP màu đỏ đậm.
- `ax.ravel()`: duỗi lưới 2×3 thành danh sách 6 ô.
- `grid_resolution=40`: tính tại 40 giá trị của mỗi biến.

```python
fig.suptitle("Gradient Boosting: PDP (đỏ) và ICE (xanh) trên log(price)")
```
- Đặt tiêu đề chung cho cả hình.

### PDP 2 chiều

```python
from sklearn.inspection import partial_dependence
fig, ax = plt.subplots(1, 2, figsize=(12.5, 4.6))
for a, (f1, f2), title in zip(ax, [("longitude", "latitude"), ("square_feet", "bedrooms")], [...]):
```
- Duyệt qua 2 cặp biến: (kinh độ, vĩ độ) và (diện tích, số phòng ngủ). Mỗi cặp vẽ ở một ô.

```python
    r = partial_dependence(gb, X_tr_tree.sample(2000, random_state=SEED), [f1, f2], grid_resolution=25, method="brute")
    g1, g2 = r["grid_values"]
```
- Tính PDP 2 chiều trên 2.000 tin ngẫu nhiên của train, lưới 25×25.
- `method="brute"`: dự đoán thật tại từng điểm của lưới. Cách này cho giá trị `log(price)` đúng mức, dễ đọc hơn cách `recursion`.
- `g1`, `g2`: các giá trị lưới của hai biến.

```python
    m = a.pcolormesh(g1, g2, r["average"][0].T, shading="auto", cmap="viridis")
    fig.colorbar(m, ax=a, label="log(price) dự đoán")
    a.set(xlabel=f1, ylabel=f2, title=title)
```
- Vẽ bản đồ nhiệt của giá dự đoán. `.T` chuyển vị ma trận để trục x ứng với `f1`.
- Thêm thanh màu và nhãn trục.

---

## 5.3 Premium theo mô hình cây

```python
def tree_premium(model, X, setting_on, setting_off):
    Xon, Xoff = X.copy(), X.copy()
    for k, v in setting_on.items():
        Xon[k] = v
    for k, v in setting_off.items():
        Xoff[k] = v
    return np.exp(model.predict(Xon)).mean() / np.exp(model.predict(Xoff)).mean() - 1
```
- Tạo 2 bản sao dữ liệu: `Xon` đặt tiện nghi = 1 cho **mọi** căn, `Xoff` đặt tiện nghi = 0 cho mọi căn.
- Dự đoán cả hai bản, đổi về giá bằng `exp`, lấy trung bình rồi tính tỉ số trừ 1. Kết quả là % chênh lệch giá khi chỉ thay đổi đúng tiện nghi đó.

```python
X_ref = X_tr_tree[X_tr_tree["has_amenities"] == 1]
```
- Chỉ dùng các tin có liệt kê tiện nghi. Nếu bật tiện nghi cho tin có `has_amenities = 0` thì sẽ tạo ra tổ hợp vô lý.

```python
tp = {}
for c in AMEN_COLS:
    tp[AMEN_LABEL[c]] = [tree_premium(m, X_ref, {c: 1}, {c: 0}) * 100 for m in (gb, rf)]
```
- Tính premium (%) của từng tiện nghi cho cả GB và RF.

```python
for lab, on in {"Thú cưng: chó + mèo": {"pet_cats": 1, "pet_dogs": 1},
                "Thú cưng: chỉ mèo": {"pet_cats": 1, "pet_dogs": 0},
                "Thú cưng: chỉ chó": {"pet_cats": 0, "pet_dogs": 1}}.items():
    tp[lab] = [tree_premium(m, X_tr_tree, on, {"pet_cats": 0, "pet_dogs": 0}) * 100 for m in (gb, rf)]
tp = pd.DataFrame(tp, index=["GB %", "RF %"]).T
```
- Với thú cưng, so từng mức với mức (0, 0) = không cho nuôi, và dùng toàn bộ train.
- Đổi từ điển thành bảng có 2 cột `GB %` và `RF %`. `.T` chuyển vị để mỗi biến là một dòng.

```python
compare = prem[["M2 % thay đổi giá", "M2 CI 95% thấp", "M2 CI 95% cao", "kết luận (M2, FDR 5%)"]].join(tp)
compare["GB nằm trong CI M2"] = compare["GB %"].between(compare["M2 CI 95% thấp"], compare["M2 CI 95% cao"])
compare["cùng dấu (M2, GB)"] = np.sign(compare["M2 % thay đổi giá"]) == np.sign(compare["GB %"])
```
- Ghép premium của M2 với premium của mô hình cây theo tên biến (`join`).
- Thêm 2 cột kiểm tra: premium GB có nằm trong CI của M2 không, và hai premium có cùng dấu không.

```python
compare.to_csv(OUT_DIR / "premium_linear_vs_trees.csv", encoding="utf-8-sig")
print("Tương quan premium M2 với GB:", round(compare["M2 % thay đổi giá"].corr(compare["GB %"]), 3), ...)
compare.style.format({...})
```
- Lưu bảng, in hệ số tương quan giữa các cách ước lượng premium, rồi hiển thị bảng.

### Hình premium tuyến tính và premium cây

```python
fig, ax = plt.subplots(figsize=(6.5, 6))
ax.scatter(compare["M2 % thay đổi giá"], compare["GB %"], c="#4C72B0", label="Gradient Boosting")
ax.scatter(compare["M2 % thay đổi giá"], compare["RF %"], c="#55A868", marker="s", s=18, label="Random Forest")
```
- Trục x là premium M2, trục y là premium cây. Mỗi biến là một điểm, chấm tròn cho GB và ô vuông cho RF.

```python
for lab, r in compare.iterrows():
    if abs(r["M2 % thay đổi giá"]) > 4 or abs(r["GB %"]) > 4:
        ax.annotate(lab.replace("Thú cưng: ", ""), (r["M2 % thay đổi giá"], r["GB %"]), fontsize=7,
                    xytext=(3, 3), textcoords="offset points")
```
- Chỉ ghi tên cho biến có premium lớn hơn 4% (theo trị tuyệt đối), để hình không bị rối chữ. Nhãn được đặt lệch 3 điểm ảnh so với điểm.

```python
lo = min(compare[["M2 % thay đổi giá", "GB %", "RF %"]].min()) - 1
hi = max(compare[["M2 % thay đổi giá", "GB %", "RF %"]].max()) + 1
ax.plot([lo, hi], [lo, hi], "k--", lw=0.8)
ax.axhline(0, color="grey", lw=0.5); ax.axvline(0, color="grey", lw=0.5)
```
- Tính khoảng vẽ, nới rộng thêm 1 đơn vị mỗi phía.
- Vẽ đường `y = x`. Điểm nằm trên đường này nghĩa là hai cách ước lượng bằng nhau.
- Vẽ thêm trục 0 ngang và dọc.

```python
ax.set(xlabel=..., ylabel=..., title=...)
ax.legend()
```
- Đặt nhãn trục, tiêu đề và chú thích.

---

## 6. Liệt kê file kết quả

```python
print("Đã lưu:")
for f in sorted(OUT_DIR.iterdir()):
    print("  ", f)
```
- In danh sách mọi file trong `outputs/`, sắp theo tên, để kiểm tra đã lưu đủ kết quả.

---

## Phụ lục: danh sách file kết quả

| File | Nội dung | Tạo ở mục |
|---|---|---|
| `price_distribution.png` | Histogram của giá và log giá | 1.3 |
| `amenity_premium.csv` / `.png` | Bảng và hình premium tiện nghi, thú cưng (M2 có CI, so với M1) | 3 |
| `model_comparison.csv` | RMSE, MAE, MAPE, R² của 5 mô hình trên tập test | 4.3 |
| `pred_vs_actual.png` | Giá dự đoán so với giá thật | 4.3 |
| `cv_group_leakage.csv` | CV ngẫu nhiên so với CV theo `group_id` | 4.3b |
| `permutation_importance.png` | 20 biến quan trọng nhất của GB | 5.1 |
| `pdp_numeric.png`, `pdp_2d.png` | PDP/ICE 1 chiều và 2 chiều | 5.2 |
| `premium_linear_vs_trees.csv` / `.png` | Premium M2 so với premium GB và RF | 5.3 |
