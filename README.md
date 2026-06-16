# 📈 Sales Forecasting with ARIMA & Prophet

A machine learning project that forecasts daily sales amounts using classical time series models — **ARIMA** (via `pmdarima` auto-selection) and **Facebook Prophet**. The project covers data loading, exploratory analysis, model training, 30–90 day forecasting, and error evaluation.

---

## 🗂️ Project Structure

```
sales-forecasting/
├── salesproject.ipynb       # Main Colab notebook (full pipeline)
├── analysis.py              # Standalone Python script (ARIMA pipeline)
├── sales_dataset.csv        # Input dataset (1,095 daily records)
├── requirements.txt         # Python dependencies
├── .gitignore               # Git ignore rules
└── README.md                # Project documentation
```

---

## 📊 Dataset

| Field            | Description                        |
|------------------|------------------------------------|
| `date`           | Daily date index (2021–2024)       |
| `product_id`     | Product identifier                 |
| `sales_quantity` | Units sold per day                 |
| `sales_amount`   | Revenue in dollars (target column) |

- **Rows:** 1,095 (3 years of daily data)
- **No missing values**
- Date range: `2021-01-01` → `2023-12-31`

---

## 🤖 Models Used

### 1. Auto ARIMA (`pmdarima`)
- Automatically selects the best ARIMA order by minimizing AIC
- Best model found: **ARIMA(5, 0, 0)** with intercept
- Used for **30-day** and **90-day** forecasting

### 2. Facebook Prophet
- Additive decomposition model (trend + seasonality + holidays)
- Weekly and yearly seasonality enabled
- Used for **30-day** forward forecasting with confidence intervals

---

## 📉 Model Results

| Metric | Value |
|--------|-------|
| Best ARIMA Order | `(5, 0, 0)` |
| AIC Score | `12,830.27` |
| MAE (90-day test) | `121.24` |
| RMSE (90-day test) | `138.40` |

> Training set: first 1,005 days | Test set: last 90 days

---

## 🚀 Getting Started

### 1. Clone the Repository
```bash
git clone https://github.com/YOUR_USERNAME/sales-forecasting.git
cd sales-forecasting
```

### 2. Install Dependencies
```bash
pip install -r requirements.txt
```

### 3. Run in Google Colab
Open `salesproject.ipynb` in [Google Colab](https://colab.research.google.com/) and run all cells.

### 4. Run Locally
```bash
python analysis.py
```
Outputs `plot_arima_forecast.png` in the working directory.

---

## 📦 Requirements

See `requirements.txt`. Key libraries:

- `pandas`, `numpy` — data manipulation
- `matplotlib`, `seaborn` — visualization
- `scikit-learn` — evaluation metrics (MAE, RMSE)
- `pmdarima` — Auto ARIMA model selection
- `prophet` — Facebook Prophet forecasting
- `statsmodels` — ARIMA base implementation

---

## 📸 Sample Output

| Plot | Description |
|------|-------------|
| Sales Trend | Daily sales amount over 3 years |
| ARIMA Forecast | Train vs Actual vs 90-day Forecast |
| Prophet Forecast | 30-day forecast with uncertainty bands |

---

## 🛠️ Tech Stack

![Python](https://img.shields.io/badge/Python-3.12-blue)
![Colab](https://img.shields.io/badge/Google_Colab-Notebook-orange)
![Prophet](https://img.shields.io/badge/Prophet-1.2.1-green)
![pmdarima](https://img.shields.io/badge/pmdarima-2.1.1-purple)

---

## 📄 License

This project is open source and available under the [MIT License](LICENSE).

---

## 👤 Author

> Made with 📊 and Python.  
> Feel free to fork, star ⭐, and contribute!
