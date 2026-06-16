"""
Sales Forecasting - Standalone Analysis Script
================================================
Reproduces the full ARIMA forecasting pipeline from the Colab notebook.
Outputs: plot_arima_forecast.png

Usage:
    python analysis.py
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from pmdarima import auto_arima
from statsmodels.tsa.arima.model import ARIMA
from sklearn.metrics import mean_absolute_error, mean_squared_error

# ── 1. Load Data ─────────────────────────────────────────────────────────────
df = pd.read_csv('sales_dataset.csv')
df['date'] = pd.to_datetime(df['date'])
df = df.set_index('date')

print("Dataset loaded:", df.shape)
print(df.head())

# ── 2. Train / Test Split (last 90 days = test) ───────────────────────────
series = df['sales_amount']
train = series.iloc[:-90]
test  = series.iloc[-90:]

print(f"\nTrain size: {len(train)} | Test size: {len(test)}")

# ── 3. Auto ARIMA Model Selection ─────────────────────────────────────────
print("\nRunning Auto ARIMA...")
auto_model = auto_arima(
    train,
    seasonal=False,
    trace=True,
    error_action='ignore',
    suppress_warnings=True,
    stepwise=True
)
print("Best ARIMA order:", auto_model.order)

# ── 4. Fit Final ARIMA Model ──────────────────────────────────────────────
best_order = auto_model.order
model = ARIMA(train, order=best_order).fit()
print(model.summary())

# ── 5. Forecast 90 Days ───────────────────────────────────────────────────
forecast_res  = model.get_forecast(steps=90)
forecast_mean = forecast_res.predicted_mean
forecast_mean.index = test.index

# ── 6. Evaluation Metrics ─────────────────────────────────────────────────
mae  = mean_absolute_error(test, forecast_mean)
rmse = np.sqrt(mean_squared_error(test, forecast_mean))
print(f"\nMAE : {mae:.4f}")
print(f"RMSE: {rmse:.4f}")

# ── 7. Plot ───────────────────────────────────────────────────────────────
plt.figure(figsize=(12, 5))
plt.plot(train.index, train, label="Train", color='steelblue')
plt.plot(test.index,  test,  label="Actual", color='green')
plt.plot(forecast_mean.index, forecast_mean, label="ARIMA Forecast", color='red', linestyle='--')
plt.title(f"ARIMA{best_order} Forecast vs Actual (90 days)")
plt.xlabel("Date")
plt.ylabel("Sales Amount ($)")
plt.legend()
plt.tight_layout()
plt.savefig("plot_arima_forecast.png")
plt.show()
print("\nPlot saved → plot_arima_forecast.png")
