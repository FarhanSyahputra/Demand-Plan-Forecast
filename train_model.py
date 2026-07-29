"""
Run this ONCE, locally, in the same folder as app.py, to generate
simulator_model.joblib and simulator_metadata.json yourself.

This avoids any issues with the binary .joblib file getting corrupted
during download/transfer.

Usage:
    1. Put your demand_forecasting.csv in this same folder
    2. python train_model.py
    3. Then run: python app.py
"""
import os
# Must be set BEFORE numpy/xgboost import — avoids an OpenBLAS threading bug
# that shows up as "Memory allocation still failed after 10 retries" on Windows.
os.environ['OPENBLAS_NUM_THREADS'] = '1'
os.environ['OMP_NUM_THREADS'] = '1'
os.environ['MKL_NUM_THREADS'] = '1'

import pandas as pd
import numpy as np
import xgboost as xgb
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import joblib
import json
import sys
import os

CSV_PATH = 'demand_forecasting.csv'

if not os.path.exists(CSV_PATH):
    print(f"ERROR: Could not find '{CSV_PATH}' in this folder.")
    print("Please copy your demand_forecasting.csv file here and run this script again.")
    sys.exit(1)

print("Loading data...")
df = pd.read_csv(CSV_PATH, parse_dates=['Date'])
df = df.sort_values(['Store ID', 'Product ID', 'Date']).reset_index(drop=True)

# ---- Calendar features ----
df['Month'] = df['Date'].dt.month
df['DayOfWeek'] = df['Date'].dt.dayofweek
df['IsWeekend'] = (df['DayOfWeek'] >= 5).astype(int)
df['Month_sin'] = np.sin(2 * np.pi * df['Month'] / 12)
df['Month_cos'] = np.cos(2 * np.pi * df['Month'] / 12)
df['DOW_sin'] = np.sin(2 * np.pi * df['DayOfWeek'] / 7)
df['DOW_cos'] = np.cos(2 * np.pi * df['DayOfWeek'] / 7)

FEATURES = [
    'Price', 'Discount', 'Inventory Level', 'Competitor Pricing',
    'Promotion', 'Epidemic', 'Month', 'DayOfWeek', 'IsWeekend',
    'Month_sin', 'Month_cos', 'DOW_sin', 'DOW_cos',
    'Category', 'Region', 'Weather Condition', 'Seasonality'
]
TARGET = 'Demand'

data = df[FEATURES + [TARGET, 'Date']].copy()
cat_cols = ['Category', 'Region', 'Weather Condition', 'Seasonality']
data_encoded = pd.get_dummies(data, columns=cat_cols, drop_first=False)
data_encoded = data_encoded.sort_values('Date')

split_date = data_encoded['Date'].quantile(0.85, interpolation='nearest')
train = data_encoded[data_encoded['Date'] <= split_date]
test = data_encoded[data_encoded['Date'] > split_date]

drop_cols = ['Date', TARGET]
X_train, y_train = train.drop(columns=drop_cols), train[TARGET]
X_test, y_test = test.drop(columns=drop_cols), test[TARGET]
X_train, X_test = X_train.align(X_test, join='left', axis=1, fill_value=0)

print("Training model...")
model = xgb.XGBRegressor(
    n_estimators=500, max_depth=6, learning_rate=0.05,
    subsample=0.8, colsample_bytree=0.8, random_state=42, n_jobs=1
)
model.fit(X_train, y_train)
preds = model.predict(X_test)

mae = mean_absolute_error(y_test, preds)
rmse = np.sqrt(mean_squared_error(y_test, preds))
r2 = r2_score(y_test, preds)
mape = np.mean(np.abs((y_test - preds) / y_test.replace(0, np.nan))) * 100

print(f"\nModel trained. MAE: {mae:.2f} | RMSE: {rmse:.2f} | R2: {r2:.4f} | MAPE: {mape:.2f}%")

joblib.dump(model, 'simulator_model.joblib')

feature_columns = list(X_train.columns)
category_options = sorted(df['Category'].unique().tolist())
region_options = sorted(df['Region'].unique().tolist())
weather_options = sorted(df['Weather Condition'].unique().tolist())
season_options = sorted(df['Seasonality'].unique().tolist())

metadata = {
    'model_name': 'XGBoost (scenario simulator)',
    'feature_columns': feature_columns,
    'test_metrics': {'MAE': mae, 'RMSE': rmse, 'R2': r2, 'MAPE%': mape},
    'input_fields': {
        'Price': {'type': 'number', 'min': float(df['Price'].min()), 'max': float(df['Price'].max()),
                   'default': round(float(df['Price'].mean()), 1), 'step': 0.5},
        'Discount': {'type': 'number', 'min': float(df['Discount'].min()), 'max': float(df['Discount'].max()),
                     'default': round(float(df['Discount'].mean())), 'step': 1},
        'Inventory Level': {'type': 'number', 'min': float(df['Inventory Level'].min()),
                             'max': float(df['Inventory Level'].max()),
                             'default': round(float(df['Inventory Level'].mean())), 'step': 10},
        'Competitor Pricing': {'type': 'number', 'min': float(df['Competitor Pricing'].min()),
                                'max': float(df['Competitor Pricing'].max()),
                                'default': round(float(df['Competitor Pricing'].mean()), 1), 'step': 0.5},
        'Promotion': {'type': 'select', 'options': [0, 1], 'default': 0},
        'Epidemic': {'type': 'select', 'options': [0, 1], 'default': 0},
        'Category': {'type': 'select', 'options': category_options, 'default': category_options[0]},
        'Region': {'type': 'select', 'options': region_options, 'default': region_options[0]},
        'Weather Condition': {'type': 'select', 'options': weather_options, 'default': weather_options[0]},
        'Seasonality': {'type': 'select', 'options': season_options, 'default': season_options[0]},
        'Month': {'type': 'select', 'options': list(range(1, 13)), 'default': 6},
        'DayOfWeek': {'type': 'select', 'options': list(range(0, 7)), 'default': 0},
    },
    'categorical_columns_onehot': cat_cols,
}
with open('simulator_metadata.json', 'w') as f:
    json.dump(metadata, f, indent=2, default=str)

print("\nSaved simulator_model.joblib + simulator_metadata.json in this folder.")
print("You can now run: python app.py")