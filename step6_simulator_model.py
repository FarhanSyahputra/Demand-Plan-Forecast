"""
STEP 6: Scenario Simulator Model
Retrains using ONLY features a planner would actually set/know in advance:
Price, Discount, Inventory Level, Category, Region, Weather, Promotion,
Competitor Pricing, Seasonality, Epidemic, Month/DayOfWeek.

Deliberately EXCLUDES Units Sold, Units Ordered, and Demand lag/rolling
features, since those aren't known ahead of time and are circular with
the target (Units Sold ~= Demand most of the time). This trades some
accuracy for a model that's actually usable as a live what-if tool.
"""
import pandas as pd
import numpy as np
import xgboost as xgb
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import joblib
import json

df = pd.read_pickle('/home/claude/outputs/features_full.pkl')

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

model = xgb.XGBRegressor(
    n_estimators=500, max_depth=6, learning_rate=0.05,
    subsample=0.8, colsample_bytree=0.8, random_state=42, n_jobs=-1
)
model.fit(X_train, y_train)
preds = model.predict(X_test)

mae = mean_absolute_error(y_test, preds)
rmse = np.sqrt(mean_squared_error(y_test, preds))
r2 = r2_score(y_test, preds)
mape = np.mean(np.abs((y_test - preds) / y_test.replace(0, np.nan))) * 100

print(f"Scenario Simulator Model (no-leakage features)")
print(f"MAE: {mae:.2f} | RMSE: {rmse:.2f} | R2: {r2:.4f} | MAPE: {mape:.2f}%")

importances = pd.Series(model.feature_importances_, index=X_train.columns).sort_values(ascending=False)
print("\nFeature importances:\n", importances.head(15))

# ---- Export for the web app ----
joblib.dump(model, '/home/claude/outputs/simulator_model.joblib')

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
        'Price': {'type': 'number', 'min': 4.0, 'max': 250.0, 'default': 65.0, 'step': 0.5},
        'Discount': {'type': 'number', 'min': 0, 'max': 30, 'default': 10, 'step': 1},
        'Inventory Level': {'type': 'number', 'min': 0, 'max': 2500, 'default': 300, 'step': 10},
        'Competitor Pricing': {'type': 'number', 'min': 4.0, 'max': 270.0, 'default': 68.0, 'step': 0.5},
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
with open('/home/claude/outputs/simulator_metadata.json', 'w') as f:
    json.dump(metadata, f, indent=2, default=str)

print("\nSaved simulator_model.joblib + simulator_metadata.json")
