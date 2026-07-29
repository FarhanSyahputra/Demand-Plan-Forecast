"""
Demand Forecast Web App
Flask backend serving a real-time prediction form backed by the trained
XGBoost scenario-simulator model.

Run:
    pip install -r requirements.txt
    python app.py
Then open http://127.0.0.1:5000
"""
import os
# Must be set BEFORE numpy/xgboost import — avoids an OpenBLAS threading bug
# that shows up as "Memory allocation still failed after 10 retries" on Windows.
os.environ['OPENBLAS_NUM_THREADS'] = '1'
os.environ['OMP_NUM_THREADS'] = '1'
os.environ['MKL_NUM_THREADS'] = '1'

from flask import Flask, render_template, request, jsonify
import joblib
import json
import numpy as np
import pandas as pd

app = Flask(__name__)

MODEL = joblib.load('simulator_model.joblib')
with open('simulator_metadata.json') as f:
    METADATA = json.load(f)

FEATURE_COLUMNS = METADATA['feature_columns']
CAT_COLUMNS = METADATA['categorical_columns_onehot']
INPUT_FIELDS = METADATA['input_fields']


def build_feature_row(payload):
    """Turns the raw form inputs into the one-hot encoded row the model expects."""
    month = int(payload['Month'])
    dow = int(payload['DayOfWeek'])

    row = {
        'Price': float(payload['Price']),
        'Discount': float(payload['Discount']),
        'Inventory Level': float(payload['Inventory Level']),
        'Competitor Pricing': float(payload['Competitor Pricing']),
        'Promotion': int(payload['Promotion']),
        'Epidemic': int(payload['Epidemic']),
        'Month': month,
        'DayOfWeek': dow,
        'IsWeekend': 1 if dow >= 5 else 0,
        'Month_sin': np.sin(2 * np.pi * month / 12),
        'Month_cos': np.cos(2 * np.pi * month / 12),
        'DOW_sin': np.sin(2 * np.pi * dow / 7),
        'DOW_cos': np.cos(2 * np.pi * dow / 7),
    }

    # one-hot encode the categorical inputs to match training columns
    for col in ['Category', 'Region', 'Weather Condition', 'Seasonality']:
        selected = payload[col]
        for opt in INPUT_FIELDS[col]['options']:
            row[f'{col}_{opt}'] = 1 if opt == selected else 0

    df_row = pd.DataFrame([row])
    df_row = df_row.reindex(columns=FEATURE_COLUMNS, fill_value=0)
    return df_row


@app.route('/')
def index():
    return render_template('index.html', fields=INPUT_FIELDS, metrics=METADATA['test_metrics'])


@app.route('/predict', methods=['POST'])
def predict():
    payload = request.get_json()
    X = build_feature_row(payload)
    pred = float(MODEL.predict(X)[0])
    pred = max(0, round(pred))
    return jsonify({'predicted_demand': pred})


if __name__ == '__main__':
    app.run(debug=True, port=5000)