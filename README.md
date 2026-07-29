# 📊 Demand Forecast Simulator

A live "what-if" web app for retail demand planning: adjust price, discount,
inventory, category, region, weather, season, and promotion status, and get
an instant demand estimate — powered by a trained XGBoost model.

<img width="1536" height="832" alt="Screenshot" src="https://github.com/user-attachments/assets/154fc400-9526-44ab-891b-4b2be0c6aa76" />



---

## Business problem

Retailers routinely have to decide, ahead of time and without knowing the
future:

- How much **inventory** to stock for a given product/store
- What **price** or **discount** to set
- Whether a **promotion** is worth running for a given category/season

Get it wrong and the cost shows up either as **stockouts** (lost sales, poor
customer experience) or **overstock** (markdowns, holding costs, waste).

**The question this project answers:**
> Given only the variables a planner actually knows *before* making a
> decision — price, discount, inventory level, category, region, weather,
> season, promotion — can we estimate demand well enough to support that
> decision, without needing historical sales data that doesn't exist yet?

## Why this model is deliberately "leakage-free"

A more accurate demand model is possible if you're allowed to use recent
sales history (lagged/rolling demand, `Units Sold`, etc.) — but those
features aren't knowable in advance, so they're useless for a genuine
what-if tool. This model **intentionally excludes** them, trading some
accuracy for something actually usable at decision time:

| Metric | Value |
|---|---|
| Test R² | 0.64 |
| MAE | ~20 units |
| RMSE | ~27 units |
| MAPE | ~30% |

**Bottom line:** planning-stage variables alone (price, discount, inventory,
seasonality) explain about 64% of demand variance in this dataset. That's
a real, if imperfect, signal — useful for directional scenario testing
and comparing options, not for precise forecasting.

---

## Dataset

- **76,000 rows** — 5 stores × 20 products × daily records, Jan 2022–Jan 2024
- Features used: `Price`, `Discount`, `Inventory Level`, `Category`,
  `Region`, `Weather Condition`, `Promotion`, `Competitor Pricing`,
  `Seasonality`, `Epidemic`, plus calendar features (month, day-of-week)
- Target: `Demand`

---

## Project structure

```
.
├── app.py                       # Flask backend + /predict endpoint
├── train_model.py               # regenerates the model locally from the CSV
├── step6_simulator_model.py     # reference: how the model was originally trained
├── simulator_model.joblib       # trained XGBoost model (no-leakage features)
├── simulator_metadata.json      # feature schema + input field config
├── demand_forecasting.csv       # training data
├── requirements.txt
├── templates/
│   └── index.html               # the form + result UI
└── static/
    ├── style.css
    └── app.js                   # live AJAX calls to /predict
```

---

## How it works

1. `index.html` renders a form from `simulator_metadata.json`'s
   `input_fields` config, so if you retrain the model with different
   fields later, you only need to update the metadata — the form
   regenerates itself.
2. `app.js` listens for any input change, debounces by 250ms, and POSTs
   the current form values as JSON to `/predict`.
3. `app.py`'s `build_feature_row()` re-creates the exact one-hot encoded
   feature row the model was trained on (same column order, same category
   dummy columns), then calls `model.predict()` and returns the result.

Training uses a **time-based** split (not random) since a random split
would leak future information into the training set.

---

## Run it

```bash
python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate
pip install -r requirements.txt

# Generate the model yourself from the included CSV
python train_model.py

python app.py
```

Then open **http://127.0.0.1:5000**. Every time you change a field, the
app calls `/predict` in the background and updates the gauge — no page
reload, no "Submit" button needed.

> `simulator_model.joblib` is included pre-trained, but running
> `train_model.py` yourself first avoids any risk of the binary file
> getting corrupted in transfer, and lets you retrain on your own data.

---

## Tech stack

Python · pandas · NumPy · XGBoost · Flask · vanilla JS/CSS (no frontend
framework)

---

## Limitations & next steps

- R²=0.64 reflects a genuinely hard problem — demand has variance that
  price/discount/inventory alone can't explain (e.g. unmodeled local
  events, marketing outside this dataset, competitor actions beyond price).
- Store- and product-specific models (rather than one global model) could
  improve accuracy further, at the cost of needing many separate models.
- The app currently serves a single global model; a natural extension is
  letting the user pick a specific Store ID / Product ID.
- Confidence intervals are currently a flat ±MAE band; a quantile
  regression or conformal prediction approach would give better-calibrated,
  per-prediction uncertainty.

---

## License

MIT
