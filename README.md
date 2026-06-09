# House Price Prediction Dashboard

An interactive machine learning dashboard built with Streamlit that predicts house prices using a Random Forest regression model.

## Features

- **Data Overview** — KPI cards, price distribution histogram, correlation heatmap, raw data table
- **Exploratory Analysis** — scatter plots, box plots, bar charts exploring key relationships
- **Model Performance** — R², RMSE, MAE metrics, predicted vs actual scatter, feature importance, residuals
- **Predict a House** — enter property details and get an instant price estimate with confidence range
- **Sidebar Filters** — filter by price range, bedrooms, waterfront, and condition across all views

## Dataset

`Project housing data .csv` — 2,999 residential property records with 12 features:

| Feature | Description |
|---|---|
| `price` | Sale price (target variable) |
| `bedrooms` | Number of bedrooms (1–8) |
| `bathrooms` | Number of bathrooms (1–6) |
| `sqft_living` | Interior living space (sq ft) |
| `sqft_lot` | Lot size (sq ft) |
| `floors` | Number of floors |
| `waterfront` | Waterfront property (0/1) |
| `view` | View quality rating (0–4) |
| `condition` | Property condition (1–5) |
| `sqft_above` | Above-ground living space (sq ft) |
| `sqft_basement` | Basement size (sq ft) |
| `yr_built` | Year built |

## Model

- **Algorithm:** Random Forest Regressor (200 trees)
- **Comparison:** Linear Regression
- **Train / Test split:** 80% / 20%
- **Preprocessing:**
  - Log-transform on `price` and `sqft_lot` (right-skewed distributions)
  - Feature engineering: `property_age`, `has_basement`
  - StandardScaler normalization
- **Metrics reported:** R², RMSE, MAE on held-out test set

## Installation

```bash
pip install streamlit pandas numpy scikit-learn plotly
```

## Usage

```bash
streamlit run app.py
```

Then open [http://localhost:8501](http://localhost:8501) in your browser.
