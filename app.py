import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error
import os
import io

st.set_page_config(
    page_title="House Price Predictor",
    page_icon="🏠",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Styling ──────────────────────────────────────────────────────────────────
st.markdown("""
<style>
.kpi-card {
    background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
    border-radius: 12px; padding: 20px; text-align: center;
    color: white; box-shadow: 0 4px 15px rgba(0,0,0,0.15);
}
.kpi-value { font-size: 2rem; font-weight: 700; margin: 0; }
.kpi-label { font-size: 0.85rem; opacity: 0.85; margin: 4px 0 0 0; }
.kpi-card-green {
    background: linear-gradient(135deg, #11998e 0%, #38ef7d 100%);
    border-radius: 12px; padding: 20px; text-align: center;
    color: white; box-shadow: 0 4px 15px rgba(0,0,0,0.15);
}
.kpi-card-orange {
    background: linear-gradient(135deg, #f7971e 0%, #ffd200 100%);
    border-radius: 12px; padding: 20px; text-align: center;
    color: white; box-shadow: 0 4px 15px rgba(0,0,0,0.15);
}
.kpi-card-red {
    background: linear-gradient(135deg, #cb2d3e 0%, #ef473a 100%);
    border-radius: 12px; padding: 20px; text-align: center;
    color: white; box-shadow: 0 4px 15px rgba(0,0,0,0.15);
}
.predict-box {
    background: linear-gradient(135deg, #1a1a2e 0%, #16213e 100%);
    border-radius: 16px; padding: 30px; text-align: center;
    color: white; margin-top: 20px; box-shadow: 0 8px 32px rgba(0,0,0,0.3);
}
.predict-price { font-size: 3rem; font-weight: 800; color: #ffd200; }
.predict-range { font-size: 1rem; opacity: 0.7; margin-top: 8px; }
.upload-box {
    background: linear-gradient(135deg, #2c3e50 0%, #3498db 100%);
    border-radius: 10px; padding: 12px; text-align: center;
    color: white; font-size: 0.8rem; margin-bottom: 8px;
}
</style>
""", unsafe_allow_html=True)

DEFAULT_CSV = os.path.join(os.path.dirname(__file__), "Project housing data .csv")


# ── Data loading & preprocessing ─────────────────────────────────────────────
@st.cache_data
def load_and_preprocess(file_bytes=None):
    if file_bytes is not None:
        df = pd.read_csv(io.BytesIO(file_bytes))
    else:
        df = pd.read_csv(DEFAULT_CSV)

    # Require a 'price' column
    if "price" not in df.columns:
        raise ValueError("CSV must contain a 'price' column.")

    # Keep only numeric columns
    df = df.select_dtypes(include=[np.number])

    # Optional feature engineering (only if original columns exist)
    if "yr_built" in df.columns:
        df["property_age"] = 2024 - df["yr_built"]
        df = df.drop(columns=["yr_built"])

    if "sqft_basement" in df.columns:
        df["has_basement"] = (df["sqft_basement"] > 0).astype(int)

    df = df.dropna()
    return df


@st.cache_data
def train_models(file_bytes=None):
    df = load_and_preprocess(file_bytes)
    feature_cols = [c for c in df.columns if c != "price"]

    X = df[feature_cols].copy()
    y = np.log1p(df["price"])

    # Log-transform sqft_lot if present (highly skewed)
    log_cols = [c for c in ["sqft_lot"] if c in X.columns]
    for col in log_cols:
        X[col] = np.log1p(X[col])

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    rf = RandomForestRegressor(n_estimators=200, random_state=42, n_jobs=-1)
    rf.fit(X_train_scaled, y_train)

    lr = LinearRegression()
    lr.fit(X_train_scaled, y_train)

    rf_pred = np.expm1(rf.predict(X_test_scaled))
    lr_pred = np.expm1(lr.predict(X_test_scaled))
    y_test_actual = np.expm1(y_test)

    metrics = {
        "rf": {
            "r2": r2_score(y_test_actual, rf_pred),
            "rmse": np.sqrt(mean_squared_error(y_test_actual, rf_pred)),
            "mae": mean_absolute_error(y_test_actual, rf_pred),
        },
        "lr": {
            "r2": r2_score(y_test_actual, lr_pred),
            "rmse": np.sqrt(mean_squared_error(y_test_actual, lr_pred)),
            "mae": mean_absolute_error(y_test_actual, lr_pred),
        },
    }

    importance_df = pd.DataFrame({
        "feature": feature_cols,
        "importance": rf.feature_importances_,
    }).sort_values("importance", ascending=False)

    test_results = pd.DataFrame({
        "actual": y_test_actual.values,
        "rf_pred": rf_pred,
        "lr_pred": lr_pred,
        "residual": y_test_actual.values - rf_pred,
    })

    return df, scaler, rf, lr, metrics, importance_df, test_results, feature_cols, X_train, X_test, log_cols


def predict_price(inputs, scaler, rf, feature_cols, log_cols):
    row = pd.DataFrame([inputs])[feature_cols]
    for col in log_cols:
        if col in row.columns:
            row[col] = np.log1p(row[col])
    row_scaled = scaler.transform(row)
    tree_preds = np.array([tree.predict(row_scaled)[0] for tree in rf.estimators_])
    price = np.expm1(tree_preds.mean())
    low = np.expm1(tree_preds.mean() - tree_preds.std())
    high = np.expm1(tree_preds.mean() + tree_preds.std())
    return price, low, high


def fmt_price(v):
    return f"${v:,.0f}"


# ── Sidebar — file uploader first ────────────────────────────────────────────
with st.sidebar:
    st.image("https://img.icons8.com/fluency/96/home.png", width=60)
    st.title("House Price Dashboard")
    st.markdown("---")

    st.markdown('<div class="upload-box">Upload your own CSV dataset</div>', unsafe_allow_html=True)
    uploaded_file = st.file_uploader(
        "CSV must include a **price** column",
        type=["csv"],
        label_visibility="visible",
    )
    if uploaded_file:
        st.success(f"Using: {uploaded_file.name}")
    else:
        st.caption("Using default: Project housing data .csv")

    st.markdown("---")

# ── Load data & train ─────────────────────────────────────────────────────────
file_bytes = uploaded_file.read() if uploaded_file else None

try:
    df, scaler, rf, lr, metrics, importance_df, test_results, feature_cols, X_train, X_test, log_cols = train_models(file_bytes)
except ValueError as e:
    st.error(str(e))
    st.stop()
except Exception as e:
    st.error(f"Failed to load data: {e}")
    st.stop()

# ── Sidebar — filters (after data loaded so ranges are data-driven) ───────────
with st.sidebar:
    st.subheader("Filters")

    price_min, price_max = int(df["price"].min()), int(df["price"].max())
    price_range = st.slider(
        "Price range ($)", min_value=price_min, max_value=price_max,
        value=(price_min, price_max), step=max(1000, (price_max - price_min) // 100),
        format="$%d",
    )

    if "bedrooms" in df.columns:
        bedroom_options = sorted(df["bedrooms"].unique().tolist())
        selected_bedrooms = st.multiselect("Bedrooms", options=bedroom_options, default=bedroom_options)
    else:
        selected_bedrooms = None

    waterfront_filter = "All"
    if "waterfront" in df.columns:
        waterfront_filter = st.selectbox("Waterfront", options=["All", "Yes", "No"], index=0)

    if "condition" in df.columns:
        cond_min, cond_max = int(df["condition"].min()), int(df["condition"].max())
        condition_range = st.slider("Condition", cond_min, cond_max, (cond_min, cond_max))
    else:
        condition_range = None

    st.markdown("---")
    st.markdown(f"**Total rows:** {len(df):,}")
    st.markdown(f"**Features:** {len(feature_cols)}")
    st.markdown(f"**Train / Test:** {len(X_train):,} / {len(X_test):,}")

# ── Apply filters ─────────────────────────────────────────────────────────────
mask = df["price"].between(*price_range)
if selected_bedrooms is not None:
    mask &= df["bedrooms"].isin(selected_bedrooms)
if waterfront_filter == "Yes":
    mask &= df["waterfront"] == 1
elif waterfront_filter == "No":
    mask &= df["waterfront"] == 0
if condition_range is not None:
    mask &= df["condition"].between(*condition_range)

df_filtered = df[mask].copy()

# ── Tabs ──────────────────────────────────────────────────────────────────────
tab1, tab2, tab3, tab4 = st.tabs([
    "📊 Data Overview",
    "🔍 Exploratory Analysis",
    "🤖 Model Performance",
    "🏠 Predict a House",
])


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# TAB 1 — Data Overview
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
with tab1:
    st.header("Data Overview")

    n = len(df_filtered)
    avg_price = df_filtered["price"].mean() if n else 0
    med_price = df_filtered["price"].median() if n else 0
    pct_waterfront = df_filtered["waterfront"].mean() * 100 if ("waterfront" in df_filtered.columns and n) else 0
    avg_sqft = df_filtered["sqft_living"].mean() if ("sqft_living" in df_filtered.columns and n) else 0

    c1, c2, c3, c4 = st.columns(4)
    with c1:
        st.markdown(f'<div class="kpi-card"><p class="kpi-value">{n:,}</p><p class="kpi-label">Properties</p></div>', unsafe_allow_html=True)
    with c2:
        st.markdown(f'<div class="kpi-card-green"><p class="kpi-value">{fmt_price(avg_price)}</p><p class="kpi-label">Average Price</p></div>', unsafe_allow_html=True)
    with c3:
        st.markdown(f'<div class="kpi-card-orange"><p class="kpi-value">{fmt_price(med_price)}</p><p class="kpi-label">Median Price</p></div>', unsafe_allow_html=True)
    with c4:
        st.markdown(f'<div class="kpi-card-red"><p class="kpi-value">{pct_waterfront:.1f}%</p><p class="kpi-label">Waterfront</p></div>', unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)
    col_left, col_right = st.columns([1.2, 1])

    with col_left:
        st.subheader("Price Distribution")
        fig_hist = px.histogram(df_filtered, x="price", nbins=60, color_discrete_sequence=["#667eea"])
        fig_hist.update_layout(bargap=0.05, showlegend=False, plot_bgcolor="rgba(0,0,0,0)", paper_bgcolor="rgba(0,0,0,0)")
        fig_hist.update_xaxes(tickformat="$,.0f")
        st.plotly_chart(fig_hist, use_container_width=True)

    with col_right:
        st.subheader("Correlation with Price")
        corr = df_filtered[feature_cols + ["price"]].corr()["price"].drop("price").sort_values()
        fig_corr = px.bar(x=corr.values, y=corr.index, orientation="h",
                          color=corr.values, color_continuous_scale=["#ef473a", "#ffd200", "#38ef7d"],
                          labels={"x": "Pearson r", "y": "Feature"})
        fig_corr.update_layout(coloraxis_showscale=False, plot_bgcolor="rgba(0,0,0,0)", paper_bgcolor="rgba(0,0,0,0)")
        st.plotly_chart(fig_corr, use_container_width=True)

    st.subheader("Correlation Heatmap")
    corr_matrix = df_filtered[feature_cols + ["price"]].corr()
    fig_heat = px.imshow(corr_matrix, color_continuous_scale="RdBu_r", zmin=-1, zmax=1, text_auto=".2f", aspect="auto")
    fig_heat.update_layout(plot_bgcolor="rgba(0,0,0,0)", paper_bgcolor="rgba(0,0,0,0)")
    st.plotly_chart(fig_heat, use_container_width=True)

    with st.expander("View raw data table"):
        st.dataframe(df_filtered.reset_index(drop=True), use_container_width=True)


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# TAB 2 — Exploratory Analysis
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
with tab2:
    st.header("Exploratory Analysis")

    # Pick best available columns for each chart
    scatter_x = next((c for c in ["sqft_living", feature_cols[0]] if c in df_filtered.columns), None)
    color_col = next((c for c in ["condition", "bedrooms"] if c in df_filtered.columns), None)
    box_col = next((c for c in ["bedrooms", "floors"] if c in df_filtered.columns), None)

    col1, col2 = st.columns(2)

    with col1:
        st.subheader(f"{scatter_x} vs Price" if scatter_x else "Scatter")
        if scatter_x:
            fig_s = px.scatter(df_filtered, x=scatter_x, y="price", color=color_col,
                               color_continuous_scale="Viridis", opacity=0.6,
                               labels={"price": "Price ($)"})
            fig_s.update_layout(plot_bgcolor="rgba(0,0,0,0)", paper_bgcolor="rgba(0,0,0,0)")
            fig_s.update_yaxes(tickformat="$,.0f")
            st.plotly_chart(fig_s, use_container_width=True)

    with col2:
        st.subheader(f"Price by {box_col.title()}" if box_col else "Box Plot")
        if box_col:
            fig_box = px.box(df_filtered, x=box_col, y="price", color=box_col,
                             color_discrete_sequence=px.colors.qualitative.Pastel,
                             labels={"price": "Price ($)"})
            fig_box.update_layout(showlegend=False, plot_bgcolor="rgba(0,0,0,0)", paper_bgcolor="rgba(0,0,0,0)")
            fig_box.update_yaxes(tickformat="$,.0f")
            st.plotly_chart(fig_box, use_container_width=True)

    col3, col4 = st.columns(2)

    with col3:
        bar_col = next((c for c in ["floors", "view", "condition"] if c in df_filtered.columns), None)
        if bar_col:
            st.subheader(f"Avg Price by {bar_col.title()}")
            avg_bar = df_filtered.groupby(bar_col)["price"].mean().reset_index().rename(columns={"price": "avg_price"})
            fig_bar = px.bar(avg_bar, x=bar_col, y="avg_price", color="avg_price",
                             color_continuous_scale="Blues", labels={"avg_price": "Avg Price ($)"})
            fig_bar.update_layout(coloraxis_showscale=False, plot_bgcolor="rgba(0,0,0,0)", paper_bgcolor="rgba(0,0,0,0)")
            fig_bar.update_yaxes(tickformat="$,.0f")
            st.plotly_chart(fig_bar, use_container_width=True)

    with col4:
        bar_col2 = next((c for c in ["view", "condition", "waterfront"] if c in df_filtered.columns and c != bar_col), None)
        if bar_col2:
            st.subheader(f"Avg Price by {bar_col2.title()}")
            avg_bar2 = df_filtered.groupby(bar_col2)["price"].mean().reset_index().rename(columns={"price": "avg_price"})
            fig_bar2 = px.bar(avg_bar2, x=bar_col2, y="avg_price", color="avg_price",
                              color_continuous_scale="Oranges", labels={"avg_price": "Avg Price ($)"})
            fig_bar2.update_layout(coloraxis_showscale=False, plot_bgcolor="rgba(0,0,0,0)", paper_bgcolor="rgba(0,0,0,0)")
            fig_bar2.update_yaxes(tickformat="$,.0f")
            st.plotly_chart(fig_bar2, use_container_width=True)

    if "property_age" in df_filtered.columns:
        st.subheader("Property Age Distribution")
        fig_age = px.histogram(df_filtered, x="property_age", nbins=50,
                               color_discrete_sequence=["#764ba2"], labels={"property_age": "Property Age (years)"})
        fig_age.update_layout(bargap=0.05, plot_bgcolor="rgba(0,0,0,0)", paper_bgcolor="rgba(0,0,0,0)")
        st.plotly_chart(fig_age, use_container_width=True)


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# TAB 3 — Model Performance
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
with tab3:
    st.header("Model Performance")
    st.caption("Models trained on 80% of data · evaluated on held-out 20%")

    model_choice = st.radio("Select model to inspect", ["Random Forest", "Linear Regression"], horizontal=True)
    m_key = "rf" if model_choice == "Random Forest" else "lr"
    pred_col = "rf_pred" if m_key == "rf" else "lr_pred"

    r2 = metrics[m_key]["r2"]
    rmse = metrics[m_key]["rmse"]
    mae = metrics[m_key]["mae"]

    k1, k2, k3 = st.columns(3)
    with k1:
        st.markdown(f'<div class="kpi-card"><p class="kpi-value">{r2:.4f}</p><p class="kpi-label">R² Score</p></div>', unsafe_allow_html=True)
    with k2:
        st.markdown(f'<div class="kpi-card-green"><p class="kpi-value">{fmt_price(rmse)}</p><p class="kpi-label">RMSE</p></div>', unsafe_allow_html=True)
    with k3:
        st.markdown(f'<div class="kpi-card-orange"><p class="kpi-value">{fmt_price(mae)}</p><p class="kpi-label">MAE</p></div>', unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)
    col_a, col_b = st.columns(2)

    with col_a:
        st.subheader("Predicted vs Actual")
        max_val = max(test_results["actual"].max(), test_results[pred_col].max())
        fig_pa = px.scatter(test_results, x="actual", y=pred_col, opacity=0.5,
                            color_discrete_sequence=["#667eea"],
                            labels={"actual": "Actual Price ($)", pred_col: "Predicted Price ($)"})
        fig_pa.add_shape(type="line", x0=0, y0=0, x1=max_val, y1=max_val,
                         line=dict(color="#ef473a", dash="dash", width=2))
        fig_pa.update_layout(plot_bgcolor="rgba(0,0,0,0)", paper_bgcolor="rgba(0,0,0,0)")
        fig_pa.update_xaxes(tickformat="$,.0f")
        fig_pa.update_yaxes(tickformat="$,.0f")
        st.plotly_chart(fig_pa, use_container_width=True)

    with col_b:
        st.subheader("Residuals Distribution")
        fig_res = px.histogram(test_results, x="residual", nbins=60,
                               color_discrete_sequence=["#38ef7d"], labels={"residual": "Residual ($)"})
        fig_res.add_vline(x=0, line_dash="dash", line_color="#ef473a")
        fig_res.update_layout(bargap=0.05, plot_bgcolor="rgba(0,0,0,0)", paper_bgcolor="rgba(0,0,0,0)")
        fig_res.update_xaxes(tickformat="$,.0f")
        st.plotly_chart(fig_res, use_container_width=True)

    if m_key == "rf":
        st.subheader("Feature Importance (Random Forest)")
        fig_imp = px.bar(importance_df, x="importance", y="feature", orientation="h",
                         color="importance", color_continuous_scale="Purples",
                         labels={"importance": "Importance", "feature": "Feature"})
        fig_imp.update_layout(coloraxis_showscale=False, plot_bgcolor="rgba(0,0,0,0)", paper_bgcolor="rgba(0,0,0,0)")
        st.plotly_chart(fig_imp, use_container_width=True)

    st.subheader("Model Comparison")
    comp_data = pd.DataFrame({
        "Model": ["Random Forest", "Linear Regression"],
        "R²": [f"{metrics['rf']['r2']:.4f}", f"{metrics['lr']['r2']:.4f}"],
        "RMSE": [fmt_price(metrics["rf"]["rmse"]), fmt_price(metrics["lr"]["rmse"])],
        "MAE": [fmt_price(metrics["rf"]["mae"]), fmt_price(metrics["lr"]["mae"])],
    })
    st.dataframe(comp_data, use_container_width=True, hide_index=True)


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# TAB 4 — Predict a House (dynamic — adapts to any dataset)
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
with tab4:
    st.header("Predict a House Price")
    st.markdown("Fill in the property details and click **Predict**.")

    # Build input widgets dynamically from feature_cols
    BINARY_COLS = {"waterfront", "has_basement"}
    FEW_VALUES_MAX = 10  # use slider for columns with <=10 unique values

    with st.form("prediction_form"):
        cols = st.columns(3)
        inputs = {}

        for i, col in enumerate(feature_cols):
            widget_col = cols[i % 3]
            col_min = float(df[col].min())
            col_max = float(df[col].max())
            col_mean = float(df[col].mean())
            n_unique = df[col].nunique()

            with widget_col:
                if col in BINARY_COLS or (col_min == 0 and col_max == 1 and n_unique == 2):
                    inputs[col] = int(st.checkbox(col.replace("_", " ").title(), value=bool(round(col_mean))))
                elif n_unique <= FEW_VALUES_MAX:
                    options = sorted(df[col].unique().tolist())
                    default_idx = min(range(len(options)), key=lambda i: abs(options[i] - col_mean))
                    inputs[col] = st.select_slider(
                        col.replace("_", " ").title(),
                        options=options,
                        value=options[default_idx],
                    )
                else:
                    step = max(1.0, round((col_max - col_min) / 100))
                    inputs[col] = st.number_input(
                        col.replace("_", " ").title(),
                        min_value=col_min,
                        max_value=col_max,
                        value=round(col_mean),
                        step=step,
                    )

        submitted = st.form_submit_button("🔮 Predict Price", use_container_width=True)

    if submitted:
        price, low, high = predict_price(inputs, scaler, rf, feature_cols, log_cols)

        st.markdown(f"""
        <div class="predict-box">
            <p style="font-size:1.2rem; opacity:0.7; margin-bottom:8px;">Estimated House Price</p>
            <p class="predict-price">{fmt_price(price)}</p>
            <p class="predict-range">Confidence range: {fmt_price(low)} — {fmt_price(high)}</p>
        </div>
        """, unsafe_allow_html=True)

        st.markdown("<br>", unsafe_allow_html=True)
        m1, m2, m3 = st.columns(3)
        with m1:
            st.metric("Your estimate", fmt_price(price))
        with m2:
            st.metric("Dataset median", fmt_price(df["price"].median()),
                      delta=fmt_price(price - df["price"].median()))
        with m3:
            pct = (price / df["price"].mean() - 1) * 100
            st.metric("vs Avg price", fmt_price(df["price"].mean()), delta=f"{pct:+.1f}%")

        with st.expander("Input summary"):
            st.json(inputs)
