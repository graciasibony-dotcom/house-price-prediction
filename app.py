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
    border-radius: 12px;
    padding: 20px;
    text-align: center;
    color: white;
    box-shadow: 0 4px 15px rgba(0,0,0,0.15);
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
    color: white; margin-top: 20px;
    box-shadow: 0 8px 32px rgba(0,0,0,0.3);
}
.predict-price { font-size: 3rem; font-weight: 800; color: #ffd200; }
.predict-range { font-size: 1rem; opacity: 0.7; margin-top: 8px; }
</style>
""", unsafe_allow_html=True)

CSV_PATH = os.path.join(os.path.dirname(__file__), "Project housing data .csv")


# ── Data loading & preprocessing ─────────────────────────────────────────────
@st.cache_data
def load_and_preprocess():
    df = pd.read_csv(CSV_PATH)

    # Feature engineering
    df["property_age"] = 2024 - df["yr_built"]
    df["has_basement"] = (df["sqft_basement"] > 0).astype(int)
    df = df.drop(columns=["yr_built"])

    return df


@st.cache_resource
def train_models(df):
    feature_cols = [c for c in df.columns if c != "price"]

    X = df[feature_cols].copy()
    y = np.log1p(df["price"])  # log-transform target

    # Log-transform sqft_lot (skewed)
    X["sqft_lot"] = np.log1p(X["sqft_lot"])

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

    # Metrics on test set (convert back from log space)
    rf_pred_log = rf.predict(X_test_scaled)
    lr_pred_log = lr.predict(X_test_scaled)

    rf_pred = np.expm1(rf_pred_log)
    lr_pred = np.expm1(lr_pred_log)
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

    return scaler, rf, lr, metrics, importance_df, test_results, feature_cols, X_train, X_test


def predict_price(inputs: dict, scaler, rf, feature_cols):
    row = pd.DataFrame([inputs])[feature_cols]
    row["sqft_lot"] = np.log1p(row["sqft_lot"])
    row_scaled = scaler.transform(row)

    tree_preds = np.array([tree.predict(row_scaled)[0] for tree in rf.estimators_])
    pred_log = tree_preds.mean()
    std_log = tree_preds.std()

    price = np.expm1(pred_log)
    low = np.expm1(pred_log - std_log)
    high = np.expm1(pred_log + std_log)
    return price, low, high


def fmt_price(v):
    return f"${v:,.0f}"


# ── Load data ─────────────────────────────────────────────────────────────────
df = load_and_preprocess()
scaler, rf, lr, metrics, importance_df, test_results, feature_cols, X_train, X_test = train_models(df)

# ── Sidebar filters ───────────────────────────────────────────────────────────
with st.sidebar:
    st.image("https://img.icons8.com/fluency/96/home.png", width=60)
    st.title("House Price Dashboard")
    st.markdown("---")
    st.subheader("Filters")

    price_min, price_max = int(df["price"].min()), int(df["price"].max())
    price_range = st.slider(
        "Price range ($)",
        min_value=price_min,
        max_value=price_max,
        value=(price_min, price_max),
        step=10_000,
        format="$%d",
    )

    bedroom_options = sorted(df["bedrooms"].unique().tolist())
    selected_bedrooms = st.multiselect(
        "Bedrooms", options=bedroom_options, default=bedroom_options
    )

    waterfront_filter = st.selectbox(
        "Waterfront", options=["All", "Yes", "No"], index=0
    )

    condition_range = st.slider("Condition", 1, 5, (1, 5))

    st.markdown("---")
    st.markdown("**Dataset:** Project Housing Data")
    st.markdown(f"**Total rows:** {len(df):,}")
    st.markdown(f"**Train / Test:** {len(X_train):,} / {len(X_test):,}")

# Apply filters
mask = (
    df["price"].between(*price_range)
    & df["bedrooms"].isin(selected_bedrooms)
    & df["condition"].between(*condition_range)
)
if waterfront_filter == "Yes":
    mask &= df["waterfront"] == 1
elif waterfront_filter == "No":
    mask &= df["waterfront"] == 0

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
    pct_waterfront = df_filtered["waterfront"].mean() * 100 if n else 0
    avg_sqft = df_filtered["sqft_living"].mean() if n else 0

    c1, c2, c3, c4 = st.columns(4)
    with c1:
        st.markdown(f"""<div class="kpi-card">
            <p class="kpi-value">{n:,}</p>
            <p class="kpi-label">Properties</p></div>""", unsafe_allow_html=True)
    with c2:
        st.markdown(f"""<div class="kpi-card-green">
            <p class="kpi-value">{fmt_price(avg_price)}</p>
            <p class="kpi-label">Average Price</p></div>""", unsafe_allow_html=True)
    with c3:
        st.markdown(f"""<div class="kpi-card-orange">
            <p class="kpi-value">{fmt_price(med_price)}</p>
            <p class="kpi-label">Median Price</p></div>""", unsafe_allow_html=True)
    with c4:
        st.markdown(f"""<div class="kpi-card-red">
            <p class="kpi-value">{pct_waterfront:.1f}%</p>
            <p class="kpi-label">Waterfront</p></div>""", unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)

    col_left, col_right = st.columns([1.2, 1])

    with col_left:
        st.subheader("Price Distribution")
        fig_hist = px.histogram(
            df_filtered, x="price", nbins=60,
            color_discrete_sequence=["#667eea"],
            labels={"price": "Price ($)"},
        )
        fig_hist.update_layout(bargap=0.05, showlegend=False,
                               plot_bgcolor="rgba(0,0,0,0)", paper_bgcolor="rgba(0,0,0,0)")
        fig_hist.update_xaxes(tickformat="$,.0f")
        st.plotly_chart(fig_hist, use_container_width=True)

    with col_right:
        st.subheader("Correlation with Price")
        corr = df_filtered[feature_cols + ["price"]].corr()["price"].drop("price").sort_values()
        fig_corr = px.bar(
            x=corr.values, y=corr.index, orientation="h",
            color=corr.values,
            color_continuous_scale=["#ef473a", "#ffd200", "#38ef7d"],
            labels={"x": "Pearson r", "y": "Feature"},
        )
        fig_corr.update_layout(coloraxis_showscale=False,
                               plot_bgcolor="rgba(0,0,0,0)", paper_bgcolor="rgba(0,0,0,0)")
        st.plotly_chart(fig_corr, use_container_width=True)

    st.subheader("Correlation Heatmap")
    corr_matrix = df_filtered[feature_cols + ["price"]].corr()
    fig_heat = px.imshow(
        corr_matrix,
        color_continuous_scale="RdBu_r",
        zmin=-1, zmax=1,
        text_auto=".2f",
        aspect="auto",
    )
    fig_heat.update_layout(plot_bgcolor="rgba(0,0,0,0)", paper_bgcolor="rgba(0,0,0,0)")
    st.plotly_chart(fig_heat, use_container_width=True)

    with st.expander("View raw data table"):
        st.dataframe(df_filtered.reset_index(drop=True), use_container_width=True)


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# TAB 2 — Exploratory Analysis
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
with tab2:
    st.header("Exploratory Analysis")

    col1, col2 = st.columns(2)

    with col1:
        st.subheader("Living Area vs Price")
        fig_scatter = px.scatter(
            df_filtered, x="sqft_living", y="price",
            color="condition",
            color_continuous_scale="Viridis",
            opacity=0.6,
            labels={"sqft_living": "Sqft Living", "price": "Price ($)", "condition": "Condition"},
            hover_data=["bedrooms", "bathrooms"],
        )
        fig_scatter.update_layout(plot_bgcolor="rgba(0,0,0,0)", paper_bgcolor="rgba(0,0,0,0)")
        fig_scatter.update_yaxes(tickformat="$,.0f")
        st.plotly_chart(fig_scatter, use_container_width=True)

    with col2:
        st.subheader("Price by Number of Bedrooms")
        fig_box = px.box(
            df_filtered, x="bedrooms", y="price",
            color="bedrooms",
            color_discrete_sequence=px.colors.qualitative.Pastel,
            labels={"bedrooms": "Bedrooms", "price": "Price ($)"},
        )
        fig_box.update_layout(showlegend=False,
                              plot_bgcolor="rgba(0,0,0,0)", paper_bgcolor="rgba(0,0,0,0)")
        fig_box.update_yaxes(tickformat="$,.0f")
        st.plotly_chart(fig_box, use_container_width=True)

    col3, col4 = st.columns(2)

    with col3:
        st.subheader("Avg Price by Floors")
        avg_floors = (
            df_filtered.groupby("floors")["price"]
            .mean()
            .reset_index()
            .rename(columns={"price": "avg_price"})
        )
        fig_floors = px.bar(
            avg_floors, x="floors", y="avg_price",
            color="avg_price",
            color_continuous_scale="Blues",
            labels={"floors": "Floors", "avg_price": "Avg Price ($)"},
            text_auto="$,.0f",
        )
        fig_floors.update_layout(coloraxis_showscale=False,
                                 plot_bgcolor="rgba(0,0,0,0)", paper_bgcolor="rgba(0,0,0,0)")
        fig_floors.update_yaxes(tickformat="$,.0f")
        st.plotly_chart(fig_floors, use_container_width=True)

    with col4:
        st.subheader("Avg Price by View Rating")
        avg_view = (
            df_filtered.groupby("view")["price"]
            .mean()
            .reset_index()
            .rename(columns={"price": "avg_price"})
        )
        view_labels = {0: "None", 1: "Fair", 2: "Average", 3: "Good", 4: "Excellent"}
        avg_view["view_label"] = avg_view["view"].map(view_labels)
        fig_view = px.bar(
            avg_view, x="view_label", y="avg_price",
            color="avg_price",
            color_continuous_scale="Oranges",
            labels={"view_label": "View Quality", "avg_price": "Avg Price ($)"},
        )
        fig_view.update_layout(coloraxis_showscale=False,
                               plot_bgcolor="rgba(0,0,0,0)", paper_bgcolor="rgba(0,0,0,0)")
        fig_view.update_yaxes(tickformat="$,.0f")
        st.plotly_chart(fig_view, use_container_width=True)

    st.subheader("Property Age Distribution")
    fig_age = px.histogram(
        df_filtered, x="property_age", nbins=50,
        color_discrete_sequence=["#764ba2"],
        labels={"property_age": "Property Age (years)"},
    )
    fig_age.update_layout(bargap=0.05, plot_bgcolor="rgba(0,0,0,0)", paper_bgcolor="rgba(0,0,0,0)")
    st.plotly_chart(fig_age, use_container_width=True)


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# TAB 3 — Model Performance
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
with tab3:
    st.header("Model Performance")
    st.caption("Models trained on 80% of data · evaluated on held-out 20%")

    model_choice = st.radio(
        "Select model to inspect",
        options=["Random Forest", "Linear Regression"],
        horizontal=True,
    )
    m_key = "rf" if model_choice == "Random Forest" else "lr"
    pred_col = "rf_pred" if m_key == "rf" else "lr_pred"

    r2 = metrics[m_key]["r2"]
    rmse = metrics[m_key]["rmse"]
    mae = metrics[m_key]["mae"]

    k1, k2, k3 = st.columns(3)
    with k1:
        st.markdown(f"""<div class="kpi-card">
            <p class="kpi-value">{r2:.4f}</p>
            <p class="kpi-label">R² Score</p></div>""", unsafe_allow_html=True)
    with k2:
        st.markdown(f"""<div class="kpi-card-green">
            <p class="kpi-value">{fmt_price(rmse)}</p>
            <p class="kpi-label">RMSE</p></div>""", unsafe_allow_html=True)
    with k3:
        st.markdown(f"""<div class="kpi-card-orange">
            <p class="kpi-value">{fmt_price(mae)}</p>
            <p class="kpi-label">MAE</p></div>""", unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)
    col_a, col_b = st.columns(2)

    with col_a:
        st.subheader("Predicted vs Actual")
        max_val = max(test_results["actual"].max(), test_results[pred_col].max())
        fig_pa = px.scatter(
            test_results,
            x="actual", y=pred_col,
            opacity=0.5,
            color_discrete_sequence=["#667eea"],
            labels={"actual": "Actual Price ($)", pred_col: "Predicted Price ($)"},
        )
        fig_pa.add_shape(
            type="line", x0=0, y0=0, x1=max_val, y1=max_val,
            line=dict(color="#ef473a", dash="dash", width=2),
        )
        fig_pa.update_layout(plot_bgcolor="rgba(0,0,0,0)", paper_bgcolor="rgba(0,0,0,0)")
        fig_pa.update_xaxes(tickformat="$,.0f")
        fig_pa.update_yaxes(tickformat="$,.0f")
        st.plotly_chart(fig_pa, use_container_width=True)

    with col_b:
        st.subheader("Residuals Distribution")
        fig_res = px.histogram(
            test_results, x="residual", nbins=60,
            color_discrete_sequence=["#38ef7d"],
            labels={"residual": "Residual ($)"},
        )
        fig_res.add_vline(x=0, line_dash="dash", line_color="#ef473a")
        fig_res.update_layout(bargap=0.05, plot_bgcolor="rgba(0,0,0,0)", paper_bgcolor="rgba(0,0,0,0)")
        fig_res.update_xaxes(tickformat="$,.0f")
        st.plotly_chart(fig_res, use_container_width=True)

    if m_key == "rf":
        st.subheader("Feature Importance (Random Forest)")
        fig_imp = px.bar(
            importance_df, x="importance", y="feature",
            orientation="h",
            color="importance",
            color_continuous_scale="Purples",
            labels={"importance": "Importance", "feature": "Feature"},
        )
        fig_imp.update_layout(coloraxis_showscale=False,
                              plot_bgcolor="rgba(0,0,0,0)", paper_bgcolor="rgba(0,0,0,0)")
        st.plotly_chart(fig_imp, use_container_width=True)

    st.subheader("Model Comparison")
    comp_data = pd.DataFrame({
        "Model": ["Random Forest", "Linear Regression"],
        "R²": [metrics["rf"]["r2"], metrics["lr"]["r2"]],
        "RMSE ($)": [metrics["rf"]["rmse"], metrics["lr"]["rmse"]],
        "MAE ($)": [metrics["rf"]["mae"], metrics["lr"]["mae"]],
    })
    comp_data["RMSE ($)"] = comp_data["RMSE ($)"].map(lambda x: f"${x:,.0f}")
    comp_data["MAE ($)"] = comp_data["MAE ($)"].map(lambda x: f"${x:,.0f}")
    comp_data["R²"] = comp_data["R²"].map(lambda x: f"{x:.4f}")
    st.dataframe(comp_data, use_container_width=True, hide_index=True)


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# TAB 4 — Predict a House
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
with tab4:
    st.header("Predict a House Price")
    st.markdown("Fill in the property details below and click **Predict** to get an estimated price.")

    with st.form("prediction_form"):
        c1, c2, c3 = st.columns(3)

        with c1:
            bedrooms = st.slider("Bedrooms", 1, 8, 3)
            bathrooms = st.slider("Bathrooms", 1, 6, 2)
            floors = st.selectbox("Floors", options=[1.0, 1.5, 2.0, 2.5, 3.0], index=0)
            waterfront = st.checkbox("Waterfront property", value=False)

        with c2:
            sqft_living = st.number_input("Sqft Living Area", min_value=500, max_value=8000, value=2000, step=50)
            sqft_lot = st.number_input("Sqft Lot", min_value=1000, max_value=100_000, value=8000, step=500)
            sqft_above = st.number_input("Sqft Above Ground", min_value=500, max_value=7000, value=1700, step=50)
            sqft_basement = st.number_input("Sqft Basement", min_value=0, max_value=2600, value=0, step=50)

        with c3:
            view = st.select_slider("View Quality", options=[0, 1, 2, 3, 4], value=0,
                                    format_func=lambda x: {0:"None",1:"Fair",2:"Average",3:"Good",4:"Excellent"}[x])
            condition = st.select_slider("Condition", options=[1, 2, 3, 4, 5], value=3,
                                         format_func=lambda x: {1:"Poor",2:"Fair",3:"Average",4:"Good",5:"Excellent"}[x])
            yr_built = st.slider("Year Built", 1900, 2015, 1975)

        submitted = st.form_submit_button("🔮 Predict Price", use_container_width=True)

    if submitted:
        inputs = {
            "bedrooms": bedrooms,
            "bathrooms": bathrooms,
            "sqft_living": sqft_living,
            "sqft_lot": sqft_lot,
            "floors": floors,
            "waterfront": int(waterfront),
            "view": view,
            "condition": condition,
            "sqft_above": sqft_above,
            "sqft_basement": sqft_basement,
            "property_age": 2024 - yr_built,
            "has_basement": int(sqft_basement > 0),
        }

        price, low, high = predict_price(inputs, scaler, rf, feature_cols)

        st.markdown(f"""
        <div class="predict-box">
            <p style="font-size:1.2rem; opacity:0.7; margin-bottom:8px;">Estimated House Price</p>
            <p class="predict-price">{fmt_price(price)}</p>
            <p class="predict-range">Confidence range: {fmt_price(low)} — {fmt_price(high)}</p>
        </div>
        """, unsafe_allow_html=True)

        st.markdown("<br>", unsafe_allow_html=True)

        col_info1, col_info2, col_info3 = st.columns(3)
        with col_info1:
            st.metric("Your estimate", fmt_price(price))
        with col_info2:
            st.metric("Dataset median", fmt_price(df["price"].median()),
                      delta=fmt_price(price - df["price"].median()))
        with col_info3:
            pct = (price / df["price"].mean() - 1) * 100
            st.metric("vs Avg price", fmt_price(df["price"].mean()),
                      delta=f"{pct:+.1f}%")

        with st.expander("Input summary"):
            st.json(inputs)
