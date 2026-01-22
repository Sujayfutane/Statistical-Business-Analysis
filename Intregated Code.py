import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from scipy.stats import shapiro, ttest_ind, t
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score
import scipy.stats as stats

# ---------------- PAGE CONFIG ----------------
st.set_page_config(
    page_title="Business Analytics Dashboard",
    layout="wide"
)

# ---------------- STYLING ----------------
st.markdown("""
<style>
.title {
    padding: 25px;
    border-radius: 20px;
    color: white;
    text-align: center;
    margin-bottom: 25px;
    font-family: Helvetica, sans-serif;
    box-shadow: 0 6px 20px rgba(0,0,0,0.2);
}
.card {
    background-color: #ffffff;
    padding: 20px;
    border-radius: 15px;
    box-shadow: 0 6px 20px rgba(0,0,0,0.12);
    margin-bottom: 25px;
}
.metric-box {
    color: white;
    padding: 15px;
    border-radius: 12px;
    text-align: center;
    margin: 10px;
    font-weight: bold;
}
</style>
""", unsafe_allow_html=True)

# ---------------- COLOR THEMES ----------------
heading_colors = {
    "Descriptive Statistics": "#6C5B7B",
    "Data Distribution": "#355C7D",
    "Correlation Analysis": "#F67280",
    "Hypothesis Testing": "#C06C84",
    "Confidence Intervals": "#F8B195",
    "Regression Analysis": "#A8E6CF",
    "Time Series Analysis": "#4D96FF",
    "Business Insights": "#FFD3B6"
}

# ---------------- SIDEBAR ----------------
st.sidebar.title("📋 Dashboard Menu")
menu = st.sidebar.radio("Select Module", list(heading_colors.keys()))

st.sidebar.subheader("📂 Upload CSV Dataset")

@st.cache_data
def load_data(file):
    return pd.read_csv(file)

uploaded_file = st.sidebar.file_uploader("Choose CSV file", type=["csv"])

if not uploaded_file:
    st.info("ℹ️ Upload a CSV file to proceed.")
    st.stop()

df = load_data(uploaded_file)
numeric_df = df.select_dtypes(include="number")

if numeric_df.empty:
    st.error("Dataset must contain numeric columns.")
    st.stop()

st.sidebar.success("✅ File loaded successfully")

# ---------------- PAGE HEADING ----------------
st.markdown(
    f"""
    <div class="title" style="background:{heading_colors[menu]}">
        <h1>{menu}</h1>
    </div>
    """,
    unsafe_allow_html=True
)

# ================= MODULES ================= #

# 1️⃣ DESCRIPTIVE STATISTICS
if menu == "Descriptive Statistics":
    st.markdown('<div class="card">', unsafe_allow_html=True)
    desc = numeric_df.describe().T
    desc["mode"] = numeric_df.apply(lambda x: x.mode().iloc[0] if not x.mode().empty else np.nan)

    for col in desc.index:
        st.subheader(col)
        c1, c2, c3, c4, c5 = st.columns(5)
        c1.metric("Mean", f"{desc.loc[col,'mean']:.2f}")
        c2.metric("Median", f"{numeric_df[col].median():.2f}")
        c3.metric("Mode", f"{desc.loc[col,'mode']:.2f}")
        c4.metric("Std Dev", f"{desc.loc[col,'std']:.2f}")
        c5.metric("Variance", f"{desc.loc[col,'std']**2:.2f}")
    st.markdown('</div>', unsafe_allow_html=True)

# 2️⃣ DATA DISTRIBUTION
elif menu == "Data Distribution":
    st.markdown('<div class="card">', unsafe_allow_html=True)
    col = st.selectbox("Select numeric column", numeric_df.columns)
    data = numeric_df[col].dropna()

    if len(data) > 5000:
        data = data.sample(1000, random_state=42)
        st.warning("Sampled 1000 rows for performance")

    fig, ax = plt.subplots()
    sns.histplot(data, kde=True, ax=ax)
    st.pyplot(fig)

    if len(data) <= 5000:
        _, p = shapiro(data)
        st.info(f"Shapiro-Wilk p-value: {p:.4f}")
    st.markdown('</div>', unsafe_allow_html=True)

# 3️⃣ CORRELATION ANALYSIS
elif menu == "Correlation Analysis":
    st.markdown('<div class="card">', unsafe_allow_html=True)
    method = st.selectbox("Method", ["pearson", "spearman", "kendall"])
    corr = numeric_df.corr(method=method)

    fig, ax = plt.subplots(figsize=(8,6))
    sns.heatmap(corr, annot=True, cmap="Blues", ax=ax)
    st.pyplot(fig)
    st.markdown('</div>', unsafe_allow_html=True)

# 4️⃣ HYPOTHESIS TESTING
elif menu == "Hypothesis Testing":
    st.markdown('<div class="card">', unsafe_allow_html=True)
    col1 = st.selectbox("Column 1", numeric_df.columns)
    col2 = st.selectbox("Column 2", numeric_df.columns)

    if col1 != col2:
        stat, p = ttest_ind(numeric_df[col1].dropna(), numeric_df[col2].dropna(), equal_var=False)
        st.metric("t-statistic", f"{stat:.4f}")
        st.metric("p-value", f"{p:.4f}")
    else:
        st.warning("Select different columns")
    st.markdown('</div>', unsafe_allow_html=True)

# 5️⃣ CONFIDENCE INTERVALS
elif menu == "Confidence Intervals":
    st.markdown('<div class="card">', unsafe_allow_html=True)
    col = st.selectbox("Column", numeric_df.columns)
    data = numeric_df[col].dropna()
    n = len(data)

    mean = data.mean()
    se = data.std(ddof=1) / np.sqrt(n)
    t_crit = t.ppf(0.975, df=n-1)
    margin = t_crit * se

    st.metric("Mean", f"{mean:.2f}")
    st.success(f"95% CI: [{mean-margin:.2f}, {mean+margin:.2f}]")
    st.markdown('</div>', unsafe_allow_html=True)

# 6️⃣ REGRESSION ANALYSIS
elif menu == "Regression Analysis":
    st.markdown('<div class="card">', unsafe_allow_html=True)
    x_col = st.selectbox("X", numeric_df.columns)
    y_col = st.selectbox("Y", numeric_df.columns)

    if x_col != y_col:
        X = numeric_df[[x_col]].dropna()
        Y = numeric_df[y_col].loc[X.index]

        model = LinearRegression()
        model.fit(X, Y)
        y_pred = model.predict(X)

        st.metric("R²", f"{r2_score(Y, y_pred):.4f}")

        fig, ax = plt.subplots()
        ax.scatter(X, Y)
        ax.plot(X, y_pred)
        st.pyplot(fig)
    st.markdown('</div>', unsafe_allow_html=True)

# 7️⃣ TIME SERIES ANALYSIS (NEW)
elif menu == "Time Series Analysis":
    st.markdown('<div class="card">', unsafe_allow_html=True)

    date_cols = df.select_dtypes(include=["object", "datetime"]).columns.tolist()

    if not date_cols:
        st.error("No date column found.")
        st.stop()

    date_col = st.selectbox("Select Date Column", date_cols)
    value_col = st.selectbox("Select Metric", numeric_df.columns)

    ts_df = df[[date_col, value_col]].dropna()
    ts_df[date_col] = pd.to_datetime(ts_df[date_col], errors="coerce")
    ts_df = ts_df.dropna().sort_values(date_col)

    ts_df["Rolling Mean"] = ts_df[value_col].rolling(7).mean()

    fig, ax = plt.subplots(figsize=(8,4))
    ax.plot(ts_df[date_col], ts_df[value_col], label="Actual")
    ax.plot(ts_df[date_col], ts_df["Rolling Mean"], label="7-day Avg")
    ax.legend()
    st.pyplot(fig)

    st.markdown('</div>', unsafe_allow_html=True)

# 8️⃣ BUSINESS INSIGHTS
elif menu == "Business Insights":
    st.markdown('<div class="card">', unsafe_allow_html=True)
    for col in numeric_df.columns:
        data = numeric_df[col].dropna()
        mean = data.mean()
        cv = data.std() / abs(mean) if mean != 0 else 0

        insight = "Stable"
        if cv > 0.5:
            insight = "High volatility"
        elif cv < 0.2:
            insight = "Highly stable"

        st.markdown(
            f'<div class="metric-box" style="background:#6C5B7B">{col}: {insight}</div>',
            unsafe_allow_html=True
        )
    st.markdown('</div>', unsafe_allow_html=True)
