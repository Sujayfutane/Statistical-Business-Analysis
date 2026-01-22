import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score

# ---------------- PAGE CONFIG ----------------
st.set_page_config(
    page_title="📈 Regression Analysis",
    layout="centered"
)

# ---------------- STYLING ----------------
st.markdown("""
<style>
.title {
    background: linear-gradient(90deg, #36d1dc, #5b86e5);
    padding: 30px;
    border-radius: 25px;
    color: white;
    text-align: center;
    margin-bottom: 35px;
    font-family: 'Helvetica', sans-serif;
}
.card {
    background-color: #ffffff;
    padding: 25px;
    border-radius: 18px;
    box-shadow: 0 8px 25px rgba(0,0,0,0.15);
    margin-bottom: 25px;
}
.result-box {
    background: linear-gradient(120deg, #11998e, #38ef7d);
    color: white;
    padding: 18px;
    border-radius: 15px;
    text-align: center;
    font-size: 18px;
    margin-top: 15px;
}
h3 { color: #5b86e5; font-family: 'Helvetica', sans-serif; }
</style>
""", unsafe_allow_html=True)

# ---------------- TITLE ----------------
st.markdown("""
<div class="title">
    <h1>📈 Linear Regression Analysis</h1>
    <p>Perform simple linear regression and calculate R-squared</p>
</div>
""", unsafe_allow_html=True)

# ---------------- FILE UPLOADER ----------------
st.markdown('<div class="card">', unsafe_allow_html=True)
st.subheader("📂 Upload your CSV Dataset")
uploaded_file = st.file_uploader("Choose a CSV file", type=["csv"])

if uploaded_file is not None:
    df = pd.read_csv(uploaded_file)
    st.success("✅ File loaded successfully!")
    st.write(df.head())
else:
    st.info("ℹ️ Please upload a CSV file to proceed.")
    st.stop()
st.markdown('</div>', unsafe_allow_html=True)

# ---------------- NUMERIC COLUMN SELECTION ----------------
numeric_df = df.select_dtypes(include=["int64", "float64"])
if numeric_df.shape[1] < 2:
    st.warning("⚠️ Need at least two numeric columns for regression.")
else:
    st.markdown('<div class="card">', unsafe_allow_html=True)
    st.subheader("Select Columns for Regression")
    col_x = st.selectbox("Select Independent Variable (X)", numeric_df.columns)
    col_y = st.selectbox("Select Dependent Variable (Y)", numeric_df.columns)
    st.markdown('</div>', unsafe_allow_html=True)

    if col_x == col_y:
        st.warning("⚠️ Independent and dependent variables must be different.")
    else:
        X = numeric_df[[col_x]].dropna()
        Y = numeric_df[col_y].loc[X.index]

        # ---------------- LINEAR REGRESSION ----------------
        model = LinearRegression()
        model.fit(X, Y)
        y_pred = model.predict(X)
        r2 = r2_score(Y, y_pred)

        slope = model.coef_[0]
        intercept = model.intercept_

        # ---------------- RESULTS ----------------
        st.markdown('<div class="card">', unsafe_allow_html=True)
        st.subheader(f"📊 Regression Results: {col_y} ~ {col_x}")
        st.markdown(f"- **Slope:** {slope:.4f}")
        st.markdown(f"- **Intercept:** {intercept:.4f}")
        st.markdown(f"- **R-squared:** {r2:.4f}")
        st.markdown(f'<div class="result-box">Equation: {col_y} = {slope:.4f}*{col_x} + {intercept:.4f}</div>', unsafe_allow_html=True)

        # ---------------- PLOT ----------------
        st.subheader("📈 Scatter Plot with Regression Line")
        fig, ax = plt.subplots(figsize=(6,4))
        ax.scatter(X, Y, color="#ff6b6b", alpha=0.7, label="Data Points")
        ax.plot(X, y_pred, color="#11998e", linewidth=2, label="Regression Line")
        ax.set_xlabel(col_x)
        ax.set_ylabel(col_y)
        ax.set_title(f"{col_y} vs {col_x}", fontsize=14, color="#5b86e5")
        ax.legend()
        st.pyplot(fig)
        st.markdown('</div>', unsafe_allow_html=True)
