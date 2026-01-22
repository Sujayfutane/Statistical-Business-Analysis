import streamlit as st
import pandas as pd
import numpy as np

# ---------------- PAGE CONFIG ----------------
st.set_page_config(
    page_title="💡 Business Insights",
    layout="centered"
)

# ---------------- STYLING ----------------
st.markdown("""
<style>
.title {
    background: linear-gradient(90deg, #f7971e, #ffd200);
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
.insight-box {
    background: linear-gradient(120deg, #ff6b6b, #ffb347);
    color: white;
    padding: 18px;
    border-radius: 15px;
    text-align: left;
    font-size: 18px;
    margin-top: 15px;
}
h3 { color: #ff6b6b; font-family: 'Helvetica', sans-serif; }
</style>
""", unsafe_allow_html=True)

# ---------------- TITLE ----------------
st.markdown("""
<div class="title">
    <h1>💡 Business Insights Dashboard</h1>
    <p>Translate statistical findings into actionable recommendations</p>
</div>
""", unsafe_allow_html=True)

# ---------------- UPLOAD DATA ----------------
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

# ---------------- BUSINESS INSIGHTS ----------------
numeric_df = df.select_dtypes(include=["int64", "float64"])

if numeric_df.empty:
    st.warning("⚠️ No numeric columns found for insights.")
else:
    st.markdown('<div class="card">', unsafe_allow_html=True)
    st.subheader("🔍 Automated Business Insights")

    for col in numeric_df.columns:
        data = numeric_df[col].dropna()
        mean = data.mean()
        std = data.std()
        ci_lower = mean - 1.96 * (std / np.sqrt(len(data)))
        ci_upper = mean + 1.96 * (std / np.sqrt(len(data)))

        # Insight logic
        insight = ""
        recommendation = ""

        if mean > 0 and (ci_lower > 0):
            insight = f"📈 The average value of **{col}** is significantly positive."
            recommendation = f"Consider leveraging **{col}** to increase business performance."
        elif mean < 0 and (ci_upper < 0):
            insight = f"📉 The average value of **{col}** is significantly negative."
            recommendation = f"Investigate factors affecting **{col}** and mitigate risk."
        else:
            insight = f"ℹ️ **{col}** is stable with no extreme deviations."
            recommendation = f"Maintain current strategy for **{col}**, monitor for changes."

        st.markdown(f"### {col}")
        st.markdown(f'<div class="insight-box">{insight}<br>💡 Recommendation: {recommendation}</div>', unsafe_allow_html=True)

    st.markdown('</div>', unsafe_allow_html=True)
