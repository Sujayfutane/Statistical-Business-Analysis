import streamlit as st
import pandas as pd
import numpy as np
from scipy import stats
import matplotlib.pyplot as plt
import os

# ---------------- PAGE CONFIG ----------------
st.set_page_config(
    page_title="📐 Confidence Interval Calculator",
    layout="centered",
)

# ---------------- STYLING ----------------
st.markdown("""
<style>
.title {
    background: linear-gradient(90deg, #ff512f, #dd2476);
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
    background: linear-gradient(120deg, #6a11cb, #2575fc);
    color: white;
    padding: 18px;
    border-radius: 15px;
    text-align: center;
    font-size: 18px;
    margin-top: 15px;
}
h3 { color: #dd2476; font-family: 'Helvetica', sans-serif; }
</style>
""", unsafe_allow_html=True)

# ---------------- TITLE ----------------
st.markdown("""
<div class="title">
    <h1>📐 Confidence Interval Calculator</h1>
    <p>Calculate 95% Confidence Intervals and Margin of Error for any CSV dataset</p>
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

if numeric_df.empty:
    st.warning("⚠️ No numeric columns found in this dataset.")
else:
    st.markdown('<div class="card">', unsafe_allow_html=True)
    col = st.selectbox("Select numeric column", numeric_df.columns)
    st.markdown('</div>', unsafe_allow_html=True)

    # ---------------- CALCULATIONS ----------------
    data = numeric_df[col].dropna()
    n = len(data)
    mean = data.mean()
    std = data.std(ddof=1)
    se = std / np.sqrt(n)
    t_crit = stats.t.ppf(0.975, df=n-1)  # two-tailed 95% CI
    margin_error = t_crit * se
    ci_lower = mean - margin_error
    ci_upper = mean + margin_error

    # ---------------- RESULTS ----------------
    st.markdown('<div class="card">', unsafe_allow_html=True)
    st.subheader(f"📊 Results for '{col}'")

    st.markdown(f"- **Sample size (n):** {n}")
    st.markdown(f"- **Sample mean:** {mean:.4f}")
    st.markdown(f"- **Sample standard deviation:** {std:.4f}")
    st.markdown(f"- **Standard error:** {se:.4f}")
    st.markdown(f"- **t-critical value (95% CI):** {t_crit:.4f}")
    st.markdown(f"- **Margin of Error:** {margin_error:.4f}")

    st.markdown(f'<div class="result-box">95% Confidence Interval: [{ci_lower:.4f}, {ci_upper:.4f}]</div>', unsafe_allow_html=True)

    # ---------------- BAR PLOT ----------------
    st.subheader("📈 Mean ± Margin of Error Visualization")
    fig, ax = plt.subplots(figsize=(6,4))
    ax.bar(0, mean, yerr=margin_error, color="#ff6b6b", alpha=0.7, capsize=10)
    ax.set_xticks([0])
    ax.set_xticklabels([col])
    ax.set_ylabel("Value")
    ax.set_title(f"{col}: Mean ± Margin of Error", fontsize=14, color="#dd2476")
    st.pyplot(fig)

    st.markdown('</div>', unsafe_allow_html=True)
