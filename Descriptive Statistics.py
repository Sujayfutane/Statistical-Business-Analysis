import streamlit as st
import pandas as pd

# ---------------- PAGE CONFIG ----------------
st.set_page_config(
    page_title="Descriptive Statistics Dashboard",
    layout="wide"
)

# ---------------- ADVANCED CSS ----------------
st.markdown("""
<style>
body {
    background-color: #f4f6f9;
}

/* Header */
.header {
    background: linear-gradient(90deg, #4b6cb7, #182848);
    padding: 25px;
    border-radius: 15px;
    color: white;
    text-align: center;
    margin-bottom: 25px;
}
.header h1 {
    font-size: 40px;
    margin-bottom: 5px;
}
.header p {
    font-size: 18px;
    opacity: 0.9;
}

/* Cards */
.card {
    background-color: white;
    padding: 20px;
    border-radius: 14px;
    box-shadow: 0 6px 18px rgba(0,0,0,0.08);
    margin-bottom: 20px;
}

/* Section titles */
.section-title {
    color: #2c3e50;
    font-size: 22px;
    font-weight: 600;
    margin-bottom: 10px;
}
</style>
""", unsafe_allow_html=True)

# ---------------- HEADER ----------------
st.markdown("""
<div class="header">
    <h1>📊 Descriptive Statistics Dashboard</h1>
    <p>Bank Churn Dataset | Statistical Business Analysis</p>
</div>
""", unsafe_allow_html=True)

# ---------------- LOAD DATA ----------------
@st.cache_data
def load_data():
    return pd.read_csv("sales_data.csv")


df = load_data()
numeric_df = df.select_dtypes(include=["int64", "float64"])

# ---------------- TABS ----------------
tab1, tab2 = st.tabs(["📄 Dataset Overview", "📊 Statistical Summary"])

# ---------------- TAB 1 ----------------
with tab1:
    st.markdown('<div class="card">', unsafe_allow_html=True)
    st.markdown('<div class="section-title">Dataset Preview</div>', unsafe_allow_html=True)
    st.dataframe(df, use_container_width=True)
    st.markdown('</div>', unsafe_allow_html=True)

# ---------------- TAB 2 ----------------
with tab2:
    col1, col2 = st.columns(2)

    with col1:
        st.markdown('<div class="card">', unsafe_allow_html=True)
        st.markdown('<div class="section-title">Mean</div>', unsafe_allow_html=True)
        st.dataframe(numeric_df.mean().to_frame("Mean"), use_container_width=True)

        st.markdown('<div class="section-title">Median</div>', unsafe_allow_html=True)
        st.dataframe(numeric_df.median().to_frame("Median"), use_container_width=True)
        st.markdown('</div>', unsafe_allow_html=True)

    with col2:
        st.markdown('<div class="card">', unsafe_allow_html=True)
        st.markdown('<div class="section-title">Mode</div>', unsafe_allow_html=True)
        st.dataframe(numeric_df.mode().iloc[0].to_frame("Mode"), use_container_width=True)

        st.markdown('<div class="section-title">Standard Deviation</div>', unsafe_allow_html=True)
        st.dataframe(numeric_df.std().to_frame("Std Dev"), use_container_width=True)
        st.markdown('</div>', unsafe_allow_html=True)
