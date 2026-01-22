import streamlit as st
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt

# ---------------- PAGE CONFIG ----------------
st.set_page_config(
    page_title="📊 Correlation Analysis",
    layout="wide"
)

# ---------------- STYLING ----------------
st.markdown("""
<style>
.title {
    background: linear-gradient(90deg, #ff512f, #dd2476);
    padding: 25px;
    border-radius: 20px;
    color: white;
    text-align: center;
    margin-bottom: 30px;
    font-family: 'Helvetica', sans-serif;
}
.card {
    background-color: #ffffff;
    padding: 25px;
    border-radius: 15px;
    box-shadow: 0 8px 25px rgba(0,0,0,0.15);
    margin-bottom: 25px;
}
h3 { color: #dd2476; font-family: 'Helvetica', sans-serif; }
</style>
""", unsafe_allow_html=True)

# ---------------- TITLE ----------------
st.markdown("""
<div class="title">
    <h1>📌 Correlation Analysis</h1>
    <p>Pearson Correlation & Heatmap</p>
</div>
""", unsafe_allow_html=True)

# ---------------- LOAD DATA ----------------
@st.cache_data
def load_data():
    try:
        return pd.read_excel("Bank_Churn_Messy.xlsx")
    except FileNotFoundError:
        st.error("❌ Excel file not found. Please upload 'Bank_Churn_Messy.xlsx'.")
        return pd.DataFrame()

df = load_data()

if not df.empty:
    numeric_df = df.select_dtypes(include=["int64", "float64"])

    st.markdown('<div class="card">', unsafe_allow_html=True)
    st.subheader("📊 Pearson Correlation Matrix")

    # Compute correlation
    corr_matrix = numeric_df.corr(method='pearson')

    # Display correlation table with color gradient
    st.dataframe(corr_matrix.style.background_gradient(cmap="RdPu", axis=None))

    st.markdown('</div>', unsafe_allow_html=True)

    st.markdown('<div class="card">', unsafe_allow_html=True)
    st.subheader("📈 Correlation Heatmap")

    # Heatmap plot
    fig, ax = plt.subplots(figsize=(10,8))
    sns.heatmap(
        corr_matrix, 
        annot=True, 
        fmt=".2f", 
        cmap="RdPu", 
        linewidths=0.5, 
        linecolor="white", 
        square=True,
        cbar=True
    )
    ax.set_title("Pearson Correlation Heatmap", fontsize=16, color="#dd2476")
    st.pyplot(fig)
    st.markdown('</div>', unsafe_allow_html=True)
