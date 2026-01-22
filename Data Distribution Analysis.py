import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from scipy.stats import shapiro, probplot

# ---------------- PAGE CONFIG ----------------
st.set_page_config(
    page_title="📊 Data Distribution Analysis",
    layout="wide",
    initial_sidebar_state="expanded"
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
    <h1>📊 Data Distribution Analysis</h1>
    <p>Histogram, KDE & Normality Test</p>
</div>
""", unsafe_allow_html=True)

# ---------------- LOAD DATA ----------------
@st.cache_data
def load_data():
    try:
        return pd.read_csv("sales_data.csv")
    except FileNotFoundError:
        st.error("❌ Excel file not found. Please upload 'sales_data.csv'.")
        return pd.DataFrame()

df = load_data()

if not df.empty:
    numeric_df = df.select_dtypes(include=["int64", "float64"])
    
    # ---------------- SIDEBAR ----------------
    st.sidebar.header("🔧 Settings")
    column = st.sidebar.selectbox("Select Numerical Column", numeric_df.columns)
    bins = st.sidebar.slider("Number of bins for histogram", 5, 50, 20)
    
    data = numeric_df[column].dropna()
    
    # ---------------- HISTOGRAM + KDE ----------------
    st.markdown('<div class="card">', unsafe_allow_html=True)
    st.subheader("📈 Histogram with KDE")
    fig, ax = plt.subplots(figsize=(8,5))
    sns.histplot(data, bins=bins, kde=True, color="#ff6f61", edgecolor="black", alpha=0.7)
    ax.set_xlabel(column)
    ax.set_ylabel("Frequency")
    ax.set_title(f"Histogram of {column}", fontsize=14, color="#dd2476")
    ax.grid(True, linestyle='--', alpha=0.4)
    st.pyplot(fig)
    st.markdown('</div>', unsafe_allow_html=True)
    
    # ---------------- QQ-PLOT ----------------
    st.markdown('<div class="card">', unsafe_allow_html=True)
    st.subheader("📊 Q-Q Plot (Visual Normality Check)")
    fig, ax = plt.subplots(figsize=(6,6))
    probplot(data, dist="norm", plot=ax)
    ax.set_title(f"Q-Q Plot of {column}", fontsize=14, color="#dd2476")
    ax.grid(True, linestyle='--', alpha=0.4)
    st.pyplot(fig)
    st.markdown('</div>', unsafe_allow_html=True)
    
    # ---------------- DESCRIPTIVE STATS ----------------
    st.markdown('<div class="card">', unsafe_allow_html=True)
    st.subheader("🧾 Descriptive Statistics")
    st.write(data.describe().T)
    st.write(f"**Skewness:** {data.skew():.4f}")
    st.write(f"**Kurtosis:** {data.kurtosis():.4f}")
    st.markdown('</div>', unsafe_allow_html=True)
    
    # ---------------- NORMALITY TEST ----------------
    st.markdown('<div class="card">', unsafe_allow_html=True)
    st.subheader("🧪 Normality Assessment")
    
    LARGE_DATASET_THRESHOLD = 5000
    skew_ok = abs(data.skew()) < 0.5
    kurt_ok = abs(data.kurtosis()) < 1.0  # Adjusted threshold for excess kurtosis

    if len(data) > LARGE_DATASET_THRESHOLD:
        # Large dataset: skip Shapiro–Wilk
        st.info(f"ℹ️ Large dataset detected (n={len(data)}). Skipping Shapiro–Wilk test.")
        st.write(f"**Skewness:** {data.skew():.4f} | **Kurtosis:** {data.kurtosis():.4f}")
        if skew_ok and kurt_ok:
            st.success("✅ Data appears approximately normal based on visual inspection and descriptive stats.")
        else:
            st.warning("⚠️ Data shows some deviation from normality, but this may be negligible for large datasets.")
    else:
        # Small dataset: use Shapiro–Wilk
        stat, p = shapiro(data)
        st.write(f"**Test Statistic:** {stat:.4f}")
        st.write(f"**p-value:** {p:.4f}")
        if p > 0.05:
            st.success("✅ Data follows a NORMAL distribution")
        else:
            st.error("❌ Data does NOT follow a normal distribution")
    
    st.markdown('</div>', unsafe_allow_html=True)
