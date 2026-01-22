import streamlit as st
import pandas as pd
from scipy.stats import ttest_1samp, ttest_ind, f_oneway
import seaborn as sns
import matplotlib.pyplot as plt

# ---------------- PAGE CONFIG ----------------
st.set_page_config(
    page_title="📊 Hypothesis Testing",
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
    <h1>🧪 Hypothesis Testing</h1>
    <p>t-Tests & ANOVA with Visualizations</p>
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
    categorical_df = df.select_dtypes(include=["object", "category"])

    # ---------------- HYPOTHESIS TEST SETTINGS ----------------
    st.markdown('<div class="card">', unsafe_allow_html=True)
    st.subheader("🔧 Select Variables for Hypothesis Testing")

    # One-sample t-test
    st.markdown("**One-sample t-test:** Test if the mean of a column equals a hypothesized value.")
    col_one = st.selectbox("Select numeric column for one-sample t-test", numeric_df.columns, key="one_sample")
    mu = st.number_input("Hypothesized mean (μ)", value=float(numeric_df[col_one].mean()))
    
    # Two-sample t-test
    st.markdown("**Two-sample t-test:** Compare means of a numeric column between two groups.")
    col_two_num = st.selectbox("Select numeric column for two-sample t-test", numeric_df.columns, key="two_sample_num")
    col_two_cat = st.selectbox("Select categorical column with 2 groups", categorical_df.columns, key="two_sample_cat")
    
    # ANOVA
    st.markdown("**ANOVA:** Compare means of a numeric column across multiple groups.")
    col_anova_num = st.selectbox("Select numeric column for ANOVA", numeric_df.columns, key="anova_num")
    col_anova_cat = st.selectbox("Select categorical column with >2 groups", categorical_df.columns, key="anova_cat")
    
    st.markdown('</div>', unsafe_allow_html=True)

    # ---------------- ONE-SAMPLE T-TEST ----------------
    st.markdown('<div class="card">', unsafe_allow_html=True)
    st.subheader("1️⃣ One-Sample t-Test")

    data_one = df[col_one].dropna()
    t_stat, p_val = ttest_1samp(data_one, popmean=mu)

    st.write(f"**Hypotheses:**")
    st.write(f"- H₀: μ = {mu}")
    st.write(f"- H₁: μ ≠ {mu}")
    st.write(f"**t-statistic:** {t_stat:.4f}")
    st.write(f"**p-value:** {p_val:.4f}")
    if p_val < 0.05:
        st.success("✅ Reject H₀ → Mean is significantly different from hypothesized value")
    else:
        st.info("ℹ️ Fail to reject H₀ → Mean is not significantly different")
    st.markdown('</div>', unsafe_allow_html=True)

    # ---------------- TWO-SAMPLE T-TEST ----------------
    st.markdown('<div class="card">', unsafe_allow_html=True)
    st.subheader("2️⃣ Two-Sample t-Test")

    groups = df[[col_two_num, col_two_cat]].dropna()
    unique_groups = groups[col_two_cat].unique()
    if len(unique_groups) != 2:
        st.error("Selected categorical column does not have exactly 2 groups!")
    else:
        group1 = groups[groups[col_two_cat] == unique_groups[0]][col_two_num]
        group2 = groups[groups[col_two_cat] == unique_groups[1]][col_two_num]
        t_stat, p_val = ttest_ind(group1, group2, equal_var=False)

        st.write(f"**Hypotheses:**")
        st.write(f"- H₀: μ₁ = μ₂")
        st.write(f"- H₁: μ₁ ≠ μ₂")
        st.write(f"**t-statistic:** {t_stat:.4f}")
        st.write(f"**p-value:** {p_val:.4f}")
        if p_val < 0.05:
            st.success(f"✅ Reject H₀ → Means of {unique_groups[0]} and {unique_groups[1]} are significantly different")
        else:
            st.info(f"ℹ️ Fail to reject H₀ → Means are not significantly different")

        # Boxplot for visual comparison
        st.write("**Boxplot for Two Groups:**")
        fig, ax = plt.subplots(figsize=(8,5))
        sns.boxplot(x=col_two_cat, y=col_two_num, data=groups, palette="RdPu")
        ax.set_title(f"{col_two_num} by {col_two_cat} (Boxplot)", fontsize=14, color="#dd2476")
        st.pyplot(fig)

    st.markdown('</div>', unsafe_allow_html=True)

    # ---------------- ANOVA ----------------
    st.markdown('<div class="card">', unsafe_allow_html=True)
    st.subheader("3️⃣ ANOVA (One-way)")

    anova_data = df[[col_anova_num, col_anova_cat]].dropna()
    group_values = [anova_data[anova_data[col_anova_cat] == g][col_anova_num] 
                    for g in anova_data[col_anova_cat].unique()]
    f_stat, p_val = f_oneway(*group_values)

    st.write(f"**Hypotheses:**")
    st.write(f"- H₀: All group means are equal")
    st.write(f"- H₁: At least one group mean is different")
    st.write(f"**F-statistic:** {f_stat:.4f}")
    st.write(f"**p-value:** {p_val:.4f}")
    if p_val < 0.05:
        st.success("✅ Reject H₀ → At least one group mean is significantly different")
    else:
        st.info("ℹ️ Fail to reject H₀ → No significant difference between group means")

    # Boxplot for ANOVA groups
    st.write("**Boxplot for ANOVA Groups:**")
    fig, ax = plt.subplots(figsize=(8,5))
    sns.boxplot(x=col_anova_cat, y=col_anova_num, data=anova_data, palette="RdPu")
    ax.set_title(f"{col_anova_num} by {col_anova_cat} (Boxplot)", fontsize=14, color="#dd2476")
    st.pyplot(fig)

    st.markdown('</div>', unsafe_allow_html=True)
