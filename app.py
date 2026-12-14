import streamlit as st
import pandas as pd
import plotly.express as px
import os

st.set_page_config(
    page_title="Public Sector Fraud Detection Dashboard",
    page_icon="🛡️",
    layout="wide"
)

@st.cache_data
def load_data():
    path = "data/transactions_scored.csv"
    if not os.path.exists(path):
        return None
    return pd.read_csv(path)

df = load_data()

if df is None:
    st.error("Dataset not found. Please run data generation and model training scripts.")
    st.stop()

# Header
st.title("🛡️ Public Sector Fraud Detection & Risk Intelligence")
st.markdown("Monitor public sector spending, detect spending anomalies, and investigate high-risk vendor transactions in real time.")

# Sidebar Filters
st.sidebar.header("Investigation Filters")

departments = ["All"] + list(df['department'].unique())
selected_dept = st.sidebar.selectbox("Department", departments)

payment_methods = ["All"] + list(df['payment_method'].unique())
selected_pmt = st.sidebar.selectbox("Payment Method", payment_methods)

min_risk = st.sidebar.slider("Minimum Risk Score", 0.0, 1.0, 0.5, 0.05)

# Filter Data
filtered_df = df.copy()
if selected_dept != "All":
    filtered_df = filtered_df[filtered_df['department'] == selected_dept]
if selected_pmt != "All":
    filtered_df = filtered_df[filtered_df['payment_method'] == selected_pmt]
    
filtered_df = filtered_df[filtered_df['risk_score'] >= min_risk]

# Top KPIs
total_txns = len(df)
total_amt = df['amount'].sum()
flagged_df = df[df['predicted_anomaly'] == 1]
total_flagged_txns = len(flagged_df)
total_flagged_amt = flagged_df['amount'].sum()

col1, col2, col3, col4 = st.columns(4)
col1.metric("Total Transactions", f"{total_txns:,}")
col2.metric("Total Amount Processed", f"${total_amt:,.2f}")
col3.metric("Flagged High-Risk Txns", f"{total_flagged_txns:,}")
col4.metric("Flagged Fraud Amount", f"${total_flagged_amt:,.2f}")

st.markdown("---")

# Main Charts Row
chart_col1, chart_col2 = st.columns(2)

with chart_col1:
    st.subheader("Risk Score Distribution")
    fig_risk = px.histogram(df, x="risk_score", nbins=30, color_discrete_sequence=["#3498db"],
                           labels={"risk_score": "Risk Score", "count": "Transaction Count"})
    fig_risk.update_layout(margin=dict(t=20, b=20, l=20, r=20), height=350)
    st.plotly_chart(fig_risk, use_container_width=True)

with chart_col2:
    st.subheader("Flagged Amounts by Department")
    dept_flagged = flagged_df.groupby('department')['amount'].sum().reset_index()
    fig_dept = px.bar(dept_flagged, x='department', y='amount', color_discrete_sequence=["#e67e22"],
                      labels={'amount': 'Total Flagged Amount ($)', 'department': 'Department'})
    fig_dept.update_layout(margin=dict(t=20, b=20, l=20, r=20), height=350)
    st.plotly_chart(fig_dept, use_container_width=True)

# Scatter plot: Amount vs Risk Score
st.subheader("Transaction Amount vs Risk Score")
fig_scatter = px.scatter(df, x="risk_score", y="amount", color="predicted_anomaly",
                         color_discrete_map={0: "#3498db", 1: "#e74c3c"},
                         hover_data=["transaction_id", "vendor_id", "department", "anomaly_reason"],
                         labels={"risk_score": "Risk Score", "amount": "Transaction Amount ($)", "predicted_anomaly": "Flagged Anomaly"})
fig_scatter.update_layout(height=400)
st.plotly_chart(fig_scatter, use_container_width=True)

# Detailed Flagged Transactions Table
st.subheader("⚠️ Flagged High-Risk Transactions Review")
display_cols = ['transaction_id', 'vendor_id', 'department', 'category', 'amount', 'transaction_date', 'payment_method', 'risk_score', 'anomaly_reason']
st.dataframe(filtered_df[filtered_df['predicted_anomaly'] == 1][display_cols].sort_values(by='risk_score', ascending=False), use_container_width=True)
