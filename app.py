import streamlit as st
import pandas as pd
from sklearn.ensemble import IsolationForest

# Website Page Setup
st.set_page_config(page_title="Smart Expense & Fraud Monitor", layout="wide")
st.title("Smart Expense Monitoring & Fraud Detection System")
st.write("Monitor daily expenses and automatically detect suspicious transactions using AI.")

# Sample Data (Used if the user hasn't uploaded a file yet)
sample_data = {
    "Date": ["2026-12-01", "2026-12-02", "2026-12-03", "2026-12-04", "2026-12-05", "2026-12-06", "2026-12-07"],
    "Category": ["Groceries", "Transport", "Food", "Electronics", "Utilities", "Groceries", "Unknown Transfer"],
    "Merchant": ["Supermarket", "Metro Rail", "Cafe", "Laptop Store", "EB Bill", "Local Mart", "Overseas Wire"],
    "Amount_INR": [1200, 150, 350, 48000, 950, 1100, 85000]
}

# Sidebar for Adding Expenses or Uploading CSV
st.sidebar.header("Upload or Add Expenses")
uploaded_file = st.sidebar.file_uploader("Upload Bank Statement (CSV)", type=["csv"])

if uploaded_file is not None:
    df = pd.read_csv(uploaded_file)
else:
    st.info("Showing sample transaction data. Upload a CSV file on the left to test your own expenses!")
    df = pd.DataFrame(sample_data)

# AI Fraud Detection Model (Isolation Forest)
if "Amount_INR" in df.columns and len(df) >= 3:
    model = IsolationForest(contamination=0.2, random_state=42)
    df["Anomaly_Score"] = model.fit_predict(df[["Amount_INR"]])
    df["Status"] = df["Anomaly_Score"].apply(lambda x: "🚨 High Fraud Risk" if x == -1 else "✅ Normal")
else:
    df["Status"] = "✅ Normal"

# Top Summary Metrics
col1, col2, col3 = st.columns(3)
col1.metric("Total Transactions", len(df))
col2.metric("Total Spent (₹)", f"₹{df['Amount_INR'].sum():,.2f}" if "Amount_INR" in df.columns else "N/A")
fraud_count = len(df[df["Status"] == "🚨 High Fraud Risk"])
col3.metric("Suspicious Alerts", fraud_count)

# Show Fraud Alerts Clearly
st.subheader("Transaction Analysis & Fraud Alerts")
st.dataframe(df.drop(columns=["Anomaly_Score"], errors="ignore"), use_container_width=True)

# Expense Breakdown Chart
if "Category" in df.columns and "Amount_INR" in df.columns:
    st.subheader("Spending by Category")
    category_totals = df.groupby("Category")["Amount_INR"].sum()
    st.bar_chart(category_totals)