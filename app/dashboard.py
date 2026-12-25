import os
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from dotenv import load_dotenv
from sqlalchemy import create_engine
from urllib.parse import quote_plus

load_dotenv()

st.set_page_config(
    page_title="Personal Finance & Anomaly Detector",
    page_icon="💸",
    layout="wide",
)

FORECAST_FILE = os.path.join("data", "processed", "spend_forecast.csv")


@st.cache_resource
def get_db_engine():
    user = os.getenv("DB_USER", "root")
    password = quote_plus(os.getenv("DB_PASSWORD", ""))
    host = os.getenv("DB_HOST", "localhost")
    port = os.getenv("DB_PORT", "3306")
    db_name = os.getenv("DB_NAME", "finance_tracker")
    return create_engine(f"mysql+mysqlconnector://{user}:{password}@{host}:{port}/{db_name}")


@st.cache_data(ttl=60)
def load_transactions():
    engine = get_db_engine()
    query = """
    SELECT 
        t.transaction_id,
        t.txn_date,
        t.txn_time,
        t.merchant_clean,
        t.raw_description,
        t.amount,
        t.txn_type,
        t.payment_mode,
        t.is_anomaly,
        t.anomaly_score,
        c.category_name,
        c.monthly_budget
    FROM transactions t
    JOIN categories c ON t.category_id = c.category_id
    ORDER BY t.txn_date DESC, t.txn_time DESC;
    """
    df = pd.read_sql(query, engine)
    df["txn_date"] = pd.to_datetime(df["txn_date"])
    return df


@st.cache_data(ttl=60)
def load_alerts():
    engine = get_db_engine()
    query = """
    SELECT 
        t.txn_date,
        t.merchant_clean,
        c.category_name,
        t.amount,
        a.alert_reason
    FROM anomaly_alerts a
    JOIN transactions t ON a.transaction_id = t.transaction_id
    JOIN categories c ON t.category_id = c.category_id
    ORDER BY t.amount DESC;
    """
    return pd.read_sql(query, engine)


def load_forecast():
    if os.path.exists(FORECAST_FILE):
        df = pd.read_csv(FORECAST_FILE)
        df["ds"] = pd.to_datetime(df["ds"])
        return df
    return pd.DataFrame()


# --- Load Data ---
try:
    txns_df = load_transactions()
    alerts_df = load_alerts()
    forecast_df = load_forecast()
except Exception as e:
    st.error(f"Could not connect to MySQL database: {e}")
    st.stop()

# --- Header ---
st.title("💸 Personal Finance & Expense Anomaly Detector")
st.caption("End-to-end pipeline: MySQL • Pandas ETL • Isolation Forest • Prophet Forecasting")

# --- Sidebar Filters ---
st.sidebar.header("Filters")
all_categories = sorted(txns_df["category_name"].unique().tolist())
selected_categories = st.sidebar.multiselect(
    "Select Categories", options=all_categories, default=all_categories
)

min_date = txns_df["txn_date"].min().date()
max_date = txns_df["txn_date"].max().date()
date_range = st.sidebar.date_input(
    "Date Range", value=(min_date, max_date), min_value=min_date, max_value=max_date
)

# Apply filters
filtered_df = txns_df[txns_df["category_name"].isin(selected_categories)]
if isinstance(date_range, tuple) and len(date_range) == 2:
    start_d, end_d = pd.to_datetime(date_range[0]), pd.to_datetime(date_range[1])
    filtered_df = filtered_df[
        (filtered_df["txn_date"] >= start_d) & (filtered_df["txn_date"] <= end_d)
    ]

debit_df = filtered_df[filtered_df["txn_type"] == "DEBIT"]
credit_df = filtered_df[filtered_df["txn_type"] == "CREDIT"]

# --- KPI Metrics Row ---
total_spent = debit_df["amount"].sum()
total_income = credit_df["amount"].sum()
net_balance = total_income - total_spent
anomaly_count = int(debit_df["is_anomaly"].sum())

col1, col2, col3, col4 = st.columns(4)
col1.metric("Total Spent", f"₹{total_spent:,.2f}")
col2.metric("Total Income", f"₹{total_income:,.2f}")
col3.metric("Net Balance", f"₹{net_balance:,.2f}")
col4.metric("Flagged Anomalies", f"{anomaly_count}", delta_color="inverse")

st.divider()

# --- Row 1: Category Breakdown & Monthly Trend ---
left_col, right_col = st.columns(2)

with left_col:
    st.subheader("Spending by Category")
    cat_spend = (
        debit_df.groupby("category_name")["amount"]
        .sum()
        .reset_index()
        .sort_values("amount", ascending=True)
    )
    fig_cat = px.bar(
        cat_spend,
        x="amount",
        y="category_name",
        orientation="h",
        text_auto=".0f",
        color="amount",
        color_continuous_scale="Teal",
        labels={"amount": "Total Spent (₹)", "category_name": "Category"},
    )
    fig_cat.update_layout(showlegend=False, height=380, margin=dict(l=10, r=10, t=20, b=10))
    st.plotly_chart(fig_cat, use_container_width=True)

with right_col:
    st.subheader("Monthly Spending Trend")
    monthly = debit_df.copy()
    monthly["month"] = monthly["txn_date"].dt.to_period("M").astype(str)
    monthly_sum = monthly.groupby("month")["amount"].sum().reset_index()
    fig_month = px.line(
        monthly_sum,
        x="month",
        y="amount",
        markers=True,
        labels={"month": "Month", "amount": "Total Spent (₹)"},
    )
    fig_month.update_traces(line_color="#008080", line_width=3)
    fig_month.update_layout(height=380, margin=dict(l=10, r=10, t=20, b=10))
    st.plotly_chart(fig_month, use_container_width=True)

# --- Row 2: Anomaly Scatter Plot ---
st.subheader("🚨 Anomaly Detection: Normal vs. Unusual Expenses")
scatter_df = debit_df.copy()
scatter_df["Status"] = scatter_df["is_anomaly"].map({True: "Anomaly", False: "Normal"})

fig_anom = px.scatter(
    scatter_df,
    x="txn_date",
    y="amount",
    color="Status",
    color_discrete_map={"Normal": "#3b82f6", "Anomaly": "#ef4444"},
    hover_data=["merchant_clean", "category_name", "payment_mode"],
    labels={"txn_date": "Date", "amount": "Amount (₹)"},
)
fig_anom.update_layout(height=400, margin=dict(l=10, r=10, t=20, b=10))
st.plotly_chart(fig_anom, use_container_width=True)

# --- Row 3: Prophet 30-Day Spend Forecast ---
if not forecast_df.empty:
    st.subheader("📈 30-Day Spending Forecast (Prophet)")
    next_30_total = forecast_df.tail(30)["yhat"].sum()
    st.info(f"Projected total spend over the next 30 days: **₹{next_30_total:,.2f}**")

    fig_fc = go.Figure()
    fig_fc.add_trace(
        go.Scatter(
            x=forecast_df["ds"],
            y=forecast_df["yhat"],
            mode="lines",
            name="Predicted Daily Spend",
            line=dict(color="#10b981", width=2.5),
        )
    )
    fig_fc.add_trace(
        go.Scatter(
            x=pd.concat([forecast_df["ds"], forecast_df["ds"][::-1]]),
            y=pd.concat([forecast_df["yhat_upper"], forecast_df["yhat_lower"][::-1]]),
            fill="toself",
            fillcolor="rgba(16, 185, 129, 0.15)",
            line=dict(color="rgba(255,255,255,0)"),
            name="Uncertainty Band",
        )
    )
    fig_fc.update_layout(
        xaxis_title="Date",
        yaxis_title="Daily Spend (₹)",
        height=380,
        margin=dict(l=10, r=10, t=20, b=10),
    )
    st.plotly_chart(fig_fc, use_container_width=True)

# --- Row 4: Flagged Anomaly Alerts Table ---
st.subheader("Flagged Anomaly Alerts")
if not alerts_df.empty:
    st.dataframe(alerts_df, use_container_width=True, hide_index=True)
else:
    st.success("No anomalies flagged in the database.")

# --- Expandable Raw Filtered Transactions ---
with st.expander("View Filtered Transactions Table"):
    st.dataframe(
        filtered_df[["txn_date", "merchant_clean", "category_name", "amount", "txn_type", "payment_mode", "is_anomaly"]],
        use_container_width=True,
        hide_index=True,
    )