import calendar
import os
import re
import sys
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from dotenv import load_dotenv
from sklearn.ensemble import IsolationForest
from sqlalchemy import create_engine
from urllib.parse import quote_plus

# Allow importing helper functions from the src/ folder
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from src.etl_pipeline import clean_merchant_name
from src.categorizer import predict_category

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


def parse_daily_expenditure_excel(uploaded_file) -> pd.DataFrame:
    """Parses the reformatted Expence-Dec.xlsx layout (with Day Total column)."""
    uploaded_file.seek(0)
    xls = pd.ExcelFile(uploaded_file)
    all_rows = []

    for sheet in xls.sheet_names:
        raw = pd.read_excel(xls, sheet_name=sheet, header=6)
        raw.columns = [str(c).strip().lower() for c in raw.columns]

        if "date" not in raw.columns:
            continue

        df = raw.iloc[1:].copy().reset_index(drop=True)
        df["date"] = pd.to_datetime(df["date"].ffill(), dayfirst=True, errors="coerce")

        if "payment mode" in df.columns:
            df["payment mode"] = df["payment mode"].replace("-", pd.NA).ffill().fillna("UPI/Cash")
        else:
            df["payment mode"] = "UPI/Cash"

        amt_col = next((c for c in df.columns if "amount(" in c or "amount (" in c), "amount(₹)")
        exp_col = next((c for c in df.columns if "expence" in c or "expense" in c), "types of expences")

        for _, r in df.iterrows():
            dt = r["date"]
            if pd.isna(dt):
                continue

            desc = str(r.get(exp_col, "")).strip()
            amt = pd.to_numeric(r.get(amt_col), errors="coerce")
            if desc and desc.lower() not in {"nan", "-", "total"} and pd.notna(amt) and amt > 0:
                all_rows.append({
                    "txn_date": dt,
                    "txn_time": "12:00:00",
                    "raw_description": desc,
                    "amount": float(amt),
                    "txn_type": "DEBIT",
                    "payment_mode": str(r["payment mode"]).strip().upper(),
                })

            c_from = str(r.get("credited from", "")).strip()
            c_amt = pd.to_numeric(r.get("credit amount"), errors="coerce")
            if c_from and c_from.lower() not in {"nan", "-"} and pd.notna(c_amt) and c_amt > 0:
                all_rows.append({
                    "txn_date": dt,
                    "txn_time": "09:00:00",
                    "raw_description": f"CREDIT FROM {c_from}",
                    "amount": float(c_amt),
                    "txn_type": "CREDIT",
                    "payment_mode": "TRANSFER",
                })

    if not all_rows:
        raise ValueError("No valid transactions found in this Excel file.")

    return pd.DataFrame(all_rows)


def extract_friend_splits(debit_df: pd.DataFrame) -> pd.DataFrame:
    """Finds expenses paid for friends, e.g. '(Rahul)', '(Rishi)', or 'Payment for Akankhya'."""
    splits = []
    for _, row in debit_df.iterrows():
        desc = str(row["raw_description"])
        # Match text in parentheses like (Rahul)
        paren_match = re.search(r"\(([^)]+)\)", desc)
        # Match phrases like "Payment for Akankhya" or "for Rishi"
        for_match = re.search(r"(?:payment\s+for|paid\s+for|for)\s+([A-Za-z]+)", desc, re.IGNORECASE)

        person = None
        if paren_match:
            person = paren_match.group(1).strip().title()
        elif for_match:
            candidate = for_match.group(1).strip().title()
            # Filter out generic words
            if candidate.lower() not in {"me", "self", "food", "bus", "auto", "tea", "dress", "room", "college"}:
                person = candidate

        if person:
            splits.append({
                "Date": row["txn_date"].date(),
                "Friend": person,
                "Description": desc,
                "Amount (₹)": float(row["amount"]),
            })

    return pd.DataFrame(splits)


def process_uploaded_file(uploaded_file) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Cleans, categorizes, and runs Isolation Forest on an uploaded CSV/Excel file."""
    uploaded_file.seek(0)
    if uploaded_file.name.lower().endswith(".csv"):
        df = pd.read_csv(uploaded_file)
    else:
        temp_df = pd.read_excel(uploaded_file)
        temp_cols = [str(c).strip().lower().replace(" ", "_") for c in temp_df.columns]
        if {"txn_date", "raw_description", "amount"}.issubset(set(temp_cols)):
            df = temp_df
        else:
            df = parse_daily_expenditure_excel(uploaded_file)

    df.columns = [str(c).strip().lower().replace(" ", "_") for c in df.columns]

    required = {"txn_date", "raw_description", "amount"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Missing required column(s): {', '.join(missing)}")

    df["raw_description"] = df["raw_description"].astype(str).str.strip()
    df = df.drop_duplicates().reset_index(drop=True)
    df["txn_date"] = pd.to_datetime(df["txn_date"], dayfirst=True, format="mixed", errors="coerce")
    df = df.dropna(subset=["txn_date"])

    df["txn_time"] = df["txn_time"].fillna("12:00:00") if "txn_time" in df.columns else "12:00:00"
    df["txn_type"] = df["txn_type"].astype(str).str.strip().str.upper() if "txn_type" in df.columns else "DEBIT"
    df["payment_mode"] = df["payment_mode"].astype(str).str.strip().str.upper() if "payment_mode" in df.columns else "UPI"

    df["amount"] = pd.to_numeric(df["amount"], errors="coerce").abs()
    df = df.dropna(subset=["amount"])

    df["merchant_clean"] = df["raw_description"].apply(clean_merchant_name)
    df["category_name"] = df.apply(
        lambda r: predict_category(r["raw_description"], r["merchant_clean"], r["txn_type"]),
        axis=1,
    )

    df["is_anomaly"] = False
    df["anomaly_score"] = 0.0
    df["monthly_budget"] = 0.0

    debit_mask = df["txn_type"] == "DEBIT"
    if debit_mask.sum() >= 15:
        debit_df = df[debit_mask].copy()
        debit_df["hour"] = pd.to_datetime(debit_df["txn_time"].astype(str), errors="coerce").dt.hour.fillna(12)
        cat_means = debit_df.groupby("category_name")["amount"].transform("mean").replace(0, 1.0)
        debit_df["amount_ratio"] = debit_df["amount"] / cat_means

        model = IsolationForest(n_estimators=150, contamination=0.03, random_state=42)
        preds = model.fit_predict(debit_df[["amount", "amount_ratio", "hour"]])
        scores = model.decision_function(debit_df[["amount", "amount_ratio", "hour"]])

        df.loc[debit_mask, "is_anomaly"] = preds == -1
        df.loc[debit_mask, "anomaly_score"] = scores

    anom_rows = df[df["is_anomaly"]].sort_values("amount", ascending=False)
    alerts = pd.DataFrame({
        "txn_date": anom_rows["txn_date"].dt.date,
        "merchant_clean": anom_rows["merchant_clean"],
        "category_name": anom_rows["category_name"],
        "amount": anom_rows["amount"],
        "alert_reason": [
            f"₹{r['amount']:.2f} at {r['merchant_clean']} flagged as unusual in {r['category_name']}."
            for _, r in anom_rows.iterrows()
        ],
    })
    return df, alerts


# --- Header ---
st.title("💸 Student Expense & Smart Finance Tracker")
st.caption("Daily Safe-to-Spend • Friend Splits • Budget Tracker • Anomaly Detection")

# --- Sidebar: Data Source Selector ---
st.sidebar.header("Data Source")
data_mode = st.sidebar.radio(
    "Choose where to load data from:",
    ["MySQL Database", "Upload CSV / Excel"],
)

if data_mode == "Upload CSV / Excel":
    uploaded_file = st.sidebar.file_uploader("Upload bank/UPI file", type=["csv", "xlsx"])
    if uploaded_file is None:
        st.info("Upload your `Expence-Dec.xlsx` tracker or a `.csv` file with `txn_date`, `raw_description`, `amount`.")
        st.stop()
    try:
        txns_df, alerts_df = process_uploaded_file(uploaded_file)
        forecast_df = pd.DataFrame()
        st.sidebar.success(f"Loaded {len(txns_df)} clean transactions!")
    except Exception as e:
        st.error(f"Error processing file: {e}")
        st.stop()
else:
    try:
        txns_df = load_transactions()
        alerts_df = load_alerts()
        forecast_df = load_forecast()
    except Exception as e:
        st.error(f"Could not connect to MySQL database: {e}")
        st.stop()

# --- Sidebar Filters ---
st.sidebar.header("Filters")
all_categories = sorted(txns_df["category_name"].unique().tolist())
selected_categories = st.sidebar.multiselect("Select Categories", options=all_categories, default=all_categories)

min_date = txns_df["txn_date"].min().date()
max_date = txns_df["txn_date"].max().date()
date_range = st.sidebar.date_input("Date Range", value=(min_date, max_date), min_value=min_date, max_value=max_date)

# Optional monthly budget setting in sidebar
st.sidebar.header("Monthly Budget Target")
default_budget = float(txns_df["txn_type"].eq("CREDIT").sum() > 0 and txns_df[txns_df["txn_type"] == "CREDIT"]["amount"].sum() or 4000)
monthly_budget_goal = st.sidebar.number_input("Total Monthly Budget (₹)", min_value=500.0, value=max(1000.0, default_budget), step=500.0)

# Apply filters
filtered_df = txns_df[txns_df["category_name"].isin(selected_categories)]
if isinstance(date_range, tuple) and len(date_range) == 2:
    start_d, end_d = pd.to_datetime(date_range[0]), pd.to_datetime(date_range[1])
    filtered_df = filtered_df[(filtered_df["txn_date"] >= start_d) & (filtered_df["txn_date"] <= end_d)]

debit_df = filtered_df[filtered_df["txn_type"] == "DEBIT"]
credit_df = filtered_df[filtered_df["txn_type"] == "CREDIT"]

# --- KPI Metrics Row (with Daily Safe-to-Spend) ---
total_spent = debit_df["amount"].sum()
total_income = credit_df["amount"].sum()
net_balance = total_income - total_spent if total_income > 0 else monthly_budget_goal - total_spent

# Calculate days remaining in the month of the latest transaction
ref_date = max_date
days_in_month = calendar.monthrange(ref_date.year, ref_date.month)[1]
days_left = max(1, days_in_month - ref_date.day)
safe_per_day = max(0.0, net_balance / days_left)

col1, col2, col3, col4 = st.columns(4)
col1.metric("Total Spent", f"₹{total_spent:,.2f}")
col2.metric("Remaining Balance", f"₹{net_balance:,.2f}")
col3.metric("Safe to Spend / Day", f"₹{safe_per_day:,.0f}", help=f"Based on {days_left} day(s) left in {ref_date.strftime('%B %Y')}.")
col4.metric("Total Credits", f"₹{total_income:,.2f}")

st.divider()

# --- NEW SECTION: Budget Progress Bar ---
st.subheader("🎯 Monthly Budget Progress")
used_pct = min(1.0, total_spent / monthly_budget_goal) if monthly_budget_goal > 0 else 0.0
st.progress(used_pct, text=f"Used ₹{total_spent:,.0f} of ₹{monthly_budget_goal:,.0f} ({used_pct * 100:.1f}%) — {days_left} day(s) left in {ref_date.strftime('%B')}")

if total_spent > monthly_budget_goal:
    st.error(f"Over budget by ₹{total_spent - monthly_budget_goal:,.0f}!")
elif used_pct >= 0.8:
    st.warning("You've used over 80% of your monthly budget. Keep daily spending light.")

# --- Category-Level Budget vs. Actual Breakdown ---
with st.expander("📊 Category-Level Budget vs. Actual Tracker", expanded=True):
    st.caption("Adjust your monthly limits per category below to see where your allowance is going.")
    cat_actuals = debit_df.groupby("category_name")["amount"].sum().to_dict()

    # Create neat 2-column grid for category budget bars
    cols = st.columns(2)
    for idx, cat in enumerate(sorted(cat_actuals.keys())):
        actual_val = float(cat_actuals[cat])
        # Use MySQL monthly_budget if available, otherwise sensible student default
        db_budget = txns_df.loc[txns_df["category_name"] == cat, "monthly_budget"].max()
        default_cat_budget = float(db_budget) if pd.notna(db_budget) and db_budget > 0 else max(300.0, round(actual_val * 1.2, -2))

        with cols[idx % 2]:
            cat_limit = st.number_input(
                f"{cat} Limit (₹)",
                min_value=100.0,
                value=default_cat_budget,
                step=100.0,
                key=f"budget_{cat}",
            )
            cat_pct = min(1.0, actual_val / cat_limit) if cat_limit > 0 else 0.0
            status_emoji = "🔴" if actual_val > cat_limit else ("🟡" if cat_pct >= 0.8 else "🟢")
            st.progress(
                cat_pct,
                text=f"{status_emoji} ₹{actual_val:,.0f} / ₹{cat_limit:,.0f} ({cat_pct * 100:.0f}%)",
            )

# --- NEW SECTION: Friend Splits ("Who Owes Me") ---
splits_df = extract_friend_splits(debit_df)
if not splits_df.empty:
    st.divider()
    st.subheader("🤝 Friend Splits / Who Owes Me")
    s_col1, s_col2 = st.columns([1, 2])
    with s_col1:
        friend_totals = splits_df.groupby("Friend")["Amount (₹)"].sum().reset_index().sort_values("Amount (₹)", ascending=False)
        st.metric("Total Paid for Friends", f"₹{friend_totals['Amount (₹)'].sum():,.2f}")
        st.dataframe(friend_totals, use_container_width=True, hide_index=True)
    with s_col2:
        st.dataframe(splits_df.sort_values("Date", ascending=False), use_container_width=True, hide_index=True)

st.divider()

# --- Row 1: Category Breakdown & Daily/Monthly Trend ---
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
    fig_cat.update_layout(showlegend=False, height=360, margin=dict(l=10, r=10, t=20, b=10))
    st.plotly_chart(fig_cat, use_container_width=True)

with right_col:
    st.subheader("Daily Spending Trend")
    daily_sum = debit_df.groupby("txn_date")["amount"].sum().reset_index()
    fig_daily = px.bar(
        daily_sum,
        x="txn_date",
        y="amount",
        labels={"txn_date": "Date", "amount": "Spent (₹)"},
        color_discrete_sequence=["#008080"],
    )
    fig_daily.update_layout(height=360, margin=dict(l=10, r=10, t=20, b=10))
    st.plotly_chart(fig_daily, use_container_width=True)

# --- Row 2: Anomaly Scatter Plot ---
st.subheader("🚨 Unusual Expense Alerts")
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
fig_anom.update_layout(height=360, margin=dict(l=10, r=10, t=20, b=10))
st.plotly_chart(fig_anom, use_container_width=True)

# --- Row 3: Prophet Forecast (when using MySQL historical DB) ---
if not forecast_df.empty:
    st.subheader("📈 30-Day Spending Forecast (Prophet)")
    next_30_total = forecast_df.tail(30)["yhat"].sum()
    st.info(f"Projected total spend over the next 30 days: **₹{next_30_total:,.2f}**")
    fig_fc = go.Figure()
    fig_fc.add_trace(go.Scatter(x=forecast_df["ds"], y=forecast_df["yhat"], mode="lines", name="Predicted", line=dict(color="#10b981", width=2.5)))
    fig_fc.add_trace(go.Scatter(
        x=pd.concat([forecast_df["ds"], forecast_df["ds"][::-1]]),
        y=pd.concat([forecast_df["yhat_upper"], forecast_df["yhat_lower"][::-1]]),
        fill="toself",
        fillcolor="rgba(16, 185, 129, 0.15)",
        line=dict(color="rgba(255,255,255,0)"),
        name="Uncertainty Band",
    ))
    fig_fc.update_layout(xaxis_title="Date", yaxis_title="Daily Spend (₹)", height=360, margin=dict(l=10, r=10, t=20, b=10))
    st.plotly_chart(fig_fc, use_container_width=True)

# --- Expandable Raw Transactions ---
with st.expander("View All Filtered Transactions"):
    st.dataframe(
        filtered_df[["txn_date", "raw_description", "category_name", "amount", "txn_type", "payment_mode", "is_anomaly"]],
        use_container_width=True,
        hide_index=True,
    )

# --- Day 9: One-Click Report Exports ---
st.divider()
st.subheader("⬇️ Download Reports")
d_col1, d_col2, d_col3 = st.columns(3)

with d_col1:
    clean_csv = filtered_df.to_csv(index=False).encode("utf-8")
    st.download_button(
        label="📄 Export Clean Transactions (CSV)",
        data=clean_csv,
        file_name="clean_transactions_report.csv",
        mime="text/csv",
        use_container_width=True,
    )

with d_col2:
    if not splits_df.empty:
        splits_csv = splits_df.to_csv(index=False).encode("utf-8")
        st.download_button(
            label="🤝 Export Friend Splits (CSV)",
            data=splits_csv,
            file_name="friend_splits_report.csv",
            mime="text/csv",
            use_container_width=True,
        )
    else:
        st.button("🤝 No Friend Splits to Export", disabled=True, use_container_width=True)

with d_col3:
    if not alerts_df.empty:
        alerts_csv = alerts_df.to_csv(index=False).encode("utf-8")
        st.download_button(
            label="🚨 Export Anomaly Alerts (CSV)",
            data=alerts_csv,
            file_name="anomaly_alerts_report.csv",
            mime="text/csv",
            use_container_width=True,
        )
    else:
        st.button("🚨 No Anomalies to Export", disabled=True, use_container_width=True)