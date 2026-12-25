import os
import warnings
import pandas as pd
import numpy as np
from dotenv import load_dotenv
from sqlalchemy import create_engine, text
from urllib.parse import quote_plus
from sklearn.ensemble import IsolationForest
from prophet import Prophet

# Silence minor Prophet/cmdstanpy console noise
warnings.filterwarnings("ignore")
load_dotenv()

FORECAST_OUTPUT = os.path.join("data", "processed", "spend_forecast.csv")


def get_db_engine():
    """Creates a SQLAlchemy connection to your local MySQL database."""
    user = os.getenv("DB_USER", "root")
    password = quote_plus(os.getenv("DB_PASSWORD", ""))
    host = os.getenv("DB_HOST", "localhost")
    port = os.getenv("DB_PORT", "3306")
    db_name = os.getenv("DB_NAME", "finance_tracker")
    return create_engine(f"mysql+mysqlconnector://{user}:{password}@{host}:{port}/{db_name}")


def detect_anomalies(df: pd.DataFrame, engine) -> pd.DataFrame:
    """
    Uses Isolation Forest to detect unusual DEBIT transactions.
    Updates 'is_anomaly' & 'anomaly_score' in MySQL 'transactions'
    and inserts readable reasons into 'anomaly_alerts'.
    """
    print("1. Running Isolation Forest Anomaly Detection...")

    # Work only on DEBIT (expense) transactions
    debit_df = df[df["txn_type"] == "DEBIT"].copy()

    # Feature Engineering: convert time to hour (0-23) and calculate z-score per category
    debit_df["hour"] = pd.to_datetime(
        debit_df["txn_time"].astype(str), errors="coerce"
    ).dt.hour.fillna(12)

    cat_stats = debit_df.groupby("category_name")["amount"].agg(["mean", "std"]).reset_index()
    cat_stats["std"] = cat_stats["std"].fillna(1.0).replace(0, 1.0)
    debit_df = debit_df.merge(cat_stats, on="category_name", how="left")
    debit_df["amount_ratio"] = debit_df["amount"] / debit_df["mean"].replace(0, 1.0)

    # Features fed into Isolation Forest
    features = debit_df[["amount", "amount_ratio", "hour"]]

    # contamination=0.02 flags roughly the top ~2% most unusual transactions
    model = IsolationForest(
        n_estimators=200,
        contamination=0.02,
        random_state=42,
    )
    debit_df["pred"] = model.fit_predict(features)       # -1 = anomaly, 1 = normal
    debit_df["anomaly_score"] = model.decision_function(features)  # lower = more unusual
    debit_df["is_anomaly"] = debit_df["pred"] == -1

    anomalies = debit_df[debit_df["is_anomaly"]].sort_values("amount", ascending=False)
    print(f"   Flagged {len(anomalies)} anomalous transactions out of {len(debit_df)} expenses.")

    # Save results back to MySQL
    with engine.begin() as conn:
        # Reset previous anomaly flags so re-running is clean
        conn.execute(text("UPDATE transactions SET is_anomaly = FALSE, anomaly_score = NULL;"))
        conn.execute(text("DELETE FROM anomaly_alerts;"))

        update_txn_sql = text(
            "UPDATE transactions "
            "SET is_anomaly = :is_anom, anomaly_score = :score "
            "WHERE transaction_id = :txn_id"
        )
        insert_alert_sql = text(
            "INSERT INTO anomaly_alerts (transaction_id, alert_reason) "
            "VALUES (:txn_id, :reason)"
        )

        for _, row in debit_df.iterrows():
            conn.execute(
                update_txn_sql,
                {
                    "is_anom": bool(row["is_anomaly"]),
                    "score": float(row["anomaly_score"]),
                    "txn_id": int(row["transaction_id"]),
                },
            )

            if row["is_anomaly"]:
                ratio = round(row["amount_ratio"], 1)
                reason = (
                    f"₹{row['amount']:.2f} at {row['merchant_clean']} is {ratio}x higher "
                    f"than your usual {row['category_name']} average (₹{row['mean']:.0f})."
                )
                conn.execute(
                    insert_alert_sql,
                    {"txn_id": int(row["transaction_id"]), "reason": reason},
                )

    print("\nTop Detected Anomalies:")
    for _, row in anomalies.head(10).iterrows():
        print(
            f"   - [{row['txn_date']}] ₹{row['amount']:.2f} | "
            f"{row['merchant_clean']} ({row['category_name']}) | {row['amount_ratio']:.1f}x avg"
        )

    return anomalies


def forecast_spending(df: pd.DataFrame, days_ahead: int = 30):
    """
    Uses Prophet to forecast daily spending for the next 30 days.
    Saves the forecast CSV to data/processed/spend_forecast.csv.
    """
    print(f"\n2. Running Prophet Time-Series Forecast ({days_ahead} days ahead)...")

    debit_df = df[df["txn_type"] == "DEBIT"].copy()
    debit_df["txn_date"] = pd.to_datetime(debit_df["txn_date"])

    # Prophet requires exact column names: 'ds' (date) and 'y' (value)
    daily_spend = (
        debit_df.groupby("txn_date")["amount"]
        .sum()
        .reset_index()
        .rename(columns={"txn_date": "ds", "amount": "y"})
    )

    model = Prophet(
        daily_seasonality=False,
        weekly_seasonality=True,
        yearly_seasonality=False,
        changepoint_prior_scale=0.05,
    )
    model.fit(daily_spend)

    future = model.make_future_dataframe(periods=days_ahead)
    forecast = model.predict(future)

    # Keep only realistic positive spending predictions
    forecast["yhat"] = forecast["yhat"].clip(lower=0)
    forecast["yhat_lower"] = forecast["yhat_lower"].clip(lower=0)
    forecast["yhat_upper"] = forecast["yhat_upper"].clip(lower=0)

    os.makedirs(os.path.dirname(FORECAST_OUTPUT), exist_ok=True)
    forecast[["ds", "yhat", "yhat_lower", "yhat_upper"]].to_csv(FORECAST_OUTPUT, index=False)

    next_30 = forecast.tail(days_ahead)["yhat"].sum()
    print(f"   SUCCESS! Forecast saved to {FORECAST_OUTPUT}")
    print(f"   Projected total spend for the next {days_ahead} days: ₹{next_30:,.2f}")


def run_ml_pipeline():
    engine = get_db_engine()

    query = """
    SELECT 
        t.transaction_id,
        t.txn_date,
        t.txn_time,
        t.merchant_clean,
        t.amount,
        t.txn_type,
        c.category_name
    FROM transactions t
    JOIN categories c ON t.category_id = c.category_id;
    """
    df = pd.read_sql(query, engine)

    detect_anomalies(df, engine)
    forecast_spending(df, days_ahead=30)
    print("\nML Pipeline complete!")


if __name__ == "__main__":
    run_ml_pipeline()