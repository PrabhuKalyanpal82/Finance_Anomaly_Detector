import os
import re
import pandas as pd
from dotenv import load_dotenv
from sqlalchemy import create_engine, text
from urllib.parse import quote_plus

# Load hidden credentials from .env file
load_dotenv()

RAW_FILE = os.path.join("data", "raw", "raw_upi_transactions.csv")
PROCESSED_FILE = os.path.join("data", "processed", "clean_upi_transactions.csv")


def get_db_engine():
    """Creates a safe SQLAlchemy connection to your local MySQL database."""
    user = os.getenv("DB_USER", "root")
    password = quote_plus(os.getenv("DB_PASSWORD", ""))  # Handles special chars like @, #, !
    host = os.getenv("DB_HOST", "localhost")
    port = os.getenv("DB_PORT", "3306")
    db_name = os.getenv("DB_NAME", "finance_tracker")

    connection_url = f"mysql+mysqlconnector://{user}:{password}@{host}:{port}/{db_name}"
    return create_engine(connection_url)


def clean_merchant_name(raw_desc: str) -> str:
    """Extracts a clean, readable merchant name from messy UPI/bank strings."""
    if not isinstance(raw_desc, str):
        return "Unknown"

    text_clean = raw_desc.strip().upper()

    # Known brand keywords to map cleanly
    keyword_map = {
        "SWIGGY": "Swiggy",
        "ZOMATO": "Zomato",
        "CHAI.POINT": "Chai Point",
        "DOMINOS": "Domino's Pizza",
        "CANTEEN": "Hostel Canteen",
        "KFC": "KFC",
        "UBER": "Uber",
        "RAPIDO": "Rapido",
        "OLA": "Ola Cabs",
        "IRCTC": "IRCTC",
        "PETROL": "HP Petrol Pump",
        "BLINKIT": "Blinkit",
        "ZEPTO": "Zepto",
        "RELIANCE SMART": "Reliance Smart",
        "KIRANA": "Local Kirana Store",
        "JIO": "Jio Recharge",
        "AIRTEL": "Airtel Broadband",
        "ELECTRICITY": "TPCODL Electricity",
        "NETFLIX": "Netflix",
        "SPOTIFY": "Spotify",
        "BOOKMYSHOW": "BookMyShow",
        "YOUTUBE": "YouTube Premium",
        "AMAZON": "Amazon",
        "FLIPKART": "Flipkart",
        "MYNTRA": "Myntra",
        "XEROX": "Xerox Print Shop",
        "COURSERA": "Coursera",
        "BOOK STORE": "Local Book Store",
        "ALLOWANCE": "Monthly Allowance",
        "SCHOLARSHIP": "Govt Scholarship",
        "SPLIT": "Friend Split Settlement",
        "ZARA": "Zara",
        "MAKEMYTRIP": "MakeMyTrip",
        "CLUB CAFE": "Club Cafe Lounge",
    }

    for keyword, clean_name in keyword_map.items():
        if keyword in text_clean:
            return clean_name

    # Fallback regex: grab the merchant part after UPI/DR/<ref>/ if unknown
    parts = text_clean.split("/")
    if len(parts) >= 4:
        return parts[3].split("@")[0].title()

    return re.sub(r"\s+", " ", text_clean).title()


def run_etl():
    # --- 1. EXTRACT ---
    print("1. Extracting raw data...")
    df = pd.read_csv(RAW_FILE)
    initial_count = len(df)
    print(f"   Loaded {initial_count} raw rows.")

    # --- 2. TRANSFORM (Clean & Standardize) ---
    print("2. Transforming and cleaning data...")

    # Remove extra spaces around raw_description
    df["raw_description"] = df["raw_description"].astype(str).str.strip()

    # Drop exact duplicate rows
    df = df.drop_duplicates().reset_index(drop=True)
    print(f"   Removed {initial_count - len(df)} duplicate rows.")

    # Fix mixed date formats (YYYY-MM-DD, DD/MM/YYYY, DD-MM-YYYY) -> standard YYYY-MM-DD
    df["txn_date"] = pd.to_datetime(df["txn_date"], dayfirst=True, format="mixed").dt.date

    # Fill missing transaction times with a default placeholder or NULL-safe value
    df["txn_time"] = df["txn_time"].fillna("00:00:00")

    # Ensure amount is numeric and positive
    df["amount"] = pd.to_numeric(df["amount"], errors="coerce").abs()
    df = df.dropna(subset=["amount", "txn_date"])

    # Clean payment mode & transaction type
    df["txn_type"] = df["txn_type"].str.strip().str.upper()
    df["payment_mode"] = df["payment_mode"].str.strip().str.upper()

    # Extract clean merchant name
    df["merchant_clean"] = df["raw_description"].apply(clean_merchant_name)

    # Sort chronologically (oldest to newest)
    df = df.sort_values(by=["txn_date", "txn_time"]).reset_index(drop=True)

    # Save a clean CSV backup
    os.makedirs(os.path.dirname(PROCESSED_FILE), exist_ok=True)
    df.to_csv(PROCESSED_FILE, index=False)
    print(f"   Saved clean CSV backup to {PROCESSED_FILE} ({len(df)} rows).")

    # --- 3. LOAD (Push into MySQL) ---
    print("3. Loading clean data into MySQL...")
    engine = get_db_engine()

    # Select only columns that match our MySQL 'transactions' table
    db_df = df[[
        "txn_date",
        "txn_time",
        "raw_description",
        "merchant_clean",
        "amount",
        "txn_type",
        "payment_mode",
    ]]

    # Clear old test data before reloading so re-running ETL doesn't double-insert
    with engine.begin() as conn:
        conn.execute(text("DELETE FROM anomaly_alerts;"))
        conn.execute(text("DELETE FROM transactions;"))

    # Push DataFrame straight into MySQL
    db_df.to_sql("transactions", con=engine, if_exists="append", index=False)
    print(f"   SUCCESS! Loaded {len(db_df)} clean transactions into MySQL 'finance_tracker.transactions'.")


if __name__ == "__main__":
    run_etl()