import os
import pandas as pd
from dotenv import load_dotenv
from sqlalchemy import create_engine, text
from urllib.parse import quote_plus

load_dotenv()


def get_db_engine():
    """Connects to your local MySQL database using .env credentials."""
    user = os.getenv("DB_USER", "root")
    password = quote_plus(os.getenv("DB_PASSWORD", ""))
    host = os.getenv("DB_HOST", "localhost")
    port = os.getenv("DB_PORT", "3306")
    db_name = os.getenv("DB_NAME", "finance_tracker")
    return create_engine(f"mysql+mysqlconnector://{user}:{password}@{host}:{port}/{db_name}")


# Rule-based keyword mapping: Category Name -> list of keywords to look for
CATEGORY_RULES = {
    "Food & Dining": [
        "swiggy", "zomato", "chai", "domino", "pizza", "canteen",
        "kfc", "burger", "cafe", "restaurant", "lounge", "food", "party", "bulk"
    ],
    "Travel & Commute": [
        "uber", "rapido", "ola", "irctc", "rail", "petrol",
        "fuel", "makemytrip", "flight", "bus", "auto", "cab", "metro"
    ],
    "Groceries": [
        "blinkit", "zepto", "reliance smart", "kirana", "grocery",
        "groceries", "bigbasket", "dmart", "supermarket", "vegetables"
    ],
    "Bills & Recharge": [
        "jio", "airtel", "recharge", "broadband", "electricity",
        "tpcodl", "bill", "wifi", "postpaid", "water"
    ],
    "Entertainment & Subscriptions": [
        "netflix", "spotify", "bookmyshow", "movie", "youtube",
        "prime", "hotstar", "subscription", "autopay"
    ],
    "Shopping": [
        "amazon", "flipkart", "myntra", "zara", "ajio",
        "meesho", "mall", "electronics", "gadget", "store"
    ],
    "Education & Stationery": [
        "xerox", "print", "coursera", "book", "udemy",
        "college", "tuition", "stationery", "exam", "course"
    ],
    "Income & Transfers": [
        "allowance", "scholarship", "split", "salary", "refund", "credit"
    ],
}


def predict_category(raw_desc: str, merchant_clean: str, txn_type: str) -> str:
    """Assigns a category by checking both merchant name and raw description."""
    # Any CREDIT transaction defaults to Income & Transfers
    if str(txn_type).upper() == "CREDIT":
        return "Income & Transfers"

    combined_text = f"{merchant_clean or ''} {raw_desc or ''}".lower()

    for category_name, keywords in CATEGORY_RULES.items():
        if category_name == "Income & Transfers":
            continue
        for kw in keywords:
            if kw in combined_text:
                return category_name

    return "Uncategorized"


def run_categorizer():
    engine = get_db_engine()

    print("1. Loading categories lookup table from MySQL...")
    categories_df = pd.read_sql("SELECT category_id, category_name FROM categories;", engine)
    # Build dictionary: {"Food & Dining": 1, "Travel & Commute": 2, ...}
    cat_map = dict(zip(categories_df["category_name"], categories_df["category_id"]))

    print("2. Reading transactions from MySQL...")
    txns_df = pd.read_sql(
        "SELECT transaction_id, raw_description, merchant_clean, txn_type FROM transactions;",
        engine,
    )
    print(f"   Found {len(txns_df)} transactions to categorize.")

    print("3. Assigning categories...")
    txns_df["predicted_category"] = txns_df.apply(
        lambda row: predict_category(
            row["raw_description"], row["merchant_clean"], row["txn_type"]
        ),
        axis=1,
    )
    txns_df["category_id"] = txns_df["predicted_category"].map(cat_map)

    # Print summary breakdown
    print("\nCategory Breakdown:")
    print(txns_df["predicted_category"].value_counts().to_string())

    print("\n4. Updating 'category_id' inside MySQL 'transactions' table...")
    update_sql = text(
        "UPDATE transactions SET category_id = :cat_id WHERE transaction_id = :txn_id"
    )

    with engine.begin() as conn:
        for _, row in txns_df.iterrows():
            conn.execute(
                update_sql,
                {
                    "cat_id": int(row["category_id"]),
                    "txn_id": int(row["transaction_id"]),
                },
            )

    print("   SUCCESS! All transactions are now categorized in MySQL.")


if __name__ == "__main__":
    run_categorizer()