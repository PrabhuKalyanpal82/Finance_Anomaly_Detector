import os
import random
from datetime import datetime, timedelta
import pandas as pd
import numpy as np

# Set seed so you get reproducible results every time you run it
random.seed(42)
np.random.seed(42)

# Output path (matches our Day 1 folder structure)
OUTPUT_DIR = os.path.join("data", "raw")
OUTPUT_FILE = os.path.join(OUTPUT_DIR, "raw_upi_transactions.csv")

# Realistic Indian merchant templates (messy raw UPI/bank strings)
MERCHANTS = {
    "Food & Dining": [
        ("UPI/DR/{ref}/SWIGGY@OKICICI/Food", (120, 480)),
        ("UPI/DR/{ref}/ZOMATO MEDIA PVT LTD/Order", (140, 520)),
        ("UPI/DR/{ref}/chai.point@ybl/Tea", (25, 110)),
        ("UPI/DR/{ref}/DOMINOS PIZZA/UPI", (250, 650)),
        ("POS/CARD/{ref}/CANTEEN HOSTEL MESS", (50, 180)),
        ("UPI/DR/{ref}/kfc.india@okaxis/Meal", (220, 580)),
    ],
    "Travel & Commute": [
        ("UPI/DR/{ref}/UBER INDIA SYSTEMS/Ride", (60, 290)),
        ("UPI/DR/{ref}/RAPIDO BIKE TAXI@paytm", (35, 140)),
        ("UPI/DR/{ref}/OLA CABS/TRIP", (75, 320)),
        ("UPI/DR/{ref}/IRCTC UTS TICKET/RAIL", (45, 450)),
        ("UPI/DR/{ref}/HP PETROL PUMP/FUEL", (200, 600)),
    ],
    "Groceries": [
        ("UPI/DR/{ref}/BLINKIT@OKHDFCBANK/Groceries", (150, 650)),
        ("UPI/DR/{ref}/ZEPTO MARKETPLACE/UPI", (120, 500)),
        ("UPI/DR/{ref}/RELIANCE SMART BAZAAR", (200, 950)),
        ("UPI/DR/{ref}/LOCAL KIRANA STORE@ybl", (40, 300)),
    ],
    "Bills & Recharge": [
        ("UPI/DR/{ref}/JIO PREPAID RECHARGE", (199, 349)),
        ("UPI/DR/{ref}/AIRTEL BROADBAND/BILL", (499, 799)),
        ("UPI/DR/{ref}/ELECTRICITY BILL TPCODL", (300, 1200)),
    ],
    "Entertainment & Subscriptions": [
        ("UPI/DR/{ref}/NETFLIX INDIA/AUTOPAY", (199, 499)),
        ("UPI/DR/{ref}/SPOTIFY INDIA@okicici", (59, 119)),
        ("UPI/DR/{ref}/BOOKMYSHOW/MOVIE TICKET", (220, 550)),
        ("UPI/DR/{ref}/YOUTUBE PREMIUM/SUB", (149, 189)),
    ],
    "Shopping": [
        ("UPI/DR/{ref}/AMAZON PAY INDIA/Order", (250, 1800)),
        ("UPI/DR/{ref}/FLIPKART PAYMENTS/UPI", (300, 1600)),
        ("UPI/DR/{ref}/MYNTRA DESIGNS PVT LTD", (450, 2200)),
    ],
    "Education & Stationery": [
        ("UPI/DR/{ref}/XEROX PRINT SHOP@ybl", (20, 150)),
        ("UPI/DR/{ref}/COURSERA INC/COURSE", (500, 1500)),
        ("UPI/DR/{ref}/LOCAL BOOK STORE/UPI", (180, 750)),
    ],
}

INCOME_SOURCES = [
    ("NEFT/CR/{ref}/MONTHLY ALLOWANCE FROM HOME", (8000, 12000)),
    ("UPI/CR/{ref}/SCHOLARSHIP CREDIT GOVT", (2500, 5000)),
    ("UPI/CR/{ref}/FRIEND SPLIT SETTLEMENT", (150, 800)),
]

PAYMENT_MODES = ["UPI", "UPI", "UPI", "UPI", "CARD", "NEFT"]  # Weighted toward UPI

# Deliberate anomalies (large or unusual spending spikes for ML testing)
ANOMALIES = [
    ("UPI/DR/{ref}/AMAZON PAY INDIA/Electronics", 8999.00, "UPI"),
    ("UPI/DR/{ref}/SWIGGY@OKICICI/LateNightParty", 3450.00, "UPI"),
    ("POS/CARD/{ref}/ZARA STORE MALL", 5200.00, "CARD"),
    ("UPI/DR/{ref}/MAKEMYTRIP FLIGHT BOOKING", 6800.00, "UPI"),
    ("UPI/DR/{ref}/UNKNOWN MERCHANT 9921@ybl", 4100.00, "UPI"),
    ("UPI/DR/{ref}/FLIPKART PAYMENTS/Gadget", 7499.00, "UPI"),
    ("UPI/DR/{ref}/ZOMATO MEDIA PVT LTD/Bulk", 2850.00, "UPI"),
    ("UPI/DR/{ref}/CLUB CAFE LOUNGE@okaxis", 3900.00, "UPI"),
]


def random_ref():
    return str(random.randint(100000000000, 999999999999))


def format_messy_date(dt: datetime) -> str:
    """Randomly mixes date formats just like real messy bank CSV exports."""
    formats = ["%Y-%m-%d", "%d/%m/%Y", "%d-%m-%Y"]
    return dt.strftime(random.choice(formats))


def generate_transactions(days: int = 180) -> pd.DataFrame:
    end_date = datetime.today()
    start_date = end_date - timedelta(days=days)
    rows = []

    current_date = start_date
    while current_date <= end_date:
        # 1. Monthly allowance on the 1st of every month
        if current_date.day == 1:
            desc_template, (low, high) = INCOME_SOURCES[0]
            rows.append({
                "txn_date": format_messy_date(current_date),
                "txn_time": f"{random.randint(8, 12):02d}:{random.randint(0, 59):02d}:00",
                "raw_description": desc_template.format(ref=random_ref()),
                "amount": round(random.uniform(low, high), 2),
                "txn_type": "CREDIT",
                "payment_mode": "NEFT",
            })

        # 2. Daily expenses (2 to 6 transactions per day)
        num_txns = random.randint(2, 6)
        for _ in range(num_txns):
            category = random.choice(list(MERCHANTS.keys()))
            desc_template, (low, high) = random.choice(MERCHANTS[category])
            raw_desc = desc_template.format(ref=random_ref())

            # Randomly add messy leading/trailing spaces
            if random.random() < 0.25:
                raw_desc = f"  {raw_desc}  "

            # Randomly leave some times missing (blank/NaN)
            txn_time = (
                None
                if random.random() < 0.1
                else f"{random.randint(7, 23):02d}:{random.randint(0, 59):02d}:00"
            )

            mode = "CARD" if "POS/CARD" in raw_desc else random.choice(PAYMENT_MODES[:4])

            rows.append({
                "txn_date": format_messy_date(current_date),
                "txn_time": txn_time,
                "raw_description": raw_desc,
                "amount": round(random.uniform(low, high), 2),
                "txn_type": "DEBIT",
                "payment_mode": mode,
            })

        # 3. Occasional friend split or credit
        if random.random() < 0.08:
            desc_template, (low, high) = random.choice(INCOME_SOURCES[1:])
            rows.append({
                "txn_date": format_messy_date(current_date),
                "txn_time": f"{random.randint(10, 22):02d}:{random.randint(0, 59):02d}:00",
                "raw_description": desc_template.format(ref=random_ref()),
                "amount": round(random.uniform(low, high), 2),
                "txn_type": "CREDIT",
                "payment_mode": "UPI",
            })

        current_date += timedelta(days=1)

    # 4. Inject deliberate anomalies on random dates
    for desc_template, amount, mode in ANOMALIES:
        rand_days = random.randint(5, days - 1)
        anom_date = start_date + timedelta(days=rand_days)
        rows.append({
            "txn_date": format_messy_date(anom_date),
            "txn_time": f"{random.randint(22, 23):02d}:{random.randint(10, 59):02d}:00",
            "raw_description": desc_template.format(ref=random_ref()),
            "amount": amount,
            "txn_type": "DEBIT",
            "payment_mode": mode,
        })

    df = pd.DataFrame(rows)

    # 5. Inject ~15 duplicate rows to test deduplication in Day 3 ETL
    duplicates = df.sample(n=15, random_state=42)
    df = pd.concat([df, duplicates], ignore_index=True)

    # Shuffle rows so dates aren't perfectly sorted
    df = df.sample(frac=1, random_state=42).reset_index(drop=True)
    return df


if __name__ == "__main__":
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    df = generate_transactions(days=180)
    df.to_csv(OUTPUT_FILE, index=False)
    print(f"Successfully generated {len(df)} messy transactions!")
    print(f"Saved to: {OUTPUT_FILE}")
    print("\nSample rows:")
    print(df.head(5))