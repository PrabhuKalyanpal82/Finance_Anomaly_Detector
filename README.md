# 💸 Personal Finance & Expense Anomaly Detector

An end-to-end Data Science & Analytics pipeline that ingests messy UPI/bank CSV exports, cleans and stores them in **MySQL**, auto-categorizes merchants, detects unusual spending spikes using **Isolation Forest**, forecasts 30-day expenses with **Prophet**, and displays everything in an interactive **Streamlit** dashboard.

## 🏗️ Architecture & Workflow
1. **Synthetic Messy Data (`src/generate_data.py`)** – Generates 180 days of realistic Indian UPI/bank transactions with mixed date formats, whitespace, missing timestamps, duplicates, and injected spending spikes.
2. **ETL Pipeline (`src/etl_pipeline.py`)** – Cleans raw CSVs using Pandas, deduplicates rows, extracts readable merchant names via regex/keyword mapping, and loads clean records into a normalized **MySQL** database (`finance_tracker`).
3. **Auto-Categorization (`src/categorizer.py`)** – Tags transactions across 8+ categories (`Food & Dining`, `Travel & Commute`, `Groceries`, etc.) using rule-based keyword matching and updates MySQL foreign keys.
4. **Machine Learning (`src/ml_models.py`)**
   - **Anomaly Detection:** `IsolationForest` (Scikit-Learn) scores debit transactions using amount, category-relative spend ratio, and transaction hour, writing plain-English alerts to `anomaly_alerts`.
   - **Forecasting:** `Prophet` predicts daily spending for the next 30 days with uncertainty bands.
5. **Interactive Dashboard (`app/dashboard.py`)** – Built with **Streamlit** and **Plotly** featuring KPI cards, category/date filters, monthly trends, an anomaly scatter plot, and a 30-day spend forecast.

## 🛠️ Tech Stack
- **Language:** Python 3.12
- **Data & ETL:** Pandas, NumPy, SQLAlchemy, Regex
- **Database:** MySQL (`finance_tracker` — 3 normalized tables with PK/FK constraints)
- **Machine Learning:** Scikit-Learn (`IsolationForest`), Prophet
- **Visualization & App:** Streamlit, Plotly

## 🚀 How to Run Locally

1. **Clone the repository**
   ```bash
   git clone [https://github.com/](https://github.com/)<your-username>/finance-anomaly-detector.git
   cd finance-anomaly-detector

1. Create and activate a virtual environment
python -m venv venv
.\venv\Scripts\activate   # On Windows

2. Install dependencies
pip install -r requirements.txt

Set up MySQL & .env

Run sql/schema.sql in MySQL Workbench to create the finance_tracker database and tables.

Create a .env file in the root directory:
DB_USER=root
DB_PASSWORD=your_mysql_password
DB_HOST=localhost
DB_PORT=3306
DB_NAME=finance_tracker

Run the Pipeline
python src/generate_data.py
python src/etl_pipeline.py
python src/categorizer.py
python src/ml_models.py
streamlit run app/dashboard.py

## 📸 Dashboard Preview

### Overview & Category Breakdown
![Dashboard Overview](assets/dashboard_overview.png)

### Anomaly Detection & 30-Day Forecast
![Anomaly and Forecast](assets/anomaly_forecast.png)

### Normal Unusual Expences
![Anomaly and Forecast](assets/unusual_expences.png)