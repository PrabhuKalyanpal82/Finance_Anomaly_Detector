CREATE DATABASE IF NOT EXISTS finance_tracker;
USE finance_tracker;

-- 2. Categories Table (Lookup table so category names stay consistent)
CREATE TABLE IF NOT EXISTS categories (
    category_id INT AUTO_INCREMENT PRIMARY KEY,
    category_name VARCHAR(50) NOT NULL UNIQUE,
    monthly_budget DECIMAL(10, 2) DEFAULT 0.00
);

-- 3. Transactions Table (Every single UPI, card, or cash expense/income)
CREATE TABLE IF NOT EXISTS transactions (
    transaction_id INT AUTO_INCREMENT PRIMARY KEY,
    txn_date DATE NOT NULL,
    txn_time TIME,
    raw_description VARCHAR(255) NOT NULL,   -- e.g., "UPI/DR/4283/SWIGGY@OKICICI"
    merchant_clean VARCHAR(100),             -- e.g., "Swiggy"
    amount DECIMAL(10, 2) NOT NULL,          -- Always positive value
    txn_type ENUM('DEBIT', 'CREDIT') NOT NULL,
    payment_mode VARCHAR(30) DEFAULT 'UPI',  -- e.g., UPI, CARD, CASH, NEFT
    category_id INT,
    is_anomaly BOOLEAN DEFAULT FALSE,        -- Flagged by Isolation Forest later
    anomaly_score FLOAT,                     -- How unusual the transaction is
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    FOREIGN KEY (category_id) REFERENCES categories(category_id)
);

-- 4. Anomaly Alerts Table (Logs why a transaction was flagged)
CREATE TABLE IF NOT EXISTS anomaly_alerts (
    alert_id INT AUTO_INCREMENT PRIMARY KEY,
    transaction_id INT NOT NULL,
    alert_reason VARCHAR(255) NOT NULL,      -- e.g., "3.5x higher than usual Food spend"
    reviewed BOOLEAN DEFAULT FALSE,
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    FOREIGN KEY (transaction_id) REFERENCES transactions(transaction_id) ON DELETE CASCADE
);

-- 5. Pre-fill starter categories so the database is ready immediately
INSERT IGNORE INTO categories (category_name, monthly_budget) VALUES
('Food & Dining', 4000.00),
('Travel & Commute', 1500.00),
('Groceries', 2500.00),
('Bills & Recharge', 1000.00),
('Entertainment & Subscriptions', 800.00),
('Shopping', 2000.00),
('Education & Stationery', 1500.00),
('Income & Transfers', 0.00),
('Uncategorized', 0.00);