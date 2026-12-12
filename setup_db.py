"""
setup_db.py
Creates a realistic multi-table SQLite database (sales_analytics.db)
for the AI Data Analyst project.

Tables: customers, products, orders, order_items
Run:    python setup_db.py   (safe to re-run, it rebuilds everything)
"""

import numpy as np
import pandas as pd
from sqlalchemy import create_engine, text

DB_URI = "sqlite:///sales_analytics.db"
SEED = 42
N_CUSTOMERS = 300
N_ORDERS = 4000

rng = np.random.default_rng(SEED)  # fixed seed = same data every run


# ---------- 1. Customers ----------
city_to_region = {
    "Mumbai": "West", "Pune": "West", "Ahmedabad": "West",
    "Delhi": "North", "Chandigarh": "North", "Jaipur": "North",
    "Bengaluru": "South", "Chennai": "South", "Hyderabad": "South",
    "Kolkata": "East", "Bhubaneswar": "East", "Guwahati": "East",
}
first_names = ["Aarav", "Vivaan", "Aditya", "Ishaan", "Rohan", "Kabir", "Arjun",
               "Ananya", "Diya", "Saanvi", "Priya", "Meera", "Kavya", "Neha", "Riya"]
last_names = ["Sharma", "Patil", "Iyer", "Reddy", "Das", "Singh", "Mehta",
              "Nair", "Gupta", "Joshi", "Khan", "Banerjee", "Kulkarni", "Verma"]

cities = rng.choice(list(city_to_region), size=N_CUSTOMERS)
signup_days = pd.date_range("2024-01-01", "2024-12-31")

customers = pd.DataFrame({
    "customer_id": np.arange(1, N_CUSTOMERS + 1),
    "customer_name": [
        f"{rng.choice(first_names)} {rng.choice(last_names)}" for _ in range(N_CUSTOMERS)
    ],
    "city": cities,
    "region": [city_to_region[c] for c in cities],
    "segment": rng.choice(
        ["Consumer", "Small Business", "Enterprise"], size=N_CUSTOMERS, p=[0.6, 0.3, 0.1]
    ),
    "signup_date": pd.to_datetime(rng.choice(signup_days, size=N_CUSTOMERS)).strftime("%Y-%m-%d"),
})


# ---------- 2. Products ----------
product_rows = [
    ("UltraBook 14", "Laptops", 64999, 52000),
    ("UltraBook 15 Pro", "Laptops", 89999, 71000),
    ("Student Laptop SE", "Laptops", 38999, 31000),
    ("Gaming Laptop X", "Laptops", 119999, 98000),
    ("NoiseCancel Headphones", "Audio", 14999, 8500),
    ("Studio Earbuds", "Audio", 6999, 3600),
    ("Bluetooth Speaker Mini", "Audio", 3499, 1900),
    ("Soundbar 2.1", "Audio", 12999, 8000),
    ("Wireless Mouse", "Accessories", 1299, 550),
    ("Mechanical Keyboard", "Accessories", 4499, 2400),
    ("USB-C Hub 7-in-1", "Accessories", 2799, 1300),
    ("Laptop Backpack", "Accessories", 1999, 900),
    ("Webcam HD", "Accessories", 3299, 1700),
    ("27in Monitor", "Accessories", 18999, 14000),
    ("Smart Bulb Pack", "Smart Home", 1799, 900),
    ("Smart Plug", "Smart Home", 999, 450),
    ("Security Camera", "Smart Home", 3999, 2200),
    ("Video Doorbell", "Smart Home", 7999, 4800),
    ("Smart Thermostat", "Smart Home", 9999, 6200),
    ("Mesh Wi-Fi Router", "Smart Home", 11999, 7500),
]
products = pd.DataFrame(
    product_rows, columns=["product_name", "category", "unit_price", "cost_price"]
)
products.insert(0, "product_id", np.arange(1, len(products) + 1))


# ---------- 3. Orders ----------
# More orders in Oct-Nov (festive season) so trend questions are interesting
all_days = pd.date_range("2025-01-01", "2026-11-30")
weights = np.where(all_days.month.isin([10, 11]), 1.6, 1.0)
weights = weights / weights.sum()
order_dates = np.sort(rng.choice(all_days, size=N_ORDERS, p=weights))

orders = pd.DataFrame({
    "order_id": np.arange(1, N_ORDERS + 1),
    "customer_id": rng.choice(customers["customer_id"], size=N_ORDERS),
    "order_date": pd.to_datetime(order_dates).strftime("%Y-%m-%d"),
    "status": rng.choice(
        ["Delivered", "Cancelled", "Returned"], size=N_ORDERS, p=[0.88, 0.07, 0.05]
    ),
})


# ---------- 4. Order items ----------
items_per_order = rng.integers(1, 5, size=N_ORDERS)  # 1 to 4 items each
items = pd.DataFrame({"order_id": np.repeat(orders["order_id"], items_per_order)})
items["product_id"] = rng.choice(products["product_id"], size=len(items))
items["quantity"] = rng.choice([1, 2, 3], size=len(items), p=[0.7, 0.2, 0.1])
items["discount_pct"] = rng.choice([0, 5, 10, 15], size=len(items), p=[0.6, 0.2, 0.15, 0.05])
items = items.merge(products[["product_id", "unit_price"]], on="product_id", how="left")
items.insert(0, "order_item_id", np.arange(1, len(items) + 1))


# ---------- 5. Create tables and load data ----------
engine = create_engine(DB_URI)

ddl = [
    "DROP TABLE IF EXISTS order_items;",
    "DROP TABLE IF EXISTS orders;",
    "DROP TABLE IF EXISTS products;",
    "DROP TABLE IF EXISTS customers;",
    """
    CREATE TABLE customers (
        customer_id   INTEGER PRIMARY KEY,
        customer_name TEXT NOT NULL,
        city          TEXT NOT NULL,
        region        TEXT NOT NULL,
        segment       TEXT NOT NULL,
        signup_date   DATE NOT NULL
    );
    """,
    """
    CREATE TABLE products (
        product_id   INTEGER PRIMARY KEY,
        product_name TEXT NOT NULL,
        category     TEXT NOT NULL,
        unit_price   REAL NOT NULL,
        cost_price   REAL NOT NULL
    );
    """,
    """
    CREATE TABLE orders (
        order_id    INTEGER PRIMARY KEY,
        customer_id INTEGER NOT NULL REFERENCES customers(customer_id),
        order_date  DATE NOT NULL,
        status      TEXT NOT NULL
    );
    """,
    """
    CREATE TABLE order_items (
        order_item_id INTEGER PRIMARY KEY,
        order_id      INTEGER NOT NULL REFERENCES orders(order_id),
        product_id    INTEGER NOT NULL REFERENCES products(product_id),
        quantity      INTEGER NOT NULL,
        discount_pct  INTEGER NOT NULL,
        unit_price    REAL NOT NULL
    );
    """,
    "CREATE INDEX idx_orders_customer ON orders(customer_id);",
    "CREATE INDEX idx_orders_date ON orders(order_date);",
    "CREATE INDEX idx_items_order ON order_items(order_id);",
    "CREATE INDEX idx_items_product ON order_items(product_id);",
]

with engine.begin() as conn:
    for stmt in ddl:
        conn.execute(text(stmt))
    customers.to_sql("customers", conn, if_exists="append", index=False)
    products.to_sql("products", conn, if_exists="append", index=False)
    orders.to_sql("orders", conn, if_exists="append", index=False)
    items.to_sql("order_items", conn, if_exists="append", index=False)


# ---------- 6. Sanity check ----------
with engine.connect() as conn:
    for table in ["customers", "products", "orders", "order_items"]:
        count = conn.execute(text(f"SELECT COUNT(*) FROM {table}")).scalar()
        print(f"{table:<12} {count:>6} rows")

    top = conn.execute(text("""
        SELECT p.category,
               ROUND(SUM(oi.quantity * oi.unit_price * (1 - oi.discount_pct / 100.0)), 0) AS revenue
        FROM order_items oi
        JOIN orders o   ON o.order_id = oi.order_id
        JOIN products p ON p.product_id = oi.product_id
        WHERE o.status = 'Delivered'
        GROUP BY p.category
        ORDER BY revenue DESC
    """)).fetchall()

print("\nDelivered revenue by category (join test):")
for category, revenue in top:
    print(f"  {category:<12} {revenue:>14,.0f}")

print("\nDatabase created: sales_analytics.db")
