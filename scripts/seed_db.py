"""Create a realistic sample e-commerce database (SQLite) for demos and evals.

    python scripts/seed_db.py            -> data/shop.db
    python scripts/seed_db.py out.db     -> custom path

Deterministic (fixed seed) so eval results are reproducible.
"""

from __future__ import annotations

import datetime as dt
import random
import sqlite3
import sys
from pathlib import Path

SEED = 42
N_CUSTOMERS = 600
N_ORDERS = 4_000
START = dt.date(2024, 1, 1)
END = dt.date(2026, 6, 30)

CITIES = [
    ("Mumbai", "Maharashtra"), ("Pune", "Maharashtra"), ("Bengaluru", "Karnataka"),
    ("Hyderabad", "Telangana"), ("Chennai", "Tamil Nadu"), ("Delhi", "Delhi"),
    ("Kolkata", "West Bengal"), ("Ahmedabad", "Gujarat"), ("Jaipur", "Rajasthan"),
    ("Kochi", "Kerala"), ("Lucknow", "Uttar Pradesh"), ("Indore", "Madhya Pradesh"),
]
CITY_WEIGHTS = [16, 8, 15, 12, 9, 14, 6, 6, 4, 3, 4, 3]

FIRST = ["Aarav", "Vivaan", "Aditya", "Ishaan", "Rohan", "Kabir", "Arjun", "Harshal", "Dev", "Rahul",
         "Ananya", "Diya", "Isha", "Meera", "Priya", "Saanvi", "Kavya", "Neha", "Riya", "Tara"]
LAST = ["Sharma", "Patel", "Shah", "Reddy", "Iyer", "Gupta", "Singh", "Nair", "Rao", "Mehta",
        "Kulkarni", "Das", "Joshi", "Menon", "Verma"]

PRODUCTS = {
    "Electronics": [("Wireless Earbuds", 2499), ("Smartwatch", 4999), ("Bluetooth Speaker", 1899),
                    ("Power Bank 20000mAh", 1499), ("Mechanical Keyboard", 3499), ("4K Webcam", 5999),
                    ("Noise Cancelling Headphones", 8999), ("USB-C Hub", 1299)],
    "Fashion": [("Cotton Kurta", 1199), ("Denim Jacket", 2799), ("Running Shoes", 3299),
                ("Silk Saree", 6499), ("Leather Wallet", 899), ("Sunglasses", 1599), ("Sneakers", 2999)],
    "Home & Kitchen": [("Air Fryer", 6999), ("Mixer Grinder", 3899), ("Pressure Cooker", 2199),
                       ("Bedsheet Set", 1499), ("Table Lamp", 1199), ("Water Purifier", 11999),
                       ("Non-stick Pan", 999)],
    "Books": [("Atomic Habits", 499), ("Clean Code", 899), ("Designing Data-Intensive Apps", 1299),
              ("The Psychology of Money", 399), ("Sapiens", 549), ("Python Crash Course", 799)],
    "Beauty": [("Face Serum", 699), ("Sunscreen SPF 50", 449), ("Hair Dryer", 1799),
               ("Perfume", 2299), ("Beard Trimmer", 1599)],
    "Sports": [("Yoga Mat", 799), ("Cricket Bat", 2499), ("Dumbbell Set", 3499),
               ("Badminton Racket", 1299), ("Cycling Helmet", 1899)],
}

STATUSES = ["delivered", "delivered", "delivered", "delivered", "delivered", "delivered",
            "shipped", "processing", "cancelled", "returned"]
PAYMENTS = ["UPI", "UPI", "UPI", "Credit Card", "Debit Card", "Cash on Delivery", "Net Banking"]

SCHEMA = """
CREATE TABLE customers (
    customer_id   INTEGER PRIMARY KEY,
    name          TEXT NOT NULL,
    email         TEXT NOT NULL UNIQUE,
    city          TEXT NOT NULL,
    state         TEXT NOT NULL,
    signup_date   DATE NOT NULL,
    is_prime      INTEGER NOT NULL           -- 1 = paid membership
);
CREATE TABLE products (
    product_id    INTEGER PRIMARY KEY,
    name          TEXT NOT NULL,
    category      TEXT NOT NULL,
    price         REAL NOT NULL,             -- list price in INR
    cost          REAL NOT NULL              -- our cost in INR
);
CREATE TABLE orders (
    order_id      INTEGER PRIMARY KEY,
    customer_id   INTEGER NOT NULL REFERENCES customers(customer_id),
    order_date    DATE NOT NULL,
    status        TEXT NOT NULL,             -- delivered/shipped/processing/cancelled/returned
    payment_method TEXT NOT NULL
);
CREATE TABLE order_items (
    order_item_id INTEGER PRIMARY KEY,
    order_id      INTEGER NOT NULL REFERENCES orders(order_id),
    product_id    INTEGER NOT NULL REFERENCES products(product_id),
    quantity      INTEGER NOT NULL,
    unit_price    REAL NOT NULL,             -- price actually paid per unit (after discount)
    discount_pct  REAL NOT NULL
);
CREATE TABLE reviews (
    review_id     INTEGER PRIMARY KEY,
    product_id    INTEGER NOT NULL REFERENCES products(product_id),
    customer_id   INTEGER NOT NULL REFERENCES customers(customer_id),
    rating        INTEGER NOT NULL,          -- 1..5
    review_date   DATE NOT NULL
);
CREATE INDEX idx_orders_customer ON orders(customer_id);
CREATE INDEX idx_orders_date ON orders(order_date);
CREATE INDEX idx_items_order ON order_items(order_id);
CREATE INDEX idx_items_product ON order_items(product_id);
"""


def rand_date(rng: random.Random, start: dt.date, end: dt.date) -> dt.date:
    return start + dt.timedelta(days=rng.randint(0, (end - start).days))


def seasonal_date(rng: random.Random) -> dt.date:
    """Orders grow over time and spike around Diwali (Oct/Nov)."""
    while True:
        d = rand_date(rng, START, END)
        growth = 0.55 + 0.45 * (d - START).days / (END - START).days
        festive = 1.8 if d.month in (10, 11) else 1.0
        if rng.random() < growth * festive / 1.8:
            return d


def build(path: Path) -> None:
    rng = random.Random(SEED)
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        path.unlink()

    con = sqlite3.connect(path)
    con.executescript(SCHEMA)

    # products
    products = []
    pid = 1
    for category, items in PRODUCTS.items():
        for name, price in items:
            margin = rng.uniform(0.18, 0.45)
            products.append((pid, name, category, float(price), round(price * (1 - margin), 2)))
            pid += 1
    con.executemany("INSERT INTO products VALUES (?,?,?,?,?)", products)
    popularity = [rng.uniform(0.3, 3.0) for _ in products]

    # customers
    customers = []
    for cid in range(1, N_CUSTOMERS + 1):
        first, last = rng.choice(FIRST), rng.choice(LAST)
        city, state = rng.choices(CITIES, CITY_WEIGHTS)[0]
        customers.append((
            cid, f"{first} {last}", f"{first.lower()}.{last.lower()}{cid}@example.com",
            city, state, rand_date(rng, START - dt.timedelta(days=365), END).isoformat(),
            int(rng.random() < 0.28),
        ))
    con.executemany("INSERT INTO customers VALUES (?,?,?,?,?,?,?)", customers)
    signup = {c[0]: dt.date.fromisoformat(c[5]) for c in customers}
    prime = {c[0]: c[6] for c in customers}

    # orders + items
    orders, items = [], []
    item_id = 1
    for oid in range(1, N_ORDERS + 1):
        cid = rng.randint(1, N_CUSTOMERS)
        if rng.random() < 0.35 and prime[cid] == 0:   # prime members order more often
            cid = rng.choice([c for c in prime if prime[c]])
        d = max(seasonal_date(rng), signup[cid])
        status = rng.choice(STATUSES) if d < END - dt.timedelta(days=10) else rng.choice(["processing", "shipped"])
        orders.append((oid, cid, d.isoformat(), status, rng.choice(PAYMENTS)))

        for prod in rng.sample(rng.choices(products, popularity, k=6), k=rng.choice([1, 1, 1, 2, 2, 3])):
            discount = rng.choice([0, 0, 0, 5, 10, 15, 20]) + (10 if d.month in (10, 11) else 0)
            items.append((item_id, oid, prod[0], rng.choice([1, 1, 1, 1, 2, 2, 3]),
                          round(prod[3] * (1 - discount / 100), 2), float(discount)))
            item_id += 1
    con.executemany("INSERT INTO orders VALUES (?,?,?,?,?)", orders)
    con.executemany("INSERT INTO order_items VALUES (?,?,?,?,?,?)", items)

    # reviews (only for delivered orders, ~30%)
    delivered = {o[0]: o for o in orders if o[3] == "delivered"}
    reviews, rid = [], 1
    for _, oid, prod_id, *_ in items:
        if oid in delivered and rng.random() < 0.3:
            quality = 3.2 + (prod_id % 5) * 0.35
            rating = max(1, min(5, round(rng.gauss(quality, 0.9))))
            rdate = dt.date.fromisoformat(delivered[oid][2]) + dt.timedelta(days=rng.randint(3, 20))
            reviews.append((rid, prod_id, delivered[oid][1], rating, rdate.isoformat()))
            rid += 1
    con.executemany("INSERT INTO reviews VALUES (?,?,?,?,?)", reviews)

    con.commit()
    con.close()
    print(f"Created {path}: {len(customers)} customers, {len(products)} products, "
          f"{len(orders)} orders, {len(items)} order items, {len(reviews)} reviews")


if __name__ == "__main__":
    build(Path(sys.argv[1] if len(sys.argv) > 1 else "data/shop.db"))
