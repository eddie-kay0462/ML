"""
generate_datasets.py
====================

Creates every dataset used in the handbook.

The data is *simulated* but designed to look and behave like real-world data:
it contains missing values, duplicate rows, inconsistent text, outliers and
realistic relationships between columns. That is deliberate: cleaning messy
data is a core skill you will practise.

Run from the repository root or from this folder:

    python datasets/generate_datasets.py

A fixed random seed (42) is used, so everyone gets identical files.
"""

from pathlib import Path

import numpy as np
import pandas as pd

OUT = Path(__file__).resolve().parent
SEED = 42


# ---------------------------------------------------------------------------
# 1. Student performance (Module 3 lessons, Module 7 workflow)
# ---------------------------------------------------------------------------
def make_students(rng: np.random.Generator, n: int = 500) -> pd.DataFrame:
    gender = rng.choice(["Female", "Male"], size=n)
    age = rng.integers(17, 25, size=n)
    study_hours = np.clip(rng.normal(12, 5, size=n), 0, 35).round(1)
    attendance = np.clip(rng.normal(85, 10, size=n), 40, 100).round(1)
    previous_score = np.clip(rng.normal(65, 12, size=n), 20, 100).round(0)
    parental_education = rng.choice(
        ["High School", "Bachelor", "Master", "PhD"], size=n, p=[0.40, 0.35, 0.20, 0.05]
    )
    internet_access = rng.choice(["Yes", "No"], size=n, p=[0.85, 0.15])
    extracurricular = rng.choice(["Yes", "No"], size=n, p=[0.45, 0.55])

    # The final score depends on the other variables plus noise.
    final_score = (
        10
        + 1.2 * study_hours
        + 0.25 * attendance
        + 0.40 * previous_score
        + np.where(internet_access == "Yes", 3, 0)
        + rng.normal(0, 6, size=n)
    )
    final_score = np.clip(final_score, 0, 100).round(1)

    df = pd.DataFrame(
        {
            "student_id": [f"S{i:04d}" for i in range(1, n + 1)],
            "gender": gender,
            "age": age,
            "study_hours_per_week": study_hours,
            "attendance_pct": attendance,
            "previous_score": previous_score,
            "parental_education": parental_education,
            "internet_access": internet_access,
            "extracurricular": extracurricular,
            "final_score": final_score,
        }
    )
    # Pass mark is 70.
    df["passed"] = np.where(df["final_score"] >= 70, "Yes", "No")

    # Inject missing values (about 4-6 % in a few columns).
    for col, frac in [("study_hours_per_week", 0.05), ("attendance_pct", 0.04),
                      ("parental_education", 0.06)]:
        idx = rng.choice(n, size=int(n * frac), replace=False)
        df.loc[idx, col] = np.nan

    # Inject a few impossible / extreme values (data-entry errors).
    df.loc[rng.choice(n, 3, replace=False), "study_hours_per_week"] = [80.0, 95.0, 120.0]
    df.loc[rng.choice(n, 2, replace=False), "age"] = [3, 99]

    # Inject 12 exact duplicate rows.
    dups = df.sample(12, random_state=SEED)
    df = pd.concat([df, dups], ignore_index=True)
    return df.sample(frac=1, random_state=SEED).reset_index(drop=True)


# ---------------------------------------------------------------------------
# 2. Retail sales + customers (Module 3 merging/groupby/dates, Project 2)
# ---------------------------------------------------------------------------
def make_retail(rng: np.random.Generator, n_orders: int = 1500, n_customers: int = 300):
    catalogue = {
        "Electronics": {"Headphones": 59.99, "Smartwatch": 149.99, "Charger": 19.99, "Speaker": 89.99},
        "Clothing": {"T-Shirt": 14.99, "Jeans": 39.99, "Jacket": 79.99, "Sneakers": 64.99},
        "Home": {"Lamp": 29.99, "Cushion": 12.99, "Kettle": 34.99, "Blender": 54.99},
        "Books": {"Novel": 11.99, "Cookbook": 24.99, "Textbook": 69.99},
    }
    categories = rng.choice(list(catalogue), size=n_orders, p=[0.30, 0.30, 0.25, 0.15])
    products = [rng.choice(list(catalogue[c])) for c in categories]
    prices = [catalogue[c][p] for c, p in zip(categories, products)]

    dates = pd.to_datetime("2024-01-01") + pd.to_timedelta(rng.integers(0, 366, n_orders), unit="D")
    region_clean = rng.choice(["North", "South", "East", "West"], size=n_orders)
    # Messy text: inconsistent case and stray whitespace, as in real exports.
    messy = []
    for r in region_clean:
        roll = rng.random()
        if roll < 0.10:
            messy.append(r.lower())
        elif roll < 0.15:
            messy.append(f" {r} ")
        elif roll < 0.18:
            messy.append(r.upper())
        else:
            messy.append(r)

    quantity = rng.integers(1, 6, size=n_orders)
    discount = rng.choice([0, 0, 0, 5, 10, 15, 20], size=n_orders)

    sales = pd.DataFrame(
        {
            "order_id": [f"ORD{i:05d}" for i in range(1, n_orders + 1)],
            "order_date": dates.strftime("%Y-%m-%d"),
            "customer_id": [f"C{i:03d}" for i in rng.integers(1, n_customers + 1, n_orders)],
            "region": messy,
            "category": categories,
            "product": products,
            "unit_price": prices,
            "quantity": quantity.astype(float),
            "discount_pct": discount,
            "payment_method": rng.choice(["Card", "Mobile Money", "Cash", "Bank Transfer"],
                                         size=n_orders, p=[0.45, 0.30, 0.15, 0.10]),
        }
    )
    # Missing values
    sales.loc[rng.choice(n_orders, 40, replace=False), "quantity"] = np.nan
    sales.loc[rng.choice(n_orders, 25, replace=False), "payment_method"] = np.nan
    # A few bulk-order outliers
    sales.loc[rng.choice(n_orders, 4, replace=False), "quantity"] = [50.0, 60.0, 75.0, 100.0]
    # Duplicated rows (the same order exported twice)
    sales = pd.concat([sales, sales.sample(20, random_state=SEED)], ignore_index=True)
    sales = sales.sample(frac=1, random_state=SEED).reset_index(drop=True)

    customers = pd.DataFrame(
        {
            "customer_id": [f"C{i:03d}" for i in range(1, n_customers + 1)],
            "customer_age": rng.integers(18, 70, n_customers),
            "segment": rng.choice(["Consumer", "Corporate", "Small Business"], n_customers, p=[0.6, 0.25, 0.15]),
            "signup_date": (pd.to_datetime("2021-01-01")
                            + pd.to_timedelta(rng.integers(0, 1095, n_customers), unit="D")).strftime("%Y-%m-%d"),
        }
    )
    return sales, customers


# ---------------------------------------------------------------------------
# 3. Weather stations (Module 2 / Project 1 – pure numeric data for NumPy)
# ---------------------------------------------------------------------------
def make_weather(rng: np.random.Generator) -> pd.DataFrame:
    days = np.arange(1, 366)
    seasonal = 26 + 4 * np.sin(2 * np.pi * (days - 60) / 365)  # yearly cycle
    offsets = np.array([0.0, -2.5, 1.5, -5.0])                  # station differences
    temps = seasonal[:, None] + offsets[None, :] + rng.normal(0, 1.2, size=(365, 4))
    temps = temps.round(1)
    # Sensor failures: NaNs
    for _ in range(15):
        temps[rng.integers(0, 365), rng.integers(0, 4)] = np.nan
    # Faulty spikes
    temps[100, 2] = 58.3
    temps[250, 0] = -12.0
    df = pd.DataFrame(temps, columns=["station_A", "station_B", "station_C", "station_D"])
    df.insert(0, "day", days)
    return df


# ---------------------------------------------------------------------------
# 4. Fitness tracker (Module 4 / Project 3 – visualisation)
# ---------------------------------------------------------------------------
def make_fitness(rng: np.random.Generator, n: int = 400) -> pd.DataFrame:
    age = rng.integers(18, 70, n)
    gender = rng.choice(["Female", "Male"], n)
    activity = rng.choice(["Low", "Moderate", "High"], n, p=[0.35, 0.45, 0.20])
    base_steps = np.select([activity == "Low", activity == "Moderate", activity == "High"], [4000, 8000, 12500])
    steps = np.clip(base_steps + rng.normal(0, 1800, n), 500, None).round(0)
    sleep = np.clip(rng.normal(7, 1.1, n), 3.5, 10.5).round(1)
    rhr = np.clip(78 - steps / 1000 * 1.3 + (age - 40) * 0.12 + rng.normal(0, 5, n), 45, 100).round(0)
    bmi = np.clip(rng.normal(26, 4.5, n) - (steps - 8000) / 4000, 16, 45).round(1)
    calories = (1600 + steps * 0.045 + np.where(gender == "Male", 250, 0) + rng.normal(0, 120, n)).round(0)
    df = pd.DataFrame({
        "participant_id": [f"P{i:03d}" for i in range(1, n + 1)],
        "age": age, "gender": gender, "activity_level": activity,
        "daily_steps": steps, "sleep_hours": sleep, "resting_heart_rate": rhr,
        "bmi": bmi, "calories_burned": calories,
    })
    # A few genuine extremes (marathon runners / tracker glitches)
    df.loc[rng.choice(n, 3, replace=False), "daily_steps"] = [38000.0, 41000.0, 45000.0]
    df.loc[rng.choice(n, 10, replace=False), "sleep_hours"] = np.nan
    return df


# ---------------------------------------------------------------------------
# 5. House prices (Module 7 / Project 4 – full EDA + ML preparation)
# ---------------------------------------------------------------------------
def make_houses(rng: np.random.Generator, n: int = 800) -> pd.DataFrame:
    city = rng.choice(["Northbridge", "Lakeside", "Hillview", "Riverton"], n, p=[0.35, 0.25, 0.25, 0.15])
    prop_type = rng.choice(["Apartment", "Townhouse", "Detached"], n, p=[0.45, 0.30, 0.25])
    size = np.select(
        [prop_type == "Apartment", prop_type == "Townhouse", prop_type == "Detached"],
        [rng.normal(75, 20, n), rng.normal(120, 25, n), rng.normal(190, 45, n)],
    )
    size = np.clip(size, 25, 500).round(0)
    bedrooms = np.clip((size / 40).round() + rng.integers(-1, 2, n), 1, 7).astype(int)
    bathrooms = np.clip((bedrooms / 2).round() + rng.integers(0, 2, n), 1, 5).astype(int)
    age_years = rng.integers(0, 60, n)
    distance = np.clip(rng.gamma(2.0, 4.0, n), 0.5, 45).round(1)
    garage = rng.choice(["Yes", "No"], n, p=[0.55, 0.45])
    energy = rng.choice(["A", "B", "C", "D", "E"], n, p=[0.10, 0.25, 0.35, 0.20, 0.10])
    city_factor = pd.Series(city).map({"Northbridge": 1.25, "Lakeside": 1.10, "Hillview": 1.0, "Riverton": 0.85}).to_numpy()
    energy_bonus = pd.Series(energy).map({"A": 15000, "B": 8000, "C": 0, "D": -6000, "E": -12000}).to_numpy()
    price = (
        (40000 + 1800 * size + 9000 * bathrooms - 900 * age_years - 2500 * distance
         + np.where(garage == "Yes", 12000, 0) + energy_bonus) * city_factor
        + rng.normal(0, 25000, n)
    )
    price = np.clip(price, 35000, None).round(-2)
    listing = (pd.to_datetime("2023-01-01") + pd.to_timedelta(rng.integers(0, 730, n), unit="D")).strftime("%Y-%m-%d")

    df = pd.DataFrame({
        "house_id": [f"H{i:04d}" for i in range(1, n + 1)],
        "city": city, "property_type": prop_type, "size_sqm": size,
        "bedrooms": bedrooms, "bathrooms": bathrooms, "age_years": age_years,
        "distance_to_center_km": distance, "has_garage": garage,
        "energy_rating": energy, "listing_date": listing, "price": price,
    })
    df.loc[rng.choice(n, 30, replace=False), "size_sqm"] = np.nan
    df.loc[rng.choice(n, 20, replace=False), "energy_rating"] = np.nan
    df.loc[rng.choice(n, 15, replace=False), "distance_to_center_km"] = np.nan
    # Luxury outliers and an obvious data-entry error
    lux = rng.choice(n, 4, replace=False)
    df.loc[lux, "price"] = [1_450_000.0, 1_600_000.0, 1_750_000.0, 2_100_000.0]
    df.loc[rng.choice(n, 1), "size_sqm"] = 4500.0   # someone typed an extra zero
    df = pd.concat([df, df.sample(10, random_state=SEED)], ignore_index=True)
    return df.sample(frac=1, random_state=SEED).reset_index(drop=True)


# ---------------------------------------------------------------------------
# 6. Telecom churn (Final readiness assessment – mini EDA)
# ---------------------------------------------------------------------------
def make_churn(rng: np.random.Generator, n: int = 600) -> pd.DataFrame:
    tenure = rng.integers(1, 73, n)
    contract = rng.choice(["Month-to-month", "One year", "Two year"], n, p=[0.55, 0.25, 0.20])
    internet = rng.choice(["Fiber", "DSL", "No internet"], n, p=[0.45, 0.35, 0.20])
    monthly = (np.select([internet == "Fiber", internet == "DSL", internet == "No internet"], [85, 60, 25])
               + rng.normal(0, 10, n)).round(2)
    total = (monthly * tenure + rng.normal(0, 30, n)).round(2)
    calls = rng.poisson(1.5, n)
    senior = rng.choice([0, 1], n, p=[0.84, 0.16])
    payment = rng.choice(["Card", "Bank Transfer", "Electronic Check", "Mobile Money"], n)
    logit = (-1.0 + 1.4 * (contract == "Month-to-month") - 0.04 * tenure
             + 0.35 * calls + 0.6 * (internet == "Fiber") + 0.4 * senior)
    churn = rng.random(n) < 1 / (1 + np.exp(-logit))
    df = pd.DataFrame({
        "customer_id": [f"T{i:04d}" for i in range(1, n + 1)],
        "tenure_months": tenure, "contract_type": contract, "internet_service": internet,
        "monthly_charges": monthly, "total_charges": total, "support_calls": calls,
        "senior_citizen": senior, "payment_method": payment,
        "churn": np.where(churn, "Yes", "No"),
    })
    df.loc[rng.choice(n, 18, replace=False), "total_charges"] = np.nan
    df.loc[rng.choice(n, 12, replace=False), "internet_service"] = np.nan
    df.loc[rng.choice(n, 2, replace=False), "support_calls"] = [25, 31]
    df = pd.concat([df, df.sample(8, random_state=SEED)], ignore_index=True)
    return df.sample(frac=1, random_state=SEED).reset_index(drop=True)


def main() -> None:
    rng = np.random.default_rng(SEED)
    students = make_students(rng)
    sales, customers = make_retail(rng)
    weather = make_weather(rng)
    fitness = make_fitness(rng)
    houses = make_houses(rng)
    churn = make_churn(rng)

    students.to_csv(OUT / "students_performance.csv", index=False)
    sales.to_csv(OUT / "retail_sales.csv", index=False)
    customers.to_csv(OUT / "customers.csv", index=False)
    weather.to_csv(OUT / "weather_stations.csv", index=False)
    fitness.to_csv(OUT / "fitness_tracker.csv", index=False)
    houses.to_csv(OUT / "house_prices.csv", index=False)
    churn.to_csv(OUT / "telecom_churn.csv", index=False)

    # A small Excel workbook to practise pd.read_excel (needs openpyxl).
    try:
        with pd.ExcelWriter(OUT / "retail_sample.xlsx") as writer:
            sales.head(100).to_excel(writer, sheet_name="orders", index=False)
            customers.head(50).to_excel(writer, sheet_name="customers", index=False)
    except ImportError:
        print("openpyxl not installed - skipped retail_sample.xlsx")

    for name, df in [("students_performance", students), ("retail_sales", sales),
                     ("customers", customers), ("weather_stations", weather),
                     ("fitness_tracker", fitness), ("house_prices", houses),
                     ("telecom_churn", churn)]:
        print(f"{name:22s} {df.shape}")


if __name__ == "__main__":
    main()
