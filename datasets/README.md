# Datasets – Data Dictionary

All files are **simulated** by [`generate_datasets.py`](generate_datasets.py) with a fixed seed (42), so they are identical on every machine. They are designed to be realistic: each has deliberate problems for you to find.

> Regenerate: `python datasets/generate_datasets.py`

---

## `students_performance.csv` (512 rows × 11 columns)

| Column | Type | Description |
|--------|------|-------------|
| `student_id` | text | Unique ID such as `S0001` |
| `gender` | categorical | Female / Male |
| `age` | integer | Age in years |
| `study_hours_per_week` | float | Self-reported weekly study hours |
| `attendance_pct` | float | % of classes attended |
| `previous_score` | float | Score in the previous term (0–100) |
| `parental_education` | categorical | High School / Bachelor / Master / PhD |
| `internet_access` | categorical | Yes / No |
| `extracurricular` | categorical | Yes / No |
| `final_score` | float | Final exam score (0–100) |
| `passed` | categorical | Yes if `final_score` ≥ 70 |

**Hidden problems:** missing values, 12 duplicate rows, impossible ages, unrealistic study hours.

## `retail_sales.csv` (1,520 rows × 10) and `customers.csv` (300 × 4)

| Column | Description |
|--------|-------------|
| `order_id` | Order identifier |
| `order_date` | Date as text `YYYY-MM-DD` (2024) |
| `customer_id` | Links to `customers.csv` |
| `region` | North / South / East / West, **inconsistently written** |
| `category`, `product` | What was bought |
| `unit_price` | Price per unit |
| `quantity` | Units bought (has missing values and bulk-order outliers) |
| `discount_pct` | Discount percentage (0–20) |
| `payment_method` | Card / Mobile Money / Cash / Bank Transfer |

`customers.csv`: `customer_id`, `customer_age`, `segment`, `signup_date`.

**Hidden problems:** messy text, missing values, duplicates, outliers.

`retail_sample.xlsx` holds the first 100 orders (sheet `orders`) and first 50 customers (sheet `customers`) for practising `pd.read_excel`.

## `weather_stations.csv` (365 rows × 5)

Daily temperature (°C) at four weather stations for a year: `day`, `station_A` … `station_D`.
**Hidden problems:** missing readings (`NaN`) and two faulty sensor spikes.

## `fitness_tracker.csv` (400 rows × 9)

`participant_id`, `age`, `gender`, `activity_level` (Low/Moderate/High), `daily_steps`, `sleep_hours`, `resting_heart_rate`, `bmi`, `calories_burned`.
**Hidden problems:** a few extreme step counts, missing sleep values.

## `house_prices.csv` (810 rows × 12)

| Column | Description |
|--------|-------------|
| `house_id` | Identifier |
| `city` | Northbridge / Lakeside / Hillview / Riverton |
| `property_type` | Apartment / Townhouse / Detached |
| `size_sqm` | Floor area in m² |
| `bedrooms`, `bathrooms` | Counts |
| `age_years` | Age of building |
| `distance_to_center_km` | Distance to city centre |
| `has_garage` | Yes / No |
| `energy_rating` | A (best) … E (worst) |
| `listing_date` | Date listed |
| `price` | **Target**: sale price |

**Hidden problems:** missing values, 10 duplicates, luxury price outliers, one data-entry error in `size_sqm`.

## `telecom_churn.csv` (608 rows × 10)

`customer_id`, `tenure_months`, `contract_type`, `internet_service` (Fiber / DSL / No internet), `monthly_charges`, `total_charges`, `support_calls`, `senior_citizen` (0/1), `payment_method`, `churn` (Yes/No, **target**).
Used in the final assessment. **Hidden problems:** you will need to find them.
