import numpy as np
import pandas as pd


def load_dataset(file_path: str | None = None) -> pd.DataFrame:
    """
    Load a user dataset from CSV, or create a realistic synthetic dataset.
    """
    if file_path:
        df = pd.read_csv(file_path)
        return standardize_columns(df)
    return create_sample_dataset()


def create_sample_dataset(n_rows: int = 500, random_state: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(random_state)

    age = rng.integers(18, 70, size=n_rows)
    gender = rng.choice(["Male", "Female"], size=n_rows, p=[0.48, 0.52])
    annual_income = np.clip(rng.normal(70000, 25000, n_rows), 15000, 200000).round(0)

    spending_score = (
        100
        - (annual_income / 3000)
        + rng.normal(0, 12, n_rows)
        + np.where(age < 30, 8, 0)
        + np.where(age > 50, -4, 0)
    )
    spending_score = np.clip(spending_score, 1, 100).round(0)

    last_purchase_amount = np.clip(
        0.18 * annual_income / 12 + (spending_score * 4) + rng.normal(0, 120, n_rows),
        20,
        3000,
    ).round(2)

    purchase_frequency_per_month = np.clip(
        1 + (spending_score / 20) + rng.normal(0, 1.4, n_rows), 1, 18
    ).round(1)

    preferred_category = np.where(
        spending_score > 70,
        rng.choice(["Premium", "Electronics", "Fashion"], size=n_rows),
        np.where(
            spending_score < 35,
            rng.choice(["Groceries", "Discount", "Essentials"], size=n_rows),
            rng.choice(["Home", "Beauty", "Sports"], size=n_rows),
        ),
    )

    data = pd.DataFrame(
        {
            "Age": age,
            "Gender": gender,
            "Annual_Income": annual_income,
            "Spending_Score": spending_score,
            "Last_Purchase_Amount": last_purchase_amount,
            "Purchase_Frequency_Per_Month": purchase_frequency_per_month,
            "Preferred_Category": preferred_category,
        }
    )

    return data


def standardize_columns(df: pd.DataFrame) -> pd.DataFrame:
    """
    Normalize column names and map common alternatives to expected schema.
    """
    rename_map = {}
    for col in df.columns:
        key = col.strip().lower().replace(" ", "_")
        if key in {"annual_income", "income"}:
            rename_map[col] = "Annual_Income"
        elif key in {"spending_score", "score"}:
            rename_map[col] = "Spending_Score"
        elif key in {"last_purchase_amount", "purchase_amount", "amount"}:
            rename_map[col] = "Last_Purchase_Amount"
        elif key in {"purchase_frequency_per_month", "purchase_frequency", "frequency"}:
            rename_map[col] = "Purchase_Frequency_Per_Month"
        elif key in {"preferred_category", "category"}:
            rename_map[col] = "Preferred_Category"
        elif key == "age":
            rename_map[col] = "Age"
        elif key == "gender":
            rename_map[col] = "Gender"

    out = df.rename(columns=rename_map).copy()
    return out


def clean_data(df: pd.DataFrame) -> pd.DataFrame:
    """
    Remove nulls and duplicates, and ensure required fields exist.
    """
    required = ["Age", "Gender", "Annual_Income", "Spending_Score"]
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError(f"Dataset missing required columns: {missing}")

    out = df.copy()
    out = out.drop_duplicates()

    for col in out.columns:
        if out[col].dtype == "O":
            out[col] = out[col].fillna(out[col].mode().iloc[0] if not out[col].mode().empty else "Unknown")
        else:
            out[col] = out[col].fillna(out[col].median())

    return out
