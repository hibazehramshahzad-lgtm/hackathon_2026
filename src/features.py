"""Feature engineering. The SAME function is used for training and live scoring,
so there is no train/serve mismatch.

Only information known at the moment of payment is used (no leakage):
  amount charged, the quoted price of the booking, the service's normal price range,
  payment method, booking channel, hour of payment, hours between booking and payment.
"""
import numpy as np
import pandas as pd

from config import CHANNELS, METHODS

# Columns the model is trained on, in a fixed order.
NUMERIC = [
    "amount_pkr", "quoted_price_pkr", "amount_ratio", "amount_minus_quote",
    "amount_vs_service_max", "over_service_max", "paid_hour", "lead_hours",
]
FEATURE_COLUMNS = NUMERIC + [f"method_{m}" for m in METHODS] + [f"channel_{c}" for c in CHANNELS]

# Columns that depend on the quoted price. Dropped in the "hard mode" ablation.
QUOTE_FEATURES = ["quoted_price_pkr", "amount_ratio", "amount_minus_quote"]


def make_features(raw: pd.DataFrame) -> pd.DataFrame:
    """raw needs: amount_pkr, quoted_price_pkr, service_max_price_pkr, method,
    channel, paid_hour, lead_hours."""
    df = pd.DataFrame(index=raw.index)
    df["amount_pkr"] = raw["amount_pkr"].astype(float)
    df["quoted_price_pkr"] = raw["quoted_price_pkr"].astype(float)
    # Core idea: how many times bigger is the charge than the agreed quote?
    df["amount_ratio"] = df["amount_pkr"] / df["quoted_price_pkr"].replace(0, np.nan)
    df["amount_ratio"] = df["amount_ratio"].fillna(1.0)
    df["amount_minus_quote"] = df["amount_pkr"] - df["quoted_price_pkr"]
    df["amount_vs_service_max"] = df["amount_pkr"] / raw["service_max_price_pkr"].astype(float)
    df["over_service_max"] = (df["amount_pkr"] > raw["service_max_price_pkr"]).astype(int)
    df["paid_hour"] = raw["paid_hour"].astype(int)
    df["lead_hours"] = raw["lead_hours"].astype(float)
    # One-hot with fixed categories.
    for m in METHODS:
        df[f"method_{m}"] = (raw["method"] == m).astype(int)
    for c in CHANNELS:
        df[f"channel_{c}"] = (raw["channel"] == c).astype(int)
    return df[FEATURE_COLUMNS]


def load_training_frame(data_dir) -> pd.DataFrame:
    """Join payments + bookings + services into one raw table, sorted by payment time."""
    pay = pd.read_csv(data_dir / "payments.csv", parse_dates=["paid_at"])
    book = pd.read_csv(data_dir / "bookings.csv", parse_dates=["booked_at"])
    serv = pd.read_csv(data_dir / "services.csv")
    df = (pay.merge(book[["booking_id", "service_id", "booked_at", "quoted_price_pkr", "channel"]],
                    on="booking_id", how="inner")
             .merge(serv[["service_id", "max_price_pkr"]], on="service_id", how="left"))
    df = df.rename(columns={"max_price_pkr": "service_max_price_pkr"})
    df["paid_hour"] = df["paid_at"].dt.hour
    df["lead_hours"] = (df["paid_at"] - df["booked_at"]).dt.total_seconds() / 3600
    return df.sort_values("paid_at").reset_index(drop=True)
