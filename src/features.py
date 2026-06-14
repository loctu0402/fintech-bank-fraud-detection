"""Feature engineering shared between M3 training, predict.py, api.py.

Single source of truth - change a feature here and the training notebook, batch
inference, and the API all see it.

Design choices, step by step:

1. **Raw signals** (`FEATURES_NUM_RAW`) - what arrives in the schema. Used by
   the simplest-baseline run to show the lift from each later step.
2. **Behavioral z-score** - `amount_z_per_customer`. Real fraud signal lives in
   "this transaction is unusual *for this customer*". Per-customer z normalizes
   amount to that user's history.
3. **Interactions** - four ratios that bundle business meaning into one column:
   - `balance_pct_change` - amount as a share of balance, scale-free risk
   - `txn_count_per_customer` - frequency proxy; bursts are a fraud tell
   - `balance_per_age_day` - wealth per day of tenure; tiny number for new
     accounts with big balance is suspicious
   - `txn_velocity_per_age` - activity intensity per day of tenure
4. **Dropped** - `amount_log`, `is_weekend`, `is_month_end`, `month_of_year`,
   `amount_round_*`. They duplicate signal already in `dow`, `dom`, raw amount,
   or `amount_z_per_customer`, and the correlation heatmap from the first pass
   confirmed redundancy (clusters > 0.7).

Categorical features stay raw - the sklearn pipeline encodes them with
`OneHotEncoder(handle_unknown='ignore')` at fit time.
"""
import numpy as np
import pandas as pd

FEATURES_NUM_RAW = [
    "transaction_amount_corrected",
    "account_balance_before",
    "account_age",
    "demo_age",
    "dow",
    "dom",
]

FEATURES_NUM_ENGINEERED = [
    "amount_z_per_customer",
    "balance_pct_change",
    "txn_count_per_customer",
    "balance_per_age_day",
    "txn_velocity_per_age",
]

FEATURES_NUM = FEATURES_NUM_RAW + FEATURES_NUM_ENGINEERED

FEATURES_CAT = [
    "transaction_type",
    "payment_method",
    "transaction_device",
    "merchant_category",
    "ua_os",
    "ua_browser",
    "ua_is_mobile_or_tablet",
    "has_demographics",
    "demo_sex",
    "demo_state",
    "ip_octet1",
    "flag_balance_overdraft",
    "flag_balance_dirty",
]


def _fit_customer_stats(df):
    """Per-customer amount mean / std / count from training rows."""
    grp = df.groupby("customer_id")["transaction_amount_corrected"]
    return (
        grp.mean(),
        grp.std().fillna(1).replace(0, 1),
        grp.size().astype("int64"),
    )


def add_raw_time_features(df):
    """Add `dow` and `dom` - kept separate so the simplest baseline can use them."""
    df = df.copy()
    df["transaction_timestamp"] = pd.to_datetime(df["transaction_timestamp"], errors="coerce")
    df["dow"] = df["transaction_timestamp"].dt.dayofweek
    df["dom"] = df["transaction_timestamp"].dt.day
    return df


def build_features(df, customer_means=None, customer_stds=None, customer_counts=None):
    """Add all engineered features. Returns (df, customer_means, customer_stds, customer_counts).

    Fit mode (stats=None) computes the per-customer stats from df.
    Inference mode applies the supplied stats; unknown customers get z=0 and
    the median count.
    """
    df = add_raw_time_features(df)

    amt = df["transaction_amount_corrected"]
    bal = df["account_balance_before"]
    age = df["account_age"].fillna(0)

    if customer_means is None:
        customer_means, customer_stds, customer_counts = _fit_customer_stats(df)

    df["amount_z_per_customer"] = (
        (amt - df["customer_id"].map(customer_means))
        / df["customer_id"].map(customer_stds)
    ).fillna(0).clip(-5, 5)

    df["balance_pct_change"] = (
        amt / bal.replace(0, np.nan)
    ).fillna(0).clip(-10, 10)

    fallback_count = float(customer_counts.median()) if len(customer_counts) else 1.0
    df["txn_count_per_customer"] = (
        df["customer_id"].map(customer_counts).fillna(fallback_count).astype(float)
    )

    age_d = age + 1.0  # +1 so brand-new accounts do not divide by zero
    df["balance_per_age_day"] = bal / age_d
    df["txn_velocity_per_age"] = df["txn_count_per_customer"] / age_d

    return df, customer_means, customer_stds, customer_counts


def select_features(df, available_only=True, engineered=True):
    """Return (numeric, categorical) feature names present in df.

    `engineered=False` returns only the raw numeric set - used by the simplest
    baseline to quantify how much the engineered features actually add.
    """
    num_list = FEATURES_NUM if engineered else FEATURES_NUM_RAW
    if not available_only:
        return num_list, FEATURES_CAT
    num = [c for c in num_list if c in df.columns]
    cat = [c for c in FEATURES_CAT if c in df.columns]
    return num, cat
