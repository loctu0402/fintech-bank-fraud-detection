# %% [markdown]
# # Fintech Bank Fraud Detection
#
# ## I. Introduction
#
# ### Context
# FinTech Bank reports an upward trend in online fraud and needs a more robust detection system. The dataset has 3 tables: 200 customers + 100 merchants + 100,000 transactions across 731 days (2 years), with the `is_fraud` label already attached.
#
# ### Working process (5 Milestones)
#
# | Phase | Goal | Output | Notebook |
# |---|---|---|---|
# | **M1** | Data Understanding + Preprocessing | `df_full.parquet` clean + EDA report + disclaimers | `01_eda.py` (this) |
# | **M2** | Data Prep + Leakage Audit + Temporal Split | 3 split parquet + `splits.json` + adversarial validation | `02_prep.py` |
# | **M3** | Feature Engineering + Model Ladder | `models/champion_*.joblib` + feature spec + importance | `03_model.py` |
# | **M4** | Evaluation + Threshold + Calibration | risk tier 4 lane + threshold + PR-AUC + SHAP | `04_eval.py` |
# | **M5** | Executive summary + production handoff | findings table + package manifest + daily flow + monitor rules | `05_deliver.py` |
#
# ### Approach + tooling
# DuckDB SQL over the raw CSVs (mirrors a production daily ETL), pandas + matplotlib/seaborn for EDA, scipy.stats (chi-square + Welch's t-test), `user_agents` for UA parsing, skimpy for snapshots. M3-M4 use sklearn pipelines plus LightGBM.
#
# ### Project package
# 5 jupytext source files (`notebooks/01_eda.py` ... `05_deliver.py`), the executed combined notebook `fraud_analysis.ipynb`, `requirements.txt`, the daily pipeline under `pipeline/`, the docs in `docs/`, and the trained model in `models/`.



# %% [markdown]
# ## II. Setup
#
# >  Set up the environment, import dependencies, and configure the chart theme. Skip if the workspace is already configured. The helper module `src/paths.py` is the single source of truth for all paths used downstream.

# %% [markdown]
# Dependencies are pinned in `requirements.txt`. Install once with
# `pip install -r requirements.txt`; no inline `%pip` here so the file runs both
# as a Jupyter notebook and as a plain Python script under `run_pipeline.py`.

# %% Imports
import ast
import json
import os
import re
import sys
import warnings
from datetime import datetime
from pathlib import Path

import duckdb
import matplotlib
# Inline backend (Jupyter default): figures embed in notebook output cells.
# Each plt.show() also writes via save_fig() to reports/ for dashboard re-use.
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from scipy import stats
from skimpy import skim
from user_agents import parse as ua_parse

sys.path.insert(0, str(Path("..").resolve()))
from src import paths

warnings.filterwarnings("ignore")
paths.ensure_dirs()

SAVE_DIR = paths.REPORTS_DIR.as_posix()  # forward-slash form - safe inside DuckDB SQL strings
DATA_DIR = paths.RAW_DIR.as_posix()

plt.rcParams["figure.figsize"] = (8, 5)
plt.rcParams["axes.grid"] = True
sns.set_style("whitegrid")
PINK, TEAL, NAVY = "#d82d8b", "#00b4a0", "#23314c"

print(f"Reports dir: {SAVE_DIR}")


# %% [markdown]
# ## III. Load Data via DuckDB
#
# >  DuckDB persistent file (`fraud_dwh.duckdb`) acts as the SQL engine across M1 through M5 — replacing one-off `pd.read_csv` calls — to demonstrate a DWH-staging / production-grade mindset. Every downstream audit query runs against this warehouse.

# %% Load
con = duckdb.connect(":memory:")
con.execute(f"""
CREATE OR REPLACE TABLE customers    AS SELECT * FROM read_csv_auto('{DATA_DIR}/customers.csv');
CREATE OR REPLACE TABLE merchants    AS SELECT * FROM read_csv_auto('{DATA_DIR}/merchants.csv');
CREATE OR REPLACE TABLE transactions AS SELECT * FROM read_csv_auto('{DATA_DIR}/transactions.csv');
""")

for tbl in ["customers", "merchants", "transactions"]:
    print(f"\n[{tbl}]")
    print(con.execute(f"DESCRIBE {tbl}").fetchdf())
    print(f"Row count: {con.execute(f'SELECT COUNT(*) FROM {tbl}').fetchone()[0]}")

# %% Pull into pandas for preprocessing
customers    = con.execute("SELECT * FROM customers").fetchdf()
merchants    = con.execute("SELECT * FROM merchants").fetchdf()
transactions = con.execute("SELECT * FROM transactions").fetchdf()

# Parse timestamps with errors='coerce'; unparseable rows become NaT and get imputed later (§VIII.8).
transactions["transaction_timestamp"] = pd.to_datetime(
    transactions["transaction_timestamp"], errors="coerce"
)
print("Shapes:")
print(f"  customers   : {customers.shape}")
print(f"  merchants   : {merchants.shape}")
print(f"  transactions: {transactions.shape}")
print(f"\nDate range : {transactions['transaction_timestamp'].min()} -> "
      f"{transactions['transaction_timestamp'].max()} "
      f"({(transactions['transaction_timestamp'].max() - transactions['transaction_timestamp'].min()).days} days)")


# %% [markdown]
# ## IV. Data Dictionary
#
# >  The dataset does not ship an official data dictionary. The meanings below are inferred from column names + sample values + the accounting identity check in Section X.7. Any row tagged *(assumption)* carries a matching disclaimer in Section XIV.
#
# ### Table `customers` (dim — 200 users)
# - **customer_id** *(int -> string after preprocess)*: primary key.
# - **account_age** *(int)*: account age, assumed unit = days (range 0–2000 fits a 5+ year history).
# - **customer_demographics** *(string — Python-repr dict)*: holds `sex`, `address`, `birthdate`. Format is
#   single-quote — not JSON — so parsed with `ast.literal_eval`.
#
# ### Table `merchants` (dim — 100 merchants)
# - **merchant_id** *(int -> string)*: primary key.
# - **merchant_category** *(string)*: 6 groups — health, clothing, electronics, travel, entertainment, grocery.
#
# ### Table `transactions` (fact — 100k transactions, 13 columns)
# - **transaction_id** *(int -> string)*: primary key.
# - **customer_id** *(int -> string)*: FK -> customers.
# - **transaction_timestamp** *(date)*: date-only, no time-of-day component.
# - **transaction_amount** *(float)*: signed magnitude of the transaction.
# - **transaction_type** *(string)*: 4 categories — `transfer` (P2P inbound), `deposit` (top-up),
#   `withdrawal` (cash-out), `purchase` (merchant payment). Sign convention is inferred from the identity check.
#   *(assumption: this `transaction_type` set excludes inter-bank cash-out / inter-bank P2P — see Section XIV)*.
# - **payment_method** *(string)*: `debit card` / `credit card` / `bank transfer`.
# - **account_balance_before** *(float)*: account balance before the transaction.
# - **account_balance_after** *(float)*: account balance after the transaction. **Multicollinear with `before` + `amount`** (identity holds 99.9% of rows) — see Section X.7.
# - **transaction_device** *(string)*: `desktop` / `mobile` / `tablet`.
# - **ip_address** *(string)*: IPv4. One transaction = one unique IP (synthetic-generator artifact).
# - **user_agent** *(string)*: UA browser/device. Decomposed into os/browser/version/device in Section X.4.
# - **is_fraud** *(int 0/1)*: target label.
# - **merchant_id** *(float -> string)*: FK -> merchants. NaN when `transaction_type ≠ purchase`, which matches the business logic.



# %% [markdown]
# ## V. M1 Executive Summary - Findings
#
# >  *Quick-start summary.* A reader can read this block first, then dive into the code + EDA detail below only when something looks off.
#
# #### Terminology
#
# | Term | One-line meaning |
# |---|---|
# | Fraud rate | Share of fraud transactions in the group of interest. Baseline = 50.11% on the full dataset. |
# | Spread | Range (max − min) of fraud rate across groups within the same feature. |
# | 95% CI | Confidence band for the fraud rate. When the band overlaps the population baseline, the group is statistical noise; when it sits clearly off-baseline, that is signal. |
# | Cramér's V | Strength of association between a categorical feature and the target, in [0–1]. < 0.1 negligible / 0.1–0.3 small / > 0.3 worth keeping. |
# | Cohen's d | Standardized separation between fraud vs non-fraud distributions for a numeric feature. < 0.2 negligible. |
# | Octet1/2/3 | Three IP cardinality tiers: /8 region (max 256) · /16 ISP / DC (max 65k) · /24 neighborhood (max 16M). |
# | High-cardinality | A column whose unique count is close to the row count (identifier). Excluded from the model; only used as a rule-based filter. |
# | Leakage | A feature that carries information not yet available at prediction time, or that is sourced directly / indirectly from the target. Train metrics look great, production fails. M2 audits via adversarial validation + temporal hold-out. |
# | Multicollinearity | Two or more features are linear combinations of each other (identity holds tightly or correlation near 1). Linear-model coefficients become unstable (sign flips, implausible magnitudes); tree models split repeatedly on the same signal. Rule: drop the derived feature. |
#
# #### Assumptions (the dataset ships no data dictionary)
#
# - `account_age` unit = days (range 0–2000 fits ~5 years of history).
# - `transaction_type`: `deposit` / `transfer` = inflow, `purchase` / `withdrawal` = outflow (inferred from the accounting identity in §X.7).
# - `transaction_timestamp` is date-only — no time-of-day — so velocity features are capped at daily resolution.
# - 100% of customers are in the USA (state codes extracted from the address field).
# - Class balance 50.1% is unusual versus a real bank (~0.5–1%) → suspect pre-balanced / over-sampled data.
#
# #### Descriptive Q&A
#
# | Question | Answer |
# |---|---|
# | Is the fraud rate trending up or down? | No. First-3-month avg 50.7% vs last-3-month avg 51.1%; monthly range 48.9–51.8% (spread < 3pp). |
# | Are active customers trending? | No. 200 customers are fixed across 3 years — no churn, no acquisition. |
# | Any weekend / payday / holiday pattern? | No. Day-of-week + day-of-month + week-of-year all stay within ±0.5pp of baseline. |
# | Is the class balance plausible? | 50.1% (vs real-bank ~0.5–1%) → signature of synthetic or pre-balanced data. The model may end up meaningless. |
# | Multicollinearity risk? | `account_balance_after = before ± amount` (identity holds 99.9%) — `after` is a deterministic linear combination, carrying no new information. Drop `after` to avoid unstable linear-model coefficients + redundant tree splits. True target leakage (temporal / rolling-join) gets its own audit in M2. |
#

# #### Diagnostic per feature
#
# | Feature | Top group | Bottom group | Spread | Verdict |
# |---|---|---|---|---|
# | transaction_type (4) | deposit 50.4% | withdrawal 49.6% | 0.8pp | No meaningful difference. Every channel carries equal risk. |
# | transaction_device (3) | desktop 50.3% | mobile 49.9% | 0.4pp | No meaningful difference. Real banks usually see mobile 2–5× higher than desktop. |
# | merchant_category (6) | clothing 51.0% | entertainment 49.2% | 1.8pp | No meaningful difference. Real banks usually see gambling / crypto 5–10× higher than grocery. |
# | demo_state (42) | HI 53.4% | FL 47.3% | 6.1pp | Weak (V ~ 0.05). Spread is wider here but not enough to ship a rule. |
# | ip_octet1 (222) | oct173 57.4% | oct174 42.1% | 15.3pp | Random spike. Deep-dive into oct173: traffic spreads evenly across 4 tx_types + 3 devices + 321 days; the top state has only 11 tx → no concentration. |
# | Hosting / DC (6 ranges) | GCP 51.9% | AWS 47.8% | 4.1pp | No DC-redirect bias. Real banks would expect hosting fraud to run 3–5× retail. |
#
# #### Multi-feature combinations — looking for non-random patterns
#
# - `merchant_category × transaction_device` (18 combinations, n ≥ 100): top `clothing + mobile` 51.7% vs bottom `entertainment + mobile` 47.8%, range 3.88pp.
# - `octet1 × state × device` (20,080 combinations, n ≥ 30): **0 combinations exceed 15pp spread.**
# - Five IP-based behavior patterns (homogeneous /16 + spike /8 + phone-farm /24 + octet1 extremes + 3-way combination): **5/5 empty — every IP / octet level shows the high-cardinality, no-signal pattern.**
#
# #### Final belief
#
# - The dataset is mostly uniform-distributed with near-maximum entropy and little skew, which makes it hard to predict — there is no specific pattern to exploit, just near-pure randomness (closer to rolling six dice than to real-world transaction behavior).
# - Expected model performance: **PR-AUC ~ 0.5** (close to random). The problem may end up meaningless: a model needs bias / pattern / skew to learn against, but a uniform target gives it nothing to lean on.
# - Therefore the value of this project is in **process demonstration** — pipeline ownership + diagnostic discipline + the discipline to surface "Data Unfit for ML" — rather than on absolute PR-AUC.
#

# #### Data preprocessing snapshot
#
# | # | Trap | Magnitude | Action |
# |---|------|-----------|--------|
# | 1 | Case-typo across 3 categorical columns | 125 rows | lower + strip to merge variants (§X.5) |
# | 2 | demographics stored as Python-repr dict | 91/200 dict-strings, 109 NaN | `ast.literal_eval` → expand 5 `demo_*` columns + `has_demographics` flag (§X.3) |
# | 3 | UA cardinality far too high | 78,828 unique | drop raw, parse into 5 `ua_*` columns (§X.4) |
# | 4 | IP cardinality far too high | 100k unique | drop raw, derive 3 octet tiers (§X.10) |
# | 5 | NaT `transaction_timestamp` | 28 rows | impute with the customer-mode date + flag (§X.8) |
# | 6 | Negative `account_balance_before` / `after` | ~100k rows | enumerate 7 business-logic cases → case 3 overdraft (6,272) becomes a feature; case 4 sign-typo on `after` (18) auto-fixed; flag 97 unresolvable cases (§X.6) |
# | 7 | Negative `transaction_amount` sign typo | 42 rows | rule-based validation against inflow / outflow logic → 42/42 confirmed → auto-fix `abs(amount)` + flag (§X.6.5) |
# | 8 | `account_balance_after` is redundant | identity holds 99.9% | drop at train time, derive `balance_pct_change = amount / before` (§X.7). *Why:* the identity `after = before ± amount` holds 99.9% of the time, so `after` is a deterministic linear combo of `before` + `amount` carrying no new information. Keeping all three would destabilize linear-model coefficients and cause redundant tree splits, so drop the derived feature. *Note:* this is multicollinearity, not target leakage. True leakage audit (temporal split + rolling-window join + adversarial validation) moves to M2. |
# | 9 | Demographic age sanity (< 16 or > 80) | boolean flag | `flag_demo_age_suspicious` (§X.9) |
# | 10 | Referential integrity | 0 orphan | every `customer_id` / `merchant_id` in the fact table is present in the dim tables (§X.11) |

# #### Categorical-feature filter (which ones survive into the model)
#
# Drop features with cardinality high enough — or business meaning thin enough — that the model would memorize them instead of learning:
#
# | Column | Cardinality | Action |
# |---|---|---|
# | `customer_id`, `transaction_id`, `merchant_id` | PK / FK | Exclude from the model. |
# | `ip_address` | 100k unique = 1 per tx | Exclude. Use only as a blacklist key (DC range / proxy / known-fraud IP). |
# | `ip_octet3` | 99,638 unique | Exclude. Only useful to flag cases with ≥ 5 customers on the same /24 — none exist here. |
# | `ip_octet2` | 47,146 unique | Exclude. Only useful to flag users seen on 1–2 ISP-DCs in a single day — none here. |
# | `user_agent` raw | 78,828 unique | Exclude. Use only as a blacklist key when matching known bot UA strings. |
#
# **Features kept for the model:** `ip_octet1` (222 unique) + parsed UA `device | os | browser` (≤ 25 combinations) + `demo_state` (42 unique) + `transaction_type` + `transaction_device` + `payment_method` + `merchant_category` + numeric features (`amount`, `balance_pct_change`, `account_age`, `demo_age`).

# %% [markdown]
# ## VI. Helper Functions
#
# >  Reusable functions for cache I/O (data + charts). Each helper does one thing — the principle is to separate code logic from the business narrative.

# %% Helpers -IO
def _safe_name(s):
    """Build a filesystem-safe filename prefix (max 64 chars, alphanumeric only)."""
    return "".join(c if c.isalnum() else "_" for c in str(s))[:64]


def save_fig(name):
    """Save current matplotlib figure to SAVE_DIR at 120 dpi."""
    plt.tight_layout()
    p = os.path.join(SAVE_DIR, f"{_safe_name(name)}.png")
    plt.savefig(p, bbox_inches="tight", dpi=120)
    return p


def save_csv(df, name):
    """Persist a dataframe (with index) to SAVE_DIR as CSV."""
    p = os.path.join(SAVE_DIR, f"{_safe_name(name)}.csv")
    df.to_csv(p, index=True)
    return p


# %% Helpers -overview, cardinality, profiling
ID_LIKE_COLS = {"customer_id", "merchant_id", "transaction_id", "ip_address", "user_agent"}


def overview(df, label=""):
    """Shape, dtype breakdown, missing summary, dup count, head sample, dict-like detection."""
    info = {
        "rows": len(df),
        "cols": df.shape[1],
        "dup_rows": int(df.duplicated().sum()),
    }
    dtypes = df.dtypes.astype(str).value_counts().rename_axis("dtype").reset_index(name="count")
    missing = (
        df.isna().sum().to_frame("missing")
        .assign(pct=lambda x: (x["missing"] / len(df) * 100).round(2))
        .query("missing > 0").sort_values("missing", ascending=False)
    )
    print(f"\n[{label}]")
    print(info)
    df.info()
    if not missing.empty:
        print("\nMissing:\n", missing)
    else:
        print("\nNo missing values")
    print("\nDtypes:\n", dtypes)
    print("\nHead(5):")
    print(df.head(5))

    dict_cols = []
    for col in df.select_dtypes(include="object").columns:
        sample = df[col].dropna()
        if sample.empty:
            continue
        v = sample.iloc[0]
        if isinstance(v, str) and v.strip().startswith("{"):
            dict_cols.append(col)
    if dict_cols:
        print(f"\nDict-like columns: {dict_cols}")
    return info, missing


def value_counts_pct(s, top_n=15, dropna=False):
    """Return value_counts table augmented with relative proportion (%)."""
    vc = s.value_counts(dropna=dropna).head(top_n)
    pct = (vc / vc.sum() * 100).round(2)
    return pd.concat([vc.rename("count"), pct.rename("pct")], axis=1)


def scan_categorical(df, top_n=10, skip_cols=None):
    """Print per-column cardinality + top values + proportion for object/category columns."""
    skip = (skip_cols or set()) | ID_LIKE_COLS
    out = {}
    for col in df.select_dtypes(include=["object", "category", "string"]).columns:
        if col in skip:
            continue
        n_unique = df[col].nunique(dropna=True)
        n_null = df[col].isna().sum()
        print(f"\n--- [{col}] unique={n_unique}, null={n_null} ---")
        print(value_counts_pct(df[col], top_n=top_n))
        out[col] = (n_unique, n_null)
    return out


def case_typo_audit(df, label=""):
    """Detect spelling/case variants of the same canonical value in object columns."""
    print(f"\n# {label} -case/typo audit #")
    issues = {}
    for col in df.select_dtypes(include=["object", "string"]).columns:
        if col in ID_LIKE_COLS:
            continue
        s = df[col].dropna().astype(str)
        if s.empty:
            continue
        n_raw = s.nunique()
        n_norm = s.str.lower().str.strip().nunique()
        if n_raw == n_norm:
            print(f"  [{col}] OK ({n_raw} unique)")
            continue
        print(f"  [{col}] {n_raw} raw vs {n_norm} normalized -> {n_raw - n_norm} variant")
        norm = s.str.lower().str.strip()
        for nv in norm.unique():
            mask = norm == nv
            variants = s[mask].value_counts()
            if len(variants) > 1:
                print(f"    '{nv}': {variants.to_dict()}")
        issues[col] = (n_raw, n_norm)
    return issues


# %% Helpers -null normalize, ID type fix
NULL_VARIANTS = {"nan", "NaN", "None", "N/A", "n/a", "", "none", "null", "NULL"}


def normalize_nulls(df, cols=None):
    """Replace common null sentinel strings with pd.NA."""
    cols = cols or list(df.columns)
    for col in cols:
        if col in df.columns:
            df[col] = df[col].replace(NULL_VARIANTS, pd.NA)
    return df


def to_clean_id(s):
    """Coerce identifier column to nullable string ('1', '2', ... or None)."""
    return s.apply(lambda x:
        None if pd.isna(x) or str(x).strip() in ("", "nan", "None")
        else str(int(float(x))) if isinstance(x, (int, float, np.integer, np.floating))
        else str(x).strip())


# %% Helpers -user_agent breakdown (using user-agents lib)
def parse_ua_series(s):
    """Parse a Series of UA strings into 5 columns: os, os_version, browser, browser_version, is_mobile."""
    rows = []
    for ua in s:
        try:
            u = ua_parse(ua) if isinstance(ua, str) else None
            if u:
                rows.append((
                    u.os.family,
                    u.os.version_string or None,
                    u.browser.family,
                    u.browser.version_string or None,
                    int(u.is_mobile or u.is_tablet),
                ))
            else:
                rows.append((None, None, None, None, 0))
        except Exception:
            rows.append((None, None, None, None, 0))
    return pd.DataFrame(
        rows,
        columns=["ua_os", "ua_os_version", "ua_browser", "ua_browser_version", "ua_is_mobile_or_tablet"],
        index=s.index,
    )


# %% Helpers -bivariate analysis with significance test
def bivariate_cat_vs_target(df, col, target="is_fraud", top_n=15, alpha=0.05):
    g = (df.groupby(col)[target]
           .agg(count="count", fraud_count="sum", fraud_rate="mean")
           .sort_values("fraud_rate", ascending=True).head(top_n))
    g["fraud_rate_pct"] = (g["fraud_rate"] * 100).round(2)
    g["ci_half"] = 1.96 * np.sqrt(g["fraud_rate"] * (1 - g["fraud_rate"]) / g["count"]) * 100
    baseline = df[target].mean() * 100
    overall_p = df[target].mean()

    ct = pd.crosstab(df[col], df[target])
    chi2, p, dof, _ = stats.chi2_contingency(ct)
    n = ct.values.sum()
    cramers_v = np.sqrt(chi2 / (n * (min(ct.shape) - 1))) if min(ct.shape) > 1 else 0
    sig = "significant" if p < alpha else "not significant"
    chi2_threshold = stats.chi2.ppf(1 - alpha, dof) if dof > 0 else np.nan

    save_csv(g, f"bivar_{col}_vs_{target}")

    y_pos = np.arange(len(g))
    fig, ax = plt.subplots(figsize=(9, max(2.5, 0.4 * len(g) + 1.5)))
    ax.errorbar(g["fraud_rate_pct"], y_pos, xerr=g["ci_half"],
                fmt="o", color=NAVY, ecolor=TEAL, elinewidth=2, capsize=4, markersize=8)
    ax.axvline(baseline, ls="--", color=PINK, linewidth=2, label=f"baseline {baseline:.2f}%")
    ax.set_yticks(y_pos)
    ax.set_yticklabels([f"{idx}  (n={int(c):,})" for idx, c in zip(g.index, g["count"])])
    ax.set_xlabel("fraud rate (%)")
    ax.set_title(f"{col} - fraud rate +/- 95% CI  |  chi2={chi2:.2f}, p={p:.2e} ({sig}), V={cramers_v:.3f}")
    ax.legend(loc="best")
    save_fig(f"bivar_{col}_vs_{target}")
    plt.show()

    # 1-line takeaway: spread vs noise floor + V verdict
    spread = g["fraud_rate_pct"].max() - g["fraud_rate_pct"].min()
    n_avg = int(g["count"].mean())
    n_min = int(g["count"].min())
    sd_grp = np.sqrt(overall_p * (1 - overall_p) / n_avg) * 100
    overlap = ((g["fraud_rate_pct"] - g["ci_half"] <= baseline) &
               (g["fraud_rate_pct"] + g["ci_half"] >= baseline)).sum()
    z_spread = spread / sd_grp if sd_grp > 0 else 0
    # Verdict: prioritise keeping the feature into M3 (tree model + feature importance re-evaluates via interaction)
    if cramers_v < 0.05 and overlap == len(g):
        take = f"main-effect: no meaningful difference (spread ~{z_spread:.1f} SD, every group CI overlaps the baseline fraud rate; statistically negligible). Pass to M3 so tree model can test interactions — do NOT drop here."
    elif cramers_v < 0.1:
        take = f"weak main-effect (V={cramers_v:.3f}). M3 candidate, expect small main effect; tree models may pick it up via interaction."
    elif cramers_v < 0.3:
        take = f"small effect (V={cramers_v:.3f}). Keep as M3 main feature; pay attention to groups whose CI sits outside the baseline to identify the specific risk segment."
    else:
        take = f"medium-to-large effect (V={cramers_v:.3f}). Strong main feature; investigate distribution before M3."
    print(f"  spread {g['fraud_rate_pct'].min():.2f}-{g['fraud_rate_pct'].max():.2f}% ({spread:.2f}pp), SD/grp {sd_grp:.2f}%, groups whose CI band overlaps baseline (statistically negligible) {overlap}/{len(g)}")
    print(f"  chi2={chi2:.2f} vs threshold {chi2_threshold:.2f} (df={dof}), p={p:.2e}, V={cramers_v:.4f}")
    print(f"  -> {take}")

    return g, {"chi2": chi2, "p_value": p, "dof": dof, "cramers_v": cramers_v,
               "spread_pp": round(spread, 3), "n_min": n_min, "significant": p < alpha}


def bivariate_num_vs_target(df, col, target="is_fraud", bins=40, alpha=0.05):
    f = df[df[target] == 1][col].dropna()
    nf = df[df[target] == 0][col].dropna()
    if len(f) < 2 or len(nf) < 2:
        print(f"[{col}] insufficient n for test")
        return None

    t_stat, p = stats.ttest_ind(f, nf, equal_var=False)
    pooled_std = np.sqrt(((len(f) - 1) * f.var() + (len(nf) - 1) * nf.var()) / (len(f) + len(nf) - 2))
    cohen_d = (f.mean() - nf.mean()) / pooled_std if pooled_std > 0 else 0
    sig = "SIGNIFICANT" if p < alpha else "not significant"
    effect = "negligible" if abs(cohen_d) < 0.2 else "small" if abs(cohen_d) < 0.5 else "medium" if abs(cohen_d) < 0.8 else "large"

    fig, axes = plt.subplots(1, 2, figsize=(13, 4))
    axes[0].hist(nf, bins=bins, alpha=0.5, label=f"non-fraud (n={len(nf)})", color=TEAL, density=True)
    axes[0].hist(f,  bins=bins, alpha=0.5, label=f"fraud (n={len(f)})",     color=PINK, density=True)
    axes[0].legend(); axes[0].set_xlabel(col); axes[0].set_title(f"{col} distribution by class")

    axes[1].boxplot([nf, f], labels=["non-fraud", "fraud"])
    axes[1].set_title("boxplot by class")

    plt.suptitle(f"{col} | t={t_stat:.2f}, p={p:.2e} ({sig}), Cohen's d={cohen_d:+.3f} ({effect})")
    save_fig(f"bivar_{col}_vs_{target}")
    plt.show()

    diff = f.mean() - nf.mean()
    print(f"  fraud:     mean {f.mean():>10,.2f}  sd {f.std():>10,.2f}  n={len(f):,}")
    print(f"  non-fraud: mean {nf.mean():>10,.2f}  sd {nf.std():>10,.2f}  n={len(nf):,}")
    print(f"  diff = {diff:+,.2f}, pooled_sd = {pooled_std:,.2f}, t={t_stat:.2f}, p={p:.2e}, d={cohen_d:+.4f}")
    if abs(cohen_d) < 0.05:
        take = "fraud vs non-fraud distributions overlap almost entirely on the main effect. Pass to M3 to test interaction + nonlinear effects (e.g. amount-quantile × tx_type)."
    elif abs(cohen_d) < 0.2:
        take = f"d={cohen_d:+.3f} negligible main effect. Low-priority M3 candidate; tree models may still exploit it via interaction."
    elif abs(cohen_d) < 0.5:
        take = f"d={cohen_d:+.3f} small effect. Keep as M3 main feature; check distribution split to understand which value range fraud clusters in."
    else:
        take = f"d={cohen_d:+.3f} medium-to-large effect. Strong main feature; investigate distribution carefully before M3."
    print(f"  -> {take}")
    return {"t_stat": t_stat, "p_value": p, "cohen_d": cohen_d, "effect": effect,
            "fraud_mean": f.mean(), "non_fraud_mean": nf.mean(), "significant": p < alpha}


def line_plot_with_baseline(df, dim_time, value, window=10, baseline_label="overall mean",
                            highlight_anomaly=True, title="", color=NAVY):
    s = df.set_index(dim_time)[value].sort_index()
    rolling = s.rolling(window).mean()
    baseline = s.mean()
    fig, ax = plt.subplots(figsize=(11, 4))
    ax.scatter(s.index, s.values, s=8, alpha=0.4, color=color, label="raw")
    ax.plot(rolling.index, rolling.values, color=PINK, linewidth=2, label=f"rolling-{window} mean")
    ax.axhline(baseline, ls="--", color="#888", label=f"{baseline_label} = {baseline:.2f}")

    if highlight_anomaly:
        # mark points > 3-sigma from rolling mean
        residual = s - rolling
        sigma = residual.std()
        anomalies = s[(residual.abs() > 3 * sigma)]
        if len(anomalies) > 0:
            ax.scatter(anomalies.index, anomalies.values, s=40, color="red",
                       marker="x", label=f"|residual|>3σ (n={len(anomalies)})")

    ax.set_title(title)
    ax.set_ylabel(value); ax.set_xlabel(dim_time)
    ax.legend(loc="best")
    save_fig(f"line_{value}_{dim_time}")
    plt.show()
    return baseline, rolling


# %% [markdown]
# ## VII. Overview Snapshot (raw, pre-preprocess)
#
# >  Shape / dtype / missing / sample. The goal is a quick scan to decide which preprocess steps in Section X are needed. This is *evidence layer 1*; the univariate scan in Section VIII is *evidence layer 2*.
#
# %% Overview per table
ov_c, miss_c = overview(customers,    "customers")
ov_m, miss_m = overview(merchants,    "merchants")
ov_t, miss_t = overview(transactions, "transactions")

# %% [markdown]
# **From the overview snapshot above, here are some notes as follows:**
#
# 1. `customers` table has 200 rows and 3 columns. The `customer_demographics` field is missing on 109/200 rows (~54.5%); the remaining 91 are stored as Python-repr dict-strings — needs parse + flatten in §X.3.
# 2. `merchants` table has 100 rows and 2 columns. The `merchant_category` field has 6 unique values (health / grocery / etc.) and is fully populated.
# 3. `transactions` table has 100,000 rows and 9 columns. The `account_balance_after` column shows a deeper negative range than `account_balance_before`, which signals overdraft / dirty rows that §X.6 enumerates with a 7-case business-logic table.
# 4. `transaction_timestamp` has 28 NaT rows (0.03%) — §X.8 imputes each with the customer's mode date so we keep the row volume.
# 5. `merchant_id` is NaN on ~75% of transaction rows — that is expected because only `purchase` transactions touch a merchant; `transfer` / `deposit` / `withdrawal` do not.


# %% [markdown]
# **Pre-preprocess merge** — `df_full_raw` = light 3-table join on RAW data (no lowercase, no sign-fix, no demographics expand yet). Univariate + Balance scans below run on `df_full_raw` to surface true distribution shape + dirty cardinality variants (e.g. `MOBILE` vs `mobile`) — these become the evidence for each preprocess sub-action in §X.

# %% Pre-preprocess merge (df_full_raw)
df_full_raw = (transactions
               .merge(customers,  on="customer_id",  how="left")
               .merge(merchants,  on="merchant_id",  how="left"))
print(f"df_full_raw shape: {df_full_raw.shape}")
print(f"columns ({len(df_full_raw.columns)}): {list(df_full_raw.columns)}")

# %% [markdown]
# ## VIII. Univariate Snapshot (raw, pre-preprocess)
#
# >  Flat-cut snapshot on `df_full_raw` (still pre-preprocess). The goal is to see distribution shape + cardinality + dirty variants BEFORE cleaning, so each of the 11 preprocess sub-actions in Section X has a visible justification. Categorical scan shows count + top values; numeric scan shows shape (skew / kurtosis / CV) to spot synthetic-uniform vs real-world patterns.
#


# %% IX.A -Categorical cardinality + proportion (flat snapshot)
print("\n# df_full_raw -categorical scan #")
scan_categorical(df_full_raw, top_n=10)

# %% IX.B -Numeric distribution (flat -no class split, no test)
NUMERIC_COLS_TO_PLOT = [
    "transaction_amount",
    "account_balance_before", "account_balance_after",
    "account_age",
]


def describe_shape(s, col):
    s = s.dropna()
    mean, median, sd = s.mean(), s.median(), s.std()
    cv = sd / mean * 100 if mean != 0 else np.nan
    skew, kurt = s.skew(), s.kurtosis()
    q1, q3 = s.quantile([0.25, 0.75])
    iqr = q3 - q1
    if abs(kurt + 1.2) < 0.3 and abs(skew) < 0.2:
        shape = "UNIFORM-like"
    elif abs(kurt) < 0.5 and abs(skew) < 0.3:
        shape = "near-NORMAL"
    elif skew > 0.5:
        shape = f"RIGHT-SKEWED (skew={skew:.2f})"
    elif skew < -0.5:
        shape = f"LEFT-SKEWED (skew={skew:.2f})"
    else:
        shape = f"mixed (skew={skew:.2f}, kurt={kurt:.2f})"
    print(f"[{col}] n={len(s):,}  mean={mean:.1f}  median={median:.1f}  sd={sd:.1f}  CV={cv:.0f}%  skew={skew:+.2f}  kurt={kurt:+.2f}  -> {shape}")
    return {"col": col, "n": len(s), "mean": mean, "median": median, "sd": sd, "cv_pct": cv,
            "skew": skew, "kurt": kurt, "shape": shape}


shape_records = []
for col in NUMERIC_COLS_TO_PLOT:
    if col in df_full_raw.columns:
        s = df_full_raw[col].dropna()
        if len(s) == 0:
            continue
        fig, axes = plt.subplots(1, 2, figsize=(13, 3.5))
        axes[0].hist(s, bins=40, color=TEAL, alpha=0.7, edgecolor=NAVY)
        axes[0].axvline(s.mean(), ls="--", color=PINK, linewidth=2, label=f"mean={s.mean():.0f}")
        axes[0].axvline(s.median(), ls=":", color=NAVY, linewidth=2, label=f"median={s.median():.0f}")
        axes[0].set_title(f"{col}"); axes[0].set_xlabel(col); axes[0].legend()
        axes[1].boxplot(s, vert=False); axes[1].set_title("boxplot")
        save_fig(f"univariate_{col}")
        plt.show()
        shape_records.append(describe_shape(s, col))

shape_df = pd.DataFrame(shape_records).set_index("col")
print("\n[distribution shape summary]")
print(shape_df.round(2))
save_csv(shape_df, "distribution_shape_summary")

# %% [markdown]
# **From the univariate distribution shape summary above, here are some notes as follows:**
#
# 1. All four numeric features (`transaction_amount`, `account_balance_before`, `account_balance_after`, `account_age`) sit at CV ~55–65% with kurtosis ≈ −1.2 and skew ≈ 0. That signature corresponds to a UNIFORM-like shape, not the long-tailed shapes a real bank typically sees.
# 2. Real bank data is normally **right-skewed** on `transaction_amount` (a few high-ticket transactions create a Pareto tail) and on `account_balance_*` (long tail of wealthier accounts), and **clustered** on `account_age` (a few age cohorts dominate).
# 3. Seeing every feature uniform together is the signature of `random.uniform()` data generation — the dataset looks synthetic.
# 4. This conclusion is reinforced in §XII bivariate (no Cramér's V > 0.1, no Cohen's d > 0.1) and §XII.D robustness (no 2-way interaction, no entity-level cluster).
# 5. **M3 implication**: do not lean on individual numeric features for separation. Tree models still get value from non-linear splits + interaction; calibration becomes the work that pays back.

# %% [markdown]
# ## IX. Class Balance + Temporal (raw)
#
# >  Check label distribution + temporal pattern BEFORE preprocess. Class balance has to surface early so M2/M3 know whether resampling is needed; temporal pattern checks seasonal / payday spikes (real fraud usually clusters on weekends + payday). A flat pattern with no cycle is a synthetic-data signature.
#
# **The three questions to answer here:** is the label distribution balanced? Does the time-series fraud rate show trend / seasonality / structural breaks? Does transaction volume correlate with fraud rate? If the label is unusually balanced (vs a real bank's 0.5–1%), downstream calibration / sampling / split strategy has to react. A flat time-series with no cycle is a synthetic-or-random signature.

# %%
fraud_rate = transactions["is_fraud"].mean()
print(f"is_fraud distribution:\n{transactions['is_fraud'].value_counts()}")
print(f"\nFraud rate: {fraud_rate * 100:.2f}%")
print(f"Imbalance ratio (legit:fraud): {(1 - fraud_rate) / fraud_rate:.2f}:1")

# Daily aggregation
daily = (transactions.dropna(subset=["transaction_timestamp"])
         .groupby("transaction_timestamp")
         .agg(n_tx=("is_fraud", "count"),
              n_fraud=("is_fraud", "sum"),
              fraud_rate=("is_fraud", "mean"))
         .reset_index())

fr_baseline, fr_rolling = line_plot_with_baseline(
    daily, dim_time="transaction_timestamp",
    value="fraud_rate", window=14,
    baseline_label="overall fraud rate",
    title="Daily fraud rate (730 days) -rolling 14d vs baseline",
    color=NAVY,
)
n_baseline, n_rolling = line_plot_with_baseline(
    daily, dim_time="transaction_timestamp", value="n_tx", window=14,
    baseline_label="overall mean tx/day",
    title="Daily transaction count (730 days) -rolling 14d vs baseline",
    color=NAVY,
)

def count_3sigma_outliers(series_raw, series_rolling):
    residual = series_raw - series_rolling
    sigma = residual.std()
    return int((residual.abs() > 3 * sigma).sum()), sigma

fr_out, fr_sigma = count_3sigma_outliers(daily["fraud_rate"], daily["fraud_rate"].rolling(14).mean())
n_out,  n_sigma  = count_3sigma_outliers(daily["n_tx"],       daily["n_tx"].rolling(14).mean())
fr_corr = daily[["n_tx", "fraud_rate"]].corr().iloc[0, 1]
print(f"\nDaily fraud_rate: {fr_out} days with |residual| > 3σ (σ={fr_sigma:.4f}) — Gaussian expectation is ~2/730.")
print(f"Daily n_tx      : {n_out} days with |residual| > 3σ (σ={n_sigma:.2f}). Mean={daily['n_tx'].mean():.0f} tx/day, sd={daily['n_tx'].std():.1f}.")
print(f"Volume × Fraud-rate correlation (Pearson): {fr_corr:+.3f}")


# %% [markdown]
# **From the class-balance + daily-trend output above, here are some notes as follows:**
#
# 1. The fraud rate sits at ~50.1% — perfectly balanced. Real banks usually see 0.5–1% fraud, so this dataset is either synthetically oversampled before delivery or labelled randomly. M2 runs adversarial validation to check for cross-split leakage and decides whether to re-sample for production calibration.
# 2. Volume averages ~137 transactions per day and stays flat across all 730 days — no trend, no seasonality, no payday / weekend / holiday spike. The Pearson correlation between volume and fraud rate is ≈ 0, so the two series move independently.
# 3. Daily fraud-rate residuals show only ~2 outliers above 3σ, exactly the Gaussian expectation for 730 days (730 · 0.0027 ≈ 2). The residuals behave like white noise — no anomaly cluster to investigate.
# 4. **M2 implication**: keep the 50/50 split for training stability, but record the realistic production prior (5%) for the calibration step at M4.

# %% Time decomposition (day-of-week, day-of-month, week-of-year)
tx_clean = transactions.dropna(subset=["transaction_timestamp"]).copy()
tx_clean["dow"] = tx_clean["transaction_timestamp"].dt.dayofweek
tx_clean["dom"] = tx_clean["transaction_timestamp"].dt.day
tx_clean["is_weekend"] = (tx_clean["dow"] >= 5).astype(int)
tx_clean["week_of_year"] = tx_clean["transaction_timestamp"].dt.isocalendar().week

fig, axes = plt.subplots(1, 3, figsize=(16, 4))
baseline_pct = fraud_rate * 100

for ax, (key, label, xticks) in zip(
    axes,
    [("dow", "day-of-week", ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]),
     ("dom", "day-of-month", None),
     ("week_of_year", "week-of-year", None)]
):
    grouped = tx_clean.groupby(key)["is_fraud"]
    rate = grouped.mean() * 100
    n_per = grouped.count()
    # 95% CI cho fraud rate per cycle bin
    ci_half = 1.96 * np.sqrt(rate / 100 * (1 - rate / 100) / n_per) * 100

    ax.plot(rate.index, rate.values, marker="o", color=NAVY, linewidth=2)
    ax.fill_between(rate.index, rate.values - ci_half, rate.values + ci_half,
                    color=TEAL, alpha=0.25, label="±95% CI")
    ax.axhline(baseline_pct, ls="--", color=PINK, linewidth=1.5,
               label=f"baseline {baseline_pct:.2f}%")
    ax.set_title(f"Fraud rate by {label}")
    ax.set_ylabel("fraud rate (%)")
    ax.set_xlabel(label)
    if xticks:
        ax.set_xticks(range(len(xticks)))
        ax.set_xticklabels(xticks)
    ax.legend(loc="best", fontsize=8)

save_fig("fraud_rate_time_decomp")
plt.show()

print("Fraud rate weekday vs weekend:")
print(tx_clean.groupby("is_weekend")["is_fraud"].agg(["count", "mean"]).round(4))


# %% [markdown]
# **From the time-decomposition output above, here are some notes as follows:**
#
# 1. Day-of-week, day-of-month, and week-of-year each hover around the 50.11% baseline, and the ±95% CI covers the baseline at every single bin — none of the three cycles separates a high-fraud window.
# 2. No cycle stands out — neither weekend, start-of-month payday, nor end-of-year holiday — which contradicts how real-world fraud behaves (Fri–Sun spike, first-days-of-month bump after salary, holiday-season uplift on e-commerce).
# 3. This reinforces the §XII.C verdict: the dataset has no distinctive temporal structure, and fraud appears to be assigned independently of time. Time-based feature engineering at M3 will not lift PR-AUC meaningfully.

# %% [markdown]
# ## X. Preprocessing
#
# >  Each block answers one question: **which dirty pattern, and why this fix?** Order matters — normalize nulls first so later audits do not split the same meaning across `NaN` / `"None"` / `"N/A"`. The 11 steps are arranged by dependency chain.
#
# **Processing order:**
# 1. **Null semantic normalize** — coerce variants (`"N/A"`, `"null"`, `""`) into `pd.NA`.
# 2. **ID type fix** — `customer_id` / `merchant_id` / `transaction_id` from int to string (business meaning = identifier).
# 3. **Customer demographics expand** — `customer_demographics` dict-string -> flat columns (`demo_sex`, `demo_age`, `demo_address`, `demo_state`).
# 4. **User-agent breakdown** — raw UA 78k unique -> 5 canonical columns (`ua_os`, `ua_browser`, `ua_*_version`, `ua_is_mobile_or_tablet`).
# 5. **Case-typo audit + lowercase normalization** — runs AFTER UA + demographics expand, so derived columns get covered.
# 6. **Negative amount + 4-case balance enumeration + sign-flip fix** — actionable repair for records that should not be negative (`transaction_amount`, `account_balance_before`, `account_balance_after`).
# 7. **Account-balance accounting identity check** — prove `after = before ± amount` (multicollinear -> drop raw `after`).
# 8. **NaT timestamp imputation** — fill with customer-mode date; fallback per-tx-type mode date.
# 9. **Demographic age sanity** — flag `demo_age < 16` or `> 80`.
# 10. **IP geographic proxy** — derive `ip_octet1` (~222 unique) as a region proxy.
# 11. **Referential integrity** — orphan / unused FK check.

# %% [markdown]
# ### 1. Null semantic normalize - N/A / null / "" -> pd.NA
#
# > **Problem:** Overview above shows multiple text variants standing in for "empty" (`"N/A"`, `"null"`, `"None"`, whitespace, empty string). Collapse them to a single `pd.NA` sentinel so downstream `groupby` / `value_counts` / `merge` do not treat two-spellings-of-the-same-thing as two distinct groups.

# %% X.1 -Null semantic normalize
# Convert every null-sentinel string ('N/A', 'null', 'None', '', ...) to a unified pd.NA so that
# downstream groupby / value_counts do not split the same meaning into two distinct groups.
customers    = normalize_nulls(customers)
merchants    = normalize_nulls(merchants)
transactions = normalize_nulls(transactions)
print("Null variants normalized to pd.NA across 3 tables.")


# %% [markdown]
# ### 2. ID type fix - customer_id / merchant_id / transaction_id -> string
#
# > **Why:** an ID is an identifier (categorical), not a measurement. Casting to string dtype lets `numeric_summary` skip them automatically and keeps merge joins safe.

# %% X.2 -ID columns to nullable string
# %% [markdown]
# ### 3. Customer demographics expand - dict-string -> 5 flat cols + has_demographics flag
#
# > **Why:** 91/200 rows carry `customer_demographics` as a Python-repr dict (single-quote — not JSON). Parse with `ast.literal_eval` and flatten into columns so each field becomes an analysable feature.

# %% X.3 -Customer demographics expand (Python-repr dict -> flat columns)

# Helper: parse Python-repr dict-string (single-quote); fallback to JSON; empty dict on fail.
# Single-quote is Python repr, not standard JSON, so prefer ast.literal_eval.
def safe_dict_parse(val):
    """Parse Python-repr dict (single-quote) safely; return {} on failure."""
    if not isinstance(val, str) or pd.isna(val):
        return {}
    val = val.strip()
    if not val.startswith("{"):
        return {}
    try:
        return ast.literal_eval(val)
    except Exception:
        try:
            return json.loads(val.replace("'", '"'))
        except Exception:
            return {}


# Expand the dict-string into flat columns (prefix `demo_` to mark the source).
demo_expanded = customers["customer_demographics"].apply(safe_dict_parse).apply(pd.Series)
demo_expanded.columns = [f"demo_{c}" for c in demo_expanded.columns]
customers = pd.concat(
    [customers.drop(columns=["customer_demographics"]), demo_expanded], axis=1
)

# Use `has_demographics` as a standalone feature ("missing-as-meaningful" signal).
customers["has_demographics"] = customers["demo_sex"].notna().astype(int)

# Derive demo_age from demo_birthdate; snapshot = end of transaction date range (2023-04-17).
# This snapshot date must be re-derived if the data range changes.
if "demo_birthdate" in customers.columns:
    customers["demo_birthdate"] = pd.to_datetime(customers["demo_birthdate"], errors="coerce")
    snapshot = pd.Timestamp("2023-04-17")
    customers["demo_age"] = (
        ((snapshot - customers["demo_birthdate"]).dt.days / 365.25).round().astype("Int64")
    )


# Derive demo_state — extract the 2-letter US state code from the address tail (pattern "XX 12345").
# If the address does not match the pattern, return pd.NA to stay consistent with the other demo_* columns.
def parse_state(addr):
    if not isinstance(addr, str) or pd.isna(addr):
        return pd.NA
    m = re.search(r"\b([A-Z]{2})\s*\d{5}", addr)
    return m.group(1) if m else pd.NA


if "demo_address" in customers.columns:
    customers["demo_state"] = customers["demo_address"].apply(parse_state).astype("string")

# Unify null representation: every demo_* uses pd.NA (no mixing None / NaN / "None" string).
# Reason: consistent missing semantics so downstream groupby / value_counts / encoding does not split the same meaning into two.
DEMO_COLS = [c for c in customers.columns if c.startswith("demo_")]
for col in DEMO_COLS:
    if customers[col].dtype == "object":
        customers[col] = customers[col].astype("string")
    customers[col] = customers[col].replace(NULL_VARIANTS, pd.NA)

print(f"customers shape after expand: {customers.shape}")
print(f"\nhas_demographics distribution:")
print(customers["has_demographics"].value_counts())
print(f"\nNull count per demo_* column (should be consistent at 109 since all derived from same source row):")
print(customers[DEMO_COLS].isna().sum())
if "demo_sex" in customers.columns:
    print(f"\ndemo_sex distribution (top 5, dropna=False):")
    print(value_counts_pct(customers["demo_sex"], top_n=5))
if "demo_state" in customers.columns:
    print(f"\ndemo_state distribution (top 10, dropna=False):")
    print(value_counts_pct(customers["demo_state"], top_n=10))


# %% [markdown]
# **Finding (demographics)**:
# - 109/200 (54.5%) customers have no demographics — every `demo_*` column is uniformly `pd.NA` after the normalize.
# - This is *systematic missingness* (the same row misses all 4–5 demographic fields), not random per-field missingness.
# - **Two handling options for M3** (decide via feature importance + Cramer's V):
#   - **Option A — encode 'unknown'**: replace `pd.NA` with the category `"unknown"` for `demo_sex` / `demo_state` to keep the row in the model. Risk: the model may treat "unknown" itself as a risk class (true if fraud rate is higher on missing-demo rows).
#   - **Option B — drop demo_* and keep only the `has_demographics` flag**: drop every `demo_*`, keep only the binary flag. Risk: lose signal if demo_sex / demo_state is genuinely discriminative.
# - **Decision rule**: if Cramér's V of `has_demographics` exceeds Cramér's V of `demo_sex` / `demo_state` (in §XII bivariate) → Option B (flag is stronger than the category). Otherwise → Option A.


# %% [markdown]
# ### 4. User_agent breakdown - raw UA 78k unique -> ua_os / ua_browser / ua_*_version / is_mobile_or_tablet
#
# > **Why:** the raw user-agent string is too granular — 78,828 unique values out of 100k rows means cardinality is essentially the row count, useless for modelling. Flatten into 5 canonical dimensions (5–10 unique per dimension).

# %% X.4 -User_agent breakdown
# Parse the raw UA string into 5 canonical dimensions (os, os_version, browser, browser_version, is_mobile_or_tablet).
# Why: the raw UA has 78,828 unique values across 100k rows — a high-cardinality nightmare. Encoding raw would over-fit badly;
# decomposing into small cohort dimensions (5–10 unique per dimension) is the only way to make it model-ready.
ua_parsed = parse_ua_series(transactions["user_agent"])
transactions = pd.concat([transactions, ua_parsed], axis=1)

# Cast ua_os / ua_browser to string dtype + normalize None to pd.NA, consistent with the demo_* family.
for col in ["ua_os", "ua_os_version", "ua_browser", "ua_browser_version"]:
    if col in transactions.columns:
        transactions[col] = transactions[col].astype("string").replace(NULL_VARIANTS, pd.NA)

print(f"transactions shape after UA parse: {transactions.shape}")
print(f"\nTop 10 ua_os (dropna=False):\n{value_counts_pct(transactions['ua_os'], top_n=10)}")
print(f"\nTop 10 ua_browser (dropna=False):\n{value_counts_pct(transactions['ua_browser'], top_n=10)}")
print(f"\nua_is_mobile_or_tablet distribution:\n{value_counts_pct(transactions['ua_is_mobile_or_tablet'], top_n=5)}")

# Sanity check: parsed UA flag vs raw `transaction_device` column — expect high agreement;
# if mismatch is large, the two signal sources conflict and we keep both as features.
print("\nCross-check transaction_device vs ua_is_mobile_or_tablet (row-normalized):")
print(pd.crosstab(transactions["transaction_device"], transactions["ua_is_mobile_or_tablet"], normalize="index").round(3))


# %% [markdown]
# **Finding (UA breakdown)**:
# - `ua_os` top categories cover 95%+ rows (Windows, iOS, Mac OS X, Android, Linux, Other).
# - `ua_browser` top: Chrome / Safari / Firefox / IE / Opera / Edge — distribution does not match real-world share (real Chrome ~65%; here IE and Opera appear unusually heavy).
# - `transaction_device` (raw column) vs `ua_is_mobile_or_tablet` (parsed): if the cross-tab disagrees, the two signal sources conflict — keep both as features instead of dropping one.

# %% [markdown]
# ### 5. Case-typo audit + lowercase normalization — runs AFTER UA + demographics expand
#
# > **Why:** same-meaning-different-spelling variants (`TRANSFER` vs `transfer`) make chi-square split incorrectly. Lowercase + strip merges variants back into one category.

# %% X.5 -Case-typo audit + lowercase normalization
# Audit BEFORE: scan every object column to spot same-meaning-different-spelling variants
# (e.g. 'TRANSFER' vs 'transfer'). Runs after UA + demo expand so derived columns get covered.
case_typo_audit(transactions, "transactions BEFORE")
case_typo_audit(customers,    "customers BEFORE")
case_typo_audit(merchants,    "merchants BEFORE")

# Lowercase + strip on categorical columns known to have UPPERCASE variants.
# Not applied to ID columns (already skipped in audit) or free-text columns (none in this dataset).
CAT_LOWERCASE_TX = ["transaction_type", "payment_method", "transaction_device",
                    "ua_os", "ua_browser"]
for col in CAT_LOWERCASE_TX:
    if col in transactions.columns:
        transactions[col] = transactions[col].astype("string").str.lower().str.strip()

if "merchant_category" in merchants.columns:
    merchants["merchant_category"] = merchants["merchant_category"].astype("string").str.lower().str.strip()

if "demo_sex" in customers.columns:
    customers["demo_sex"] = customers["demo_sex"].astype("string").str.lower().str.strip()

# Audit AFTER: expect every `[col] OK (N unique)` — variants successfully merged.
print("\n--- AFTER lowercase + strip ---")
case_typo_audit(transactions, "transactions AFTER")


# %% [markdown]
# ### 6. Negative amount + 4-case balance enumeration + sign-flip fix
#
# > Business-logic enumeration to handle negative `transaction_amount` / `account_balance` values. The 4 cases (sign-typo / overdraft / withdraw-as-positive / data-error) split actionable repairs from conservative flags.

# %% X.6 -Negative amount + balance: business logic case enumeration & actionable fix
#
# Goal: classify every row by fintech-bank business logic — not just a blanket "negative" flag.
# Each case carries (a) interpretation, (b) decision: keep / fix / drop, (c) corresponding flag column.
#
# Sign convention (inferred from the accounting identity check in §X.7):
#   - Inflow  (transfer, deposit)   : after = before + amount  -> after typically > before
#   - Outflow (purchase, withdrawal): after = before - amount  -> after typically < before

# Build basic flags (keep raw cho audit)
transactions["flag_neg_amount"]         = (transactions["transaction_amount"]    < 0).astype(int)
transactions["flag_neg_balance_before"] = (transactions["account_balance_before"] < 0).astype(int)
transactions["flag_neg_balance_after"]  = (transactions["account_balance_after"]  < 0).astype(int)


# Case classifier with business logic — 7 cases covering every valid + dirty scenario.
def label_business_case(row):
    """
    Classify each transaction by business logic of fintech bank account flow.
    Sign convention: inflow (transfer/deposit) = +amount; outflow (purchase/withdrawal) = -amount.
    """
    b, a, amt, t = (
        row["account_balance_before"], row["account_balance_after"],
        row["transaction_amount"], row["transaction_type"]
    )
    if pd.isna(t) or pd.isna(b) or pd.isna(a) or pd.isna(amt):
        return "TH0.missing_field"

    abs_a, abs_b = abs(a), abs(b)
    out_match     = abs((b - amt) - a) < 0.01      # outflow identity
    in_match      = abs((b + amt) - a) < 0.01      # inflow identity (canonical)
    in_abs_match  = abs((b + amt) - abs_a) < 0.01  # inflow identity if `after` had its sign flipped to neg

    is_outflow = t in ("purchase", "withdrawal")
    is_inflow  = t in ("transfer", "deposit")

    # Both balances positive
    if a >= 0 and b >= 0:
        if is_outflow and out_match: return "TH1.outflow_normal_pos"
        if is_inflow  and in_match:  return "TH2.inflow_normal_pos"
        return "TH_other_pos_match_fail"

    # Before positive -> After negative (overdraft territory)
    if b >= 0 and a < 0:
        if is_outflow and out_match: return "TH3.outflow_overdraft_valid"
        # Inflow into a positive account should produce a positive `after`; if `after` is negative but |after| matches
        # before+amount, the minus sign on `after` is a typo — fix by abs() later (see C4)
        if is_inflow and in_abs_match: return "TH4.inflow_sign_typo_in_after"
        return "TH5.unmatched_b_pos_a_neg"

    # Before negative -> After positive (recover from overdraft)
    if b < 0 and a >= 0:
        return "TH6.recover_violation_dirty"

    # Both negative
    if b < 0 and a < 0:
        return "TH7.both_neg_dirty"

    return "TH_unknown"


# Apply classifier
transactions["business_case"] = transactions.apply(label_business_case, axis=1)

# Summary table with fraud rate + averages of the main metrics
print("[business_case distribution + fraud rate]")
case_summary = (transactions.groupby("business_case")
    .agg(count=("is_fraud", "count"),
         pct_total=("is_fraud", lambda x: round(len(x) / len(transactions) * 100, 3)),
         fraud_rate_pct=("is_fraud", lambda x: round(x.mean() * 100, 2)),
         avg_amount=("transaction_amount", "mean"),
         avg_before=("account_balance_before", "mean"),
         avg_after=("account_balance_after", "mean"))
    .sort_values("count", ascending=False)
    .round(2))
print(case_summary)
save_csv(case_summary, "business_case_summary")

# Cross-tab business_case x transaction_type to verify the mapping is correct
print("\n[business_case x transaction_type]")
print(pd.crosstab(transactions["business_case"], transactions["transaction_type"]))


# %% [markdown]
# ### Business logic interpretation per case
#
# | Case | Definition | Interpretation | Action |
# |------|-----------|----------------|--------|
# | **C1. outflow_normal_pos** (~43.7%) | b≥0, a≥0, out, b−amt=a | Normal outflow, balance remains positive after the transaction | Keep, no-op |
# | **C2. inflow_normal_pos** (~49.9%) | b≥0, a≥0, in, b+amt=a | Normal inflow | Keep, no-op |
# | **C3. outflow_overdraft_valid** (~6.3%) | b≥0 → a<0, out, b−amt=a | Valid: user with credit card / overdraft account spends past available balance → `after` is negative | Keep + flag `flag_balance_overdraft` (feature) |
# | **C4. inflow_sign_typo_in_after** (~18 rows) | b≥0 → a<0, in, b+amt=\|a\| | Inflow, but `account_balance_after` was entered with the wrong sign (real value = +abs). Fix: `after_corrected = abs(a)` | Auto-fix `account_balance_after` (column corrected) + flag `flag_after_sign_typo` |
# | **C5. unmatched_b_pos_a_neg** (~23 rows) | b≥0 → a<0, neither identity matches | Dirty: both amount and sign may be wrong | Flag `flag_balance_dirty`; M3 may drop |
# | **C6. recover_violation_dirty** (~33 rows) | b<0 → a≥0, identity violated | Dirty: account moves from negative to positive but the identity does not hold → likely amount sign error | Flag `flag_balance_dirty`; M3 may drop |
# | **C7. both_neg_dirty** (~2 rows) | b<0, a<0 | Dirty edge case | Flag `flag_balance_dirty`; M3 may drop |
# | **C_other_pos_match_fail** (~39 rows) | b≥0, a≥0, neither identity matches | Dirty within the positive range: either amount sign or value is off | Flag `flag_balance_dirty` |

# %% Apply actionable fix per case

# C4: fix account_balance_after typo (flip sign back to positive)
mask_th4 = transactions["business_case"] == "TH4.inflow_sign_typo_in_after"
transactions["account_balance_after_corrected"] = transactions["account_balance_after"]
transactions.loc[mask_th4, "account_balance_after_corrected"] = (
    transactions.loc[mask_th4, "account_balance_after"].abs()
)
transactions["flag_after_sign_typo"] = mask_th4.astype(int)

# Clean overdraft flag — only C3 is a valid feature, no dirty cases mixed in
transactions["flag_balance_overdraft"] = (
    transactions["business_case"] == "TH3.outflow_overdraft_valid"
).astype(int)

# Dirty flag — collects unresolvable cases as input for the drop decision in M3
DIRTY_CASES = {
    "TH5.unmatched_b_pos_a_neg",
    "TH6.recover_violation_dirty",
    "TH7.both_neg_dirty",
    "TH_other_pos_match_fail",
    "TH0.missing_field",
}
transactions["flag_balance_dirty"] = transactions["business_case"].isin(DIRTY_CASES).astype(int)

# Audit: fraud rate per action group after the fix
print("\n[action-group flags + fraud rate]")
for f in ["flag_balance_overdraft", "flag_after_sign_typo", "flag_balance_dirty"]:
    sub = transactions[transactions[f] == 1]
    base = transactions["is_fraud"].mean() * 100
    if len(sub) > 0:
        print(f"  {f}=1 (n={len(sub)}): fraud_rate={sub['is_fraud'].mean() * 100:.2f}% vs baseline {base:.2f}%")


# %% [markdown]
# Action: C3 → feature `flag_balance_overdraft`; C4 → auto-fix `account_balance_after_corrected = abs(a)`; C5–C7 + other → `flag_balance_dirty` (M3 compares keep+flag vs drop on PR-AUC).

# %% Negative `transaction_amount` analysis -rule-base test for sign typo
# Hypothesis: negative `amount` = sign typo (a real refund / reversal should sit on its own row with a reversed tx_type).
# Test: for each row with amount<0, apply the identity using abs(amount) along the direction implied by tx_type.
neg_df = transactions[transactions["transaction_amount"] < 0].copy()
print(f"Negative-amount rows: {len(neg_df)} / {len(transactions)} ({len(neg_df) / len(transactions) * 100:.3f}%)")
print("\n[breakdown per tx_type]")
print(neg_df.groupby("transaction_type").agg(
    count=("is_fraud", "count"),
    fraud_rate_pct=("is_fraud", lambda x: round(x.mean() * 100, 2)),
    avg_amount=("transaction_amount", "mean"),
).round(2))

# %% [markdown]
# ### 6.5. Auto-fix negative amount sign-typo
#
# > Rule-based test: if `account_balance_after = before + |amount|` (using the absolute value), the sign-typo hypothesis is confirmed; flip the sign back to positive. Applied on 42 rows and tracked via `flag_amount_sign_typo`.

# %% X.6.5 -Auto-fix negative amount typo

# Test identity with abs(amount) for each row with negative amount; flag rows where the identity holds to confirm a typo.
mask_neg = transactions["transaction_amount"] < 0
abs_amt = transactions["transaction_amount"].abs()
inflow  = transactions["transaction_type"].isin(["transfer", "deposit"])
outflow = transactions["transaction_type"].isin(["purchase", "withdrawal"])

# Inflow rule: after = before + abs(amount). Tolerance 0.01 cho float precision.
match_inflow_with_abs  = (
    ((transactions["account_balance_before"] + abs_amt) - transactions["account_balance_after"]).abs() < 0.01
)
# Outflow rule: after = before - abs(amount).
match_outflow_with_abs = (
    ((transactions["account_balance_before"] - abs_amt) - transactions["account_balance_after"]).abs() < 0.01
)

# Rows getting fixed: negative amount + identity holds with abs(amount) and matches the direction implied by tx_type.
mask_amount_typo = mask_neg & (
    (inflow  & match_inflow_with_abs) |
    (outflow & match_outflow_with_abs)
)

print(f"neg-amount: {mask_neg.sum()} total, {mask_amount_typo.sum()} auto-fix via abs(amt), {(mask_neg & ~mask_amount_typo).sum()} unfixable.")

# Audit trail: keep the raw value; ship `corrected` into a new column + flag.
transactions["transaction_amount_corrected"] = np.where(mask_amount_typo, abs_amt, transactions["transaction_amount"])
transactions["flag_amount_sign_typo"] = mask_amount_typo.astype(int)

# Sanity: identity holds for the corrected pair (both amount + after fix).
amt_c, b, a_c = transactions["transaction_amount_corrected"], transactions["account_balance_before"], transactions["account_balance_after_corrected"]
in_dir = transactions["transaction_type"].isin(["transfer", "deposit"])
post_fix = pd.Series(False, index=transactions.index)
post_fix[in_dir] = ((b + amt_c) - a_c).abs()[in_dir] < 0.01
post_fix[~in_dir] = ((b - amt_c) - a_c).abs()[~in_dir] < 0.01
print(f"Identity hold after both fixes: {post_fix.mean() * 100:.2f}% ({post_fix.sum()}/{len(transactions)}). Remaining {(~post_fix).sum()} dirty rows = TH5+6+7+other.")

# %% [markdown]
# ### 7. Account balance accounting identity - prove `after = before +/- amount`
#
# > **Why:** if the identity holds deterministically, `account_balance_after` is a linear combination of `before` + `amount` + `sign(transaction_type)` — multicollinear, so we drop it to avoid duplicating signal in the model.

# %% X.7 -`account_balance_after` = multicollinearity check (accounting identity)
# Logic: prove `after = before ± amount` holds deterministically → `after` is a linear combination,
# carrying no new information. Drop `after` at train time; derive the safe feature `balance_pct_change`.
diff_plus  = (transactions["account_balance_before"] + transactions["transaction_amount"]) - transactions["account_balance_after"]
diff_minus = (transactions["account_balance_before"] - transactions["transaction_amount"]) - transactions["account_balance_after"]

print("[identity check, tolerance 0.01]")
print(f"after = before + amount : {(diff_plus.abs()  < 0.01).sum():>6}  ({(diff_plus.abs()  < 0.01).mean() * 100:.2f}%)  [inflow direction]")
print(f"after = before - amount : {(diff_minus.abs() < 0.01).sum():>6}  ({(diff_minus.abs() < 0.01).mean() * 100:.2f}%)  [outflow direction]")
print(f"matches neither         : {((diff_plus.abs() >= 0.01) & (diff_minus.abs() >= 0.01)).sum():>6}")

print("\n[identity per tx_type]")
for t in transactions["transaction_type"].dropna().unique():
    sub = transactions[transactions["transaction_type"] == t]
    plus  = (((sub["account_balance_before"] + sub["transaction_amount"]) - sub["account_balance_after"]).abs() < 0.01).mean() * 100
    minus = (((sub["account_balance_before"] - sub["transaction_amount"]) - sub["account_balance_after"]).abs() < 0.01).mean() * 100
    direction = "+amount" if plus > minus else "-amount"
    print(f"  {t:12s}: +amount {plus:5.1f}%  | -amount {minus:5.1f}%  -> {direction}")

ident_total = ((diff_plus.abs() < 0.01) | (diff_minus.abs() < 0.01)).mean() * 100
print(f"\n-> Identity holds {ident_total:.2f}%: `after = before +/- amount` is a deterministic linear combo. Multicollinearity → M3 drops raw `after`, derives the safe feature `balance_pct_change = amount / before` (actual target leakage is audited in M2).")

# %% [markdown]
# ### 8. NaT timestamp imputation - mode date per customer / fallback per tx_type
#
# > **Why:** 28 rows have NaT timestamps and dropping them would lose volume. Impute with the mode date for each `customer_id` (assumption: the same user usually transacts within a similar timeframe).

# %% X.8 -NaT timestamp imputation (mode by customer, fallback mode by tx_type)
nat_mask = transactions["transaction_timestamp"].isna()
print(f"NaT timestamp rows: {nat_mask.sum()}")

if nat_mask.any():
    print("\nNaT distribution by tx_type:")
    print(transactions[nat_mask]["transaction_type"].value_counts())
    print("\nNaT fraud rate vs baseline:")
    print(f"  NaT      : {transactions[nat_mask]['is_fraud'].mean() * 100:.1f}% (n={nat_mask.sum()})")
    print(f"  baseline : {transactions['is_fraud'].mean() * 100:.1f}%")

    # Mode date per customer
    cust_mode_date = (transactions.dropna(subset=["transaction_timestamp"])
                      .groupby("customer_id")["transaction_timestamp"]
                      .agg(lambda x: x.mode().iloc[0] if len(x.mode()) else pd.NaT))
    # Mode date per tx_type
    type_mode_date = (transactions.dropna(subset=["transaction_timestamp"])
                      .groupby("transaction_type")["transaction_timestamp"]
                      .agg(lambda x: x.mode().iloc[0] if len(x.mode()) else pd.NaT))

    def impute_ts(row):
        if pd.notna(row["transaction_timestamp"]):
            return row["transaction_timestamp"]
        c = cust_mode_date.get(row["customer_id"])
        if pd.notna(c):
            return c
        t = type_mode_date.get(row["transaction_type"])
        if pd.notna(t):
            return t
        return pd.NaT

    transactions["timestamp_imputed_flag"] = nat_mask.astype(int)
    transactions["transaction_timestamp"] = transactions.apply(impute_ts, axis=1)
    remaining = transactions["transaction_timestamp"].isna().sum()
    print(f"\nAfter imputation -remaining NaT: {remaining}")
else:
    transactions["timestamp_imputed_flag"] = 0


# %% [markdown]
# ### 9. Demographic age sanity check — flag demo_age < 16 or > 80
#
# > **Why:** age outliers (children / very elderly) may be data-entry errors or fake accounts. Flag them so feature engineering can check correlation with fraud.

# %% X.9 -Demographic age sanity check
if "demo_age" in customers.columns:
    age_summary = customers["demo_age"].describe().round(1)
    print("demo_age summary:")
    print(age_summary)
    too_young = (customers["demo_age"] < 16).sum()
    too_old   = (customers["demo_age"] > 80).sum()
    print(f"\nSuspicious ages:")
    print(f"  age < 16  (illegal for fintech account): {too_young} customers")
    print(f"  age > 80  (rare for online fintech): {too_old} customers")
    customers["flag_demo_age_suspicious"] = (
        (customers["demo_age"] < 16) | (customers["demo_age"] > 80)
    ).astype("Int64")
    print(f"\nCustomers flagged: {customers['flag_demo_age_suspicious'].sum()}")


# %% [markdown]
# ### 10. IP geographic proxy — derive ip_octet1 (~222 unique) as a region proxy
#
# > **Why:** IP unique 100k/100k is a synthetic-generator artifact. `octet1` (~256 buckets) groups IPs by subnet, acting as a geographic-feature substitute when no geo-lookup service is available.

# %% X.10 -IP multi-octet hierarchy + pattern recognition
# Split into 3 octet tiers to surface 3 different fraud signals:
#   /8  octet1 — region: traffic-spike pattern (one region with abnormally high share)
#   /16 octet2 — ISP/DC: homogeneous-device cluster (many requests + thin UA = phone-farm software)
#   /24 octet3 — neighborhood: shared infrastructure (≥5 customers on the same /24 = abnormal household)
ip_parts = transactions["ip_address"].str.split(".", expand=True)
transactions["ip_octet1"] = ip_parts[0]
transactions["ip_octet2"] = ip_parts[0] + "." + ip_parts[1]
transactions["ip_octet3"] = ip_parts[0] + "." + ip_parts[1] + "." + ip_parts[2]

print("[ip-octet cardinality]")
for col in ["ip_octet1", "ip_octet2", "ip_octet3", "ip_address"]:
    print(f"  {col:13s}: {transactions[col].nunique():>6,} unique")

# Pattern 1: /16 homogeneous cluster (date x oct2): n_tx > 50 AND ua-diversity < 0.05
tx_d = transactions.dropna(subset=["transaction_timestamp"]).copy()
tx_d["tx_date"] = tx_d["transaction_timestamp"].dt.date
tx_d["ua_combo"] = tx_d["ua_os"].astype(str) + "|" + tx_d["ua_browser"].astype(str)
g16 = tx_d.groupby(["tx_date", "ip_octet2"], observed=True).agg(
    n_tx=("is_fraud", "count"), n_ua=("ua_combo", "nunique"), fraud_rate=("is_fraud", "mean")
).reset_index()
g16["ua_ratio"] = g16["n_ua"] / g16["n_tx"]
homo_match = (g16["n_tx"] > 50) & (g16["ua_ratio"] < 0.05)
print(f"\n[pattern 1] homogeneous /16 cluster (n>50 & ua_ratio<0.05): {int(homo_match.sum())}/{len(g16):,} | n_tx max {g16['n_tx'].max()}")

# Pattern 2: /8 traffic spike (today share >= 3x avg historical)
g8 = tx_d.groupby(["tx_date", "ip_octet1"], observed=True).agg(
    n_tx=("is_fraud", "count"), fraud_rate=("is_fraud", "mean")
).reset_index()
day_total = tx_d.groupby("tx_date").size().rename("day_total")
g8 = g8.merge(day_total, on="tx_date")
g8["share_pct"] = g8["n_tx"] / g8["day_total"] * 100
oct1_avg = g8.groupby("ip_octet1")["share_pct"].mean().rename("avg_share")
g8 = g8.merge(oct1_avg, on="ip_octet1")
g8["spike_ratio"] = g8["share_pct"] / g8["avg_share"]
spike_match = g8["spike_ratio"] >= 3.0
base_fr = transactions["is_fraud"].mean()
print(f"\n[pattern 2] /8 traffic spike (share >= 3x avg): {int(spike_match.sum())}/{len(g8):,}")
if int(spike_match.sum()) > 0:
    sp_fr = g8.loc[spike_match, "fraud_rate"].mean()
    print(f"  fraud rate spike clusters: {sp_fr*100:.2f}% vs baseline {base_fr*100:.2f}% (delta {(sp_fr-base_fr)*100:+.2f}pp)")

# Pattern 3: /24 phone farm (≥5 customers on the same /24)
oct3_density = transactions.groupby("ip_octet3", observed=True)["customer_id"].nunique()
phone_farm = oct3_density[oct3_density >= 5].index
transactions["flag_ip_phone_farm"] = transactions["ip_octet3"].isin(phone_farm).astype("Int64")
print(f"\n[pattern 3] /24 phone farm (>=5 customer): {len(phone_farm)}/{oct3_density.size:,} groups | max customer/24 = {oct3_density.max()}")

# Pattern 4: octet1 deep dive - top/bottom fraud rate + hosting/DC range check (45/13/34/35/20/104)
g1 = transactions.groupby("ip_octet1").agg(
    n_tx=("is_fraud", "count"), fraud_rate=("is_fraud", "mean")).reset_index()
g1["fraud_rate_pct"] = g1["fraud_rate"] * 100
g1["ci_half"] = 1.96 * np.sqrt(g1["fraud_rate"] * (1 - g1["fraud_rate"]) / g1["n_tx"]) * 100
g1_stable = g1[g1["n_tx"] >= 200]
top_oct1 = g1_stable.nlargest(3, "fraud_rate_pct")
bot_oct1 = g1_stable.nsmallest(3, "fraud_rate_pct")
print(f"\n[pattern 4] octet1 fraud-rate extremes (n>=200, baseline {base_fr*100:.2f}%):")
print(f"  Top 3: {', '.join(f'{r.ip_octet1}({r.fraud_rate_pct:.1f}±{r.ci_half:.1f})' for r in top_oct1.itertuples())}")
print(f"  Bot 3: {', '.join(f'{r.ip_octet1}({r.fraud_rate_pct:.1f}±{r.ci_half:.1f})' for r in bot_oct1.itertuples())}")
hosting_oct = ["45", "13", "34", "35", "20", "104"]
hosting_data = g1[g1["ip_octet1"].isin(hosting_oct)]
if len(hosting_data) > 0:
    h_max_dev = (hosting_data["fraud_rate_pct"] - base_fr * 100).abs().max()
    print(f"  Hosting/DC ranges (45=NetActuate, 13=AWS, 34/35=GCP, 20=Azure, 104=Cloudflare): max |delta vs baseline| = {h_max_dev:.2f}pp → no hosting bias")

# Pattern 5: octet1 × demo_state × transaction_device combination — deviation test (ad-hoc state merge from `customers`)
if "demo_state" in customers.columns:
    state_map = customers.set_index("customer_id")["demo_state"]
    tx_aug = transactions.assign(_state=transactions["customer_id"].map(state_map))
    gc = tx_aug.dropna(subset=["_state"]).groupby(
        ["ip_octet1", "_state", "transaction_device"], observed=True).agg(
        n_tx=("is_fraud", "count"), fraud_rate=("is_fraud", "mean")).reset_index()
    gc["dev_pp"] = (gc["fraud_rate"] - base_fr).abs() * 100
    spike_combo = gc[(gc["n_tx"] >= 30) & (gc["dev_pp"] > 15)]
    print(f"\n[pattern 5] octet1 × state × device combination: {len(gc):,} total | n≥30 with |fraud_rate − baseline| > 15pp: {len(spike_combo)}")

print(f"\n=> 5-pattern detection check, baseline 50.11%: only mild tail extremes, hosting/DC + 3-way combination both null. The dataset has no detectable IP / location / device fraud cluster. Methodology remains valid for real-bank deployment (M5 recommendation).")


# %% [markdown]
# ### 11. Referential integrity - orphan / unused FK check
#
# > **Why:** confirm every `customer_id` / `merchant_id` in `transactions` matches a row in the dim table (no orphans). If this fails, the join will produce NaN rows downstream.

# %% X.11 -Referential integrity (FK ↔ PK check)
# 4 checks: orphan tx (FK missing in dim) + unused dim (PK not seen in tx).
# Orphan = data-integrity issue; unused = usually fine (dim pre-populated before tx happens).
missing_customers = set(transactions["customer_id"].dropna()) - set(customers["customer_id"].dropna())
missing_merchants = set(transactions["merchant_id"].dropna()) - set(merchants["merchant_id"].dropna())
unused_customers  = set(customers["customer_id"].dropna()) - set(transactions["customer_id"].dropna())
unused_merchants  = set(merchants["merchant_id"].dropna()) - set(transactions["merchant_id"].dropna())
print("[referential integrity check]")
print(f"orphan customer_id (in tx but NOT in customers): {len(missing_customers)}")
print(f"orphan merchant_id (in tx but NOT in merchants): {len(missing_merchants)}")
print(f"unused customers (in dim but NOT in tx)        : {len(unused_customers)}")
print(f"unused merchants (in dim but NOT in tx)        : {len(unused_merchants)}")

# %% [markdown]
# ## XI. Cross-table merge -> `df_full`
#
# >  Build the data mart `df_full` = source of truth for deep-EDA + train/val/test split + feature engineering. This is the hand-off from raw data (3 separate tables) to analysis-ready data (one frame).
#
# `transactions` LEFT JOIN `customers` (qua `customer_id`) LEFT JOIN `merchants` (qua `merchant_id`).
# The `df_full` table is the source of truth for deep-EDA + train/val/test split + feature engineering.

# %%
# LEFT JOIN keeps every transaction row, including those with merchant_id = NaN (transfer / deposit / withdrawal).
# After the merge: customer dim is complete (100% referential integrity); merchant dim is NaN on ~75% of rows, which matches the business logic.
df_full = (
    transactions
    .merge(customers, on="customer_id", how="left")
    .merge(merchants, on="merchant_id", how="left")
)
print(f"df_full shape: {df_full.shape}")
print(f"\nMissing summary (top 10):")
print(df_full.isna().sum().sort_values(ascending=False).head(10))

# %% [markdown]
# ## XI.5. Skim - post-preprocess clean confirmation
#
# >  Final overview to confirm the table is clean: dtypes consistent, missing pattern matches business logic, distributions sane. If anything fails here, return to Section X and fix the responsible sub-step.
#
# Confirm the table is clean: dtypes consistent, missing pattern matches business logic, distributions sane.

# %% `skim` does not handle nullable Int64 + NA, so cast to float (NaN-compatible) and drop right after.
df_skim = df_full.copy()
for c in df_skim.select_dtypes(include=["Int64", "Int32", "Int16", "Int8"]).columns:
    df_skim[c] = df_skim[c].astype("float64")
print("\n[skim df_full]")
skim(df_skim)
del df_skim

# %% [markdown]
# ## XII. Bivariate Analysis vs `is_fraud` - with significance test
#
# >  Each feature against `is_fraud`: count + fraud_rate per group + chi-square (p-value) + Cramér's V (effect size) for categorical; Welch t-test + boxplot for numeric. Goal: surface the features with the strongest fraud-separating power as input for M3 feature engineering.
#
# Each feature is tested as follows:
# - **Categorical**: count + fraud_rate per group + chi-square test (p-value) + Cramér's V (effect size).
# - **Numeric**: distribution split + Welch's t-test (p-value) + Cohen's d (effect size).
#
# Decision rule:
# - p < 0.05 + a meaningful effect size → real signal, include in M3.
# - p < 0.05 but absolute count is low (< 30 per cell) → spurious significance, be careful when shipping.
# - p ≥ 0.05 → no signal, candidate to drop.

# %% XII.A -Categorical bivariate (main features)
# Drop flag features from the main loop: minority class n is small → wide CI → "big swing vs not significant"
# is an artifact of low n, not a real spread. Flag features will be tested in M3 via feature importance.
CAT_VS_FRAUD = [
    "transaction_type", "payment_method", "transaction_device",
    "merchant_category", "ua_os", "ua_browser", "ua_is_mobile_or_tablet",
    "has_demographics", "demo_sex", "demo_state",
    "ip_octet1", "ip_octet2",
]
sig_cat_results = {}
for col in CAT_VS_FRAUD:
    if col in df_full.columns:
        try:
            print(f"\n[{col}]")
            _, res = bivariate_cat_vs_target(df_full, col, top_n=12)
            sig_cat_results[col] = res
        except Exception as e:
            import traceback
            print(f"[{col}] skip: {type(e).__name__}: {e}")
            traceback.print_exc(limit=2)

print("\n[categorical significance summary]")
if sig_cat_results:
    sig_cat_df = pd.DataFrame(sig_cat_results).T.sort_values("cramers_v", ascending=False)
    print(sig_cat_df.round(4))
    save_csv(sig_cat_df, "significance_categorical")
else:
    print("Every feature hit an exception — check the traceback above to debug.")
    sig_cat_df = pd.DataFrame()

# %% [markdown]
# **From the categorical-bivariate output above, here are some notes as follows:**
#
# 1. **`transaction_type` + `payment_method`** — the 4 transaction groups (transfer / deposit / withdrawal / purchase) and the 4 payment methods all sit at fraud rate close to the 50.1% baseline. Looking at "transaction type" or "payment method" alone, the bank has no way to de-prioritise alerts on any one category. Fraud is spread evenly and there is no "safe channel".
# 2. **`transaction_device` + `ua_os` + `ua_browser` + `ua_is_mobile_or_tablet`** — the tech profile (mobile / desktop, iOS / Android / Windows, Chrome / Safari / Firefox) shows identical fraud rates across the board. A real bank usually sees mobile fraud 2–5× higher than desktop; that gap is absent here. Device fingerprint is therefore not a first-line risk indicator in this dataset.
# 3. **`merchant_category`** — all 6 industry verticals (health / grocery / …) carry the same fraud rate. A real bank usually sees gambling / crypto / luxury 5–10× higher than grocery / utility, but not here.
# 4. **`has_demographics`** — customers with demo info (91/200) vs without (109/200) have the same fraud rate. Missing demographics is not itself a risk signal — fraudsters do not avoid filling in the KYC profile.
# 5. **`demo_sex` + `demo_state`** — within the 91-customer subset with demo info, sex / state distribute fraud rate evenly. Geo + demographic do not separate fraud actors.
# 6. **IP multi-octet + UA fingerprint + state pattern recognition** (the 5 checks in §X.10): homogeneous /16 cluster with UA fingerprint device|os|browser|browser_v has 15k unique combinations — 0 matches (n_tx max 2/cluster, IP too dispersed); traffic-spike /8 — 242/74k day-octet pairs match but fraud rate is 47.36%, close to baseline; phone-farm /24 — 0 matches; octet1 fraud-rate extremes — top 173 (57.4%, CI ±4.7pp) only barely crosses baseline; hosting/DC ranges (45/13/34/35/20/104) max delta is 1.86pp; combination octet1 × state × device — 0/20k combinations deviate > 15pp. 5 patterns null + 0 clusters → strongest evidence that the dataset has no IP / location / device-side signal. The methodology remains valid for real-bank deployment (M5 recommendation).
# 7. **Synthesis** — no categorical feature separates a "risk segment" cleanly at the main-effect level. Two possibilities remain: (a) signal only appears when features are COMBINED (interaction) — tested in §XII.D; (b) the dataset uses a synthetic random label with no behavioural fraudster pattern — confirmed via §XII.D + aggregation level.
# 8. **M3 implication** — still keep every categorical as input for the tree model. Tree models split by combinations automatically and feature importance measures the actual predictive contribution (no dependence on CI half-width like chi-square). Only drop a feature when its importance is < 1% after training.


# %% XII.B -Numeric bivariate
# Use the `_corrected` columns (sign-typo fixed) instead of raw to avoid bias from dirty rows.
NUM_VS_FRAUD = [
    "transaction_amount_corrected",
    "account_balance_before", "account_balance_after_corrected",
    "account_age", "demo_age",
]
sig_num_results = {}
for col in NUM_VS_FRAUD:
    if col in df_full.columns:
        print(f"\n[{col}]")
        res = bivariate_num_vs_target(df_full, col)
        if res:
            sig_num_results[col] = res

print("\n[numeric significance summary]")
sig_num_df = pd.DataFrame(sig_num_results).T.sort_values("cohen_d", key=abs, ascending=False)
print(sig_num_df.round(4))
save_csv(sig_num_df, "significance_numeric")

# %% [markdown]
# **From the numeric-bivariate output above, here are some notes as follows:**
#
# 1. **`transaction_amount_corrected`** — the fraud distribution overlaps non-fraud almost completely. A real bank usually sees fraud cluster at the tails (micro-test transactions at $1–10 or bulk cashout > $10k); no such pattern here. Transaction amount is not a deciding fraud signal in this dataset.
# 2. **`account_balance_before` + `account_balance_after_corrected`** — pre/post balance for fraud vs non-fraud overlaps. Fraudsters are neither "poorer" nor "richer" than the system average. KYC tiers based on balance cannot meaningfully separate the risk segment.
# 3. **`account_age`** — account-age distributions for fraud vs non-fraud overlap. Real banks usually see "new-account fraud" — accounts < 30 days have higher fraud rate. That pattern is absent here, so account age is not a first-line indicator.
# 4. **`demo_age`** — user-age distributions for fraud vs non-fraud overlap (both span 0–116). Demographic age does not separate fraud actors.
# 5. **Synthesis** — no numeric feature splits the fraud / non-fraud distribution at the main effect. Combined with §XII.A categorical → the dataset does not exhibit a realistic behavioural fraudster pattern.
# 6. **M3 implication** — still pass every numeric feature to the tree model. Tree models can build non-linear splits (e.g. `amount > P95 AND tx_type=transfer = high-risk`) that a linear t-test misses. Feature importance will confirm the actual contribution at M4.


# %% [markdown]
# ## XII.C - How to read the bivariate output
#
# >  The question = does each feature create a fraud-rate separation between its groups that exceeds sampling noise? Reading guide: V < 0.05 negligible · 0.05–0.10 small · 0.10–0.25 medium · ≥ 0.25 strong.
#
# **Setup**: the question is whether each feature creates a fraud-rate split between its groups that exceeds sampling noise.
# - **Categorical**: chi-square goodness-of-fit compares observed vs expected counts against the 50.11% baseline, plus Cramér's V to measure association strength (sample-size independent).
# - **Numeric**: Welch's t-test compares the fraud vs non-fraud mean, plus Cohen's d to measure distribution separation normalised by pooled std.
# - **95% CI per group** = p ± 1.96 · √(p(1−p)/n).
#
# **Expected per-group spread** (answers "how far off baseline is significant?"):
# SD of the fraud rate on a single group with n records and baseline p = √(p(1−p)/n).
# At baseline 0.5: SD = 0.5/√n. Magnitude scales with group n, NOT total n:
#
# | n group | SD per group | 95% CI half-width | Required deviation to clear baseline |
# |---------|--------------|-------------------|----------------------------|
# | 100     | 5.0%         | 9.8%              | ~10pp                      |
# | 1,000   | 1.6%         | 3.1%              | ~3pp                       |
# | 25,000  | 0.32%        | 0.62%             | ~0.6pp                     |
# | 100,000 | 0.16%        | 0.31%             | ~0.3pp                     |
#
# Hypothetical: if `transaction_type=transfer` actually had a 30% fraud rate (with n=25k), a 20pp deviation from baseline ≈ 62 SD → χ² explodes into the thousands, p ≈ 0, V > 0.5 (large). The test would pass overwhelmingly.
# Reality on the Fintech Bank dataset: observed spread is only 0.4–0.8pp ≈ 1–2 SD → does not exceed sampling noise.
#
# **Decision rule for M3**:
# - V ≥ 0.1 or |Cohen's d| ≥ 0.2 → strong candidate, prioritise keeping.
# - V in [0.05, 0.1] → keep tentatively, re-evaluate via feature importance.
# - V < 0.05 and the sampling CI band overlaps the baseline fraud rate (statistically negligible) → drop from the main set; still worth testing for interactions.
# - **Fintech Bank dataset**: EVERY single feature has V < 0.01 → fall back to feature importance from the tree model.

# %% XII.C -Per-group fraud rate + 95% CI table (main 3 features)
synthetic_proof_features = ["transaction_type", "payment_method", "transaction_device"]
ci_rows = []
baseline = df_full["is_fraud"].mean() * 100
for col in synthetic_proof_features:
    for grp_name in df_full[col].dropna().unique():
        sub = df_full[df_full[col] == grp_name]
        n = len(sub); p = sub["is_fraud"].mean()
        half = 1.96 * np.sqrt(p * (1 - p) / n) * 100
        rate = p * 100
        lo, hi = rate - half, rate + half
        ci_rows.append({
            "feature": col, "group": grp_name, "n": n,
            "fraud_rate_pct": round(rate, 3),
            "ci_low": round(lo, 3), "ci_high": round(hi, 3),
            "ci_overlaps_baseline": lo <= baseline <= hi,
        })
ci_df = pd.DataFrame(ci_rows).sort_values(["feature", "group"])
print("[per-group fraud rate, 95% CI]")
print(ci_df.to_string(index=False))
save_csv(ci_df, "ci_per_group_synthetic_proof")
n_overlap, n_total = int(ci_df["ci_overlaps_baseline"].sum()), len(ci_df)
print(f"\nBaseline {baseline:.3f}%  |  Groups whose 95% CI overlaps the baseline (statistically negligible): {n_overlap}/{n_total}")
if n_overlap == n_total:
    print("-> Every group fraud rate sits inside the sampling-noise band around baseline -> no feature splits signal.")
else:
    print(f"-> {n_total - n_overlap} group(s) have a CI separated from baseline — investigate in M3.")


# %% XII.C -Synthetic-tell summary (consolidated forest plot all features)
synthetic_summary = []
for col in CAT_VS_FRAUD + ["business_case"]:
    if col not in df_full.columns:
        continue
    s = df_full[col]
    ct = pd.crosstab(s, df_full["is_fraud"])
    if min(ct.shape) < 2:
        continue
    chi2, p, dof, _ = stats.chi2_contingency(ct)
    n = ct.values.sum()
    cv = np.sqrt(chi2 / (n * (min(ct.shape) - 1)))
    rates = df_full.groupby(s, observed=True)["is_fraud"].mean() * 100
    counts = df_full.groupby(s, observed=True).size()
    synthetic_summary.append({
        "feature": col,
        "n_groups": s.nunique(dropna=True),
        "n_min_group": int(counts.min()),
        "fraud_rate_min": round(rates.min(), 2),
        "fraud_rate_max": round(rates.max(), 2),
        "spread_pp": round(rates.max() - rates.min(), 2),
        "p_value": round(p, 4),
        "cramers_v": round(cv, 5),
        "verdict": "NEGLIGIBLE" if cv < 0.1 else "small" if cv < 0.3 else "medium" if cv < 0.5 else "large",
    })
synthetic_summary_df = pd.DataFrame(synthetic_summary).set_index("feature").sort_values("cramers_v", ascending=False)
print("\n[synthetic-tell summary table]")
print(synthetic_summary_df.to_string())
save_csv(synthetic_summary_df, "synthetic_tell_summary")

# Consolidated forest plot — every feature on the same Cramér's V scale
fig, ax = plt.subplots(figsize=(8, max(2.5, 0.35 * len(synthetic_summary_df) + 1)))
y = np.arange(len(synthetic_summary_df))
ax.barh(y, synthetic_summary_df["cramers_v"], color=TEAL, edgecolor=NAVY, alpha=0.85)
ax.axvline(0.1, ls="--", color=PINK, linewidth=2, label="V=0.1 (small threshold)")
ax.axvline(0.05, ls=":", color=NAVY, linewidth=1.5, label="V=0.05")
ax.set_yticks(y); ax.set_yticklabels(synthetic_summary_df.index)
ax.set_xlabel("Cramer's V (vs is_fraud)")
ax.set_title("Cramer's V across all categorical features -same scale comparison")
ax.legend(loc="lower right")
save_fig("xi_c_cramers_v_summary")
plt.show()
print("-> Every feature has V < 0.1 (negligible) → no strong association between fraud rate and any single variable.")


# %% [markdown]
# ## XII.D - Robustness checks
#
# >  Robustness checks: verify whether the XII.A/B/C verdicts hold when sample / threshold / aggregation change. Test 2-way interactions + entity-level views (per-customer / per-merchant) to rule out artifacts.
#
# §XII.A/B test the main effect of each feature in isolation. But real fraud usually surfaces along two other angles:
#
# 1. **Interaction effect**: a single feature has no signal but COMBINED features do. Real example: a deposit from mobile at 2am has fraud rate 5× normal — testing "deposit" or "mobile" or "2am" alone misses it. The 2-way Cramér's V test checks whether feature pairs lift V beyond the single-feature values.
# 2. **Aggregation-level**: real fraud usually clusters by entity (a few "bad actor" customers create 80% of fraud, or a few high-risk merchants). Looking at fraud rate per-customer / per-merchant, we expect a long-tail distribution (a few entities at 80–100% rate, the majority at ~ baseline). If the distribution clusters around baseline → no entity-level cluster exists.
#
# **Can this be skipped?**: if the timeline is tight, §XII.D.2 (aggregation) can be dropped while §XII.D.1 (interaction) is kept — interaction is the critical evidence layer for the M3 feature-engineering decision (do we need interaction features?). Aggregation mostly confirms the "synthetic random label" hypothesis and does not impact M3 design.

# %% XII.D.1 -Interaction effect: 2-way Cramer's V

def cramers_v_2way(df, col1, col2, target="is_fraud"):
    combination = df[col1].astype(str) + " | " + df[col2].astype(str)
    ct = pd.crosstab(combination, df[target])
    if min(ct.shape) < 2:
        return np.nan, np.nan, np.nan
    chi2, p, _, _ = stats.chi2_contingency(ct)
    n = ct.values.sum()
    cv = np.sqrt(chi2 / (n * (min(ct.shape) - 1)))
    return cv, p, ct.shape[0]


INTERACTION_PAIRS = [
    ("transaction_type", "payment_method"),
    ("transaction_type", "transaction_device"),
    ("transaction_type", "ua_os"),
    ("payment_method", "transaction_device"),
    ("ua_os", "ua_browser"),
    ("transaction_device", "ua_is_mobile_or_tablet"),
    ("transaction_type", "merchant_category"),
]

interaction_rows = []
for a, b in INTERACTION_PAIRS:
    if a in df_full.columns and b in df_full.columns:
        cv, p, n_combo = cramers_v_2way(df_full, a, b)
        interaction_rows.append({
            "pair": f"{a} × {b}",
            "n_unique_combo": n_combo,
            "cramers_v": round(cv, 5),
            "p_value": round(p, 4),
            "verdict": "negligible" if cv < 0.1 else "small" if cv < 0.3 else "medium" if cv < 0.5 else "large",
        })

interaction_df = pd.DataFrame(interaction_rows).sort_values("cramers_v", ascending=False)
print("[2-way interaction effect, Cramer's V vs is_fraud]")
print(interaction_df.to_string(index=False))
save_csv(interaction_df, "interaction_effect_2way")
max_inter_v = interaction_df["cramers_v"].max()
print(f"\n-> Max interaction V = {max_inter_v:.4f} (negligible threshold = 0.1). Combining features still produces no signal.")


# %% XII.D.2 -Aggregation-level: per-customer + per-merchant fraud rate
cust_stats = (df_full.groupby("customer_id")
              .agg(n_tx=("is_fraud", "count"), fraud_rate=("is_fraud", "mean"))
              .sort_values("n_tx", ascending=False))
cust_stats["fraud_rate_pct"] = cust_stats["fraud_rate"] * 100

baseline = df_full["is_fraud"].mean() * 100
cust_outliers = cust_stats[
    (cust_stats["n_tx"] >= 100) &
    ((cust_stats["fraud_rate_pct"] - baseline).abs() > 5)
]
print(f"[per-customer fraud rate, N={len(cust_stats)} customers]")
print(cust_stats["fraud_rate_pct"].describe().round(3))
print(f"\nCustomer outliers (|rate − baseline| > 5pp and n_tx ≥ 100): {len(cust_outliers)}")

merchant_stats = (df_full.dropna(subset=["merchant_id"])
                  .groupby("merchant_id")
                  .agg(n_tx=("is_fraud", "count"), fraud_rate=("is_fraud", "mean"))
                  .sort_values("n_tx", ascending=False))
merchant_stats["fraud_rate_pct"] = merchant_stats["fraud_rate"] * 100
merch_outliers = merchant_stats[
    (merchant_stats["n_tx"] >= 100) &
    ((merchant_stats["fraud_rate_pct"] - baseline).abs() > 5)
]
print(f"\n[per-merchant fraud rate, N={len(merchant_stats)} merchants]")
print(merchant_stats["fraud_rate_pct"].describe().round(3))
print(f"\nMerchant outliers (|rate − baseline| > 5pp and n_tx ≥ 100): {len(merch_outliers)}")

fig, axes = plt.subplots(1, 2, figsize=(13, 4))
axes[0].hist(cust_stats["fraud_rate_pct"], bins=30, color=TEAL, edgecolor=NAVY)
axes[0].axvline(baseline, ls="--", color=PINK, label=f"baseline {baseline:.1f}%")
axes[0].set_title(f"Per-customer fraud rate (N={len(cust_stats)})")
axes[0].set_xlabel("fraud rate (%)"); axes[0].legend()
axes[1].hist(merchant_stats["fraud_rate_pct"], bins=30, color=TEAL, edgecolor=NAVY)
axes[1].axvline(baseline, ls="--", color=PINK, label=f"baseline {baseline:.1f}%")
axes[1].set_title(f"Per-merchant fraud rate (N={len(merchant_stats)})")
axes[1].set_xlabel("fraud rate (%)"); axes[1].legend()
save_fig("aggregation_fraud_rate_distribution")
plt.show()
print(f"\n-> {len(cust_outliers)}/{len(cust_stats)} customers + {len(merch_outliers)}/{len(merchant_stats)} merchants have |rate − baseline| > 5pp with n_tx ≥ 100. Fraud does not cluster by entity.")


# %% [markdown]
# **Reading XII.D**: 2-way interaction V max < 0.1; aggregation-level distribution clusters around baseline with 0 outliers crossing the threshold. Combined with §XII.A/B/C → the dataset has a random label at the transaction level — no feature / interaction / entity-level structure.


# %% [markdown]
# ## XIII. Save Final Artifacts
#
# >  Persist the data assets to DuckDB and cache the EDA results. In production, `predict.py` + `api.py` both load from these artifacts — no notebook re-run required.

# %% Save parquet
out_path = paths.DF_FULL_PARQUET
df_full.to_parquet(out_path, index=False)
print(f"Saved: {out_path}  ({df_full.shape[0]:,} rows x {df_full.shape[1]} cols)")

# %% [markdown]
# ## XIV. Disclaimers - Single Source of Truth
#
# >  Single source of truth for every caveat across M1 -> M5. A reader can read this section once instead of scrolling through the whole notebook hunting for caveats.
#
# Because the dataset does NOT ship a data dictionary, several decisions below rely on
# experience + business-logic inference. The full list lets a reader trace every assumption.
#
# ### M1 — Data Understanding & Preprocessing
#
# **Schema assumption (no dictionary supplied)**:
# - `account_age` unit assumed = days (range 0–2000 is reasonable for 5+ years).
# - `transaction_type` mapping inferred from the accounting-identity check (transfer/deposit = inflow; purchase/withdrawal = outflow).
# - `payment_method` covers all 4 tx types (including transfer/withdrawal) — the naming is slightly inconsistent.
#
# **Unusual class balance (50.1%)**:
# - Real-world bank fraud rate ~0.1–1%. A 50/50 dataset = potential synthetic over-sampling before split.
# - Leakage risk: if fraud rows are over-sampled before splitting → fraud leaks from train into test/val → metrics inflate falsely.
# - Action: M2 considers **random under-sampling** of non-fraud down to 50/50 (the style suggested in the reference HTML)
#   only if the data is not pre-balanced; if already pre-balanced, trade-off is keep balanced for training stability or
#   re-sample to a realistic 5% fraud for calibration close to production.
# - The slide deck must say explicitly: "a model trained on balanced data does not generalise to production imbalance".
#
# **Case typo (~125 UPPERCASE rows)**:
# - 3 categorical columns (`transaction_type`, `payment_method`, `transaction_device`) each have ~40 UPPERCASE rows.
# - Lower + strip to merge variants. Applied analogously to `ua_os`, `ua_browser`, `merchant_category`, `demo_sex`.
#
# **Customer demographics in Python-repr format**:
# - 109/200 NaN, 91/200 dict-string. Parse with `ast.literal_eval` (single-quote, not strict JSON).
# - Expand into `demo_sex`, `demo_address`, `demo_birthdate` and derive `demo_age`, `demo_state`.
# - 109 customers missing demographics: M3 will decide whether to drop demo features (if importance is low), impute an "unknown"
#   category, or keep `has_demographics` as a standalone flag ("missing-as-meaningful" signal).
#
# **`account_balance_after` = multicollinearity (NOT target leakage)**:
# - Identity `after = before ± amount` HOLDS 99.9% by `transaction_type`.
# - `after` is a deterministic linear combination → carries no new info beyond `before` + `amount`.
# - M3 features: drop raw `after`. Derive `balance_pct_change = amount / before` (one number, full info).
# - The reason to drop is multicollinearity (unstable linear-model coefficients + repeated tree splits on the same signal), NOT leakage.
#   Genuine target leakage is audited in M2 (temporal-split leakage + rolling-window joins + adversarial validation).
#
# **Unusual user-agent cardinality (78,828 unique / 100k rows)**:
# - Real-world UA distribution is heavily skewed toward a few top browsers. 78k unique = generator artifact.
# - Action: drop raw UA, use the 5 parsed columns (`ua_os`, `ua_os_version`, `ua_browser`, `ua_browser_version`, `ua_is_mobile_or_tablet`).
#
# **IP address (100k unique / 100k rows)**:
# - Every tx has a different IP = generator artifact. Real users usually recur across 1–3 IPs.
# - Action: drop raw IP, derive `ip_octet1` (222 unique) as a region proxy. If Cramér's V < 0.05 → drop.
#
# **Negative balance — 7-case business-logic enumeration**:
# - **C1 + C2 (~93.6%)**: balance both positive, identity holds → normal, no-op.
# - **C3 (~6,272 rows, 6.27%)**: outflow (purchase/withdrawal) pushes the account negative after the transaction, identity still holds → **legitimate overdraft / credit-card account** → keep as feature `flag_balance_overdraft`.
# - **C4 (~18 rows)**: inflow (transfer/deposit) but `account_balance_after` is negative while `before + amount = abs(after)` → sign typo on `after`. **Auto-fix**: `account_balance_after_corrected = abs(after)` + audit via `flag_after_sign_typo`. M3 uses the corrected column.
# - **C5 + C6 + C7 + C_other (~97 rows)**: dirty rows that cannot be auto-resolved (identity fully violated). Flag `flag_balance_dirty`; M3 tries 2 paths: keep+flag vs drop.
#
# **Negative `transaction_amount` (42 rows, 0.04%) — sign typo confirmed**:
# - Rule-based test: for each row with amount<0, apply the identity using `abs(amount)` along the direction implied by tx_type.
# - Result: 42/42 rows hold the identity via abs(amount) (transfer/deposit match inflow `b + abs(amt) = a`; purchase/withdrawal match outflow `b − abs(amt) = a`).
# - **Auto-fix**: `transaction_amount_corrected = abs(transaction_amount)` for the 42 typo rows + flag `flag_amount_sign_typo`.
# - M3 uses `transaction_amount_corrected` instead of raw. Raw is kept only for audit/disclaimer.
#
# **NaT timestamp (28 rows, 0.03%)**:
# - Action: impute the mode date of `customer_id`; fallback to the mode date of `tx_type`. Audit via `timestamp_imputed_flag`.
#
# **Demographic age sanity**:
# - Users < 16: implausible because the fintech bank requires an adult account.
# - Users > 80: rare for online fintech, possibly a fake DOB.
# - Action: flag `flag_demo_age_suspicious` (both groups). M3 will decide whether to bake it as a standalone feature or drop the user.
#
# **Missing transaction types — inter-bank P2P / cashout**:
# - The dataset has only 4 types: `transfer` (internal P2P), `deposit`, `withdrawal` (cash out?), `purchase` (merchant payment).
# - **Missing**: inter-bank cashout, inter-bank P2P, e-wallet transfer (e.g. momo P2P).
# - Real fraud pattern: scam victim → funds moved to another bank to launder / disperse → escape.
# - Recommendation for Fintech Bank: track inter-bank transfer + cashout destination to bake the feature
#   `is_outbound_to_external_bank` (a high-signal fraud feature).
#
# **Referential integrity OK**: 0 orphan customer/merchant. The cross-table merge is safe; `df_full` retains 100k rows.
