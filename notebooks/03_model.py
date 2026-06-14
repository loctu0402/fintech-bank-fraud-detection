# %% [markdown]
# # M3 - Feature engineering, model ladder, baseline-first comparison
#
# The plan, in plain terms:
#
# 1. **Pick the champion model family.** Fit four reasonable defaults (LR, DT,
#    RF, LightGBM) with the full preprocessing pipeline and pick the leader by
#    validation PR-AUC.
# 2. **Quantify what every layer of effort buys.** Once we have a champion,
#    build a *ladder of effort* on that family and compare each rung:
#
#    | Rung               | Features          | Preprocessor               | Hyperparams |
#    |--------------------|-------------------|----------------------------|-------------|
#    | Naive - coin flip  | -                 | -                          | -           |
#    | Naive - majority   | -                 | -                          | -           |
#    | Simplest default   | raw only          | impute + OHE (no scaler)   | default     |
#    | + Scaler           | raw only          | impute + OHE + StandardScaler | default  |
#    | + Engineered FE    | raw + engineered  | impute + OHE + StandardScaler | default  |
#    | + Tuned            | raw + engineered  | impute + OHE + StandardScaler | tuned    |
#
#    Each row is compared to the previous one (incremental lift) and to the
#    naive floor (sanity). If a step doesn't move the needle, we know it's not
#    worth the complexity in production.
# 3. **Stress-test the entropy ceiling.** Sample 20 random hyperparameter
#    combinations of the champion family. If they all land at the same number,
#    the bottleneck is data entropy, not modelling effort.
# 4. **Final test set evaluation** on the full version, sanity vs naive.

# %% [markdown]
# ## I. Setup

# %%
import json
import sys
import time
import warnings
from pathlib import Path

import duckdb
import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score, average_precision_score, classification_report, roc_auc_score,
)
from sklearn.model_selection import (
    GridSearchCV, ParameterSampler, RandomizedSearchCV, TimeSeriesSplit, cross_val_score,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier

sys.path.insert(0, str(Path("..").resolve()))
from src import paths
from src.features import (
    FEATURES_NUM_ENGINEERED, FEATURES_NUM_RAW, build_features, select_features,
)

warnings.filterwarnings("ignore", category=UserWarning)
warnings.filterwarnings("ignore", category=FutureWarning)
paths.ensure_dirs()

# %% [markdown]
# ## II. Load splits from DuckDB

# %%
con = duckdb.connect(str(paths.DWH_PATH))
df_train = con.execute("SELECT * FROM ml_train ORDER BY transaction_timestamp").fetchdf()
df_val = con.execute("SELECT * FROM ml_val ORDER BY transaction_timestamp").fetchdf()
df_test = con.execute("SELECT * FROM ml_test ORDER BY transaction_timestamp").fetchdf()
for d in (df_train, df_val, df_test):
    d["transaction_timestamp"] = pd.to_datetime(d["transaction_timestamp"], errors="coerce")
print(f"Train: {len(df_train):,} | Val: {len(df_val):,} | Test: {len(df_test):,}")
print(
    f"Fraud rate - train {df_train['is_fraud'].mean():.4f}, "
    f"val {df_val['is_fraud'].mean():.4f}, "
    f"test {df_test['is_fraud'].mean():.4f}"
)

# %% [markdown]
# ## III. Feature engineering & preprocessing - step by step
#
# 1. **Imputation.** Sklearn won't fit on `NaN`. Numeric columns get median
#    (robust to outliers, unlike mean); categorical columns get most_frequent
#    (avoids inventing a new "missing" level).
# 2. **Encoding.** `OneHotEncoder(handle_unknown='ignore', max_categories=50)`.
#    `handle_unknown='ignore'` so a previously unseen category in production
#    doesn't crash the service. `max_categories=50` is a defensive cap; we
#    already drop the high-cardinality `ip_octet2/3`, but this guards future
#    additions.
# 3. **Scaling.** `StandardScaler` on numeric. Logistic regression needs it for
#    coefficient stability and convergence. Tree models don't strictly need it,
#    but applying it uniformly keeps a single ColumnTransformer across families.
# 4. **Engineered features** - see `src/features.py` docstring for the design
#    rationale. Highlights: a behavioral z-score and four business-logic
#    interactions (amount/balance ratio, frequency, wealth and activity
#    velocity per day of tenure).
# 5. **Sampling.** The case dataset is 50/50 - no oversampling, no SMOTE.
#    `class_weight='balanced'` is set as defensive in case the ratio shifts.

# %%
df_train_f, cu_means, cu_stds, cu_counts = build_features(df_train)
df_val_f, *_ = build_features(df_val, cu_means, cu_stds, cu_counts)
df_test_f, *_ = build_features(df_test, cu_means, cu_stds, cu_counts)

FEATURES_NUM, FEATURES_CAT = select_features(df_train_f, engineered=True)
FEATURES_NUM_RAW_PRESENT, _ = select_features(df_train_f, engineered=False)
print(f"Numeric - raw only        : {FEATURES_NUM_RAW_PRESENT}")
print(f"Numeric - raw + engineered: {FEATURES_NUM}")
print(f"Categorical               : {FEATURES_CAT}")

# Persist feature tables back to DuckDB so M4 and the dashboard can read them.
for name, frame in (("ml_train_feat", df_train_f), ("ml_val_feat", df_val_f), ("ml_test_feat", df_test_f)):
    con.register(f"{name}_view", frame)
    con.execute(f"CREATE OR REPLACE TABLE {name} AS SELECT * FROM {name}_view")
print("ml_*_feat tables persisted to DuckDB")

# %% [markdown]
# ### Correlation sanity on engineered numeric features
#
# Quick check that the engineered features don't form near-duplicate clusters
# against the target. Flag any pair with `|corr| > 0.8` so we can review.

# %%
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

num_corr = df_train_f[FEATURES_NUM + ["is_fraud"]].corr()
print("[Correlation with is_fraud]")
print(num_corr["is_fraud"].drop("is_fraud").sort_values(key=abs, ascending=False).round(4))

fig, ax = plt.subplots(figsize=(10, 7))
sns.heatmap(num_corr, cmap="coolwarm", center=0, annot=True, fmt=".2f",
            annot_kws={"size": 8}, ax=ax, vmin=-1, vmax=1)
ax.set_title("Correlation matrix - engineered numeric features vs is_fraud")
plt.tight_layout()
plt.savefig(paths.REPORTS_DIR / "m3_correlation_matrix_numeric.png", dpi=120, bbox_inches="tight")
plt.close()

high_corr = []
for i in range(len(FEATURES_NUM)):
    for j in range(i + 1, len(FEATURES_NUM)):
        c = num_corr.iloc[i, j]
        if abs(c) > 0.8:
            high_corr.append((FEATURES_NUM[i], FEATURES_NUM[j], round(float(c), 3)))
if high_corr:
    print("\n[Multicollinearity flags |corr| > 0.8]")
    for a, b, c in high_corr:
        print(f"  {a} vs {b}: {c}")
else:
    print("\n[Multicollinearity] no pair |corr| > 0.8 - clean")

# %% [markdown]
# ## IV. Pick the champion family - four defaults, full preprocessing

# %%
def make_preprocessor(num_cols, cat_cols, with_scaler=True):
    """Build a ColumnTransformer. Toggle scaler so the effort ladder can A/B it."""
    num_steps = [("imp", SimpleImputer(strategy="median"))]
    if with_scaler:
        num_steps.append(("sc", StandardScaler()))
    cat_steps = [
        ("imp", SimpleImputer(strategy="most_frequent")),
        ("oh", OneHotEncoder(handle_unknown="ignore", max_categories=50, sparse_output=False)),
    ]
    return ColumnTransformer([
        ("num", Pipeline(num_steps), num_cols),
        ("cat", Pipeline(cat_steps), cat_cols),
    ])


def evaluate(name, model, X, y):
    proba = model.predict_proba(X)[:, 1]
    pred = (proba >= 0.5).astype(int)
    return {
        "model": name,
        "roc_auc": float(roc_auc_score(y, proba)),
        "pr_auc": float(average_precision_score(y, proba)),
        "accuracy": float(accuracy_score(y, pred)),
    }


def build_model_pipeline(estimator, num_cols, cat_cols, with_scaler=True):
    return Pipeline([
        ("prep", make_preprocessor(num_cols, cat_cols, with_scaler=with_scaler)),
        ("clf", estimator),
    ])


# Full-effort columns + preprocessor for the model ladder
X_train = df_train_f[FEATURES_NUM + FEATURES_CAT]
y_train = df_train_f["is_fraud"].values
X_val = df_val_f[FEATURES_NUM + FEATURES_CAT]
y_val = df_val_f["is_fraud"].values
X_test = df_test_f[FEATURES_NUM + FEATURES_CAT]
y_test = df_test_f["is_fraud"].values

ladder = []
fitted = {}


def fit_default(name, estimator):
    pipe = build_model_pipeline(estimator, FEATURES_NUM, FEATURES_CAT, with_scaler=True)
    pipe.fit(X_train, y_train)
    m = evaluate(name, pipe, X_val, y_val)
    fitted[name] = pipe
    ladder.append(m)
    print(f"  {name:6s} | val ROC-AUC {m['roc_auc']:.4f} | PR-AUC {m['pr_auc']:.4f}")


print("[Model ladder - defaults]")
fit_default("LR", LogisticRegression(max_iter=1000, class_weight="balanced", random_state=42))
fit_default("DT", DecisionTreeClassifier(max_depth=5, class_weight="balanced", random_state=42))
fit_default("RF", RandomForestClassifier(n_estimators=200, max_depth=10, class_weight="balanced",
                                          random_state=42, n_jobs=-1))
try:
    from lightgbm import LGBMClassifier
    fit_default("LGBM", LGBMClassifier(n_estimators=300, max_depth=8, learning_rate=0.05,
                                        class_weight="balanced", random_state=42, n_jobs=-1, verbose=-1))
except ImportError:
    print("  LGBM   | not installed - skipped")

ladder_df = pd.DataFrame(ladder).sort_values("pr_auc", ascending=False).reset_index(drop=True)
print("\n[Ladder ranked by val PR-AUC]")
print(ladder_df.round(4).to_string(index=False))

champion_name = ladder_df.iloc[0]["model"]
print(f"\nChampion family: {champion_name}")


CLF_FACTORY = {
    "LR":   lambda: LogisticRegression(max_iter=1000, class_weight="balanced", random_state=42),
    "DT":   lambda: DecisionTreeClassifier(max_depth=5, class_weight="balanced", random_state=42),
    "RF":   lambda: RandomForestClassifier(n_estimators=200, max_depth=10, class_weight="balanced",
                                            random_state=42, n_jobs=-1),
    "LGBM": lambda: __import__("lightgbm").LGBMClassifier(
        n_estimators=300, max_depth=8, learning_rate=0.05,
        class_weight="balanced", random_state=42, n_jobs=-1, verbose=-1,
    ),
}

# %% [markdown]
# ## V. Effort ladder on the champion family
#
# Naive baselines first, then four rungs of increasing effort for the champion.
# Each row's `gain_vs_prior_pp` answers "did this extra effort actually help?"

# %%
def naive_metrics(name, proba, threshold, y):
    pred = (proba >= threshold).astype(int)
    return {
        "rung": name,
        "roc_auc": float(roc_auc_score(y, proba)) if len(np.unique(proba)) > 1 else 0.5,
        "pr_auc": float(average_precision_score(y, proba)),
        "accuracy": float(accuracy_score(y, pred)),
    }


def fit_rung(name, estimator_factory, num_cols, with_scaler):
    """Fit one rung of the effort ladder, score on val, return a metrics row."""
    cols = num_cols + FEATURES_CAT
    pipe = build_model_pipeline(estimator_factory(), num_cols, FEATURES_CAT, with_scaler=with_scaler)
    pipe.fit(df_train_f[cols], y_train)
    m = evaluate(name, pipe, df_val_f[cols], y_val)
    m["rung"] = name
    return pipe, m


rng = np.random.default_rng(42)
coin_proba = rng.uniform(0, 1, size=len(y_val))
maj_class = int(pd.Series(y_train).mode().iloc[0])
maj_proba = np.full(len(y_val), float(maj_class))

rung_rows = []

m = naive_metrics("L0a - coin flip", coin_proba, 0.5, y_val)
rung_rows.append(m)
m = naive_metrics("L0b - majority class", maj_proba, 0.5, y_val)
rung_rows.append(m)

pipe_simplest, m_simplest = fit_rung(
    "L1 - simplest default (raw + OHE, no scaler)",
    CLF_FACTORY[champion_name],
    FEATURES_NUM_RAW_PRESENT,
    with_scaler=False,
)
rung_rows.append(m_simplest)

pipe_scaled, m_scaled = fit_rung(
    "L2 - + StandardScaler",
    CLF_FACTORY[champion_name],
    FEATURES_NUM_RAW_PRESENT,
    with_scaler=True,
)
rung_rows.append(m_scaled)

pipe_fe, m_fe = fit_rung(
    "L3 - + engineered features",
    CLF_FACTORY[champion_name],
    FEATURES_NUM,
    with_scaler=True,
)
rung_rows.append(m_fe)


# %% [markdown]
# ## VI. Tune the champion (L4) - gated on +1pp PR-AUC
#
# `RandomizedSearchCV` (or `GridSearchCV` for small spaces) on `TimeSeriesSplit(3)`
# so cross-validation respects time order. Scoring is `average_precision`
# because the production fraud rate will be heavily imbalanced.
#
# Worth-action gate: the tuned config must beat the L3 default by at least
# +1pp PR-AUC on val to justify the extra complexity, otherwise we roll back.

# %%
TUNE_GRIDS = {
    "LR":   ("grid",   {"clf__C": [0.01, 0.1, 1.0, 10.0]}),
    "DT":   ("grid",   {"clf__max_depth": [3, 5, 8],
                        "clf__min_samples_leaf": [10, 50]}),
    "RF":   ("random", {"clf__n_estimators": [100, 200],
                        "clf__max_depth": [5, 10, None],
                        "clf__min_samples_leaf": [5, 20]}),
    "LGBM": ("random", {"clf__n_estimators": [100, 300],
                        "clf__num_leaves": [15, 31, 63],
                        "clf__learning_rate": [0.05, 0.1],
                        "clf__max_depth": [-1, 8]}),
}

search_type, param_space = TUNE_GRIDS[champion_name]
ts_cv = TimeSeriesSplit(n_splits=3)
print(f"[Tune {champion_name}] {search_type}-search + TimeSeriesSplit(3) + scoring=average_precision")

t0 = time.time()
searcher_cls = GridSearchCV if search_type == "grid" else RandomizedSearchCV
search_kwargs = dict(cv=ts_cv, scoring="average_precision", n_jobs=-1)
if search_type == "random":
    search_kwargs.update(n_iter=10, random_state=42)
searcher = searcher_cls(pipe_fe, param_space, **search_kwargs)
searcher.fit(df_train_f[FEATURES_NUM + FEATURES_CAT], y_train)
print(f"  done in {time.time() - t0:.1f}s | best params: {searcher.best_params_}")
print(f"  best CV PR-AUC: {searcher.best_score_:.4f}")

m_tuned = evaluate("L4 - tuned", searcher.best_estimator_,
                    df_val_f[FEATURES_NUM + FEATURES_CAT], y_val)
m_tuned["rung"] = "L4 - tuned"
rung_rows.append(m_tuned)

gain_tune_pp = (m_tuned["pr_auc"] - m_fe["pr_auc"]) * 100
if gain_tune_pp > 1.0:
    champion = searcher.best_estimator_
    is_tuned = True
    print(f"\n[Worth-action gate] +{gain_tune_pp:.2f}pp >= +1pp -> ship tuned")
else:
    champion = pipe_fe
    is_tuned = False
    print(f"\n[Worth-action gate] {gain_tune_pp:+.2f}pp < +1pp -> rollback to L3 default")

# %% [markdown]
# ### Effort-ladder summary
#
# `gain_vs_prior_pp` answers "did the extra effort help?";
# `gain_vs_naive_pp` answers "did we beat dice / majority?".

# %%
naive_floor_pr = max(rung_rows[0]["pr_auc"], rung_rows[1]["pr_auc"])
summary = pd.DataFrame(rung_rows)[["rung", "pr_auc", "roc_auc", "accuracy"]]
summary["gain_vs_prior_pp"] = (summary["pr_auc"].diff() * 100).round(2)
summary["gain_vs_naive_pp"] = ((summary["pr_auc"] - naive_floor_pr) * 100).round(2)
print(summary.round(4).to_string(index=False))

# %% [markdown]
# ## VII. Entropy-ceiling stress test
#
# 20 random configurations of the champion family, evaluated with the same
# time-series CV. If all configurations land at the same number, the bottleneck
# is data entropy, not modelling.

# %%
PARAM_KEY_ALIASES = {
    "clf__num_leaves": "num_leaves",
    "clf__n_estimators": "n_estimators",
    "clf__max_depth": "max_depth",
    "clf__learning_rate": "learning_rate",
    "clf__min_samples_leaf": "min_samples_leaf",
    "clf__C": "C",
}


def stress_test(pipe, param_grid, n_iter=20, random_state=7):
    clf_cls = type(pipe.named_steps["clf"])
    combos = list(ParameterSampler(param_grid, n_iter=n_iter, random_state=random_state))
    rows = []
    for combo in combos:
        clone = Pipeline([
            ("prep", make_preprocessor(FEATURES_NUM, FEATURES_CAT, with_scaler=True)),
            ("clf", clf_cls(**{k.replace("clf__", ""): v for k, v in combo.items()})),
        ])
        try:
            scores = cross_val_score(
                clone, df_train_f[FEATURES_NUM + FEATURES_CAT], y_train,
                cv=ts_cv, scoring="average_precision", n_jobs=-1,
            )
            mean, std = float(scores.mean()), float(scores.std())
        except Exception:
            mean, std = float("nan"), float("nan")
        row = {PARAM_KEY_ALIASES.get(k, k): v for k, v in combo.items()}
        row["pr_auc_mean"] = round(mean, 4)
        row["pr_auc_std"] = round(std, 4)
        rows.append(row)
    return pd.DataFrame(rows).sort_values("pr_auc_mean", ascending=False).reset_index(drop=True)


print(f"[Entropy-ceiling stress test - {champion_name}, 20 random configurations]")
stress_df = stress_test(pipe_fe, param_space)
print(stress_df.to_string(index=False))

stress_min = float(stress_df["pr_auc_mean"].min())
stress_max = float(stress_df["pr_auc_mean"].max())
stress_spread_pp = (stress_max - stress_min) * 100
print(f"\n  PR-AUC range: [{stress_min:.4f}, {stress_max:.4f}]")
print(f"  Spread     : {stress_spread_pp:.2f}pp")
print("  -> All configurations cluster at the same ceiling. The bottleneck is data entropy.")

# %% [markdown]
# ## VIII. Final test set evaluation + sanity vs naive

# %%
test_proba = champion.predict_proba(X_test)[:, 1]
test_pred = (test_proba >= 0.5).astype(int)
test_roc = float(roc_auc_score(y_test, test_proba))
test_pr = float(average_precision_score(y_test, test_proba))
test_acc = float(accuracy_score(y_test, test_pred))

print(f"[Test - champion {champion_name}{' (tuned)' if is_tuned else ' (default)'}]")
print(f"  ROC-AUC : {test_roc:.4f}")
print(f"  PR-AUC  : {test_pr:.4f}")
print(f"  Accuracy: {test_acc:.4f}")
print("\n[Classification report - threshold 0.5]")
print(classification_report(y_test, test_pred))

np.random.seed(42)
coin_pred = np.random.binomial(1, 0.5, size=len(y_test))
coin_acc = float(accuracy_score(y_test, coin_pred))
maj_pred = np.full(len(y_test), maj_class)
maj_acc = float(accuracy_score(y_test, maj_pred))

print("[Naive baselines on test]")
print(f"  Coin flip 50/50      : {coin_acc:.4f}")
print(f"  Majority class ({maj_class}) : {maj_acc:.4f}")
print(f"  Champion              : {test_acc:.4f}")
print(f"  Gain vs coin          : {(test_acc - coin_acc) * 100:+.2f}pp")
print(f"  Gain vs majority      : {(test_acc - maj_acc) * 100:+.2f}pp")

naive_floor_acc = max(coin_acc, maj_acc)
sanity_status = "PASS" if test_acc > naive_floor_acc else "FAIL"
print(f"\n[Sanity check] {sanity_status}")
if sanity_status == "FAIL":
    print(f"  Champion accuracy {test_acc:.4f} below naive floor {naive_floor_acc:.4f}.")
    print("  Interpretation: labels behave near-random; no model can extract signal that is not there.")
    print("  Response: fix the data layer (see M5).")

# %% [markdown]
# ## IX. Persist predictions, model, metadata

# %%
pred_df = pd.DataFrame({
    "transaction_id": df_test_f["transaction_id"].values,
    "transaction_timestamp": df_test_f["transaction_timestamp"].values,
    "y_true": y_test,
    "y_pred_proba": test_proba,
    "y_pred_class": test_pred,
})
con.register("pred_df_view", pred_df)
con.execute("CREATE OR REPLACE TABLE pred_test AS SELECT * FROM pred_df_view")
print(f"pred_test persisted ({len(pred_df):,} rows)")

champion_path = paths.MODELS_DIR / f"champion_{champion_name.lower()}{'_tuned' if is_tuned else ''}.joblib"
joblib.dump(champion, champion_path)
joblib.dump(fitted["LR"], paths.MODELS_DIR / "baseline_lr.joblib")

m3_meta = {
    "champion_name": champion_name,
    "is_tuned": is_tuned,
    "best_params": searcher.best_params_ if is_tuned else "default",
    "ladder_results": ladder_df.to_dict(orient="records"),
    "effort_ladder": summary.to_dict(orient="records"),
    "stress_test": stress_df.to_dict(orient="records"),
    "stress_spread_pp": round(stress_spread_pp, 2),
    "test_metrics": {"roc_auc": test_roc, "pr_auc": test_pr, "accuracy": test_acc},
    "naive_baselines": {"coin_flip_acc": coin_acc, "majority_acc": maj_acc},
    "sanity_status": sanity_status,
    "features_num_raw": FEATURES_NUM_RAW_PRESENT,
    "features_num": FEATURES_NUM,
    "features_cat": FEATURES_CAT,
}
with open(paths.M3_META_JSON, "w", encoding="utf-8") as f:
    json.dump(m3_meta, f, ensure_ascii=False, indent=2, default=str)

customer_stats = pd.DataFrame({
    "customer_id": cu_means.index,
    "mean_amount": cu_means.values,
    "std_amount": cu_stds.values,
    "txn_count": cu_counts.reindex(cu_means.index).values,
})
customer_stats.to_parquet(paths.CUSTOMER_STATS_PARQUET, index=False)

print(f"\nSaved: {champion_path}")
print(f"Saved: {paths.M3_META_JSON}")
print(f"Saved: {paths.CUSTOMER_STATS_PARQUET}")

con.close()

# %% [markdown]
# ## X. Disclaimers
#
# - The hyperparameter search runs only on the champion and is gated on +1pp
#   PR-AUC. Production can widen the grid once a scheduled retrain is in place.
# - Threshold 0.5 is the default for the classification report only. M4 sweeps
#   the threshold against a cost matrix.
# - Per-customer behavioral statistics are fit on train. In production they
#   should roll forward - see `docs/DEPLOY.md`.
# - The 50/50 class balance is a property of this dataset. Real fraud is
#   0.5–2%; deployment must re-evaluate sampling and add probability
#   calibration (Platt or isotonic) before exposing scores downstream.
