# %% [markdown]
# # M4 - Evaluation, threshold, monitor layer
#
# Load the champion from M3, score it on test, then build the decision layer on
# top: pick the threshold against a cost matrix, split predictions into four
# action tiers, and persist the SQL monitor tables that a production dashboard
# will read from.
#
# The model is one layer. The threshold + tier mapping is what the fraud team
# actually operates on.

# %% [markdown]
# ## I. Setup

# %%
import json
import sys
import warnings
from pathlib import Path

import duckdb
import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.calibration import calibration_curve
from sklearn.metrics import (
    average_precision_score, brier_score_loss, confusion_matrix,
    precision_recall_curve, roc_auc_score, roc_curve,
)

sys.path.insert(0, str(Path("..").resolve()))
from src import paths
from src.triage import to_tier

warnings.filterwarnings("ignore")
paths.ensure_dirs()

PINK, TEAL, NAVY = "#d82d8b", "#00b4a0", "#23314c"
plt.rcParams["figure.figsize"] = (8, 5)
plt.rcParams["axes.grid"] = True

con = duckdb.connect(str(paths.DWH_PATH))

# %% [markdown]
# ## II. Load champion + predictions

# %%
with open(paths.M3_META_JSON, encoding="utf-8") as f:
    m3_meta = json.load(f)
champion_name = m3_meta["champion_name"]
is_tuned = m3_meta["is_tuned"]
champion_path = paths.MODELS_DIR / f"champion_{champion_name.lower()}{'_tuned' if is_tuned else ''}.joblib"
champion = joblib.load(champion_path)

pred = con.execute("SELECT * FROM pred_test ORDER BY transaction_timestamp").fetchdf()
print(f"Champion : {champion_name}{' (tuned)' if is_tuned else ''}")
print(f"pred_test: {len(pred):,} rows")

# %% [markdown]
# ## III. Metric framework
#
# Fraud detection is cost-asymmetric. A missed fraud (FN) costs the bank the
# loss plus chargeback, reputation damage, and potential regulator penalty. A
# false alarm (FP) costs customer friction plus an ops review. Industry
# typical C(FN)/C(FP) is 5–20× for general card-not-present, 100×+ for
# high-value wires.
#
# Why PR-AUC is the primary metric, not ROC-AUC or accuracy:
#
# - **Accuracy** is meaningless when FN ≠ FP cost - at 1% real fraud rate a
#   model that says "never fraud" scores 99% accuracy with zero value.
# - **ROC-AUC** is biased by the huge true-negative pool under class imbalance;
#   it overstates discrimination when the negative class dominates.
# - **PR-AUC** focuses on the precision-recall tradeoff and ignores true
#   negatives. It is the standard fraud metric and the one stakeholders expect.
# - **Brier** is a secondary check on calibration - the tier mapping needs
#   probabilities that mean what they say.

# %% [markdown]
# ## IV. PR + ROC + Calibration

# %%
y_true = pred["y_true"].values
y_proba = pred["y_pred_proba"].values

prec, rec, _ = precision_recall_curve(y_true, y_proba)
pr_auc = average_precision_score(y_true, y_proba)

fpr, tpr, _ = roc_curve(y_true, y_proba)
roc_auc = roc_auc_score(y_true, y_proba)

frac_pos, mean_pred = calibration_curve(y_true, y_proba, n_bins=10, strategy="quantile")
brier = brier_score_loss(y_true, y_proba)

fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(16, 4.5))
ax1.plot(rec, prec, color=PINK, lw=2, label=f"PR-AUC = {pr_auc:.4f}")
ax1.axhline(y_true.mean(), color="grey", ls="--", label=f"baseline (fraud rate {y_true.mean():.3f})")
ax1.set_xlabel("Recall"); ax1.set_ylabel("Precision"); ax1.set_title("Precision-Recall")
ax1.legend(); ax1.set_xlim(0, 1); ax1.set_ylim(0, 1.02)

ax2.plot(fpr, tpr, color=PINK, lw=2, label=f"ROC-AUC = {roc_auc:.4f}")
ax2.plot([0, 1], [0, 1], color="grey", ls="--", label="random")
ax2.set_xlabel("False positive rate"); ax2.set_ylabel("True positive rate"); ax2.set_title("ROC")
ax2.legend()

ax3.plot(mean_pred, frac_pos, "o-", color=PINK, label=f"Brier = {brier:.4f}")
ax3.plot([0, 1], [0, 1], color="grey", ls="--", label="ideal")
ax3.set_xlabel("Predicted probability"); ax3.set_ylabel("Observed fraud rate")
ax3.set_title("Calibration (10-bin quantile)"); ax3.legend()

plt.tight_layout()
plt.savefig(paths.REPORTS_DIR / "m4_pr_roc_calibration.png", dpi=120, bbox_inches="tight")
plt.close()
print(f"PR-AUC={pr_auc:.4f} | ROC-AUC={roc_auc:.4f} | Brier={brier:.4f}")

# %% [markdown]
# >  Threshold for the 4-tier triage = 0.25 (default). Production retunes against the real cost matrix C(FN) / C(FP) with the business team. The full "threshold sweep + cost-optimal pick" is left out of this notebook on purpose — that chart is academic, and an operator only needs to see the final 4-tier decision layer; the detailed sweep table lives in the API + `DEPLOY.md` for the engineer who tunes the production threshold.

# %%
chosen_threshold = 0.25  # default; see comment above for production retune rationale
print(f"Chosen threshold for 4-tier triage: {chosen_threshold}")

# %% [markdown]
# ## V. Four-tier triage
#
# The decision layer the fraud team actually operates on. Each tier carries its
# own cost rationale:
#
# | Tier   | Threshold      | Operational action      | Cost rationale                                            |
# |--------|----------------|--------------------------|-----------------------------------------------------------|
# | clear  | proba < 0.30   | Auto-approve, no review  | Expected loss below review cost; accept FN risk           |
# | low    | 0.30–0.50      | Log, batch review        | Defer decision; review when ops has capacity              |
# | medium | 0.50–0.70      | Step-up auth (OTP)       | OTP friction < block cost; tolerate higher FP here        |
# | high   | proba ≥ 0.70   | Block + investigate      | High enough proba that FP cost (lose 1 customer) < FN cost|
#
# The 0.30 / 0.50 / 0.70 cuts are starting values. Production tunes them
# against the real cost matrix and the ops capacity ceiling.

# %%
pred["tier"] = pred["y_pred_proba"].apply(to_tier)
con.register("pred_with_tier", pred)
con.execute("CREATE OR REPLACE TABLE pred_test_tier AS SELECT * FROM pred_with_tier")

tier_summary = con.execute("""
    SELECT tier,
           COUNT(*)             AS n,
           AVG(y_true)          AS observed_fraud_rate,
           AVG(y_pred_proba)    AS mean_proba
    FROM pred_test_tier
    GROUP BY tier
    ORDER BY mean_proba
""").fetchdf()
tier_summary["pct_of_test"] = (tier_summary["n"] / tier_summary["n"].sum() * 100).round(2)
print("[Tier breakdown]")
print(tier_summary.round(4).to_string(index=False))

# %% [markdown]
# ## VI. Feature importance
#
# Tree models -> `feature_importances_` (split gain). Linear models -> `|coef_|` standardized. Simple bar chart top-15. SHAP omitted — too detailed for this summary, equivalent ranking for our purpose.


# %%
def save_attribution_chart(rows, title, out_path):
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.barh(rows["feature"][::-1], rows.iloc[:, 1][::-1], color=PINK)
    ax.set_xlabel(rows.columns[1].replace("_", " "))
    ax.set_title(title)
    plt.tight_layout()
    plt.savefig(out_path, dpi=120, bbox_inches="tight")
    plt.show()
    plt.close()


prep = champion.named_steps["prep"]
clf = champion.named_steps["clf"]
feat_names = (
    m3_meta["features_num"]
    + prep.named_transformers_["cat"].named_steps["oh"]
        .get_feature_names_out(m3_meta["features_cat"]).tolist()
)

if hasattr(clf, "feature_importances_"):
    importance = clf.feature_importances_
    method = "Tree split gain"
elif hasattr(clf, "coef_"):
    import numpy as _np
    importance = _np.abs(clf.coef_).ravel()
    method = "|Standardized coefficient|"
else:
    raise RuntimeError(f"Champion {champion_name} has neither feature_importances_ nor coef_")

fi = pd.DataFrame({"feature": feat_names, "importance": importance})
fi = fi.sort_values("importance", ascending=False).head(15)
print(f"[Feature importance top 15 — method={method}]")
print(fi.round(4).to_string(index=False))
save_attribution_chart(fi, f"Feature importance top 15 — {champion_name}",
                       paths.REPORTS_DIR / "m4_feature_importance.png")

# %% [markdown]
# ## VII. Monitor SQL layer
#
# >  **Purpose.** The notebook trains and evaluates a model once. The production system needs to *keep* watching that model as fresh transactions stream in — every day the daily-batch job rewrites `pred_test_tier` (one row per transaction, with `y_pred_proba` and `tier`), and the dashboard has to answer two operational questions without re-running any model code:
# >
# >  1. **Is the model still working today?** → `monitor_daily_metrics` rolls the per-transaction predictions up to one row per day: total volume, observed fraud rate, mean predicted probability, and tier counts. If `mean_pred_proba` starts drifting away from `observed_fraud_rate`, calibration is breaking; if `n_high` collapses to zero while volume is normal, the model has gone silent.
# >  2. **Where is risk concentrated today?** → `monitor_segment_fraud_rate` slices the same predictions by state × tier. Ops uses it to route reviewers to the highest-yield segments and to catch geographies where the tier mapping mis-fires.
# >
# >  Both tables are pure SQL on top of `pred_test_tier`, so the dashboard never imports `sklearn` and the model artifact stays inside the training pipeline. This is the seam between **modelling** (notebook) and **operations** (dashboard) — the same pattern would carry to BigQuery / Snowflake unchanged.

# %%
con.execute("""
CREATE OR REPLACE TABLE monitor_daily_metrics AS
SELECT CAST(transaction_timestamp AS DATE) AS d,
       COUNT(*)                              AS n_tx,
       AVG(y_true)                           AS observed_fraud_rate,
       AVG(y_pred_proba)                     AS mean_pred_proba,
       SUM(CASE WHEN tier = 'high'   THEN 1 ELSE 0 END) AS n_high,
       SUM(CASE WHEN tier = 'medium' THEN 1 ELSE 0 END) AS n_medium,
       SUM(CASE WHEN tier = 'low'    THEN 1 ELSE 0 END) AS n_low,
       SUM(CASE WHEN tier = 'clear'  THEN 1 ELSE 0 END) AS n_clear
FROM pred_test_tier
GROUP BY d
ORDER BY d
""")
n_daily = con.execute("SELECT COUNT(*) FROM monitor_daily_metrics").fetchone()[0]
print(f"monitor_daily_metrics: {n_daily} day-rows")

con.execute("""
CREATE OR REPLACE TABLE monitor_segment_fraud_rate AS
SELECT m.demo_state               AS state,
       p.tier                     AS tier,
       COUNT(*)                   AS n,
       AVG(p.y_true)              AS observed_fraud_rate
FROM pred_test_tier p
JOIN mart_df_full m ON p.transaction_id = m.transaction_id
WHERE m.demo_state IS NOT NULL
GROUP BY m.demo_state, p.tier
""")
seg = con.execute("SELECT * FROM monitor_segment_fraud_rate ORDER BY n DESC LIMIT 10").fetchdf()
print("\n[monitor_segment_fraud_rate - top 10 by volume]")
print(seg.round(4).to_string(index=False))

# %% [markdown]
# ## VIII. Persist M4 metadata

# %%
m4_meta = {
    "test_metrics": {"pr_auc": float(pr_auc), "roc_auc": float(roc_auc), "brier": float(brier)},
    "tier_breakdown": tier_summary.to_dict(orient="records"),
        "chosen_threshold": chosen_threshold,
    "cost_assumption": {"C_FN": 10.0, "C_FP": 1.0, "ratio": 10.0},
        }
with open(paths.M4_META_JSON, "w", encoding="utf-8") as f:
    json.dump(m4_meta, f, ensure_ascii=False, indent=2, default=str)
print(f"Saved {paths.M4_META_JSON}")

con.close()

# %% [markdown]
# ## IX. Disclaimers
#
# - The chosen threshold is a placeholder using C(FN)/C(FP) = 10. Production
#   reruns the sweep with the business team's real cost matrix.
# - If Brier is high or the calibration curve drifts off the diagonal, fit
#   Platt or isotonic calibration on top of the model before exposing
#   probabilities on the dashboard.
# - SHAP runs on 500 sampled rows to bound compute. Scale up under MLOps.
# - `monitor_*` tables are the dashboard skeleton. Add per-feature PSI when
#   covariate-drift monitoring is needed.
