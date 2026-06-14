"""Stage 3 - validate today's predictions against actual labels.

In production the fraud team confirms labels N days later (dispute window, SOC
investigation). The demo dataset ships labels with the transactions so the join
runs immediately.

Alert rule: if PR-AUC drops more than `ALERT_PR_AUC_DROP_PP` below the M4 test
baseline, log a warning. Hook to Slack / PagerDuty in production.
"""
import json
import sys
from pathlib import Path

import duckdb
import pandas as pd
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src import paths
from src.io_utils import RUN_DATE, dated_path, latest_copy

ALERT_PR_AUC_DROP_PP = 5.0


def _baseline_pr_auc() -> float:
    """Read the M4 test PR-AUC if available; fall back to chance (0.50)."""
    if paths.M4_META_JSON.exists():
        with open(paths.M4_META_JSON, encoding="utf-8") as f:
            return float(json.load(f).get("test_metrics", {}).get("pr_auc", 0.5))
    return 0.5


def main():
    if not paths.DWH_PATH.exists():
        print(f"[validate] {paths.DWH_PATH} not found")
        return

    con = duckdb.connect(str(paths.DWH_PATH))
    df = con.execute("""
        SELECT p.transaction_id,
               p.y_pred_proba,
               p.y_pred_class,
               p.tier,
               r.is_fraud              AS y_true,
               r.transaction_timestamp
        FROM pred_today p
        LEFT JOIN ml_today_raw r USING (transaction_id)
        WHERE r.is_fraud IS NOT NULL
    """).fetchdf()

    if len(df) == 0:
        print("[validate] no labeled rows to validate - skipping")
        con.close()
        return

    pr_auc = float(average_precision_score(df["y_true"], df["y_pred_proba"]))
    roc_auc = float(roc_auc_score(df["y_true"], df["y_pred_proba"]))
    brier = float(brier_score_loss(df["y_true"], df["y_pred_proba"]))
    tier_counts = df["tier"].value_counts().to_dict()

    metrics = {
        "run_date": RUN_DATE,
        "n_scored": len(df),
        "fraud_rate_observed": round(float(df["y_true"].mean()), 4),
        "fraud_rate_predicted": round(float(df["y_pred_class"].mean()), 4),
        "pr_auc": round(pr_auc, 4),
        "roc_auc": round(roc_auc, 4),
        "brier": round(brier, 4),
        "tier_clear": tier_counts.get("clear", 0),
        "tier_low": tier_counts.get("low", 0),
        "tier_medium": tier_counts.get("medium", 0),
        "tier_high": tier_counts.get("high", 0),
    }

    new_row = pd.DataFrame([metrics])
    con.register("new_row", new_row)
    con.execute("CREATE TABLE IF NOT EXISTS monitor_daily AS SELECT * FROM new_row WHERE 1=0")
    con.execute("DELETE FROM monitor_daily WHERE run_date = ?", [RUN_DATE])
    con.execute("INSERT INTO monitor_daily SELECT * FROM new_row")

    csv_dated = dated_path("monitor_daily", "csv", paths.REPORTS_DIR)
    con.execute("SELECT * FROM monitor_daily ORDER BY run_date").fetchdf().to_csv(csv_dated, index=False)
    latest_copy(csv_dated)

    print(f"[validate] n={metrics['n_scored']:,} | PR-AUC={metrics['pr_auc']} | "
          f"Brier={metrics['brier']} | fraud_pred={metrics['fraud_rate_predicted']} "
          f"vs observed={metrics['fraud_rate_observed']}")
    print(f"[validate] tier breakdown: {tier_counts}")

    baseline = _baseline_pr_auc()
    drop_pp = (baseline - pr_auc) * 100
    if drop_pp > ALERT_PR_AUC_DROP_PP:
        print(f"[validate] ALERT: PR-AUC dropped {drop_pp:.2f}pp from baseline {baseline:.4f}")
        print("[validate]        -> trigger investigation; consider retraining")
    else:
        print(f"[validate] PR-AUC drift OK (drop {drop_pp:.2f}pp < {ALERT_PR_AUC_DROP_PP}pp gate)")

    con.close()
    print(f"[validate] DONE (run_date={RUN_DATE})")


if __name__ == "__main__":
    main()
