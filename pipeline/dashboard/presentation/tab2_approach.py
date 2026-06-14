"""Tab 2 - End-to-End Approach + Analyst-Engineer Mindset.

6 sections A–F covering workflow planning, DWH-first architecture, 6
analyst-engineer case examples, real-world adoption path, proactive
ownership behaviours, and a sprint-by-sprint roadmap. Pure markdown - no
charts, just typography and callouts.
"""
from __future__ import annotations


def render() -> str:
    return """
<div class='report-shell'>

  <section class='report-section' id='sec-A'>
    <div class='section-head'>
      <span class='section-num'>A</span>
      <span class='section-title'>Workflow planning - 5 progressive milestones</span>
    </div>
    <div class='section-body'>
      <p class='lead'>Progressive discipline: lock acceptance criteria only for M1 + M2 (data-independent); sketch M3+ then refine as we reach it (chicken-egg with EDA findings). Drop the 14-section academic pre-template - the reader sees genuine thinking, not a pasted format.</p>
      <table class='metric-table'>
        <thead><tr><th style='width:80px'>Phase</th><th>Goal</th><th>Output</th><th>Gate</th></tr></thead>
        <tbody>
          <tr><td><strong>M1</strong></td><td>Data understanding + preprocessing</td><td><code>df_full.parquet</code> + EDA report + disclaimers</td><td>univariate + bivariate finalize, data-quality issues identified</td></tr>
          <tr><td><strong>M2</strong></td><td>Data prep + leakage audit + temporal split</td><td>3 split tables + <code>splits.json</code> + adversarial validation</td><td>ROC-AUC ~ 0.5 = no drift</td></tr>
          <tr><td><strong>M3</strong></td><td>Feature engineering + model ladder + tune + sanity</td><td><code>champion_*.joblib</code> + <code>m3_meta.json</code></td><td>worth-action gate +1pp · sanity vs coin / majority</td></tr>
          <tr><td><strong>M4</strong></td><td>Evaluation + threshold + calibration + monitor SQL</td><td>PR / ROC / Calibration / threshold / 4-tier breakdown</td><td>cost-matrix justified, monitor tables populated</td></tr>
          <tr><td><strong>M5</strong></td><td>Deliver + recommendations + production playbook</td><td>5 SMART recommendations + continuous training playbook + dashboard</td><td>anyone can reproduce from clone</td></tr>
        </tbody>
      </table>
    </div>
  </section>

  <section class='report-section' id='sec-B'>
    <div class='section-head'>
      <span class='section-num'>B</span>
      <span class='section-title'>DWH-first architecture (DuckDB persistent)</span>
    </div>
    <div class='section-body'>
      <p class='lead'>Single source of truth in <code>fraud_dwh.duckdb</code> persistent file - an analyst opens DBeaver / DuckDB CLI and queries directly without re-running the notebook. Production swap connection string to BigQuery / Snowflake / Postgres - the SQL logic stays the same.</p>
      <table class='metric-table'>
        <thead><tr><th>Layer</th><th>Tables</th><th>Production equivalent</th></tr></thead>
        <tbody>
          <tr><td><strong>stg_*</strong></td><td>stg_transactions / stg_customers / stg_merchants (raw CSV load)</td><td>Lakehouse raw zone (S3 + Athena / GCS + BQ external)</td></tr>
          <tr><td><strong>clean_*</strong></td><td>clean_transactions / clean_customers / clean_merchants (dtype + null normalize)</td><td>dbt staging models</td></tr>
          <tr><td><strong>mart_*</strong></td><td>mart_ttt_full (joined fact + dim + derived feature)</td><td>Feature store (Feast / Tecton)</td></tr>
          <tr><td><strong>ml_*</strong></td><td>ml_train / ml_val / ml_test (versioned temporal split snapshot)</td><td>Versioned dataset (DVC / LakeFS)</td></tr>
          <tr><td><strong>pred_*</strong></td><td>pred_test / pred_today (scoring output + tier)</td><td>Online scoring API output table</td></tr>
          <tr><td><strong>monitor_*</strong></td><td>monitor_daily / monitor_segment_fraud_rate</td><td>Grafana / Looker drift dashboard</td></tr>
        </tbody>
      </table>
    </div>
  </section>

  <section class='report-section' id='sec-C'>
    <div class='section-head'>
      <span class='section-num'>C</span>
      <span class='section-title'>Analyst-engineer mindset - case examples</span>
    </div>
    <div class='section-body'>

      <div class='strength-card'>
        <div class='card-title'>7-case business-logic enumeration for negative balance</div>
        <div class='card-body'>
          M1 §X Q6 does not "drop negative amount" the way a mechanical DA would. Instead it enumerates 7 cases by cashflow + accounting identity:
          Cases 1 / 2 normal (~93.6%) · case 3 outflow_overdraft_valid (~6,272 rows = legitimate credit-card overdraft &rarr; flag <code>flag_balance_overdraft</code>) · case 4 inflow_sign_typo_in_after (~18 rows &rarr; auto-fix <code>after_corrected = abs(a)</code>) · cases 5 / 6 / 7 / other (~97 unrecoverable dirty rows &rarr; <code>flag_balance_dirty</code>, M3 decides keep+flag vs drop). <strong>Preserve volume + audit trail</strong>, no silent drops.
        </div>
      </div>

      <div class='strength-card'>
        <div class='card-title'>Sign-typo auto-fix rule-based test (M1 §X Q7)</div>
        <div class='card-body'>
          Caught tx_id=3738 with a sign-flipped <code>transaction_amount</code>. Hypothesis: data-entry typo, magnitude correct. Test: 42 / 42 rows satisfy the identity using <code>abs(amount)</code> - 100% of transfer / deposit match inflow direction, 100% of purchase / withdrawal match outflow &rarr; auto-fix <code>amount_corrected = abs(amount)</code> + flag <code>flag_amount_sign_typo</code>. <strong>The DA asks business logic first, then writes code</strong> - no reflex row-drop.
        </div>
      </div>

      <div class='strength-card'>
        <div class='card-title'>Adversarial validation - drift check before modelling</div>
        <div class='card-body'>
          M2 trains a separate RF classifier to predict "is this row from train or test?". ROC-AUC ~ 0.5 (3-fold) &rarr; train / test are exchangeable; the fraud model trained on train will generalize to test. Real banks usually see strong drift from changing user behavior - this benchmark is standard MLOps discipline, not case-specific.
        </div>
      </div>

      <div class='strength-card'>
        <div class='card-title'>Worth-action gate + entropy-ceiling stress test</div>
        <div class='card-body'>
          M3 randomized tuning ran 10 iterations with gain &lt; 1pp gate &rarr; rollback to default. Then an entropy-ceiling stress test: 20 random hyperparameter configurations to confirm the conclusion with the full model space. <strong>Avoid over-engineering</strong> - if tuning does not clear the gate, stop, do not spend more compute.
        </div>
      </div>

      <div class='strength-card'>
        <div class='card-title'>Sanity baseline before declaring the model "good"</div>
        <div class='card-body'>
          Compare champion accuracy with (a) coin flip and (b) majority class. FAILED both &rarr; escalate the <strong>"Data Unfit for ML"</strong> disclaimer. This shows the discipline to stop modelling rather than silently over-fit when the data does not support it - a hard-to-teach maturity signal.
        </div>
      </div>

      <div class='strength-card'>
        <div class='card-title'>Cost-matrix threshold + 4-tier operational decision</div>
        <div class='card-body'>
          Threshold is chosen under <code>C(FN) / C(FP) = 10x</code> (a missed fraud costs 10× a false alarm). The 4 tiers (clear &lt; 0.30 / low / medium / high ≥ 0.70) map to operational actions (auto-approve / log / step-up auth / block + manual review). <strong>The model is one layer; the decision layer is what the Fraud team actually operates on</strong> - this is where ML connects to the business workflow.
        </div>
      </div>

    </div>
  </section>

  <section class='report-section' id='sec-D'>
    <div class='section-head'>
      <span class='section-num'>D</span>
      <span class='section-title'>Real-world adoption path - production swap</span>
    </div>
    <div class='section-body'>
      <p class='lead'>Local DuckDB + cron + Plotly HTML is not a limitation - it is a deliberate choice for a 1–2 day case. Production swap on each component preserves the SQL / Python logic.</p>
      <table class='metric-table'>
        <thead><tr><th>Layer</th><th>Case deliverable</th><th>Production swap</th></tr></thead>
        <tbody>
          <tr><td>Storage</td><td>DuckDB persistent file</td><td>BigQuery / Snowflake / Postgres - SQL syntax 95% identical</td></tr>
          <tr><td>Scheduling</td><td>cron + run_pipeline.py</td><td>Airflow DAG / Dagster / Prefect - one task per stage</td></tr>
          <tr><td>Online scoring</td><td>Embedded FastAPI <code>api.py</code></td><td>Containerise with Docker + K8s deploy + horizontal scale</td></tr>
          <tr><td>Dashboard</td><td>Standalone HTML + Streamlit</td><td>Looker Studio / Metabase / Streamlit Cloud - same DuckDB query</td></tr>
          <tr><td>Model registry</td><td>joblib + dated naming + latest pointer</td><td>MLflow / Weights &amp; Biases - native artifact versioning</td></tr>
          <tr><td>Drift alert</td><td>SQL <code>monitor_*</code> + cron query</td><td>Evidently AI / WhyLabs - automatic drift detection + alerts</td></tr>
        </tbody>
      </table>
    </div>
  </section>

  <section class='report-section' id='sec-E'>
    <div class='section-head'>
      <span class='section-num'>E</span>
      <span class='section-title'>Proactive data-ownership mindset</span>
    </div>
    <div class='section-body'>

      <div class='action-item'>
        <div class='card-title'>Append-only disclaimer log discipline</div>
        <div class='card-body'>
          Every assumption / judgment call ships one entry in <code>disclaimers.md</code> with Issue / Choice / Why / Impact. Anyone can trace every decision; anyone taking over does not have to reverse-engineer the pipeline.
        </div>
      </div>

      <div class='action-item'>
        <div class='card-title'>Escalate "Data Unfit for ML" rather than silent over-fit</div>
        <div class='card-body'>
          Sanity FAILED &rarr; escalate the disclaimer to the main verdict + 5 recommendations. <strong>Demonstrates pushing back on the business</strong>, not just executing a spec. This pattern repeats in daily work when data quality is poor.
        </div>
      </div>

      <div class='action-item'>
        <div class='card-title'>Question the premise - 50/50 class-balance check</div>
        <div class='card-body'>
          M1 immediately flags <strong>real bank fraud rate is 0.5–2%; this 50/50 dataset is synthetic over-sampling</strong>. Noted in case-plan.md + disclaimer + final recommendations. The premise is not trusted by default.
        </div>
      </div>

      <div class='action-item'>
        <div class='card-title'>Reproduce-from-clone deliverable discipline</div>
        <div class='card-body'>
          README has a 4-step quickstart (clone + venv + pip + run_pipeline). Anyone opens a terminal and runs it. This is the default expectation for any production analytics deliverable.
        </div>
      </div>

    </div>
  </section>

  <section class='report-section' id='sec-F'>
    <div class='section-head'>
      <span class='section-num'>F</span>
      <span class='section-title'>Next steps - once data quality is fixed</span>
    </div>
    <div class='section-body'>
      <ol style='font-size:13px;color:#4a4f66;line-height:1.75;padding-left:20px'>
        <li><strong>Sprint 1 (1–2 weeks)</strong>: A1 fix label + A2 velocity feature &rarr; rerun M1 bivariate, expect 2–3 features with Cramér's V ≥ 0.10.</li>
        <li><strong>Sprint 2 (1–2 weeks)</strong>: A3 IP reputation feed integration + A4 calibration discipline &rarr; re-run M3 on the clean label, expect PR-AUC ≥ 0.65 on the real 0.5–2% distribution.</li>
        <li><strong>Sprint 3 (1 sprint)</strong>: A5 deploy monitor + alert webhook + canary deploy with 5% shadow-mode traffic.</li>
        <li><strong>Quarterly</strong>: full retrain + champion-challenger swap (worth-action +1pp gate); review the cost matrix with the Fraud business team.</li>
      </ol>
    </div>
  </section>

</div>
"""
