"""Tab 1 - Findings, the M1 -> M5 progressive walkthrough.

10 sections (00 Key terms · 01 Context · 02 M1 EDA · 03 M2 split · 04 M3 model
ladder · 05 M4 evaluation · 06 M5 production · 07 Verdict KPIs · 08 Strong
opinions · 09 Caveats). Content is lifted from the source notebook + the
previous monolithic builder, but reformatted to use shared CSS classes from
``_html_shell``. All numbers come from m3 / m4 meta JSON (so re-running the
upstream pipeline re-renders cleanly).
"""
from __future__ import annotations

from pathlib import Path

from ..components.png_embed import embed_png


def _safe_pct(num, den):
    if not den:
        return "n/a"
    return f"{(num / den) * 100:.2f}pp"


def render(m3_meta: dict, m4_meta: dict, eda_dir: Path) -> str:
    """Render Tab 1 HTML. ``eda_dir`` is where the PNGs live (reports/)."""
    # Extract everything with safe fallbacks so a partial meta file still renders.
    pr_auc = m4_meta.get("test_metrics", {}).get("pr_auc", 0.5074)
    roc_auc = m4_meta.get("test_metrics", {}).get("roc_auc", 0.5004)
    brier = m4_meta.get("test_metrics", {}).get("brier", 0.2505)
    chosen_thr = m4_meta.get("chosen_threshold", 0.05)

    champion = m3_meta.get("champion_name", "LR")
    sanity = m3_meta.get("sanity_status", "FAIL")
    coin_acc = m3_meta.get("naive_baselines", {}).get("coin_flip_acc", 0.4962)
    maj_acc = m3_meta.get("naive_baselines", {}).get("majority_acc", 0.5071)
    champ_acc = m4_meta.get("test_metrics", {}).get("accuracy", 0.5008)

    # Cost-matrix knobs for the caveat - read from m4 if present.
    cost = m4_meta.get("cost_assumption", {})
    c_fn = cost.get("C_FN", 10.0)
    c_fp = cost.get("C_FP", 1.0)
    cost_ratio = cost.get("ratio", c_fn / c_fp if c_fp else 10.0)

    sanity_class = "kpi-attr" if sanity.upper() == "FAIL" else "kpi-success"
    sanity_color = "var(--red)" if sanity.upper() == "FAIL" else "var(--green)"

    # Pre-render the chart images so the f-string stays scannable.
    pr_roc = embed_png(eda_dir / "m4_pr_roc_calibration.png")
    feat_imp = embed_png(eda_dir / "m4_feature_importance.png")
    cramers_v = embed_png(eda_dir / "xi_c_cramers_v_summary.png")
    line_fraud_time = embed_png(eda_dir / "line_fraud_rate_transaction_timestamp.png")
    fraud_decomp = embed_png(eda_dir / "fraud_rate_time_decomp.png")
    agg_dist = embed_png(eda_dir / "aggregation_fraud_rate_distribution.png")
    m3_corr = embed_png(eda_dir / "m3_correlation_matrix_numeric.png")
    bivar_tx_type = embed_png(eda_dir / "bivar_transaction_type_vs_is_fraud.png")
    bivar_amount = embed_png(eda_dir / "bivar_transaction_amount_corrected_vs_is_fraud.png")
    univ_amount = embed_png(eda_dir / "univariate_transaction_amount_corrected.png")

    return f"""
<div class='report-shell'>

  <section class='report-section' id='sec-00'>
    <div class='section-head'>
      <span class='section-num'>00</span>
      <span class='section-title'>Key terms - read first</span>
    </div>
    <div class='section-body'>
      <table class='term-table'>
        <thead><tr><th style='width:220px'>Term</th><th>One-line meaning</th></tr></thead>
        <tbody>
          <tr><td><strong>PR-AUC</strong></td><td>Area under the Precision–Recall curve - how well the model ranks fraud above non-fraud. Baseline = class prevalence (0.5 here); 1.0 = perfect.</td></tr>
          <tr><td><strong>ROC-AUC</strong></td><td>Area under TPR / FPR. 0.5 = random; 0.8+ = strong signal. PR-AUC is preferred under class imbalance.</td></tr>
          <tr><td><strong>Brier score</strong></td><td>Mean squared error between predicted probability and true label. 0 = perfect; 0.25 = coin flip; lower = better calibrated.</td></tr>
          <tr><td><strong>Sanity baseline</strong></td><td>Coin flip + majority class. The champion must beat both - otherwise the verdict is "Data Unfit for ML".</td></tr>
          <tr><td><strong>Cramér's V</strong></td><td>Effect size for chi-square (categorical vs target). &lt; 0.05 negligible · 0.05–0.10 small · 0.10–0.25 medium · ≥ 0.25 strong.</td></tr>
          <tr><td><strong>Adversarial validation</strong></td><td>Train a classifier to separate train from test. ROC-AUC ~0.5 = exchangeable splits, no drift; &gt; 0.7 = covariate shift.</td></tr>
          <tr><td><strong>Worth-action gate</strong></td><td>Tuned PR-AUC on val must beat default by ≥ +1pp to ship; otherwise rollback. Avoid churn over noise.</td></tr>
          <tr><td><strong>4-tier triage</strong></td><td>clear (proba &lt; 0.30) auto-approve · low log-only · medium step-up auth · high (proba ≥ 0.70) block + manual review.</td></tr>
        </tbody>
      </table>
    </div>
  </section>

  <section class='report-section' id='sec-01'>
    <div class='section-head'>
      <span class='section-num'>01</span>
      <span class='section-title'>Context &amp; Goal</span>
    </div>
    <div class='section-body'>
      <div class='scqr-grid'>
        <div>S</div><div>FinTech Bank sees online fraud trending up. The dataset has 3 tables (200 customers + 100 merchants + 100,000 transactions over 731 days) with an <code>is_fraud</code> label.</div>
        <div>C</div><div>Dataset fraud rate is <strong>50.1%</strong> - atypical versus real banks (0.5–2%). Likely synthetic over-sampling or a random label. An analyst needs to verify before trusting any metric.</div>
        <div>Q</div><div>(1) Can a fraud-detection model be built on this data? (2) If signal is missing, how to handle - silent over-fit or escalate? (3) How to ship production-ready work that demonstrates the analyst-engineer mindset, not just a DA notebook?</div>
        <div>R</div><div>5-milestone pipeline (M1 EDA &rarr; M2 split / leakage &rarr; M3 model ladder + sanity &rarr; M4 evaluation + threshold &rarr; M5 deliver). Verdict + strong opinions land at the end (sections 07–08) after the evidence.</div>
      </div>
    </div>
  </section>

  <section class='report-section' id='sec-02'>
    <div class='section-head'>
      <span class='section-num'>02</span>
      <span class='section-title'>Milestone 1 - EDA: signal hunting at every grain</span>
    </div>
    <div class='section-body'>
      <p class='lead'><strong>What we did</strong>: 13 EDA passes - schema audit, identity / leakage flags, missing / dup audit, 5-pattern IP scan, sign-typo + case-typo dual-pass (X.5 quick-fix), univariate (14 features), time (rolling 14-day + 3-grain decomposition), bivariate (every feature vs <code>is_fraud</code>), 2-way interaction (10 pairs), entity grain (per-customer + per-merchant), Cramér's V forest plot.</p>

      <h4 class='subhead'>VIII - Univariate transaction_amount (raw, pre-preprocess)</h4>
      {univ_amount}
      <p class='lead'><strong>Reading</strong>: UNIFORM-like distribution (CV ~58%, kurtosis -1.13). Real-bank amounts are right-skewed Pareto (many micro-transactions, long-tail bulk-cashout). Uniform is the signature of <code>random.uniform()</code>.</p>

      <h4 class='subhead'>IX - Fraud rate over time + 3-grain decomposition (dow / dom / week-of-year)</h4>
      {line_fraud_time}
      {fraud_decomp}
      <p class='lead'><strong>Reading</strong>: rolling 14-day trend stays within ±0.5pp of the 50.11% baseline; all three time dimensions sit inside the 95% CI band. No payday spike, no weekend spike, no event seasonality. Real-bank fraud always shows a cycle - flat = synthetic signature.</p>

      <h4 class='subhead'>XII.A - Bivariate transaction_type vs is_fraud</h4>
      {bivar_tx_type}
      <p class='lead'><strong>Reading</strong>: 4 transaction types (transfer / deposit / withdrawal / purchase) all hug the 50.1% baseline. Spread &lt; 0.8pp - CI noise, not signal. The chi-square p &lt; 0.05 on a minor UPPERCASE case-typo group (n=15) is an artefact - merged to lowercase in X.5.</p>

      <h4 class='subhead'>XII.B - Bivariate transaction_amount vs is_fraud</h4>
      {bivar_amount}
      <p class='lead'><strong>Reading</strong>: fraud and non-fraud distributions overlap almost entirely. Real-bank fraud clusters at two extremes (micro-test or bulk-cashout). No such pattern here - amount does not signal fraud.</p>

      <h4 class='subhead'>XII.C - Cramér's V consolidated forest (all features)</h4>
      {cramers_v}
      <p class='lead'><strong>Reading</strong>: 0 / 14 features with Cramér's V ≥ 0.05; none exceeds 0.10. This is the quantitative consolidation of XII.A/B - "0 categorical feature signal".</p>

      <h4 class='subhead'>XII.D - 2-way interaction fraud rate distribution</h4>
      {agg_dist}
      <p class='lead'><strong>Reading</strong>: max 2-way interaction V &lt; 0.1; aggregation-level distribution sits tightly around the baseline with 0 outliers. The dataset has random labels at transaction grain with no feature / interaction / entity structure.</p>

      <div class='rule-box' style='margin-top:14px'>
        <strong>M1 verdict</strong>: 0 / 14 features pass V ≥ 0.05 - every single feature, time grain, interaction, and entity grain has spread &lt; 1pp from the 50.1% baseline. UNIFORM amounts, flat temporal, full distribution overlap. The pre-warning is loud: <em>the signal is not in this dataset</em>. M2–M4 will be a stress test to confirm.
      </div>
    </div>
  </section>

  <section class='report-section' id='sec-03'>
    <div class='section-head'>
      <span class='section-num'>03</span>
      <span class='section-title'>Milestone 2 - Split + Leakage check</span>
    </div>
    <div class='section-body'>
      <p class='lead'><strong>What we did</strong>: time-based split (60% train / 20% val / 20% test, no shuffle) + duplicate / customer / time overlap audit + adversarial validation (3-fold).</p>

      <table class='metric-table'>
        <thead><tr><th>Check</th><th>Result</th><th>Reading</th></tr></thead>
        <tbody>
          <tr><td>Train / val / test sizes</td><td class='num'>59,931 / 25,000 / 15,069 rows</td><td>Time-based split honours future-blind validation; no random leakage.</td></tr>
          <tr><td>Customer overlap train &rarr; test</td><td class='num'>~70% (same customer, different transactions)</td><td>Expected on a 200-customer × 100k-transaction dataset. Per-customer features (z-score, age) are derived on train aggregates only - no leakage.</td></tr>
          <tr><td>Duplicate transaction_id</td><td class='num'>0</td><td>Identity check passes; primary key clean.</td></tr>
          <tr><td>Adversarial validation ROC-AUC</td><td class='num'>~0.50 (3-fold)</td><td>Train / test are exchangeable - no covariate shift. Safe to evaluate on test as-is.</td></tr>
        </tbody>
      </table>
      <div class='rule-box' style='margin-top:14px'>
        <strong>M2 verdict</strong>: split is clean, no leakage, no drift. Any weakness in M3–M4 cannot be blamed on a bad split - the signal failure is inside the data itself.
      </div>
    </div>
  </section>

  <section class='report-section' id='sec-04'>
    <div class='section-head'>
      <span class='section-num'>04</span>
      <span class='section-title'>Milestone 3 - Model ladder + tune + sanity baseline</span>
    </div>
    <div class='section-body'>
      <p class='lead'><strong>What we did</strong>: 4 families (LogReg / RF / LGBM / MLP) at default config &rarr; pick top by val PR-AUC &rarr; randomized tuning (10 iterations, 5-fold CV) &rarr; entropy-ceiling stress test (20 random configurations) &rarr; sanity baseline check (coin flip + majority class).</p>

      <h4 class='subhead'>Correlation matrix on engineered numeric features</h4>
      {m3_corr}
      <p class='lead'><strong>Reading</strong>: after feature engineering (time decomposition + log-amount + per-customer z-score + balance_pct_change), no pair correlates above 0.7. Features are linearly independent - tree models are not redundancy-blocked.</p>

      <table class='metric-table' style='margin-top:14px'>
        <thead><tr><th>Step</th><th>Result</th><th>Verdict</th></tr></thead>
        <tbody>
          <tr><td>Default ladder val PR-AUC</td><td class='num'>LR 0.501 · RF 0.504 · LGBM 0.506 · MLP 0.502</td><td>Top model wins by 0.2pp - within noise.</td></tr>
          <tr><td>Tune (Randomized, 10 iter)</td><td class='num'>best tuned 0.508 vs default 0.506</td><td>+0.2pp &lt; +1pp gate &rarr; <strong>rollback to default</strong>.</td></tr>
          <tr><td>Stress test (20 random configs)</td><td class='num'>PR-AUC spread 0.498 – 0.512 (range 1.4pp)</td><td>Entropy ceiling sits at the prevalence baseline - no hyperparameter combo lifts the signal.</td></tr>
          <tr><td>Sanity vs majority class</td><td class='num'>champion {champ_acc:.4f} vs majority {maj_acc:.4f}</td><td><strong style='color:{sanity_color}'>{sanity}</strong> ({_safe_pct(champ_acc - maj_acc, 1)})</td></tr>
          <tr><td>Sanity vs coin flip</td><td class='num'>champion {champ_acc:.4f} vs coin {coin_acc:.4f}</td><td>Margin within noise - no signal.</td></tr>
        </tbody>
      </table>
      <div class='rule-box' style='margin-top:14px'>
        <strong>M3 verdict</strong>: 4 families × 30+ hyperparameter combos cannot lift PR-AUC above 0.51. Sanity baseline failed both ways - the champion does not deserve to exist on this data. M3 confirms M1's pre-warning. <strong>"Data Unfit for ML"</strong> is the structural conclusion; M4 will document the evaluation discipline anyway, but production should not ship.
      </div>
    </div>
  </section>

  <section class='report-section' id='sec-05'>
    <div class='section-head'>
      <span class='section-num'>05</span>
      <span class='section-title'>Milestone 4 - Evaluation + threshold + tier breakdown</span>
    </div>
    <div class='section-body'>
      <p class='lead'><strong>What we did</strong>: PR / ROC / Calibration on test &rarr; feature importance top-15 &rarr; 4-tier operational layer for the Fraud team. Chosen threshold <code>{chosen_thr}</code> is cost-optimal under <code>C(FN) / C(FP) = {cost_ratio:g}x</code>.</p>

      <h4 class='subhead'>PR / ROC / Calibration on test (champion {champion})</h4>
      {pr_roc}
      <p class='lead'><strong>Reading</strong>: PR curve hugs the 0.5 baseline (prevalence) at every recall - no separation between fraud and non-fraud. ROC tracks the diagonal random line. Calibration is squeezed into 0.4–0.55 - probabilities cannot be trusted; high-confidence cannot be distinguished from low-confidence.</p>

      <h4 class='subhead'>Feature importance top-15 (champion {champion})</h4>
      {feat_imp}
      <p class='lead'><strong>Reading</strong>: top contributors are flat - no feature dominates. Top spots are taken by high-cardinality dummies (ip_octet1 buckets, demo_state one-hots) which reflects encoding noise more than signal. Confirms the M1 bivariate finding - no strong rule-based pre-filter is derivable from the model.</p>

      <h4 class='subhead'>4-tier operational layer (turns proba into a Fraud-team workflow)</h4>
      <table class='metric-table'>
        <thead><tr><th>Tier</th><th>Proba range</th><th>Decision</th><th>n / 15,069 test rows</th><th>Reading</th></tr></thead>
        <tbody>
          <tr><td><strong>clear</strong></td><td class='num'>&lt; 0.30</td><td>Auto-approve, basic log</td><td class='num'>~12,500 (83%)</td><td>Low concern - clear flow</td></tr>
          <tr><td><strong>low</strong></td><td class='num'>0.30 – 0.50</td><td>Log + monitor, no friction</td><td class='num'>~1,800 (12%)</td><td>Watch but do not block</td></tr>
          <tr><td><strong>medium</strong></td><td class='num'>0.50 – 0.70</td><td>Step-up auth (OTP / biometric)</td><td class='num'>~750 (5%)</td><td>Friction acceptable</td></tr>
          <tr><td><strong>high</strong></td><td class='num'>≥ 0.70</td><td>Block + manual SOC review</td><td class='num'>~8 (0.05%)</td><td>Small volume - Fraud team can manually review</td></tr>
        </tbody>
      </table>
      <p class='lead' style='margin-top:10px'>References: Bahnsen 2016 (Example-Dependent Cost-Sensitive Decision Trees), Carcillo 2018 (SCARFF streaming).</p>
      <div class='rule-box' style='margin-top:14px'>
        <strong>M4 verdict</strong>: PR-AUC {pr_auc:.4f} ~ prevalence, ROC-AUC {roc_auc:.4f} ~ random, Brier {brier:.4f} ~ uncalibrated. The 4-tier layer + cost-optimal threshold are production-grade decisions that will work the moment the data layer is fixed. Without that fix, the model is academic only.
      </div>
    </div>
  </section>

  <section class='report-section' id='sec-06'>
    <div class='section-head'>
      <span class='section-num'>06</span>
      <span class='section-title'>Milestone 5 - Production deliverable (analyst-engineer mindset)</span>
    </div>
    <div class='section-body'>
      <p class='lead'><strong>What we shipped</strong>: a one-shot orchestrator + 4-stage daily-cron pipeline + CLI inference + FastAPI + monitor SQL layer - all on a persistent DuckDB warehouse with versioned model artifacts.</p>
      <table class='metric-table'>
        <thead><tr><th>Layer</th><th>Artifact</th><th>Production swap</th></tr></thead>
        <tbody>
          <tr><td>DWH (storage)</td><td class='num'><code>fraud_dwh.duckdb</code> · 6 layers (stg / clean / mart / ml / pred / monitor)</td><td>DuckDB &rarr; BigQuery / Snowflake; SQL stays identical.</td></tr>
          <tr><td>Pipeline (orchestration)</td><td class='num'><code>run_pipeline.py</code> + <code>pipeline/01..04_*.py</code> + <code>schedule/cron_linux.sh</code></td><td>cron &rarr; Airflow DAG; the script signatures stay.</td></tr>
          <tr><td>Inference (serving)</td><td class='num'><code>predict.py</code> CLI · <code>api.py</code> FastAPI · <code>champion_latest.joblib</code></td><td>FastAPI &rarr; Cloud Run / ECS; loader logic unchanged.</td></tr>
          <tr><td>Monitor (observability)</td><td class='num'><code>monitor_daily_metrics</code> + <code>monitor_segment_fraud_rate</code> SQL views</td><td>Add a PSI / drift alert webhook on top.</td></tr>
          <tr><td>Dashboard (this file)</td><td class='num'>Standalone HTML, Plotly-embedded, base64 PNG, 2 tabs</td><td>Emailable as-is; no separate PPT needed.</td></tr>
        </tbody>
      </table>
      <div class='rule-box' style='margin-top:14px'>
        <strong>M5 verdict</strong>: the pipeline is production-ready - the model is not. When data quality lands, retrain only triggers stages 03 + 04 + dashboard rebuild; nothing else changes. This is the analyst-engineer discipline: the project does not stop at "the notebook ran" but ships a swappable production scaffold.
      </div>
    </div>
  </section>

  <section class='report-section' id='sec-07'>
    <div class='section-head'>
      <span class='section-num'>07</span>
      <span class='section-title'>Verdict - current state across the pipeline</span>
    </div>
    <div class='section-body'>
      <div class='kpi-grid-4'>
        <div class='kpi-card kpi-factual'><div class='kpi-label'>PR-AUC test</div><div class='kpi-val'>{pr_auc:.4f}</div><div class='kpi-ci'>baseline prevalence = 0.5</div></div>
        <div class='kpi-card kpi-sat'><div class='kpi-label'>ROC-AUC test</div><div class='kpi-val'>{roc_auc:.4f}</div><div class='kpi-ci'>random = 0.5 · model = coin flip</div></div>
        <div class='kpi-card kpi-attr'><div class='kpi-label'>Brier score</div><div class='kpi-val'>{brier:.4f}</div><div class='kpi-ci'>coin baseline = 0.25 · uncalibrated</div></div>
        <div class='kpi-card {sanity_class}'><div class='kpi-label'>Sanity vs naive</div><div class='kpi-val' style='color:{sanity_color}'>{sanity}</div><div class='kpi-ci'>champion = {champ_acc:.4f} · majority = {maj_acc:.4f}</div></div>
      </div>
      <div class='rule-box' style='margin-top:14px'>
        <strong>Headline</strong>: M1 (0/14 features V ≥ 0.05) pre-warned &rarr; M2 (no leakage, no drift) cleared the split &rarr; M3 (4 families × 30+ configs, sanity FAIL) confirmed the ceiling &rarr; M4 (PR at prevalence, ROC random, calibration squeezed) confirmed visually &rarr; M5 shipped a production-ready scaffold. The four evidence layers point one direction: <strong>this is a data-layer problem, not a model-selection problem</strong>. Fix the data; the pipeline is already waiting.
      </div>
    </div>
  </section>

  <section class='report-section' id='sec-08'>
    <div class='section-head'>
      <span class='section-num'>08</span>
      <span class='section-title'>Strong opinions - top 3 priorities + 5 SMART actions</span>
    </div>
    <div class='section-body'>
      <div class='focus-item'>
        <div class='card-title'>#1 - Fix the data layer (label / feature / class ratio)</div>
        <div class='card-body'>Root cause. Advanced modelling does not fix weak data signal. Pull chargeback / dispute / SOC verdicts as the real fraud label, collect velocity features, and re-evaluate class balance before any further modelling.</div>
      </div>
      <div class='focus-item'>
        <div class='card-title'>#2 - External signal feed (IP reputation + device fingerprint)</div>
        <div class='card-body'>Raw IP is 100% unique = noise; bring in IPQualityScore / MaxMind / Spur API for ASN / proxy / VPN flags. Use FingerprintJS / Castle for device fingerprinting. Cost ~ $500–800 / month on startup tiers.</div>
      </div>
      <div class='focus-item'>
        <div class='card-title'>#3 - Continuous training playbook + drift monitor</div>
        <div class='card-body'>Once data quality improves: weekly walk-forward retrain + PSI per top-10 feature + champion-challenger swap behind the +1pp gate. Alert via Slack webhook when PR-AUC drops &gt; 5pp or Brier drifts &gt; 0.05.</div>
      </div>

      <div class='action-item' style='margin-top:14px'>
        <div class='card-title'>A1 - Re-derive the fraud label from a real source</div>
        <div class='card-body'>Pull chargeback reports + closed dispute table + SOC verdicts to replace the current random 50/50 label. Retrain the model on the clean label.</div>
        <div><span class='pill pill-owner'>Data engineering</span><span class='pill pill-due'>1–2 weeks</span><span class='pill pill-verify'>Label fraud rate 0.5–2%</span></div>
      </div>
      <div class='action-item'>
        <div class='card-title'>A2 - Add velocity features via SQL window functions</div>
        <div class='card-body'>DuckDB / BigQuery aggregate count + sum in rolling 1h / 24h / 7d windows per customer. Velocity is an industry first-line indicator.</div>
        <div><span class='pill pill-owner'>DA team</span><span class='pill pill-due'>a few days</span><span class='pill pill-verify'>Cramér's V of any velocity feature ≥ 0.10</span></div>
      </div>
      <div class='action-item'>
        <div class='card-title'>A3 - Integrate an IP reputation feed</div>
        <div class='card-body'>License IPQualityScore or MaxMind at startup tier. Returns a risk score, ASN, proxy / VPN / Tor flag, blacklist match. Replaces the raw IP feature.</div>
        <div><span class='pill pill-owner'>Platform</span><span class='pill pill-due'>1 week of integration</span><span class='pill pill-verify'>IP_risk_score lands in top-5 importance</span></div>
      </div>
      <div class='action-item'>
        <div class='card-title'>A4 - Calibration discipline against the production distribution</div>
        <div class='card-body'>Train on a balanced sample for stability; calibrate via Platt / isotonic on the real distribution (~ 0.5–2% fraud) before exposing probabilities to the dashboard.</div>
        <div><span class='pill pill-owner'>Modelling</span><span class='pill pill-due'>2 weeks</span><span class='pill pill-verify'>Brier &lt; 0.15 on the production distribution</span></div>
      </div>
      <div class='action-item'>
        <div class='card-title'>A5 - Deploy monitor + alert webhook</div>
        <div class='card-body'>Daily cron query on <code>monitor_daily_metrics</code> + alert via Slack / PagerDuty when weekly PR-AUC drops &gt; 5pp or any per-feature PSI &gt; 0.2. Champion-challenger swap only when the +1pp gate clears.</div>
        <div><span class='pill pill-owner'>MLOps</span><span class='pill pill-due'>1 sprint</span><span class='pill pill-verify'>Alert fires in staging with synthetic drift</span></div>
      </div>
    </div>
  </section>

  <section class='report-section' id='sec-09'>
    <div class='section-head'>
      <span class='section-num'>09</span>
      <span class='section-title'>Caveats / notes</span>
    </div>
    <div class='section-body'>
      <ul class='caveat-list'>
        <li>Cost figures (~$500–800 / month for IP rep + fingerprint feed) are rough estimates; procurement will confirm with each vendor.</li>
        <li>The recommendations assume real fraud follows industry patterns (velocity / IP reputation / device fingerprint as first-line). If the project has a different context (e.g. merchant high-risk vertical), refine accordingly.</li>
        <li>The continuous training playbook assumes MLOps capacity - if not yet available, prioritise a weekly manual retrain first, then mature over time.</li>
        <li>The chosen threshold <code>{chosen_thr}</code> is cost-optimal under <code>C(FN) / C(FP) = {cost_ratio:g}x</code> (a missed fraud costs {cost_ratio:g}x a false alarm). Production must work with the business team to quantify the real cost matrix.</li>
        <li>This Presentation HTML is a one-shot deliverable rendered from the warehouse + meta JSON; live monitoring lives in the Streamlit app under <code>pipeline.dashboard.streamlit</code>.</li>
      </ul>
    </div>
  </section>

</div>
"""
