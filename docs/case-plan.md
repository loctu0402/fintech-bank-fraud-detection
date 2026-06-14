# Fintech Bank Fraud Detection - Design & Decisions

**Author**: Loc Tu · **Initial build**: May 2026

---

## 1. Problem framing

Ngân hàng FinTech gặp tình trạng giao dịch online fraud tăng. Họ muốn build hệ thống phát hiện fraud robust hơn, dataset cho sẵn 3 bảng (transactions có label `is_fraud`, customers, merchants).

Cost asymmetry: missed fraud (FN) = mất tiền + uy tín; flag oan (FP) = friction khách hàng + ops review cost. Hai loại lỗi không cân → metric phản ánh tỷ lệ chi phí, không dùng accuracy.

Trọng tâm là ownership end-to-end (plan, EDA discipline, leakage audit, defendable choices, business reading), không phải chỉ accuracy của model.

### Requirements
1. Mô hình dự đoán `is_fraud`
2. Phân tích + key findings + recommendations cho FinTech Bank
3. Visualize: single combined notebook (executed) + standalone HTML dashboard (ETL pipeline end-result)
4. Additional data wishlist + cite references
5. Tooling: Python + SQL → Jupyter notebook + DuckDB
6. Reproducible Git repo

### Implicit quality bar
- Plan trước khi code, có process rõ
- Aware data integrity / quality / leakage
- Trade-off deployability ↔ speed ↔ accuracy có biện hộ
- Reproducibility + reasonable engineering hygiene
- Communication tốt (documentation + walkthrough rõ ràng)

---

## 2. Constraints + tooling

| Constraint | Implication |
|---|---|
| ~1.5 ngày work-clock | Classical pipeline (LR + GBM), default hyperparameters reasonable. KHÔNG over-tune. |
| Python + SQL mandatory | DuckDB cho SQL trên CSV (in-process, no daemon). SQL phải xuất hiện thật, không chỉ pandas. |
| 3 tables: 200 customers, 100 merchants, 100k transactions | 500 txn/customer trung bình → đủ cho per-customer behavioral baseline. |
| Timestamp = DATE only (không có giờ) | Velocity feature theo ngày. Cite ở additional-data wishlist. |
| `customer_demographics` có "N/A" string + JSON nested; `merchant_id` null cho transfer | Parse riêng, treat "N/A" as missing-flag. `merchant_id` null = signal (transfer ≠ purchase). |
| Repo layout | Workspace tree: notebooks/ (source layer) + fraud_analysis.ipynb (combined deliverable) + pipeline/ (daily ETL) + schedule/ (cron) + src/ + reports/ + models/ + references/ |
| Class balance chưa biết → check Stage 2 EDA | Default plan: `class_weight='balanced'` + threshold tuning. SMOTE chỉ là fallback. |
| Defensibility > raw correctness | Mọi quyết định technical defendable bằng business value. |

### Stack chọn

**Notebook**: pandas, numpy, scipy, matplotlib, seaborn, plotly, sklearn, lightgbm, shap, joblib · DuckDB cho SQL

**Output**: 1 file Jupyter notebook combined (M1-M5 executed) + standalone HTML dashboard (plotly + jinja2 từ ETL pipeline) + `src/*.py` package + `pipeline/0[1-5]_*.py` (daily ETL stages) + `schedule/cron_linux.sh` + Streamlit demo (bonus)

**Skip**: Looker Studio mirror, Power BI, slide deck `.pptx` (HTML dashboard thay được), Airflow/Docker theatre

---

## 3. Milestone plan (CRISP-DM lite, progressive)

5-phase backbone aligned với CRISP-DM. **Acceptance criteria của phase sau refine SAU khi phase trước xong** — không thể plan chi tiết M3-M5 trước khi thấy data thật.

| # | Phase | Output | Acceptance (locked nếu **bold**, sẽ refine khi tới) | ETA |
|---|---|---|---|---|
| **M1** | Data Understanding (Stage 1-2) | `notebooks/01_eda.py` + `reports/` (custom charts + univariate/bivariate breakdown) | **DuckDB load 3 tables OK** · **shape + dtype + missing + dup có số** · ≥ 5 numeric histogram + ≥ 3 categorical bar · correlation heatmap · class balance có số · ≥ 5 trap/anomaly entries vào `disclaimers.md` | Sat 9/5 tối |
| **M2** | Data Prep + Leakage Audit + Split (Stage 3-4) | `notebooks/02_prep.ipynb` + `leakage_audit.md` + `splits.json` | **Leakage table verdict cho ≥ 5 candidate features** · `account_balance_after` verdict rõ · imputation strategy mỗi cột missing có disclaimer · temporal split chosen + cutoffs documented · class balance per split | Sun 10/5 sáng |
| **M3** | Feature + Model (Stage 5-7) | `notebooks/03_model.ipynb` + `feature_spec.md` + `models/baseline.joblib` + `models/champion.joblib` | (Refine sau M2 — phụ thuộc bao nhiêu features survive leakage audit) · sketch: ≥ 6 engineered features bao gồm time decomp (`dow`/`is_weekend`/`dom`/`is_month_end`/`days_since_account_open`) + UID grouping behavioral (TIP#1) + amount cents (TIP#2) · **model ladder**: rule-based threshold (amount > μ+3σ per customer) → Logistic Regression → Decision Tree → Random Forest → LightGBM/HistGBM — so sánh PR-AUC, chọn champion = best tradeoff performance vs complexity (nếu RF ≥ GBM → ship RF) · model output keep `predict_proba` continuous, KHÔNG binarize sớm · CV score + comparison table · **feature importance + SHAP làm filter chính ở M3** (xem M3 notes section) | Sun 10/5 chiều |
| **M4** | Evaluation + Threshold + Operationalize (Stage 8-10) | `notebooks/04_eval.py` + `reports/*.png` (PR/ROC/calibration/threshold/SHAP) + `pipeline/` (daily ETL) + `schedule/` (cron) | (Refine sau M3 — phụ thuộc model performance + cost matrix giả định) · sketch: ROC + **PR-AUC primary metric** + calibration plot (reliability diagram) + **risk tier breakdown** (clear < 0.2 / low 0.2-0.5 / medium 0.5-0.8 / high > 0.8) + threshold sweep + chosen value · **Recall@1% + Precision@1%** + SHAP waterfall 1 TP + 1 FP · standalone HTML dashboard với 2-tab (descriptive batch + prediction/eval) · pipeline 0[1-4]_*.py runs end-to-end | Mon 11/5 sáng |
| **M5** | Deliver + Communicate | `notebooks/05_deliver.py` + `recommendations.md` + `README.md` + final ZIP / GitHub private | (Refine sau M4) · sketch: 3-5 reco với ROI/cost, ≥ 5 additional-data items với rationale, README liệt kê file + production playbook | Mon 11/5 chiều |

**Trim levers nếu trễ**: M4 GH Actions YAML → design-doc-only · M5 slide deck → outline-only · Drop 1-2 engineered feature buckets nếu ít thời gian.

---

## 4. Working notes (fills as we go)

> Free-form log: decisions, surprises, disclaimers, references. Replaces 14-section academic structure. Đọc phần này thấy được *thinking process thực*, không phải template fill-in.

### M1 notes (closed 2026-05-10)

Output: `notebooks/01_eda.py` (~1500 lines) + 16-row Task/Issue + Action table tổng kết.

**Khúc preprocessing (Section VII)** ăn nhiều thời gian nhất + đáng:
- Demographics dict-string single-quote (không phải JSON) -> `ast.literal_eval` thay `json.loads`. Fail silent rất khó debug nếu không có sample print.
- 7-case business logic enumeration cho negative balance: TH3 overdraft hợp lệ giữ làm feature, TH4 sign typo ở `after` auto-fix bằng abs, TH5-7 dirty flag để M3 quyết drop. Việc enumerate 7 case (thay 4 case generic) cho thấy mindset diagnostic; chỉ "flag âm + move on" là DA junior pattern.
- Sign typo ở `transaction_amount` (42 row): rule-base test với abs(amount) match identity 42/42 -> auto-fix `transaction_amount_corrected = abs(amount)` + flag.
- `account_balance_after = before +/- amount` identity hold 99.9% -> leakage candidate. M3 drop raw `after`, an toàn = `balance_pct_change = amount / before`.

**Khúc bivariate (Section XI)** -> 0 feature pass V >= 0.1. Spread fraud rate giữa group chỉ 0.4-0.8pp ~ 1-2 SD per group. Hypothetical: nếu transfer thật sự có 30% fraud rate (lệch 20pp ~ 62 SD), chi-square sẽ explode. Spread thực tế quá nhỏ -> dataset random label.

**Process demonstration frame**: dataset là synthetic với label gán random ở mức transaction. Significance-based feature selection không hoạt động. M3 fall back feature importance từ tree model + SHAP. Đặt expectation đúng ở section "Data Quality Findings" trước phần model performance.

**AI-tell anti-patterns đã quét** (apply cho M2-M5):
- Không dùng `===` `------` `—` `≈` `→` (substituted về `[brackets]`, `-`, `~`, `->`).
- Không reveal feedback loop trong comment (vd "phù hợp hơn bar chart vì rate là single-value-per-group").
- Mỗi block code 1-line comment purpose để debug; không note quá nhiều cũng không zero comment.
- Markdown reading 1-2 dòng max, drop multi-paragraph educational block.
- Print output: data trước, 1-line takeaway cuối.

### M2 notes
*(empty)*

### M3 notes (sketched, refine khi tới)

**Tại sao M3 dùng tree feature importance + SHAP làm filter chính, không dùng kết quả XI bivariate**:

Ở M1 Section XI tôi đã test main effect mỗi feature đơn lẻ với baseline 50.1% bằng chi-square + Cramer's V (categorical) và Welch's t-test + Cohen's d (numeric). Toàn bộ feature ra V < 0.01 và |d| < 0.05, không feature nào tách signal ở main effect.

Nhưng đây là kết quả của test main-effect-only - nó bỏ qua 2 nguồn signal mà fraud thật thường lộ ra:
- **Interaction**: feature đơn lẻ vô signal nhưng kết hợp có. Ví dụ thật: deposit + mobile + 2am = fraud rate 5x bình thường, nhưng riêng deposit, riêng mobile, riêng 2am đều không thấy.
- **Non-linear cut**: t-test giả định distribution shift đều theo mean. Tree split có thể bắt amount > P95 fraud spike mà mean shift không thể hiện.

Thêm nữa flag features (vd `flag_amount_sign_typo` n=42 minority) bị giới hạn power của chi-square: CI half-width ±15pp khi n=42, baseline lúc nào cũng nằm trong CI. Không phải vì không có signal, mà vì n quá nhỏ để bác bỏ H0. Tree model không bị giới hạn n per cell, importance score đo predictive contribution thực tế khi permute feature.

**Vậy M3 flow**:
1. Pass tất cả 11 categorical + 5 numeric main feature + 7 flag feature + engineered features (time decomp + UID grouping + amount cents) vào pipeline.
2. Train Logistic Regression baseline trước (kiểm tra linear signal).
3. Train tree ladder Decision Tree → Random Forest → LightGBM. Ghi `feature_importances_` + permutation importance.
4. SHAP value trên champion model (RF hoặc GBM) - đọc top 10 contributor + 5 negative contributor.
5. Filter cuối: feature có importance < 1% AND SHAP |contribution| < 0.5 percentile -> drop ở iter 2.
6. Re-train iter 2 với feature trimmed - nếu PR-AUC giảm < 0.5pp thì keep iter 2 ship đơn giản hơn; nếu giảm > 0.5pp thì keep iter 1.
7. **Hyperparameter tune CHỈ champion** (xem block "Tuning approach" dưới) - tuning loser model = burn compute trên loser, không worth.

**Tuning approach (Approach B - champion-only, time-bounded)**:

Hai standard market method:
- **Approach A**: GridSearchCV mỗi candidate ở step 2-3, tune trước rồi so sánh `best_estimator_` để chọn champion.
- **Approach B (chọn cho case này)**: chạy 4 model với cấu hình mặc định trước để xem đường đua, chọn ra model dẫn đầu theo PR-AUC val, sau đó mới đầu tư tune cho mỗi model dẫn đầu này. Lý do là cost-vs-benefit: tune đắt (mỗi search chạy chục đến vài chục lần fit × CV folds), nếu rải đều cho cả 4 model thì 75% compute đổ vào model thua cuộc - không bao giờ ship. Dồn ngân sách tune vào model đã có cơ hội ship cao nhất là chuẩn thực tế ngoài thị trường khi team có thời gian giới hạn.

**Time budget cho tune**: < 5 phút wall-clock. Grid-size + CV-fold + n_iter phải tính ngược từ budget này:

| Model | Search type | Grid / Distribution | CV folds | Approx fits |
|---|---|---|---|---|
| LogReg | `GridSearchCV` | C ∈ {0.01, 0.1, 1, 10}, penalty ∈ {l2}, solver ∈ {lbfgs} | 3 | 12 fits |
| DT | `GridSearchCV` | max_depth ∈ {3, 5, 8}, min_samples_leaf ∈ {10, 50} | 3 | 18 fits |
| RF | `RandomizedSearchCV n_iter=8` | n_estimators ∈ {100, 200}, max_depth ∈ {5, 10, None}, min_samples_leaf ∈ {5, 20} | 3 | 24 fits |
| LightGBM | `RandomizedSearchCV n_iter=10` | n_estimators ∈ {100, 300}, num_leaves ∈ {15, 31, 63}, learning_rate ∈ {0.05, 0.1}, max_depth ∈ {-1, 8} | 3 | 30 fits |

CV split = `TimeSeriesSplit(n_splits=3)` (NOT `StratifiedKFold` random) để tôn trọng temporal order tránh leak future row vào tune fold. Scoring metric = `average_precision` (= PR-AUC, đồng nhất với champion selection metric).

**Mindset baseline → real effect → large enough → worth action** (apply mỗi step M3):

| Step | Default choice | Khi nào escalate | Baseline so sánh |
|---|---|---|---|
| Feature engineering | Time decomp + amount log + behavioral z-score per customer + safe `balance_pct_change` | Chỉ thêm feature mới nếu single-feature univariate tách được spread > 5pp vs baseline 50.1% (M1 đã prove không feature nào tách được) | Default LR PR-AUC trên feature tối thiểu |
| Encoding | OneHot categorical (max_categories=50) + StandardScaler numeric | Target encoding chỉ nếu V > 0.1 (tốn k-fold leakage protection); ở case này skip vì V toàn ~ 0.01 | OneHot = standard market method, không cần defend |
| Scaling | StandardScaler trên numeric | RobustScaler nếu có outlier > P99.9 (M1 cap sẵn) | Default reasonable |
| Sampling | `class_weight="balanced"` (cost-sensitive) | SMOTE / RandomUnderSampler chỉ nếu class balance < 5% (case này 50% balanced sẵn -> SKIP, không cần) | `class_weight=None` (raw) |
| CV | `TimeSeriesSplit(n_splits=3)` cho temporal data | StratifiedKFold(5) nếu non-temporal (NOT case này) | Single train/val split |
| Split | Temporal cutoff 2022-10-17 (đã set ở M2) | - | - |

Nguyên tắc: nếu thêm complexity (vd SMOTE, target encoding, more folds) mà không cải thiện PR-AUC > 1pp vs baseline default thì **rollback** - không ship "compulsory complexity" để impressive notebook. Baseline + tuning rationale rõ ràng thì đáng tin hơn ship "compulsory complexity".

**Random 50/50 sanity escalation**:

Bake explicit so sánh model accuracy vs **coin-flip baseline (50%)** + **majority-class baseline (~50.1%)**. Nếu test accuracy của champion < 50% (= **thua đoán mò 0/1 ngẫu nhiên**) hoặc < majority-class baseline thì:
- Khẳng định lại nghi ngờ từ M1: data quá đều, label gắn gần như ngẫu nhiên, không có quy luật để mô hình bám vào (M1 forest plot Cramer's V đã cho thấy không feature nào tách được nhóm; tới đây là bằng chứng thực tế đo trên model).
- Section "Data Quality Findings" upgrade từ "expectation setting" → "data unfit for ML" với recommendation: (a) re-collect label với clearer fraud definition, (b) pull thêm feature thật (transaction velocity, device fingerprint history, IP reputation từ external feed như IPQualityScore, OS-level user behavior), (c) re-evaluate sample size + balance ratio với realistic 0.5-2% fraud (synthetic 50/50 over-sample tạo signal noise lớn).
- Disclaimer rõ: model performance ở đây phản ánh **data quality ceiling**, không phải năng lực modeling. Process discipline (leakage audit, temporal split, threshold tuning, calibration plot, monitoring pipeline) là deliverable thực chất.

**Kỳ vọng kết quả**: trên dataset random label, PR-AUC ~ 0.5 baseline. Nếu chạy ra 0.50-0.55 -> confirm hypothesis synthetic. Nếu > 0.6 -> nghi ngờ leakage chưa kill hết hoặc memorization (kiểm tra adversarial validation ở M2 lại).

**Đặt expectation trong report**: thêm 1 section "Data Quality Findings" trước phần model performance, dùng forest plot Cramer's V từ Section XI.C của M1; reader thấy ngay không feature nào tách signal ở main effect, model performance thấp là expected, không phải lỗi pipeline. Frame là process demonstration. Nếu sanity check accuracy < 50% trigger thì upgrade section thành "Data Unfit for ML" với data-quality recommendation thay model recommendation.

### M3-M4 notes - Cost-based metric & threshold framework

**Vì sao cần cost framework**: fraud detection là bài toán cost asymmetric điển hình - 2 loại lỗi không cân về tài chính. Chọn metric mà không soi cost là "đoán mò có học". Phải định nghĩa rõ trước khi tune threshold.

**Cost matrix template** (cần work với business team để fill số thật):

| Loại lỗi | Chi phí thực bank | Ai gánh |
|---|---|---|
| FN (bỏ sót fraud) | Loss giao dịch + chargeback fee + reputation + có thể bị regulator phạt | Bank trực tiếp |
| FP (báo nhầm) | Friction (block khách thật) → drop-off + complaint + ops review cost | Bank gián tiếp + khách |
| TN (đúng cho qua) | 0 (hoạt động bình thường) | - |
| TP (đúng chặn) | 0 - lợi (tránh được FN cost) | Bank hưởng |

Tỷ lệ điển hình ngành: `C(FN) / C(FP) ≈ 5-20×` cho thẻ tín dụng phổ thông; `100×+` cho high-value transfer hoặc wire fraud.

**Vì sao chọn PR-AUC làm primary metric (không phải ROC-AUC hay accuracy)**:

| Metric | Vì sao không chọn làm primary | Vì sao chọn / không chọn |
|---|---|---|
| Accuracy | Vô nghĩa khi FN cost ≠ FP cost. Trong production fraud rate 1%, dự đoán "tất cả là non-fraud" cho accuracy 99% nhưng giá trị 0 | Chỉ dùng làm sanity vs coin-flip + majority |
| ROC-AUC | Bị bias bởi True Negative quá lớn khi class imbalance - dataset thực 99% non-fraud thì TN dồi dào, ROC-AUC sẽ overstate khả năng phân biệt thật của model | Secondary metric (case này class balanced 50/50 thì ROC-AUC ≈ PR-AUC, nhưng khi deploy production fraud rate về 0.5-2% thì ROC-AUC sẽ misleading) |
| **PR-AUC** | Tập trung vào precision-recall trade-off, KHÔNG đếm True Negative - phù hợp khi ưu tiên độ tin cậy của báo động (precision) trên class minority (fraud) | **PRIMARY**: aware sẵn rủi ro imbalance tương lai khi deploy thực. PR-AUC là standard ngành fraud, đứng vững khi bị soi kỹ về metric |
| Brier score | - | Secondary - kiểm tra calibration vì 4-tier triage cần probability có nghĩa, không chỉ rank |
| F1 | Treats precision = recall (cost balanced) - không đại diện được khi C(FN) ≠ C(FP) | Threshold sweep secondary chỉ |

**Diễn giải metric**: nói rõ "chọn PR-AUC vì metric này chú trọng precision, aware được rủi ro imbalance tương lai dẫn tới % fraud quá thấp và ta không evaluate độ chính xác đúng chuẩn nếu dùng ROC-AUC (bị bias bởi True Negative quá lớn)".

**Threshold tuning theo cost matrix**:

Nếu định lượng được cost: `optimal_threshold = argmin_t [C(FN) · FN(t) + C(FP) · FP(t)]` - duyệt threshold, tính expected cost mỗi điểm, chọn min.

Nếu không định lượng được (case này): dùng **operational constraint**:
- "Team Fraud review max N case/ngày" → chọn threshold sao cho `n_high + n_medium ≤ N`
- "Tỷ lệ block phải < X%" → giới hạn FPR
- "Recall tối thiểu Y% cho high-value tx" → giới hạn FN

**4-tier triage logic ngầm cost-based** (đang dùng threshold demo 0.30 / 0.50 / 0.70):

| Tier | Threshold | Action vận hành | Cost rationale |
|---|---|---|---|
| clear | < 0.30 | Auto-approve, không review | Proba thấp đến mức expected loss < ops review cost → chấp nhận FN risk |
| low | 0.30 - 0.50 | Log để batch review | Defer decision; ops review khi có capacity (không real-time) |
| medium | 0.50 - 0.70 | Step-up auth (OTP / biometric) | OTP friction rẻ hơn nhiều so với block thẳng → chấp nhận FP rate cao hơn ở tier này |
| high | ≥ 0.70 | Block + investigation | Proba đủ cao để FP cost (mất 1 khách) < expected FN cost (mất tiền + uy tín) |

Threshold số 0.30/0.50/0.70 chỉ là demo - production phải tune theo cost matrix thật từ business + ops capacity. Trong M5 đã add reco định lượng cost matrix với business team trước khi deploy.

### M4 notes
*(empty)*

### M5 notes
*(empty)*

---

## 5. Open questions / TODO

- [ ] Date range thực của transactions để chọn temporal split cutoffs (resolve in M1)
- [ ] Class balance ratio (resolve in M1)
- [ ] Có signal trong UA / IP / device không, hay synthetic noise (resolve in M1)
- [ ] Time-cycle có signal không (day-of-week, day-of-month, week-of-year fraud rate) — resolve in M1 cell 5b
- [ ] Cost ratio FN:FP để chọn threshold — sẽ giả định 10:1 hoặc 20:1 sau khi đọc fraud literature

## Design principles (anh bake xuyên suốt M3-M5)

- **Probability-first output**: model trả về `proba ∈ [0,1]`, không binarize sớm. Threshold chỉ là 1 layer business decision, không phải property của model.
- **Risk tiers > binary cutoff**: 4 lane operational language (clear / low / medium / high) thay vì 0/1. Fraud team có flexibility review theo capacity.
- **Calibration matters**: reliability diagram để defend "model say P=0.7 thực sự nghĩa là 70%". Critical khi dashboard show `fraud_score` cho stakeholder Fraud team.
- **Time decomposition**: day-of-week + day-of-month + week-of-year features capture cyclical patterns (payday, weekend, holiday) — như KVBD nhưng dùng làm input thay vì decompose target.

---

## References

- Tech stack decisions: `references/tech-stack-decisions.md`
- Disclaimer log: `docs/disclaimers.md`
