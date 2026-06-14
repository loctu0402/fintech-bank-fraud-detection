# Tech Stack Decisions — Fintech Bank Fraud Detection

## Libraries chọn (Python)

```python
# Core
pandas, numpy, scipy

# Database
duckdb                         # in-process SQL on CSV/Parquet

# Visualization
matplotlib, seaborn            # static charts
plotly.express                 # interactive cho HTML notebook

# Auto EDA
ydata-profiling                # auto-generated EDA HTML report
missingno                      # missing pattern visualization (optional)

# Modeling
scikit-learn                   # LR, RF, GBM, GridSearchCV, metrics
imbalanced-learn (imblearn)    # SMOTE, NearMiss nếu cần resample
shap                           # explainability (optional)

# Persistence
joblib                         # save model artifacts
```

## EDA helper functions

Build các function reuse:
- `dataset_overview(df)` → shape, memory, dtypes, missing, dup count + HTML snippet
- `numeric_summary(df)` → describe + skew + kurtosis + variance-ranked histograms
- `categorical_summary(df)` → top-K cols + top-K values + bar plots
- `outlier_report(df, k=1.5)` → IQR bounds + outlier rows
- `correlation_analysis(df)` → heatmap + top abs corr pairs
- `save_fig`, `save_table_csv`, `embed_img_tag` → save artifacts
- `write_html_report(title, sections)` → assemble final HTML

**Pattern**: each function returns dict + saves CSV/PNG to `reports/`. Final cell calls `write_html_report` to bundle.

`ydata-profiling`: gọi 1 lần với `ProfileReport(df, minimal=True, explorative=True)` → HTML báo cáo tự động (1000+ chart, distributions, correlations, missing). Tốt cho **first overview**, KHÔNG thay thế custom EDA cho chuyên sâu.

## Modeling pattern

```python
# Model comparison loop
classifiers = {
    "LogisticRegression": LogisticRegression(class_weight='balanced'),
    "RandomForest": RandomForestClassifier(class_weight='balanced'),
    "GradientBoosting": HistGradientBoostingClassifier(),
}
for name, clf in classifiers.items():
    score = cross_val_score(clf, X_train, y_train, cv=5, scoring='roc_auc')
    print(f"{name}: {score.mean():.3f} ± {score.std():.3f}")
```

Sau đó pick top 1-2 → GridSearchCV hyperparameter tune.

## Imbalance handling

Một pattern phổ biến trong fraud modeling là NearMiss undersample + SMOTE inside CV (đúng kỷ luật, không leak).
Cho project này: bắt đầu với **`class_weight='balanced'` + threshold tuning** (đơn giản, không phá data). SMOTE chỉ là fallback.

## Dashboard delivery

Project này **không** dùng Power BI. Lý do:
- Người xem cần thấy pipeline output ngay, nên dùng standalone HTML dashboard (plotly inline, không cần install) ship cùng repo.
- Pipeline ETL → DuckDB → `pipeline/04_build_dashboard.py` render `dashboard_demo.html` mỗi ngày. Stakeholder mở browser là xem.
- Streamlit app làm interactive demo bonus (`streamlit run pipeline/05_streamlit_app.py`).
- Production swap nếu cần: DuckDB → BigQuery, HTML dashboard giữ nguyên hoặc thay bằng Looker Studio/Streamlit Cloud.

## Production swap path

- DuckDB local file is the only thing that changes when this goes to a real warehouse — the layered `stg / clean / mart / ml / pred / monitor` SQL contract stays identical against BigQuery / Snowflake / Postgres.
- The HTML dashboard and the FastAPI scorer read from that same contract, so neither has to be rewritten when the storage engine is swapped.
