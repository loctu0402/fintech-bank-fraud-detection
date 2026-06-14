"""Fintech Bank fraud scoring API - demo only.

Run:    uvicorn api:app --host 127.0.0.1 --port 8000
Docs:   http://127.0.0.1:8000/docs

This is a local demo. The URL above only works on the machine that runs
uvicorn; if the laptop is off, the endpoint is unreachable. For hosted-URL
options (Hugging Face Spaces, Render, Railway, self-hosted VM) see
`docs/DEPLOY-API.md`. Before production traffic, see the hardening list
at the bottom of that file (auth, rate limiting, probability calibration,
drift monitor).

Input must already be cleaned by M1 (columns like transaction_amount_corrected,
ip_octet1, ua_*, flag_*, ...). The API does not re-run cleaning - the upstream
feature service is responsible for shape.
"""
import io
import json
import sys
from contextlib import asynccontextmanager
from pathlib import Path
from typing import List, Optional

import joblib
import pandas as pd
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field

sys.path.insert(0, str(Path(__file__).resolve().parent))
from src import paths
from src.features import build_features
from src.io_utils import load_threshold
from src.triage import DEFAULT_THRESHOLD, to_tier_action


class State:
    model = None
    meta = None
    customer_means = None
    customer_stds = None
    customer_counts = None
    threshold = DEFAULT_THRESHOLD


@asynccontextmanager
async def lifespan(app: FastAPI):
    if not paths.M3_META_JSON.exists():
        raise RuntimeError(f"{paths.M3_META_JSON} missing. Run 'python run_pipeline.py' first.")
    with open(paths.M3_META_JSON, encoding="utf-8") as f:
        State.meta = json.load(f)

    name = State.meta["champion_name"]
    suffix = "_tuned" if State.meta["is_tuned"] else ""
    State.model = joblib.load(paths.MODELS_DIR / f"champion_{name.lower()}{suffix}.joblib")

    if paths.CUSTOMER_STATS_PARQUET.exists():
        cs = pd.read_parquet(paths.CUSTOMER_STATS_PARQUET)
        State.customer_means = cs.set_index("customer_id")["mean_amount"]
        State.customer_stds = cs.set_index("customer_id")["std_amount"].replace(0, 1).fillna(1)
        State.customer_counts = cs.set_index("customer_id")["txn_count"].astype("int64")

    State.threshold = load_threshold(paths.M4_META_JSON)

    print(f"Loaded champion: {name}{' (tuned)' if State.meta['is_tuned'] else ''} | threshold = {State.threshold}")
    yield


app = FastAPI(title="Fintech Bank fraud scoring API", version="1.0.0", lifespan=lifespan)


class TransactionInput(BaseModel):
    transaction_id: str
    customer_id: str
    transaction_timestamp: str
    transaction_amount_corrected: float
    account_balance_before: float
    account_age: int
    demo_age: Optional[float] = None
    transaction_type: str = Field(..., description="transfer / deposit / withdrawal / purchase")
    payment_method: str
    transaction_device: str
    merchant_category: Optional[str] = None
    ua_os: str
    ua_browser: str
    ua_is_mobile_or_tablet: int = Field(..., ge=0, le=1)
    has_demographics: int = Field(..., ge=0, le=1)
    demo_sex: Optional[str] = None
    demo_state: Optional[str] = None
    ip_octet1: str
    flag_balance_overdraft: int = Field(0, ge=0, le=1)
    flag_balance_dirty: int = Field(0, ge=0, le=1)


class PredictionOutput(BaseModel):
    transaction_id: str
    predicted_proba: float
    predicted_class: int
    tier: str
    action: str


class BatchInput(BaseModel):
    transactions: List[TransactionInput]


class BatchOutput(BaseModel):
    n: int
    predictions: List[PredictionOutput]


def predict_dataframe(df: pd.DataFrame) -> pd.DataFrame:
    df_f, _, _, _ = build_features(
        df, State.customer_means, State.customer_stds, State.customer_counts,
    )
    features = State.meta["features_num"] + State.meta["features_cat"]
    missing = [c for c in features if c not in df_f.columns]
    if missing:
        raise HTTPException(400, f"Missing columns: {missing}")
    proba = State.model.predict_proba(df_f[features])[:, 1]
    tiers, actions = zip(*[to_tier_action(p) for p in proba])
    return pd.DataFrame({
        "transaction_id": df["transaction_id"].astype(str).values,
        "predicted_proba": proba.round(4),
        "predicted_class": (proba >= State.threshold).astype(int),
        "tier": tiers,
        "action": actions,
    })


@app.get("/health")
def health():
    if State.model is None:
        raise HTTPException(503, "Model not loaded")
    return {
        "status": "ok",
        "champion": State.meta["champion_name"],
        "is_tuned": State.meta["is_tuned"],
        "threshold": State.threshold,
        "n_features": len(State.meta["features_num"]) + len(State.meta["features_cat"]),
        "test_metrics": State.meta["test_metrics"],
    }


@app.post("/predict_one", response_model=PredictionOutput)
def predict_one(tx: TransactionInput):
    out = predict_dataframe(pd.DataFrame([tx.dict()]))
    return PredictionOutput(**out.iloc[0].to_dict())


@app.post("/predict_batch", response_model=BatchOutput)
def predict_batch(batch: BatchInput):
    out = predict_dataframe(pd.DataFrame([t.dict() for t in batch.transactions]))
    return BatchOutput(n=len(out), predictions=[PredictionOutput(**r) for r in out.to_dict(orient="records")])


@app.post("/predict_csv")
async def predict_csv(file: UploadFile = File(...)):
    raw = await file.read()
    try:
        df = pd.read_csv(io.BytesIO(raw))
    except Exception as e:
        raise HTTPException(400, f"Could not parse CSV: {e}")
    out = predict_dataframe(df)
    buf = io.StringIO()
    out.to_csv(buf, index=False)
    buf.seek(0)
    return StreamingResponse(
        iter([buf.getvalue()]),
        media_type="text/csv",
        headers={"Content-Disposition": f"attachment; filename=predictions_{file.filename}"},
    )


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
