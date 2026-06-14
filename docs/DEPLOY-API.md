# Deploying the FastAPI scoring server

`api.py` is the demo HTTP entry point for the trained model. By
default `uvicorn api:app --host 127.0.0.1 --port 8000` only listens
on localhost - the URL works on the developer's machine and nowhere
else. This page sketches three ways to expose it to a real client,
ranked by effort.

The model artifact at `models/champion_*.joblib` is ~ 40 KB; the full
warehouse (`data/warehouse/fraud_dwh.duckdb`) is ~ 44 MB. The
production endpoint only needs the joblib + the customer-stats
parquet + `src/features.py` + `api.py` + `src/triage.py` + a few
constants - not the entire warehouse.

## Option 1 - Hugging Face Spaces (lowest effort)

Best for a 1-week demo URL. Free tier, no credit card.

1. Create a new Space with **Docker** SDK at
   `https://huggingface.co/new-space`.
2. Push the repo (`requirements.txt`, `api.py`, `src/`, `models/`,
   `data/warehouse/customer_stats.parquet` ONLY).
3. Add a `Dockerfile`:
   ```dockerfile
   FROM python:3.12-slim
   WORKDIR /app
   COPY requirements.txt .
   RUN pip install --no-cache-dir -r requirements.txt
   COPY . .
   EXPOSE 7860
   CMD ["uvicorn", "api:app", "--host", "0.0.0.0", "--port", "7860"]
   ```
4. The Space boots in ~ 2 minutes and gives you a public URL of the
   form `https://<user>-<space>.hf.space`.

**Limits.** Free Spaces sleep after 48 h of inactivity; the first
request after sleep takes 30-90 s to wake up. Acceptable for demo,
not for production traffic.

## Option 2 - Render or Railway (production-feel)

Best for a 24/7 endpoint without managing infrastructure.

1. Sign up at `https://render.com` (or `https://railway.app`).
2. Create a new **Web Service** pointed at the GitHub repo.
3. Render auto-detects the Python runtime; the build command is
   `pip install -r requirements.txt` and the start command is
   `uvicorn api:app --host 0.0.0.0 --port $PORT`.
4. Pin the model artifact: Render's free tier disk is ephemeral, so
   either commit `models/champion_*.joblib` to the repo or pull it
   from object storage on boot. The joblib is small enough to commit.

**Cost.** Render free web service supports 750 hours/month, which is
just under a full 24/7 month. Once you exceed that the spin-down
penalty matches HF Spaces.

## Option 3 - Self-hosted on a small VM (full control)

Best when the endpoint must live on your own infrastructure (private
data, on-prem, etc.). 1 vCPU + 1 GB RAM is plenty for this model.

```bash
# On the VM
git clone https://github.com/loctu0402/fintech-bank-fraud-detection.git
cd fintech-bank-fraud-detection
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

# Production startup with gunicorn + uvicorn workers
pip install gunicorn
gunicorn api:app -k uvicorn.workers.UvicornWorker \
  --bind 0.0.0.0:8000 --workers 2 --timeout 60
```

Put nginx in front for TLS, or use Caddy for automatic HTTPS:

```caddy
fraud.example.com {
    reverse_proxy 127.0.0.1:8000
}
```

systemd unit to keep the worker alive:

```ini
[Unit]
Description=fraud-api
After=network.target

[Service]
User=fraud
WorkingDirectory=/opt/fintech-bank-fraud-detection
ExecStart=/opt/fintech-bank-fraud-detection/.venv/bin/gunicorn api:app \
  -k uvicorn.workers.UvicornWorker --bind 127.0.0.1:8000 --workers 2
Restart=always

[Install]
WantedBy=multi-user.target
```

## What to harden before production

Whatever the host, `api.py` as shipped is a demo. Before traffic hits
it, add at minimum:

- **Authentication** - an API key header or OAuth2 bearer token.
- **Rate limiting** - via the reverse proxy or `slowapi`.
- **Input validation** - `pydantic` already enforces the schema; add
  business-rule checks (no future timestamps, no negative amounts on
  outflow types, etc.).
- **Probability calibration** - the current model is trained on a
  balanced dataset. In production, run `CalibratedClassifierCV`
  (Platt or isotonic) over a recent holdout so the probability tracks
  the production fraud rate.
- **Drift monitor** - reuse `pipeline/02_score_batch.py` to compute
  PSI on the live score distribution daily; alert when PSI > 0.2.
- **Logging** - structured JSON to stdout, scraped into the existing
  observability stack.
- **Model rollback** - keep the last 7 champion joblibs in S3; the
  API loads the latest by default but can be pinned via env var.

See `docs/DEPLOY.md` for the cron + monitor side. This file is only
about the HTTP serving layer.
