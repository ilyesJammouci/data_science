# Return Risk: model, SHAP explanations, AI summaries and dashboards

Predicts whether a purchase will be returned, using the features prepared in
`Copy_of_analysis.ipynb` (feature set `selected`, 44 features, XGBoost).

- **Client portal** (`/`): enter customer and product details (or pick the high/low-risk
  example) and get:
  - the probability of return on a gauge, with a risk level
  - a **GPT-written paragraph** explaining why the model answered that way
  - a **SHAP waterfall** showing exactly how each input moved the estimate
  - the session's recent predictions
- **Admin console** (`/admin`, password protected), with five sections:
  - *Overview*: headline numbers, daily use, risk mix, the main drivers.
  - *Usage*: request counts, rejected requests, latency, segments, recent requests, CSV export.
  - *Model performance*: test metrics, ROC, calibration, gain importance, per-country results,
    learning curve, confusion matrix.
  - *Explainability*: global SHAP importance by input, a SHAP beeswarm, and the drivers in
    served predictions.
  - *AI explanations*: OpenAI status, counts, tokens, recent paragraphs, and the prompt used.

Both portals have a light/dark theme toggle.

## Setup

```powershell
pip install -r requirements.txt
```

## AI explanations: `.env`

Open `.env` in the project folder and fill in the Groq lines (key from https://console.groq.com/keys):

```
GROQ_API_KEY=gsk_...
GROQ_MODEL=llama-3.3-70b-versatile
```

Groq is used whenever `GROQ_API_KEY` is set. If it is empty, `OPENAI_API_KEY` / `OPENAI_MODEL`
are used instead. The file is re-read on every request, so no restart is needed. Without these two values the app still works and shows the SHAP chart only.
Each prediction's paragraph is generated once and saved; "Rewrite" generates a new one.
The prompt lives in `returns_app/prompts.py`.

## Train the model (about 5 minutes, already done)

```powershell
python train.py --data-dir "C:\Users\ilyes\Downloads\dataset"
```

This writes `models/model.json`, `models/metadata.json` and `models/shap_global.json`.
To refresh only the global SHAP summary:

```powershell
python shap_global.py --data-dir "C:\Users\ilyes\Downloads\dataset"
```

## Run

```powershell
$env:ADMIN_PASSWORD = "choose-a-password"
python -m uvicorn returns_app.main:app --port 8000
```

- Client: http://localhost:8000
- Admin: http://localhost:8000/admin (default password `admin` if not set)
- API docs: http://localhost:8000/docs

## Tests

```powershell
python -m pytest tests
```

The tests use the real model. OpenAI is mocked, so no API calls are made and nothing is billed.

## Layout

```
train.py                 training -> models/
shap_global.py           global SHAP summary -> models/shap_global.json
.env                     OPENAI_API_KEY, OPENAI_MODEL
returns_app/features.py  feature building shared by training and serving
returns_app/model.py     model loading and prediction
returns_app/explain.py   SHAP (TreeExplainer): per-prediction waterfall + global summary
returns_app/prompts.py   the GPT prompt
returns_app/llm.py       OpenAI call (reads .env)
returns_app/storage.py   SQLite log: predictions, SHAP, AI explanations
returns_app/main.py      FastAPI app
returns_app/static/      client and admin pages
tests/test_app.py        tests
```
