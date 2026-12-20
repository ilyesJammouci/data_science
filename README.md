# Return Risk: model, SHAP explanations, AI summaries and dashboards

A web app that predicts whether an online fashion purchase will be **returned**, explains every
prediction, and lets an admin monitor the model and retrain it from a CSV.

The model is an XGBoost classifier trained on the features prepared in `Copy_of_analysis.ipynb`
(feature set `selected`, 44 features). On 1.45 million held-out purchases it reaches
**ROC AUC 0.679** and **accuracy 63.1%** (always guessing "returned" would score 54.6%).

- **Client portal** (`/`): enter customer and product details (or pick the high/low-risk
  example) and get:
  - the probability of return on a gauge, with a risk level (low < 35%, medium 35–65%, high ≥ 65%)
  - an **AI-written paragraph** (Groq or OpenAI) explaining why the model answered that way
  - a **SHAP waterfall** showing exactly how each input moved the estimate
  - the session's recent predictions
- **Admin console** (`/admin`, password protected), with six sections:
  - *Overview*: headline numbers, daily use, risk mix, the main drivers.
  - *Usage*: request counts, rejected requests, latency, segments, recent requests, CSV export.
  - *Model performance*: test metrics, ROC, calibration, gain importance, per-country results,
    learning curve, confusion matrix, and what the model was trained on.
  - *Explainability*: global SHAP importance by input, a SHAP beeswarm, and the drivers in
    served predictions.
  - *AI explanations*: provider status, counts, tokens, recent paragraphs, and the prompt used.
  - *Training*: upload a CSV of past purchases, filter it, and train a new model (see below).

Both portals have a light/dark theme toggle. A full write-up is in `Return_Risk_Project_Report.pdf`.

## How it works

1. **Data.** Three tables per split (customers, products, purchase events) are joined into one row per
   purchase. Return-history features are left out on purpose: they would leak the answer.
2. **Features** (`returns_app/features.py`, shared by training and serving): implausible birth years
   become missing; flags mark missing customer/product records; countries, product types and brands are
   one-hot encoded; sales counts and price are log-transformed; price is compared with its product
   type's median.
3. **Model.** XGBoost, early stopping on a 10% validation split, evaluated on the separate testing split.
4. **Prediction.** The app validates the inputs, predicts, explains the prediction with SHAP
   (TreeExplainer, exact for tree models), and logs it in SQLite.
5. **AI paragraph.** The prediction and its SHAP effects are sent to an LLM with a strict prompt
   (`returns_app/prompts.py`); the paragraph is generated once per prediction and saved.

## Setup

```powershell
pip install -r requirements.txt
```

## Configuration: `.env`

Settings are read from environment variables first, then from `.env` in the project folder.

| Setting | Purpose | Default |
|---|---|---|
| `GROQ_API_KEY`, `GROQ_MODEL` | AI paragraph via Groq (key from https://console.groq.com/keys) | not set |
| `OPENAI_API_KEY`, `OPENAI_MODEL` | used instead when no Groq key is set | not set |
| `ADMIN_PASSWORD` | admin console password | `1234` (shown on the sign-in page while unchanged; change it) |
| `RETURNS_MODEL_DIR`, `RETURNS_DB` | model folder and SQLite file | `models/`, `data/app.db` |
| `MAX_UPLOAD_MB` | largest training CSV accepted | `200` |

The AI settings are re-read on every request, so no restart is needed. Without an AI key the app still
works and shows the SHAP chart only. "Rewrite" in the client generates a new paragraph.

## Run

```powershell
$env:ADMIN_PASSWORD = "choose-a-password"
python -m uvicorn returns_app.main:app --port 8000
```

- Client: http://localhost:8000
- Admin: http://localhost:8000/admin
- API docs: http://localhost:8000/docs

While developing, add `--reload` so code changes are picked up. **Restart the server after updating the
code**: the pages are read from disk on every request, but the API is not, so an old server shows new
pages whose buttons fail (for example the example CSV downloads as `template.json`, a 404 message).

## Train the model from the original dataset (about 5 minutes, already done)

```powershell
python train.py --data-dir path\to\dataset
```

The folder holds the six pickles used by the notebook (`customer_nodes_*.p`, `product_nodes_*.p`,
`event_table_*.p` for `training` and `testing`). This writes `models/model.json`, `models/metadata.json`
and `models/shap_global.json`. To refresh only the global SHAP summary:

```powershell
python shap_global.py --data-dir path\to\dataset
```

## Train from a CSV in the admin console

Admin → **Training**. *Example CSV* downloads a template; `sample_data/training_sample.csv`
(5,000 realistic purchases with an `orderDate` column) is ready for a test run.

1. **Choose a CSV.** It is uploaded and checked right away; problems are listed.
   Columns: `yearOfBirth, isMale, premier, shippingCountry, salesPerCustomer, productType, brandDesc,
   avgGbpPrice, avgDiscountValue, salesPerProduct, isReturned` (any order). `isReturned` must be 0/1 on
   every row; other cells may be blank. Extra columns are ignored, except columns of dates
   (e.g. `orderDate`), which are detected and offered as a date filter.
2. **Filters** (built from what is in the file, with row counts):
   - shipping country, product type, brand: tick the values to keep
   - price range (rows without a price are removed when a range is set)
   - remove unknown customers (every customer cell blank)
   - remove implausible birth years (1900 placeholder, or outside 1920–2005)
   - date range on a date column

   **Training options:** test share 10–30% (default 20%, stratified) and decision threshold 0.05–0.95
   (default 0.5). A live preview shows how many rows remain; at least 200 rows, 20 of each class, are needed.
3. **Start training.** It runs in the background with a live log. On success the new model goes live
   immediately (its threshold is used for labels) and the old one is copied to `models/previous/`;
   *Restore previous model* swaps them back. On failure the live model is untouched.

Notes:
- A model trained on a subset (e.g. three countries) only knows those values; the client form then
  offers only them.
- Filters and options are saved in the model's `metadata.json` (`training_options`).
- Uploads are kept in `data/training_runs/`.

## API

| Method and path | Who | What |
|---|---|---|
| `GET /api/health`, `GET /api/schema` | anyone | status; categories and ranges for the form |
| `POST /api/predict` | anyone | prediction + SHAP explanation (logged) |
| `POST /api/predictions/{id}/ai-explanation` | anyone | AI paragraph (cached; `?refresh=true` rewrites) |
| `POST /api/admin/login`, `/logout` | admin | session cookie (12 h) |
| `GET /api/admin/model`, `/usage`, `/explainability`, `/ai` | admin | dashboard data |
| `GET /api/admin/predictions.csv` | admin | full prediction log |
| `GET /api/admin/training` | admin | training status and log |
| `POST /api/admin/training/upload` | admin | CSV body → `upload_id` and filter choices |
| `POST /api/admin/training/preview`, `/start` | admin | JSON `upload_id`, `filters`, `test_share`, `threshold` |
| `POST /api/admin/training` | admin | upload and train in one call, no filters |
| `POST /api/admin/training/restore` | admin | swap back to the previous model |
| `GET /api/admin/training/template.csv` | admin | example CSV |

## Tests

```powershell
python -m pytest tests
```

43 tests, using the real model. The AI provider is mocked, so no API calls are made and nothing is
billed. Training tests work on a temporary copy of `models/`, so the live model is never changed.

## Layout

```
Copy_of_analysis.ipynb   exploratory analysis and feature preparation
train.py                 training from the original pickles -> models/
shap_global.py           global SHAP summary -> models/shap_global.json
.env                     AI keys, admin password (not committed)
models/                  model.json, metadata.json, shap_global.json (+ previous/ after a CSV training)
data/                    app.db (SQLite log) and training_runs/ (uploads), not committed
sample_data/             training_sample.csv for trying the Training tab
returns_app/features.py  feature building shared by training and serving
returns_app/model.py     model loading, input validation and prediction
returns_app/training.py  training (CLI + CSV upload), filters, background job, model swap
returns_app/explain.py   SHAP (TreeExplainer): per-prediction waterfall + global summary
returns_app/prompts.py   the AI prompt
returns_app/llm.py       Groq / OpenAI call (reads .env)
returns_app/storage.py   SQLite log: predictions, SHAP, AI explanations
returns_app/main.py      FastAPI app and API
returns_app/static/      client and admin pages
tests/test_app.py        tests
```
