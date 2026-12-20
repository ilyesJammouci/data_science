"""FastAPI app: client prediction page, admin dashboard, and their JSON APIs.

Run:  python -m uvicorn returns_app.main:app --port 8000
Config (.env in the project root, or environment variables):
      GROQ_API_KEY, GROQ_MODEL      - AI explanation paragraph via Groq (optional;
                                      OPENAI_API_KEY / OPENAI_MODEL also work)
      ADMIN_PASSWORD                - admin dashboard password (default "1234")
      RETURNS_MODEL_DIR, RETURNS_DB - model folder and SQLite log location
      MAX_UPLOAD_MB                 - largest training CSV accepted (default 200)
"""
from __future__ import annotations

import csv
import hashlib
import io
import logging
import os
import secrets
import time
from contextlib import asynccontextmanager
from pathlib import Path
from datetime import date
from typing import Optional

from dotenv import dotenv_values
from fastapi import Depends, FastAPI, HTTPException, Request, Response
from fastapi.exceptions import RequestValidationError
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse, RedirectResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from .llm import LLMExplainer, LLMFailed, LLMNotConfigured
from .model import ReturnModel
from .prompts import SYSTEM_PROMPT, build_user_prompt
from .storage import Store
from .training import (TEST_SHARE_RANGE, THRESHOLD_RANGE, CsvError, TrainingBusy, TrainingJob,
                       template_csv)

ROOT = Path(__file__).resolve().parent.parent
STATIC = Path(__file__).resolve().parent / "static"
ENV_FILE = ROOT / ".env"
SESSION_COOKIE = "admin_session"
DEFAULT_ADMIN_PASSWORD = "1234"
log = logging.getLogger("returns_app")


class PredictionInput(BaseModel):
    yearOfBirth: Optional[int] = Field(None, description="Leave empty if unknown")
    isMale: bool
    premier: bool
    shippingCountry: str
    salesPerCustomer: int = Field(..., ge=1)
    productType: str
    brandDesc: str
    avgGbpPrice: float = Field(..., gt=0)
    avgDiscountValue: float = Field(..., ge=0)
    salesPerProduct: int = Field(..., ge=1)


class LoginInput(BaseModel):
    password: str


class TrainingFilters(BaseModel):
    """Which uploaded rows to train on. Leave a field out (or null) to keep every row."""
    shippingCountry: Optional[list[str]] = Field(None, description="Countries to keep")
    productType: Optional[list[str]] = Field(None, description="Product types to keep")
    brandDesc: Optional[list[str]] = Field(None, description="Brands to keep")
    min_price: Optional[float] = Field(None, ge=0)
    max_price: Optional[float] = Field(None, ge=0)
    drop_unknown_customers: bool = Field(False, description="Remove rows whose customer cells are all blank")
    drop_bad_birth_years: bool = Field(False, description="Remove rows with birth year 1900 or outside 1920-2005")
    date_column: Optional[str] = Field(None, description="Date column the range applies to")
    date_from: Optional[date] = None
    date_to: Optional[date] = None


class TrainingRequest(BaseModel):
    upload_id: str
    filters: TrainingFilters = Field(default_factory=TrainingFilters)
    test_share: float = Field(0.2, ge=TEST_SHARE_RANGE[0], le=TEST_SHARE_RANGE[1],
                              description="Share of rows held out to test the model")
    threshold: float = Field(0.5, ge=THRESHOLD_RANGE[0], le=THRESHOLD_RANGE[1],
                             description="Probability at or above which a purchase is predicted returned")


def static_version() -> str:
    """Short hash of the static files' sizes and modification times (changes whenever one is edited)."""
    stamp = "".join(f"{p.name}:{p.stat().st_mtime_ns}:{p.stat().st_size};" for p in sorted(STATIC.iterdir()) if p.is_file())
    return hashlib.sha1(stamp.encode()).hexdigest()[:10]


def setting(name: str, default: str | None = None, env_file: Path = ENV_FILE) -> str | None:
    """Environment variable first, then the .env file."""
    if os.environ.get(name):
        return os.environ[name]
    if env_file.exists():
        value = dotenv_values(env_file).get(name)
        if value:
            return value
    return default


def create_app(model_dir: Path | None = None, db_path: Path | None = None, admin_password: str | None = None,
               env_file: Path | None = None, llm: LLMExplainer | None = None) -> FastAPI:
    env_file = env_file or ENV_FILE
    model_dir = model_dir or Path(setting("RETURNS_MODEL_DIR", str(ROOT / "models"), env_file))
    db_path = db_path or Path(setting("RETURNS_DB", str(ROOT / "data" / "app.db"), env_file))
    admin_password = admin_password or setting("ADMIN_PASSWORD", DEFAULT_ADMIN_PASSWORD, env_file)
    max_upload_bytes = int(float(setting("MAX_UPLOAD_MB", "200", env_file)) * 1024 * 1024)
    llm = llm or LLMExplainer(env_file)
    sessions: set[str] = set()

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        app.state.model = ReturnModel(model_dir)
        app.state.store = Store(db_path)
        app.state.llm = llm

        def reload_model() -> None:            # called by the training thread once new files are in place
            app.state.model = ReturnModel(model_dir)

        app.state.training = TrainingJob(model_dir, db_path.parent / "training_runs", on_success=reload_model)
        if admin_password == DEFAULT_ADMIN_PASSWORD:
            log.warning("ADMIN_PASSWORD is the default '%s'; set it in the environment or .env to change it.",
                        DEFAULT_ADMIN_PASSWORD)
        yield
        app.state.store.close()

    app = FastAPI(title="Return risk model", lifespan=lifespan)
    app.mount("/static", StaticFiles(directory=STATIC), name="static")

    def is_admin(request: Request) -> bool:
        return request.cookies.get(SESSION_COOKIE) in sessions

    def require_admin(request: Request) -> None:
        if not is_admin(request):
            raise HTTPException(status_code=401, detail="Admin login required")

    # ---- pages -------------------------------------------------------------------------------
    # /admin serves a different page depending on the session, so pages must never be cached.
    # Asset links carry ?v=<hash of the static files>, so a browser never mixes a new page with
    # an old cached style.css / common.js after an update.
    no_store = {"Cache-Control": "no-store"}

    def page(name: str) -> HTMLResponse:
        html = (STATIC / name).read_text(encoding="utf-8").replace("__V__", static_version())
        # The sign-in page names the default password only while it is still in use.
        hint = (f'<p class="note" id="password-hint" style="margin:-4px 0 16px">Default password: '
                f'<span class="code">{DEFAULT_ADMIN_PASSWORD}</span>. Change it with ADMIN_PASSWORD in '
                f'<span class="code">.env</span>.</p>') if admin_password == DEFAULT_ADMIN_PASSWORD else ""
        html = html.replace("__PASSWORD_HINT__", hint)
        return HTMLResponse(html, headers=no_store)

    @app.middleware("http")
    async def revalidate_static(request: Request, call_next):
        response = await call_next(request)
        if request.url.path.startswith("/static/"):
            response.headers["Cache-Control"] = "no-cache"
        return response

    @app.get("/", include_in_schema=False)
    def client_page():
        return page("client.html")

    @app.get("/admin", include_in_schema=False)
    def admin_page(request: Request):
        return page("admin.html" if is_admin(request) else "login.html")

    @app.get("/favicon.ico", include_in_schema=False)
    def favicon():
        return FileResponse(STATIC / "favicon.svg", media_type="image/svg+xml")

    @app.get("/admin/logout", include_in_schema=False)
    def logout_page(request: Request):
        sessions.discard(request.cookies.get(SESSION_COOKIE, ""))
        response = RedirectResponse("/admin", status_code=303)
        response.delete_cookie(SESSION_COOKIE)
        return response

    # ---- client API --------------------------------------------------------------------------
    @app.get("/api/health")
    def health(request: Request):
        return {"status": "ok", "model_version": request.app.state.model.version}

    @app.get("/api/schema")
    def schema(request: Request):
        """Everything the client form needs: categories, ranges, defaults, and whether AI text is on."""
        meta = request.app.state.model.metadata
        ai = request.app.state.llm.status()
        return {"categories": meta["categories"], "inputs": meta["inputs"], "threshold": meta["threshold"],
                "model_version": meta["version"], "test_return_rate": meta["data"]["test_return_rate"],
                "ai": {"configured": ai["configured"], "provider": ai["provider"], "model": ai["model"]}}

    @app.post("/api/predict")
    def predict(payload: PredictionInput, request: Request):
        model: ReturnModel = request.app.state.model
        store: Store = request.app.state.store
        inputs = payload.model_dump()
        errors = model.validate(inputs)
        if errors:
            store.log(status="invalid", inputs=inputs, error="; ".join(errors), model_version=model.version)
            raise HTTPException(status_code=422, detail=errors)
        start = time.perf_counter()
        result = model.predict(inputs)
        latency_ms = round((time.perf_counter() - start) * 1000, 2)
        result["id"] = store.log(status="ok", inputs=inputs, probability=result["probability"],
                                 label=result["label"], risk=result["risk"], latency_ms=latency_ms,
                                 model_version=model.version, explanation=result["explanation"])
        result["latency_ms"] = latency_ms
        return result

    @app.post("/api/predictions/{prediction_id}/ai-explanation")
    def ai_explanation(prediction_id: int, request: Request, refresh: bool = False):
        """AI paragraph (Groq or OpenAI) explaining a stored prediction. Cached: one call per prediction."""
        store: Store = request.app.state.store
        row = store.get_prediction(prediction_id)
        if row is None or row["status"] != "ok" or not row["explanation"]:
            raise HTTPException(status_code=404, detail="Prediction not found")
        if not refresh:
            cached = store.latest_ai_explanation(prediction_id)
            if cached:
                return {"text": cached["text"], "model": cached["model"], "cached": True}
        prediction = {"probability": row["probability"], "risk": row["risk"],
                      "threshold": request.app.state.model.threshold}
        try:
            out = request.app.state.llm.generate(prediction, row["explanation"])
        except LLMNotConfigured as exc:
            raise HTTPException(status_code=503, detail=str(exc))
        except LLMFailed as exc:
            store.log_ai_explanation(prediction_id=prediction_id, status="error",
                                     model=request.app.state.llm.settings().model, error=str(exc))
            raise HTTPException(status_code=502, detail=str(exc))
        store.log_ai_explanation(prediction_id=prediction_id, status="ok", **out)
        return {"text": out["text"], "model": out["model"], "cached": False}

    @app.exception_handler(RequestValidationError)
    async def validation_error(request: Request, exc: RequestValidationError):
        errors = [f"{'.'.join(str(p) for p in e['loc'][1:]) or 'body'}: {e['msg']}" for e in exc.errors()]
        if request.url.path == "/api/predict":
            body = exc.body if isinstance(exc.body, dict) else {"raw": str(exc.body)[:500]}
            request.app.state.store.log(status="invalid", inputs=body, error="; ".join(errors),
                                        model_version=request.app.state.model.version)
        return JSONResponse(status_code=422, content={"detail": errors})

    # ---- admin API ---------------------------------------------------------------------------
    @app.post("/api/admin/login")
    def login(payload: LoginInput, response: Response):
        if not secrets.compare_digest(payload.password.encode(), admin_password.encode()):
            raise HTTPException(status_code=401, detail="Wrong password")
        token = secrets.token_urlsafe(32)
        sessions.add(token)
        response.set_cookie(SESSION_COOKIE, token, httponly=True, samesite="strict", max_age=12 * 3600)
        return {"ok": True}

    @app.post("/api/admin/logout")
    def logout(request: Request, response: Response):
        sessions.discard(request.cookies.get(SESSION_COOKIE, ""))
        response.delete_cookie(SESSION_COOKIE)
        return {"ok": True}

    @app.get("/api/admin/model", dependencies=[Depends(require_admin)])
    def admin_model(request: Request):
        return request.app.state.model.metadata

    @app.get("/api/admin/usage", dependencies=[Depends(require_admin)])
    def admin_usage(request: Request, days: int = 30):
        return request.app.state.store.usage(days=max(1, min(days, 365)))

    @app.get("/api/admin/explainability", dependencies=[Depends(require_admin)])
    def admin_explainability(request: Request):
        return {"global": request.app.state.model.shap_global,
                "served": request.app.state.store.mean_shap_served()}

    @app.get("/api/admin/ai", dependencies=[Depends(require_admin)])
    def admin_ai(request: Request):
        example = {"probability": 0.857, "risk": "high", "threshold": request.app.state.model.threshold}
        sample = {"base_probability": 0.555, "factors": [
            {"label": "Shipping country", "value_text": "Country_E", "direction": "raises", "strength": "strong", "impact_pp": 12.1},
            {"label": "Average price", "value_text": "£89.52", "direction": "raises", "strength": "moderate", "impact_pp": 7.4},
        ]}
        return {"status": request.app.state.llm.status(), **request.app.state.store.ai_usage(),
                "system_prompt": SYSTEM_PROMPT, "example_user_prompt": build_user_prompt(example, sample)}

    @app.get("/api/admin/predictions.csv", dependencies=[Depends(require_admin)])
    def admin_export(request: Request):
        rows = request.app.state.store.all_rows()
        cols = ["id", "created_at", "status", "inputs", "probability", "label", "risk", "latency_ms",
                "model_version", "error"]
        buf = io.StringIO()
        writer = csv.writer(buf)
        writer.writerow(cols)
        for r in rows:
            writer.writerow([r[k] for k in cols])
        return StreamingResponse(iter([buf.getvalue()]), media_type="text/csv",
                                 headers={"Content-Disposition": "attachment; filename=predictions.csv"})

    # ---- training from an uploaded CSV --------------------------------------------------------
    @app.get("/api/admin/training", dependencies=[Depends(require_admin)])
    def training_status(request: Request):
        return request.app.state.training.status()

    async def read_csv_body(request: Request) -> bytes:
        declared = int(request.headers.get("content-length") or 0)
        if declared > max_upload_bytes:
            raise HTTPException(status_code=413, detail=f"The file is larger than {max_upload_bytes // 2**20} MB")
        data = await request.body()
        if len(data) > max_upload_bytes:
            raise HTTPException(status_code=413, detail=f"The file is larger than {max_upload_bytes // 2**20} MB")
        if not data.strip():
            raise HTTPException(status_code=422, detail=["The file is empty"])
        return data

    def training_call(fn, *args, **kwargs):
        try:
            return fn(*args, **kwargs)
        except TrainingBusy as exc:
            raise HTTPException(status_code=409, detail=str(exc))
        except CsvError as exc:
            raise HTTPException(status_code=422, detail=exc.problems)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=exc.args[0])

    @app.post("/api/admin/training/upload", dependencies=[Depends(require_admin)])
    async def training_upload(request: Request, filename: str = "upload.csv"):
        """Step 1. Body: the CSV file (Content-Type text/csv). Returns an upload id and what the filters can offer."""
        data = await read_csv_body(request)
        return training_call(request.app.state.training.add_upload, data, Path(filename).name or "upload.csv")

    @app.post("/api/admin/training/preview", dependencies=[Depends(require_admin)])
    def training_preview(payload: TrainingRequest, request: Request):
        """Step 2. How many rows the filters leave, and whether that is enough to train."""
        return training_call(request.app.state.training.preview, payload.upload_id,
                             payload.filters.model_dump(mode="json"), payload.test_share)

    @app.post("/api/admin/training/start", dependencies=[Depends(require_admin)], status_code=202)
    def training_start(payload: TrainingRequest, request: Request):
        """Step 3. Train on the filtered rows in the background."""
        return training_call(request.app.state.training.start, payload.upload_id,
                             payload.filters.model_dump(mode="json"), payload.test_share, payload.threshold)

    @app.post("/api/admin/training", dependencies=[Depends(require_admin)], status_code=202)
    async def training_one_shot(request: Request, filename: str = "upload.csv"):
        """Upload and train in one call, with no filters and the default options. Body: the CSV file."""
        if request.app.state.training.running():
            raise HTTPException(status_code=409, detail="A training run is already in progress")
        data = await read_csv_body(request)
        return training_call(request.app.state.training.start_csv, data, Path(filename).name or "upload.csv")

    @app.post("/api/admin/training/restore", dependencies=[Depends(require_admin)])
    def training_restore(request: Request):
        try:
            request.app.state.training.restore_previous()
        except TrainingBusy as exc:
            raise HTTPException(status_code=409, detail=str(exc))
        except FileNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc))
        return {"ok": True, "model_version": request.app.state.model.version}

    @app.get("/api/admin/training/template.csv", dependencies=[Depends(require_admin)])
    def training_template():
        return Response(template_csv(), media_type="text/csv",
                        headers={"Content-Disposition": "attachment; filename=training_template.csv"})

    return app


app = create_app()
