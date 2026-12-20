"""End-to-end tests of the web app against the real trained model (models/).

OpenAI is never called for real: the LLM client gets an httpx MockTransport that plays the
Chat Completions API, so the request the SDK sends and the response parsing are both exercised.
"""
import json
import sqlite3
from pathlib import Path

import httpx
import numpy as np
import pandas as pd
import pytest
import xgboost as xgb
from fastapi.testclient import TestClient

from returns_app.explain import input_group, sigmoid
from returns_app.features import build_features, feature_columns
from returns_app.llm import LLMExplainer, clean_paragraph
from returns_app.main import create_app
from returns_app.prompts import SYSTEM_PROMPT, build_user_prompt
from returns_app.storage import Store

ROOT = Path(__file__).resolve().parent.parent
MODEL_DIR = ROOT / "models"
PASSWORD = "test-password"

VALID = {
    "yearOfBirth": 1993, "isMale": False, "premier": False, "shippingCountry": "Country_G",
    "salesPerCustomer": 12, "productType": "productType_B", "brandDesc": "Brand_K",
    "avgGbpPrice": 19.69, "avgDiscountValue": 17.27, "salesPerProduct": 60,
}
HIGH = {**VALID, "yearOfBirth": 1982, "isMale": True, "shippingCountry": "Country_B", "salesPerCustomer": 5,
        "productType": "productType_B", "brandDesc": "Brand_C", "avgGbpPrice": 89.52, "salesPerProduct": 300}


@pytest.fixture(autouse=True)
def no_real_openai_env(monkeypatch):
    for name in ("OPENAI_API_KEY", "OPENAI_MODEL", "OPENAI_BASE_URL", "GROQ_API_KEY", "GROQ_MODEL", "GROQ_BASE_URL", "ADMIN_PASSWORD"):
        monkeypatch.delenv(name, raising=False)


def fake_openai(calls: list, text="The model gives a 94.5% chance of return, a high risk.", status=200):
    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        calls.append({"url": str(request.url), "auth": request.headers.get("authorization"), "body": body})
        if status != 200:
            return httpx.Response(status, json={"error": {"message": "Incorrect API key provided", "type": "invalid_request_error"}})
        return httpx.Response(200, json={
            "id": "chatcmpl-test", "object": "chat.completion", "created": 0, "model": body["model"],
            "choices": [{"index": 0, "finish_reason": "stop", "message": {"role": "assistant", "content": text}}],
            "usage": {"prompt_tokens": 420, "completion_tokens": 80, "total_tokens": 500},
        })
    return httpx.Client(transport=httpx.MockTransport(handler))


def make_client(tmp_path, env_text="", http_client=None):
    env_file = tmp_path / ".env"
    env_file.write_text(env_text)
    llm = LLMExplainer(env_file, http_client=http_client)
    app = create_app(model_dir=MODEL_DIR, db_path=tmp_path / "test.db", admin_password=PASSWORD,
                     env_file=env_file, llm=llm)
    return TestClient(app), env_file


@pytest.fixture()
def client(tmp_path):
    c, _ = make_client(tmp_path)
    with c:
        yield c


def login(client):
    assert client.post("/api/admin/login", json={"password": PASSWORD}).status_code == 200


# ---- pages ------------------------------------------------------------------------------------
def test_pages_and_static(client):
    assert "Will this purchase be returned?" in client.get("/").text
    assert "Admin sign in" in client.get("/admin").text
    for f in ["style.css", "common.js", "client.js", "admin.js", "favicon.svg"]:
        assert client.get(f"/static/{f}").status_code == 200
    login(client)
    assert "Explainability" in client.get("/admin").text
    assert client.get("/").headers["cache-control"] == "no-store"


def test_health_and_schema(client):
    assert client.get("/api/health").json()["status"] == "ok"
    s = client.get("/api/schema").json()
    assert len(s["categories"]["shippingCountry"]) == 9 and len(s["categories"]["brandDesc"]) == 11
    assert s["ai"] == {"configured": False, "provider": "Groq", "model": None}


# ---- prediction & SHAP ------------------------------------------------------------------------
def test_predict_valid(client):
    body = client.post("/api/predict", json=VALID).json()
    assert 0 <= body["probability"] <= 1
    assert body["label"] == int(body["probability"] >= body["threshold"])
    assert body["risk"] in {"low", "medium", "high"} and body["id"] == 1
    inputs = {f["input"] for f in body["explanation"]["factors"]}
    assert inputs == set(VALID) | {"data_completeness"}


def test_shap_waterfall_adds_up(client):
    body = client.post("/api/predict", json=HIGH).json()
    ex = body["explanation"]
    logit = ex["base_logit"] + sum(f["shap"] for f in ex["factors"])
    assert sigmoid(logit) == pytest.approx(body["probability"], abs=1e-3)
    assert ex["final_probability"] == pytest.approx(body["probability"], abs=1e-3)
    assert ex["factors"][0]["start"] == pytest.approx(ex["base_probability"], abs=1e-4)
    for a, b in zip(ex["factors"], ex["factors"][1:]):           # steps chain end-to-start
        assert a["end"] == pytest.approx(b["start"], abs=1e-4)
    assert sum(f["impact_pp"] for f in ex["factors"]) == pytest.approx((body["probability"] - ex["base_probability"]) * 100, abs=0.1)
    assert [abs(f["shap"]) for f in ex["factors"]] == sorted((abs(f["shap"]) for f in ex["factors"]), reverse=True)
    assert body["risk"] == "high" and body["probability"] > 0.9


def test_shap_matches_xgboost_tree_shap(client):
    model = client.app.state.model
    X = model.features_for(HIGH)
    contribs = model.booster.predict(xgb.DMatrix(X, feature_names=model.features), pred_contribs=True)[0]
    grouped = {}
    for f, v in zip(model.features, contribs[:-1]):
        grouped[input_group(f)] = grouped.get(input_group(f), 0) + v
    ex = model.explainer.explain(X, HIGH)
    assert ex["base_logit"] == pytest.approx(float(contribs[-1]), abs=1e-4)
    for f in ex["factors"]:
        assert f["shap"] == pytest.approx(grouped[f["input"]], abs=1e-4)


def test_matches_direct_model_call(client):
    model = client.app.state.model
    X = build_features(pd.DataFrame([{**VALID, "isMale": 0, "premier": 0}]), model.categories, model.type_median_price)
    assert list(X.columns) == model.features == feature_columns(model.categories)
    direct = float(model.booster.predict(xgb.DMatrix(X, feature_names=model.features))[0])
    assert client.post("/api/predict", json=VALID).json()["probability"] == pytest.approx(direct, abs=1e-4)


def test_feature_values(client):
    model = client.app.state.model
    X = build_features(pd.DataFrame([{**VALID, "isMale": 1, "premier": 0, "yearOfBirth": np.nan}]),
                       model.categories, model.type_median_price).iloc[0]
    assert X["birth_year_placeholder"] == 1 and np.isnan(X["yearOfBirth"])
    assert X["no_customer_row"] == 0 and X["shippingCountry=Country_G"] == 1
    assert X["price_vs_type_median"] == pytest.approx(19.69 / model.type_median_price["productType_B"], rel=1e-5)


def test_unknown_birth_year(client):
    body = client.post("/api/predict", json={**VALID, "yearOfBirth": None}).json()
    birth = next(f for f in body["explanation"]["factors"] if f["input"] == "yearOfBirth")
    assert birth["value_text"] == "unknown"


@pytest.mark.parametrize("change, fragment", [
    ({"shippingCountry": "Mars"}, "shippingCountry"),
    ({"avgGbpPrice": 99999}, "avgGbpPrice"),
    ({"yearOfBirth": 1850}, "yearOfBirth"),
    ({"salesPerCustomer": 0}, "salesPerCustomer"),
    ({"avgGbpPrice": "abc"}, "avgGbpPrice"),
])
def test_invalid_inputs_rejected_and_logged(client, change, fragment):
    r = client.post("/api/predict", json={**VALID, **change})
    assert r.status_code == 422 and any(fragment in d for d in r.json()["detail"])
    login(client)
    assert client.get("/api/admin/usage").json()["totals"]["invalid"] == 1


# ---- AI explanation ---------------------------------------------------------------------------
def test_ai_not_configured(client):
    pid = client.post("/api/predict", json=VALID).json()["id"]
    r = client.post(f"/api/predictions/{pid}/ai-explanation")
    assert r.status_code == 503 and "OPENAI_API_KEY" in r.json()["detail"]
    assert client.post("/api/predictions/999/ai-explanation").status_code == 404


def test_ai_explanation_flow(tmp_path):
    calls = []
    c, _ = make_client(tmp_path, "OPENAI_API_KEY=sk-test-123\nOPENAI_MODEL=gpt-4o-mini\n",
                       fake_openai(calls, text='**The model** gives Country_B a "high" risk.'))
    with c:
        assert c.get("/api/schema").json()["ai"] == {"configured": True, "provider": "OpenAI", "model": "gpt-4o-mini"}
        pid = c.post("/api/predict", json=HIGH).json()["id"]
        r = c.post(f"/api/predictions/{pid}/ai-explanation")
        assert r.status_code == 200, r.text
        assert r.json() == {"text": 'The model gives Country_B a "high" risk.', "model": "gpt-4o-mini", "cached": False}
        # the request the SDK sent
        sent = calls[0]
        assert sent["url"].endswith("/chat/completions") and sent["auth"] == "Bearer sk-test-123"
        assert sent["body"]["model"] == "gpt-4o-mini"
        assert sent["body"]["messages"][0] == {"role": "system", "content": SYSTEM_PROMPT}
        user = sent["body"]["messages"][1]["content"]
        assert "Probability of return:" in user and "Country_B" in user and "£89.52" in user
        assert "temperature" not in sent["body"]
        # cached: no second API call
        assert c.post(f"/api/predictions/{pid}/ai-explanation").json()["cached"] is True
        assert len(calls) == 1
        # refresh forces a new one
        assert c.post(f"/api/predictions/{pid}/ai-explanation?refresh=true").json()["cached"] is False
        assert len(calls) == 2
        login(c)
        a = c.get("/api/admin/ai").json()
        assert a["status"]["configured"] and a["totals"]["ok"] == 2 and a["totals"]["prompt_tokens"] == 840
        assert a["recent"][0]["prediction_id"] == pid and a["system_prompt"] == SYSTEM_PROMPT


def test_ai_api_error_is_reported_and_logged(tmp_path):
    calls = []
    c, _ = make_client(tmp_path, "OPENAI_API_KEY=sk-bad\nOPENAI_MODEL=gpt-4o-mini\n", fake_openai(calls, status=401))
    with c:
        pid = c.post("/api/predict", json=VALID).json()["id"]
        r = c.post(f"/api/predictions/{pid}/ai-explanation")
        assert r.status_code == 502 and "Incorrect API key" in r.json()["detail"]
        login(c)
        assert c.get("/api/admin/ai").json()["totals"]["failed"] == 1


def test_env_file_is_reread_without_restart(tmp_path):
    c, env_file = make_client(tmp_path, "OPENAI_API_KEY=\nOPENAI_MODEL=\n", fake_openai([]))
    with c:
        assert c.get("/api/schema").json()["ai"]["configured"] is False
        env_file.write_text("OPENAI_API_KEY=sk-new\nOPENAI_MODEL=gpt-4.1-mini\n")
        assert c.get("/api/schema").json()["ai"] == {"configured": True, "provider": "OpenAI", "model": "gpt-4.1-mini"}


def test_groq_is_used_when_its_key_is_set(tmp_path):
    calls = []
    c, _ = make_client(tmp_path, "OPENAI_API_KEY=sk-old
OPENAI_MODEL=gpt-4
"
                                 "GROQ_API_KEY=gsk_test
GROQ_MODEL=llama-3.3-70b-versatile
",
                       fake_openai(calls, text="<think>reasoning</think> High risk because of Country_B."))
    with c:
        assert c.get("/api/schema").json()["ai"] == {"configured": True, "provider": "Groq", "model": "llama-3.3-70b-versatile"}
        pid = c.post("/api/predict", json=HIGH).json()["id"]
        r = c.post(f"/api/predictions/{pid}/ai-explanation")
        assert r.status_code == 200, r.text
        assert r.json()["text"] == "High risk because of Country_B."
        assert calls[0]["url"] == "https://api.groq.com/openai/v1/chat/completions"
        assert calls[0]["auth"] == "Bearer gsk_test" and calls[0]["body"]["model"] == "llama-3.3-70b-versatile"


def test_prompt_and_cleanup():
    ex = {"base_probability": 0.555, "factors": [
        {"label": "Shipping country", "value_text": "Country_E", "direction": "raises", "strength": "strong", "impact_pp": 12.1},
        {"label": "Average price", "value_text": "£89.52", "direction": "raises", "strength": "moderate", "impact_pp": 5.0},
    ]}
    text = build_user_prompt({"probability": 0.52, "risk": "medium", "threshold": 0.5}, ex)
    assert "52.0%" in text and "likely to be returned" in text and "Country_E" in text and "+12.1 percentage points" in text
    assert clean_paragraph("## Summary\n**Brand_B** and `productType_D` push it up.") == "Summary Brand_B and productType_D push it up."


# ---- admin ------------------------------------------------------------------------------------
def test_admin_requires_login(client):
    for path in ["/api/admin/model", "/api/admin/usage", "/api/admin/predictions.csv", "/api/admin/explainability", "/api/admin/ai"]:
        assert client.get(path).status_code == 401
    assert client.post("/api/admin/login", json={"password": "wrong"}).status_code == 401


def test_admin_usage_and_explainability(client):
    for _ in range(3):
        client.post("/api/predict", json=VALID)
    client.post("/api/predict", json=HIGH)
    client.post("/api/predict", json={**VALID, "brandDesc": "nope"})
    login(client)
    u = client.get("/api/admin/usage").json()
    assert (u["totals"]["ok"], u["totals"]["invalid"], u["totals"]["today"]) == (4, 1, 4)
    assert u["per_day"][-1] == {"day": u["per_day"][-1]["day"], "ok": 4, "invalid": 1}
    assert "explanation" not in u["recent"][0]
    e = client.get("/api/admin/explainability").json()
    assert e["global"]["n_rows"] == 5000 and len(e["global"]["beeswarm"]) == 12
    served = {s["input"]: s for s in e["served"]}
    assert served["shippingCountry"]["count"] == 4


def test_admin_export_and_logout(client):
    client.post("/api/predict", json=VALID)
    login(client)
    csv = client.get("/api/admin/predictions.csv")
    assert csv.status_code == 200 and csv.text.count("\n") == 2
    client.post("/api/admin/logout")
    assert client.get("/api/admin/usage").status_code == 401


def test_old_database_is_migrated(tmp_path):
    db = tmp_path / "old.db"
    con = sqlite3.connect(db)
    con.execute("CREATE TABLE predictions (id INTEGER PRIMARY KEY AUTOINCREMENT, created_at TEXT NOT NULL, status TEXT NOT NULL,"
                " inputs TEXT NOT NULL, probability REAL, label INTEGER, risk TEXT, latency_ms REAL, model_version TEXT, error TEXT)")
    con.execute("INSERT INTO predictions (created_at, status, inputs, probability, label, risk) VALUES "
                "('2026-11-25T10:00:00+00:00', 'ok', '{\"productType\": \"productType_B\"}', 0.4, 0, 'medium')")
    con.commit(); con.close()
    store = Store(db)
    assert store.usage()["totals"]["ok"] == 1 and store.get_prediction(1)["explanation"] is None
    store.close()


def test_log_survives_restart(tmp_path):
    c, _ = make_client(tmp_path)
    with c:
        c.post("/api/predict", json=VALID)
    c2, _ = make_client(tmp_path)
    with c2:
        login(c2)
        assert c2.get("/api/admin/usage").json()["totals"]["ok"] == 1
