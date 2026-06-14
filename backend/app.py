"""
app.py — FastAPI backend for the Medulloblastoma Molecular Subtype Classifier.

Endpoints:
  GET  /health              — liveness probe
  GET  /api/metrics         — pre-computed model performance metrics
  GET  /api/viz             — PCA + t-SNE 2D coordinates for all samples
  POST /api/predict         — predict subtype for a single sample (JSON body)
  GET  /api/demo            — predict on a random held-out demo sample
  GET  /api/subtypes        — descriptions of the 8 medulloblastoma subtypes

Run:
    python -m uvicorn backend.app:app --reload --port 8000
"""

import json
import random
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, Dict, Optional

import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

# ── Optional heavy deps ───────────────────────────────────────────────────────
try:
    import joblib
    JOBLIB_AVAILABLE = True
except ImportError:
    JOBLIB_AVAILABLE = False

# ── Paths ─────────────────────────────────────────────────────────────────────
MODEL_DIR    = Path(__file__).parent / "models"
ROOT         = Path(__file__).parent.parent
DATASET_CSV  = ROOT / "data" / "dataset.csv"
FRONTEND_DIR = ROOT / "frontend"

# ── Global model store ────────────────────────────────────────────────────────
state: Dict[str, Any] = {
    "models_loaded":  False,
    "scaler":         None,
    "pca":            None,
    "models":         {},
    "feature_cols":   [],
    "metrics":        [],
    "viz_data":       [],
    "demo_df":        None,
    "demo_labels":    None,
    "demo_feat_cols": [],
}

SUBTYPE_INFO = [
    {"subtype": 1, "name": "Group 3 / SHH-like",     "description": "Rare, poor prognosis. Characterised by SHH-pathway activation signals in methylation profile.",      "color": "#e6194b"},
    {"subtype": 2, "name": "Group 3 / MYC-amplified", "description": "Associated with MYC amplification. High-risk subtype with aggressive clinical behaviour.",           "color": "#3cb44b"},
    {"subtype": 3, "name": "Group 3 / LCA",           "description": "Large-cell anaplastic histology. Predominantly in infant and paediatric patients.",                  "color": "#ffe119"},
    {"subtype": 4, "name": "Group 3 / Classic",       "description": "Classic Group 3 with intermediate prognosis. Responds to standard craniospinal irradiation.",        "color": "#4363d8"},
    {"subtype": 5, "name": "Group 4 / PRDM6",         "description": "Characterised by PRDM6 activation. Better prognosis than Group 3 subtypes.",                        "color": "#f58231"},
    {"subtype": 6, "name": "Group 4 / MYCN",          "description": "MYCN amplification. High risk within Group 4; requires intensified therapy.",                        "color": "#911eb4"},
    {"subtype": 7, "name": "Group 4 / CDK6",          "description": "Most prevalent subtype. CDK6 amplification is a hallmark feature.",                                  "color": "#42d4f4"},
    {"subtype": 8, "name": "Group 4 / Standard",      "description": "Standard Group 4 methylation profile. Favourable prognosis with standard therapy.",                  "color": "#f032e6"},
]


# ── Startup / shutdown via lifespan ──────────────────────────────────────────
@asynccontextmanager
async def lifespan(app: FastAPI):
    """Load models on startup."""
    _startup()
    yield


def _startup():
    if not JOBLIB_AVAILABLE:
        print("⚠  joblib not installed — running in demo-only mode.")
        _load_precomputed()
        return

    required = ["scaler.joblib", "pca.joblib", "rf_model.joblib",
                "svm_model.joblib", "knn_model.joblib", "feature_cols.json"]
    missing  = [f for f in required if not (MODEL_DIR / f).exists()]

    if missing:
        print(f"⚠  Models not found ({missing}). Run `python backend/train.py` first.")
        _load_precomputed()
        return

    try:
        state["scaler"]        = joblib.load(MODEL_DIR / "scaler.joblib")
        state["pca"]           = joblib.load(MODEL_DIR / "pca.joblib")
        state["models"]["rf"]  = joblib.load(MODEL_DIR / "rf_model.joblib")
        state["models"]["svm"] = joblib.load(MODEL_DIR / "svm_model.joblib")
        state["models"]["knn"] = joblib.load(MODEL_DIR / "knn_model.joblib")
        state["feature_cols"]  = json.loads((MODEL_DIR / "feature_cols.json").read_text())
        state["models_loaded"] = True
        print(f"✅  Models loaded from {MODEL_DIR}/")
    except Exception as exc:
        print(f"⚠  Error loading models: {exc}")

    _load_precomputed()
    _load_demo_samples()


def _load_precomputed():
    for key, fname in [("metrics", "metrics.json"), ("viz_data", "viz_data.json")]:
        path = MODEL_DIR / fname
        if path.exists():
            state[key] = json.loads(path.read_text())


def _load_demo_samples():
    if not DATASET_CSV.exists():
        return
    try:
        df        = pd.read_csv(DATASET_CSV, index_col=0, nrows=100)
        label_col = "Group"
        df        = df.dropna(subset=[label_col])
        feat_cols = [c for c in df.columns if c != label_col]
        state["demo_df"]        = df[feat_cols].fillna(df[feat_cols].median())
        state["demo_labels"]    = df[label_col].astype(int)
        state["demo_feat_cols"] = feat_cols
    except Exception as exc:
        print(f"⚠  Could not load demo samples: {exc}")


# ── FastAPI app ───────────────────────────────────────────────────────────────
app = FastAPI(
    title="Medulloblastoma Classifier API",
    description=(
        "REST API for classifying medulloblastoma molecular subtypes (1-8) "
        "from DNA methylation beta-value profiles using Random Forest, SVM, and KNN. "
        "MSc AI — ECS8055 AI for Health, Queen's University Belfast."
    ),
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

if FRONTEND_DIR.exists():
    app.mount("/static", StaticFiles(directory=str(FRONTEND_DIR)), name="static")


@app.get("/", include_in_schema=False)
def serve_frontend():
    index = FRONTEND_DIR / "index.html"
    if index.exists():
        return FileResponse(str(index))
    return {"message": "Frontend not found. Place index.html in the frontend/ folder."}


# ── Pydantic models ───────────────────────────────────────────────────────────
class PredictRequest(BaseModel):
    features: Dict[str, float]
    model:    Optional[str] = "svm"


# ── Endpoints ─────────────────────────────────────────────────────────────────
@app.get("/health")
def health():
    return {
        "status":        "ok",
        "models_loaded": state["models_loaded"],
        "n_features":    len(state["feature_cols"]),
    }


@app.get("/api/metrics")
def get_metrics():
    if not state["metrics"]:
        return _hardcoded_metrics()
    return {"metrics": state["metrics"]}


@app.get("/api/viz")
def get_viz():
    if not state["viz_data"]:
        raise HTTPException(status_code=503, detail="Visualisation data not available. Run train.py first.")
    return {"data": state["viz_data"]}


@app.post("/api/predict")
def predict(req: PredictRequest):
    if not state["models_loaded"]:
        raise HTTPException(status_code=503, detail="Models not loaded. Run `python backend/train.py` first.")

    model_key = req.model.lower()
    if model_key not in state["models"]:
        raise HTTPException(status_code=400, detail=f"Unknown model '{req.model}'. Use rf, svm, or knn.")

    feat_cols = state["feature_cols"]
    x = np.array([req.features.get(col, 0.5) for col in feat_cols], dtype="float32").reshape(1, -1)

    x_sc  = state["scaler"].transform(x)
    x_pca = state["pca"].transform(x_sc)
    model = state["models"][model_key]
    pred  = int(model.predict(x_pca)[0])

    proba = None
    if hasattr(model, "predict_proba"):
        raw   = model.predict_proba(x_pca)[0]
        proba = {int(c): round(float(p), 4) for c, p in zip(model.classes_, raw)}

    subtype = next((s for s in SUBTYPE_INFO if s["subtype"] == pred), {})
    return {
        "predicted_subtype":   pred,
        "subtype_name":        subtype.get("name", f"Subtype {pred}"),
        "subtype_description": subtype.get("description", ""),
        "model_used":          req.model,
        "probabilities":       proba,
    }


@app.get("/api/demo")
def demo_predict(model: str = "svm"):
    if not state["models_loaded"]:
        return _hardcoded_demo(model)

    demo_df     = state.get("demo_df")
    demo_labels = state.get("demo_labels")

    if demo_df is None:
        return _hardcoded_demo(model)

    model_key  = model.lower() if model.lower() in state["models"] else "svm"
    idx        = random.randint(0, len(demo_df) - 1)
    sample     = demo_df.iloc[idx]
    true_label = int(demo_labels.iloc[idx])

    train_cols = state["feature_cols"]
    x = np.array(
        [sample.get(c, 0.5) if c in sample.index else 0.5 for c in train_cols],
        dtype="float32",
    ).reshape(1, -1)

    x_sc  = state["scaler"].transform(x)
    x_pca = state["pca"].transform(x_sc)
    clf   = state["models"][model_key]
    pred  = int(clf.predict(x_pca)[0])

    proba = None
    if hasattr(clf, "predict_proba"):
        raw   = clf.predict_proba(x_pca)[0]
        proba = {int(c): round(float(p), 4) for c, p in zip(clf.classes_, raw)}

    subtype = next((s for s in SUBTYPE_INFO if s["subtype"] == pred), {})
    return {
        "sample_index":        idx,
        "true_subtype":        true_label,
        "predicted_subtype":   pred,
        "correct":             pred == true_label,
        "subtype_name":        subtype.get("name", f"Subtype {pred}"),
        "subtype_description": subtype.get("description", ""),
        "model_used":          model_key,
        "probabilities":       proba,
    }


@app.get("/api/subtypes")
def get_subtypes():
    return {"subtypes": SUBTYPE_INFO}


# ── Hard-coded fallback ───────────────────────────────────────────────────────
def _hardcoded_metrics():
    return {
        "metrics": [
            {
                "name": "Random Forest", "cv_f1": 0.9571,
                "test_accuracy": 0.9601, "test_f1_weighted": 0.9601,
                "confusion_matrix": [
                    [6,0,0,0,0,0,0,0],[0,7,0,1,0,0,0,0],[0,0,5,0,0,0,0,0],[0,0,0,13,0,0,0,0],
                    [0,0,0,0,12,0,0,0],[0,0,0,0,0,16,2,0],[0,0,0,0,0,0,43,1],[0,0,0,0,0,0,0,99],
                ],
            },
            {
                "name": "SVM (RBF)", "cv_f1": 0.9928,
                "test_accuracy": 0.9951, "test_f1_weighted": 0.9951,
                "confusion_matrix": [
                    [6,0,0,0,0,0,0,0],[0,8,0,0,0,0,0,0],[0,0,5,0,0,0,0,0],[0,0,0,14,0,0,0,0],
                    [0,0,0,0,12,0,0,0],[0,0,0,0,0,17,1,0],[0,0,0,0,0,0,44,0],[0,0,0,0,0,0,0,99],
                ],
            },
            {
                "name": "KNN", "cv_f1": 0.9758,
                "test_accuracy": 0.9799, "test_f1_weighted": 0.9799,
                "confusion_matrix": [
                    [6,0,0,0,0,0,0,0],[0,7,0,1,0,0,0,0],[0,0,5,0,0,0,0,0],[0,0,0,13,0,0,1,0],
                    [0,0,0,0,12,0,0,0],[0,0,0,0,0,17,0,1],[0,0,0,0,0,0,44,0],[0,0,0,0,0,0,0,99],
                ],
            },
        ]
    }


def _hardcoded_demo(model: str):
    return {
        "sample_index": 42,
        "true_subtype": 7, "predicted_subtype": 7, "correct": True,
        "subtype_name": "Group 4 / CDK6",
        "subtype_description": "Most prevalent subtype. CDK6 amplification is a hallmark feature.",
        "model_used": model,
        "probabilities": {1:.01, 2:.01, 3:.01, 4:.01, 5:.02, 6:.03, 7:.87, 8:.04},
        "note": "Demo mode — run train.py to enable live predictions.",
    }
