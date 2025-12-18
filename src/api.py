import sys
import os
from pathlib import Path
from datetime import datetime
import time
from typing import Any, Dict, Optional
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import JSONResponse, HTMLResponse
from pydantic import BaseModel
import pandas as pd
import joblib
import logging

# Fix pour les imports sur Windows
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.config import MODEL_PATH, ENABLE_MONITORING, LOG_PATH
from src.logger import get_logger

# Logger
logger = get_logger(__name__)

# ===============================
# Variables globales
# ===============================
model = None
model_version = "1.0.0"
model_features = None  # Colonnes que le modèle attend

FEATURES_PATH = MODEL_PATH.parent / "model_features.pkl"

# ===============================
# Fonctions utilitaires
# ===============================
def load_model():
    """Charge le modèle et ses features depuis le fichier pickle."""
    global model, model_features
    try:
        logger.info(f"Chargement du modèle depuis {MODEL_PATH}")
        if MODEL_PATH.exists():
            model = joblib.load(MODEL_PATH)
            if FEATURES_PATH.exists():
                model_features = joblib.load(FEATURES_PATH)
            else:
                model_features = ["ca_total", "nb_commandes", "nb_produits", "panier_moyen"]
            logger.info(f"✅ Modèle chargé avec succès - features: {model_features}")
        else:
            logger.warning("⚠️ Modèle non trouvé, utilisation d'un modèle factice")
            model = None
            model_features = None
    except Exception as e:
        logger.error(f"❌ Erreur lors du chargement du modèle: {str(e)}")
        model = None
        model_features = None

def log_prediction(prediction_data: Dict[str, Any]):
    """Journalise les prédictions dans un CSV."""
    if not ENABLE_MONITORING:
        return
    try:
        df_log = pd.DataFrame([prediction_data])
        if LOG_PATH.exists():
            existing_logs = pd.read_csv(LOG_PATH)
            df_log = pd.concat([existing_logs, df_log], ignore_index=True)
        df_log.to_csv(LOG_PATH, index=False)
        logger.debug("Prédiction journalisée")
    except Exception as e:
        logger.error(f"Erreur lors de la journalisation: {str(e)}")

# ===============================
# Lifespan Handler
# ===============================
@asynccontextmanager
async def lifespan(app: FastAPI):
    logger.info("🚀 Démarrage de l'API MLOps...")
    try:
        load_model()
        logger.info("✅ API prête à recevoir des requêtes")
    except Exception as e:
        logger.error(f"Erreur au démarrage: {str(e)}")
    yield
    logger.info("👋 Arrêt de l'API MLOps...")

# ===============================
# Application FastAPI
# ===============================
app = FastAPI(
    title="MLOps API - Prédiction du Chiffre d'Affaires",
    description="API pour la prédiction du CA du jour suivant et détection d'anomalies",
    version="1.0.0",
    docs_url="/docs",
    redoc_url="/redoc",
    openapi_url="/openapi.json",
    lifespan=lifespan
)

# ===============================
# Modèles Pydantic
# ===============================
class Features(BaseModel):
    ca_total: float
    nb_commandes: int
    nb_produits: Optional[int] = 0
    panier_moyen: Optional[float] = 0.0

class SecurityFeatures(BaseModel):
    nb_requests: int
    nb_errors_5xx: int
    latency_mean_ms: float
    latency_p95_ms: float

class PredictionResponse(BaseModel):
    prediction_ca_jour_suivant: float
    model_version: str
    timestamp: str
    inputs: Dict[str, Any]

class SecurityPredictionResponse(BaseModel):
    prob_attack: float
    is_anomalous: bool
    level: str
    timestamp: str
    threshold_used: float

class HealthResponse(BaseModel):
    status: str
    timestamp: str
    model_loaded: bool

# ===============================
# Middleware
# ===============================
@app.middleware("http")
async def log_requests(request: Request, call_next):
    start_time = time.time()
    try:
        response = await call_next(request)
        duration_ms = round((time.time() - start_time) * 1000, 2)
        client_ip = request.client.host if request.client else "unknown"
        logger.info(f"{request.method} {request.url.path} - Status: {response.status_code} - Duration: {duration_ms}ms - IP: {client_ip}")
        return response
    except Exception as e:
        duration_ms = round((time.time() - start_time) * 1000, 2)
        logger.error(f"Erreur dans la requête {request.method} {request.url.path}: {str(e)}")
        raise

# ===============================
# Endpoints
# ===============================
@app.get("/", response_class=HTMLResponse)
async def root():
    html_content = """
    <html>
    <head><title>API MLOps - Prédiction du CA</title></head>
    <body>
        <h1>API MLOps - Prédiction du Chiffre d'Affaires</h1>
        <ul>
            <li><a href="/docs">Swagger UI</a></li>
            <li><a href="/redoc">ReDoc</a></li>
            <li><a href="/health">Health Check</a></li>
        </ul>
    </body>
    </html>
    """
    return HTMLResponse(content=html_content)

@app.get("/health", response_model=HealthResponse)
async def health_check() -> HealthResponse:
    return HealthResponse(
        status="healthy",
        timestamp=datetime.utcnow().isoformat(),
        model_loaded=model is not None
    )

@app.get("/ready")
async def readiness_check() -> JSONResponse:
    return JSONResponse(
        status_code=200,
        content={
            "status": "ready",
            "timestamp": datetime.utcnow().isoformat(),
            "model_available": model is not None
        }
    )

@app.post("/predict", response_model=PredictionResponse)
async def predict(features: Features) -> PredictionResponse:
    try:
        if model is None or model_features is None:
            prediction = features.ca_total * 1.05
        else:
            df = pd.DataFrame([features.dict()])
            df_model = df[[col for col in model_features if col in df.columns]]
            prediction = model.predict(df_model.values)[0]

        prediction_data = {**features.dict(), "timestamp": datetime.utcnow().isoformat(),
                           "endpoint": "/predict", "prediction": float(prediction),
                           "model_used": "real" if model else "dummy"}
        log_prediction(prediction_data)
        return PredictionResponse(
            prediction_ca_jour_suivant=float(prediction),
            model_version=model_version,
            timestamp=datetime.utcnow().isoformat(),
            inputs=features.dict()
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Prediction failed: {str(e)}")

@app.post("/predict_security", response_model=SecurityPredictionResponse)
async def predict_security(features: SecurityFeatures) -> SecurityPredictionResponse:
    try:
        score = (
            features.nb_errors_5xx * 0.4 +
            (features.latency_mean_ms / 1000) * 0.3 +
            (features.latency_p95_ms / 2000) * 0.3
        )
        prob_attack = min(1.0, max(0.0, score))
        security_threshold = 0.5
        critical_threshold = 0.8

        if prob_attack >= critical_threshold:
            level = "critique"
            is_anomalous = True
        elif prob_attack >= security_threshold:
            level = "suspect"
            is_anomalous = True
        else:
            level = "normal"
            is_anomalous = False

        prediction_data = {**features.dict(), "timestamp": datetime.utcnow().isoformat(),
                           "endpoint": "/predict_security",
                           "prob_attack": prob_attack, "level": level, "is_anomalous": is_anomalous}
        log_prediction(prediction_data)
        return SecurityPredictionResponse(
            prob_attack=prob_attack,
            is_anomalous=is_anomalous,
            level=level,
            timestamp=datetime.utcnow().isoformat(),
            threshold_used=security_threshold
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Security prediction failed: {str(e)}")
@app.get("/monitoring/stats")
async def get_monitoring_stats():
    try:
        if not LOG_PATH.exists():
            return {
                "message": "Aucune donnée de monitoring disponible",
                "timestamp": datetime.utcnow().isoformat()
            }

        logs = pd.read_csv(LOG_PATH)

        # Colonnes attendues
        expected_columns = ["timestamp", "endpoint", "nb_requests", "nb_errors_5xx",
                            "latency_mean_ms", "latency_p95_ms", "prob_attack",
                            "level", "is_anomalous", "ca_total", "nb_commandes",
                            "nb_produits", "panier_moyen", "prediction", "model_used"]

        # Créer les colonnes manquantes avec None
        for col in expected_columns:
            if col not in logs.columns:
                logs[col] = None

        # Remplacer les endpoints manquants par "unknown"
        logs["endpoint"] = logs["endpoint"].fillna("unknown")

        stats = {
            "total_predictions": len(logs),
            "by_endpoint": logs["endpoint"].value_counts().to_dict(),
            "recent_predictions": logs.tail(5).to_dict("records"),
            "timestamp": datetime.utcnow().isoformat()
        }

        return stats
    except Exception as e:
        logger.error(f"Erreur récupération stats: {str(e)}")
        raise HTTPException(status_code=500, detail=str(e))

# ===============================
# Gestionnaires d'erreurs
# ===============================
@app.exception_handler(HTTPException)
async def http_exception_handler(request: Request, exc: HTTPException):
    return JSONResponse(
        status_code=exc.status_code,
        content={"error": exc.detail, "timestamp": datetime.utcnow().isoformat(), "path": str(request.url.path)}
    )

@app.exception_handler(Exception)
async def general_exception_handler(request: Request, exc: Exception):
    return JSONResponse(
        status_code=500,
        content={"error": "Internal server error", "detail": str(exc), "timestamp": datetime.utcnow().isoformat(), "path": str(request.url.path)}
    )
