"""Configuration du projet."""

import os
from pathlib import Path
from dotenv import load_dotenv

# Charger les variables d'environnement depuis .env si présent
load_dotenv()

# ===============================
# Répertoires principaux
# ===============================
BASE_DIR = Path(__file__).parent.parent.resolve()
DATA_DIR = BASE_DIR / "data"
RAW_DIR = DATA_DIR / "raw"
PROCESSED_DIR = DATA_DIR / "processed"
MODELS_DIR = BASE_DIR / "models"
REPORTS_DIR = BASE_DIR / "reports"

# Créer les répertoires si nécessaire
for directory in [RAW_DIR, PROCESSED_DIR, MODELS_DIR, REPORTS_DIR]:
    directory.mkdir(parents=True, exist_ok=True)

# ===============================
# Chemins des fichiers
# ===============================
RAW_DATA_PATH = RAW_DIR / "ventes_ecommerce.csv"
PROCESSED_DATA_PATH = PROCESSED_DIR / "data.parquet"
MODEL_PATH = MODELS_DIR / "model_latest.pkl"
MODEL_FEATURES_PATH = MODELS_DIR / "model_features.pkl"
LOG_PATH = PROCESSED_DIR / "predictions_log.csv"

# ===============================
# Configuration API
# ===============================
API_HOST = os.getenv("API_HOST", "0.0.0.0")
API_PORT = int(os.getenv("API_PORT", "8000"))
API_RELOAD = os.getenv("API_RELOAD", "true").lower() == "true"

# ===============================
# Configuration Machine Learning
# ===============================
TEST_SIZE = float(os.getenv("TEST_SIZE", "0.2"))
RANDOM_SEED = int(os.getenv("RANDOM_SEED", "42"))
N_ESTIMATORS = int(os.getenv("N_ESTIMATORS", "200"))

# ===============================
# Configuration Monitoring / Logs
# ===============================
ENABLE_MONITORING = os.getenv("ENABLE_MONITORING", "true").lower() == "true"
LOG_LEVEL = os.getenv("LOG_LEVEL", "INFO")
