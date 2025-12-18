"""Script d'entraînement du modèle."""

import sys
import os
from pathlib import Path
from datetime import datetime
import json
import logging

# Fix pour les imports sur Windows
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import joblib

from src.config import PROCESSED_DATA_PATH, MODEL_PATH, TEST_SIZE, RANDOM_SEED, N_ESTIMATORS, REPORTS_DIR

# Configuration du logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s"
)
logger = logging.getLogger(__name__)

MODEL_FEATURES_PATH = MODEL_PATH.parent / "model_features.pkl"

# ===============================
# Fonctions
# ===============================
def load_and_prepare_data() -> tuple:
    """Charge et prépare les données pour l'entraînement."""
    logger.info(f"Chargement des données depuis {PROCESSED_DATA_PATH}")
    
    df = pd.read_parquet(PROCESSED_DATA_PATH)
    logger.info(f"Données chargées: {len(df)} lignes")
    
    # Features et label
    expected_features = ["ca_total", "nb_commandes", "nb_produits", "panier_moyen"]
    features = [f for f in expected_features if f in df.columns]

    if len(features) < len(expected_features):
        missing = set(expected_features) - set(features)
        logger.warning(f"Colonnes manquantes dans le fichier: {missing}. Elles seront ignorées.")
    
    X = df[features].values
    y = df["label"].values
    
    logger.info(f"Shape X: {X.shape}, Shape y: {y.shape}")
    logger.info(f"Features utilisées: {features}")
    
    return X, y, features


def train_and_evaluate_model(X: np.ndarray, y: np.ndarray) -> tuple:
    """Entraîne et évalue le modèle."""
    logger.info(f"Division train/test (test_size={TEST_SIZE})")
    
    split_idx = int(len(X) * (1 - TEST_SIZE))
    X_train = X[:split_idx]
    X_test = X[split_idx:]
    y_train = y[:split_idx]
    y_test = y[split_idx:]
    
    logger.info(f"Train: {len(X_train)} échantillons")
    logger.info(f"Test: {len(X_test)} échantillons")
    
    logger.info("Entraînement du modèle Random Forest...")
    model = RandomForestRegressor(
        n_estimators=N_ESTIMATORS,
        random_state=RANDOM_SEED,
        n_jobs=-1
    )
    model.fit(X_train, y_train)
    logger.info("Modèle entraîné avec succès")
    
    y_pred = model.predict(X_test)
    metrics = {
        "mae": mean_absolute_error(y_test, y_pred),
        "rmse": mean_squared_error(y_test, y_pred, squared=False),
        "r2": r2_score(y_test, y_pred),
        "mae_percentage": mean_absolute_error(y_test, y_pred) / np.mean(y_test) * 100
    }
    
    logger.info("=" * 50)
    logger.info("📈 MÉTRIQUES DU MODÈLE")
    logger.info("=" * 50)
    logger.info(f"MAE: {metrics['mae']:.2f} €")
    logger.info(f"RMSE: {metrics['rmse']:.2f} €")
    logger.info(f"R²: {metrics['r2']:.3f}")
    logger.info(f"MAE (% du CA moyen): {metrics['mae_percentage']:.1f}%")
    logger.info("=" * 50)
    
    return model, metrics, X_test, y_test, y_pred


def save_results(model, metrics: dict, features: list) -> None:
    """Sauvegarde le modèle et les résultats."""
    logger.info(f"Sauvegarde du modèle dans {MODEL_PATH}")
    joblib.dump(model, MODEL_PATH)
    
    # Sauvegarde des features du modèle pour l'API
    joblib.dump(features, MODEL_FEATURES_PATH)
    logger.info(f"Features sauvegardées dans {MODEL_FEATURES_PATH}")
    
    # Sauvegarde des métriques
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    metrics_path = REPORTS_DIR / "model_metrics.json"
    results = {
        "timestamp": datetime.now().isoformat(),
        "model_type": "RandomForestRegressor",
        "n_estimators": N_ESTIMATORS,
        "features": features,
        "metrics": metrics,
        "random_seed": RANDOM_SEED,
        "test_size": TEST_SIZE
    }
    
    with open(metrics_path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)
    
    logger.info(f"Métriques sauvegardées dans {metrics_path}")
    
    # Importance des features
    if hasattr(model, "feature_importances_"):
        importance_df = pd.DataFrame({
            "feature": features,
            "importance": model.feature_importances_
        }).sort_values("importance", ascending=False)
        
        importance_path = REPORTS_DIR / "feature_importance.csv"
        importance_df.to_csv(importance_path, index=False)
        
        logger.info("Importance des features:")
        for _, row in importance_df.iterrows():
            logger.info(f"  {row['feature']}: {row['importance']:.3f}")


def run_training() -> None:
    """Pipeline complet d'entraînement."""
    logger.info("🤖 Démarrage du pipeline d'entraînement")
    
    try:
        X, y, features = load_and_prepare_data()
        model, metrics, X_test, y_test, y_pred = train_and_evaluate_model(X, y)
        save_results(model, metrics, features)
        
        logger.info("\n📊 Exemple de prédictions:")
        for i in range(min(5, len(y_pred))):
            logger.info(f"  Jour {i+1}: Prédit = {y_pred[i]:.2f} € | Réel = {y_test[i]:.2f} € | Erreur = {abs(y_pred[i]-y_test[i]):.2f} €")
        
        logger.info("✅ Pipeline d'entraînement terminé avec succès")
        
    except Exception as e:
        logger.error(f"❌ Erreur dans le pipeline d'entraînement: {str(e)}")
        raise


if __name__ == "__main__":
    run_training()
