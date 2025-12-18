import pandas as pd
from src.config import LOG_PATH

# Charger le CSV
logs = pd.read_csv(LOG_PATH)

# Colonnes attendues
expected_columns = [
    "timestamp", "endpoint", "nb_requests", "nb_errors_5xx",
    "latency_mean_ms", "latency_p95_ms", "prob_attack",
    "level", "is_anomalous", "ca_total", "nb_commandes",
    "nb_produits", "panier_moyen", "prediction", "model_used"
]

# Ajouter les colonnes manquantes avec None
for col in expected_columns:
    if col not in logs.columns:
        logs[col] = None

# Remplacer les endpoints manquants par "unknown"
logs["endpoint"] = logs["endpoint"].fillna("unknown")

# Facultatif : remplacer les NaN numériques par 0
numeric_cols = ["nb_requests", "nb_errors_5xx", "latency_mean_ms", "latency_p95_ms",
                "prob_attack", "ca_total", "nb_commandes", "nb_produits", "panier_moyen", "prediction"]
for col in numeric_cols:
    logs[col] = pd.to_numeric(logs[col], errors='coerce').fillna(0)

# Sauvegarder le fichier nettoyé
logs.to_csv(LOG_PATH, index=False)

print("✅ CSV nettoyé et sauvegardé:", LOG_PATH)
