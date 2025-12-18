"""Module pour les features de sécurité et détection d'anomalies."""

from dataclasses import dataclass
from typing import Final, Optional

import pandas as pd
import numpy as np

from src.logger import get_logger

logger = get_logger(__name__)


@dataclass(slots=True)
class SecurityFeatureConfig:
    """Configuration pour les règles de détection d'anomalies."""

    max_mean_latency_ms: int = 500
    max_5xx_errors: int = 10
    min_requests_threshold: int = 100
    max_requests_threshold: int = 10000


CONFIG: Final[SecurityFeatureConfig] = SecurityFeatureConfig()


def build_daily_security_features(raw_logs: pd.DataFrame) -> pd.DataFrame:
    """Agréger les logs au niveau journalier pour analyse de sécurité.

    Args:
        raw_logs: DataFrame contenant au moins les colonnes:
            - timestamp (datetime)
            - status_code (int)
            - latency_ms (float)
            - endpoint (str, optionnel)
            - bytes_sent (int, optionnel)

    Returns:
        DataFrame indexé par date avec des indicateurs de sécurité.
    """
    logger.info("Construction des features de sécurité quotidiennes")
    
    df = raw_logs.copy()
    
    # S'assurer que timestamp est datetime
    if not pd.api.types.is_datetime64_any_dtype(df['timestamp']):
        df['timestamp'] = pd.to_datetime(df['timestamp'])
    
    # Extraire la date
    df['date'] = df['timestamp'].dt.date
    
    # Calculer les indicateurs par jour
    grouped = (
        df.groupby('date')
        .agg(
            nb_requests=('status_code', 'count'),
            nb_errors_5xx=('status_code', lambda s: (s >= 500).sum()),
            latency_mean_ms=('latency_ms', 'mean'),
            latency_p95_ms=('latency_ms', lambda s: s.quantile(0.95)),
            unique_endpoints=('endpoint', 'nunique') if 'endpoint' in df.columns else ('status_code', lambda s: 1),
            total_bytes=('bytes_sent', 'sum') if 'bytes_sent' in df.columns else ('status_code', lambda s: 0),
        )
        .reset_index()
    )
    
    # Convertir la date en datetime
    grouped['date'] = pd.to_datetime(grouped['date'])
    
    # Calculer des ratios supplémentaires
    grouped['error_rate'] = grouped['nb_errors_5xx'] / grouped['nb_requests']
    grouped['avg_bytes_per_request'] = grouped['total_bytes'] / grouped['nb_requests']
    
    logger.info(f"Features construites: {len(grouped)} jours analysés")
    logger.info(f"Colonnes générées: {list(grouped.columns)}")
    
    return grouped


def add_security_label(
    features: pd.DataFrame,
    config: Optional[SecurityFeatureConfig] = None,
) -> pd.DataFrame:
    """Ajouter une colonne label (0 = normal, 1 = anormal) selon des règles métier.

    Args:
        features: DataFrame avec les features quotidiennes
        config: Configuration des seuils, utilise CONFIG par défaut

    Returns:
        DataFrame avec une colonne 'label' ajoutée
    """
    logger.info("Ajout des labels de sécurité")
    
    cfg = config or CONFIG
    df = features.copy()
    
    # Conditions pour détecter les anomalies
    conditions_anormal = (
        (df['latency_mean_ms'] > cfg.max_mean_latency_ms) |
        (df['nb_errors_5xx'] > cfg.max_5xx_errors) |
        (df['nb_requests'] < cfg.min_requests_threshold) |
        (df['nb_requests'] > cfg.max_requests_threshold)
    )
    
    df['label'] = conditions_anormal.astype(int)
    
    # Statistiques
    normal_days = (df['label'] == 0).sum()
    anomaly_days = (df['label'] == 1).sum()
    
    logger.info(f"Jours normaux: {normal_days}, Jours anormaux: {anomaly_days}")
    logger.info(f"Taux d'anomalie: {anomaly_days / len(df):.2%}")
    
    return df


def generate_synthetic_logs(
    n_days: int = 30,
    avg_requests_per_day: int = 1000,
    anomaly_prob: float = 0.1
) -> pd.DataFrame:
    """Générer des logs synthétiques pour les tests.
    
    Args:
        n_days: Nombre de jours à générer
        avg_requests_per_day: Nombre moyen de requêtes par jour
        anomaly_prob: Probabilité qu'un jour soit anormal
    
    Returns:
        DataFrame de logs synthétiques
    """
    logger.info(f"Génération de logs synthétiques ({n_days} jours)")
    
    np.random.seed(42)
    
    # Générer des dates
    dates = pd.date_range(start='2024-01-01', periods=n_days, freq='D')
    
    logs = []
    
    for day_idx, date in enumerate(dates):
        # Déterminer si c'est un jour anormal
        is_anomaly = np.random.random() < anomaly_prob
        
        # Nombre de requêtes pour ce jour
        if is_anomaly:
            n_requests = np.random.randint(50, 200)  # Peu ou trop de requêtes
        else:
            n_requests = np.random.randint(avg_requests_per_day - 200, avg_requests_per_day + 200)
        
        # Générer les requêtes pour ce jour
        for i in range(n_requests):
            # Temps dans la journée
            hour = np.random.randint(0, 24)
            minute = np.random.randint(0, 60)
            second = np.random.randint(0, 60)
            
            timestamp = pd.Timestamp(date.year, date.month, date.day, hour, minute, second)
            
            # Déterminer le statut HTTP
            if is_anomaly:
                # Jours anormaux: plus d'erreurs 5xx
                status_code = np.random.choice([200, 404, 500, 502], 
                                              p=[0.7, 0.1, 0.15, 0.05])
                # Latence plus élevée
                latency = np.random.exponential(1000 if np.random.random() < 0.3 else 200)
            else:
                # Jours normaux
                status_code = np.random.choice([200, 404, 500], 
                                              p=[0.9, 0.08, 0.02])
                latency = np.random.exponential(150)
            
            # Endpoint
            endpoints = ['/api/data', '/api/predict', '/health', '/docs', '/login']
            endpoint = np.random.choice(endpoints)
            
            # Bytes envoyés
            bytes_sent = np.random.randint(100, 5000)
            
            logs.append({
                'timestamp': timestamp,
                'status_code': status_code,
                'latency_ms': latency,
                'endpoint': endpoint,
                'bytes_sent': bytes_sent
            })
    
    df_logs = pd.DataFrame(logs)
    logger.info(f"Logs synthétiques générés: {len(df_logs)} requêtes")
    
    return df_logs


if __name__ == "__main__":
    # Exemple d'utilisation
    logs = generate_synthetic_logs(n_days=10)
    features = build_daily_security_features(logs)
    labeled_features = add_security_label(features)
    
    print("\nFeatures générées:")
    print(labeled_features.head())
    print(f"\nDistribution des labels: {labeled_features['label'].value_counts().to_dict()}")