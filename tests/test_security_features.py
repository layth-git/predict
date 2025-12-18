"""Tests unitaires pour le module security_features."""

import pandas as pd
import numpy as np
import pytest
from datetime import datetime, timedelta

from src.security_features import (
    build_daily_security_features,
    add_security_label,
    SecurityFeatureConfig,
    generate_synthetic_logs
)


class TestSecurityFeatures:
    """Tests pour les fonctions de features de sécurité."""
    
    @pytest.fixture
    def sample_logs(self):
        """Générer des logs de test."""
        np.random.seed(42)
        
        dates = pd.date_range(start='2024-01-01', periods=3, freq='D')
        logs = []
        
        for date in dates:
            for i in range(100):  # 100 requêtes par jour
                timestamp = date + timedelta(hours=np.random.randint(0, 24),
                                           minutes=np.random.randint(0, 60))
                
                logs.append({
                    'timestamp': timestamp,
                    'status_code': np.random.choice([200, 404, 500], p=[0.9, 0.08, 0.02]),
                    'latency_ms': np.random.exponential(150),
                    'endpoint': f'/api/test{i%5}',
                    'bytes_sent': np.random.randint(100, 5000)
                })
        
        return pd.DataFrame(logs)
    
    def test_build_daily_security_features_columns(self, sample_logs):
        """Vérifier que les bonnes colonnes sont générées."""
        features = build_daily_security_features(sample_logs)
        
        expected_columns = [
            'date', 'nb_requests', 'nb_errors_5xx', 
            'latency_mean_ms', 'latency_p95_ms',
            'unique_endpoints', 'total_bytes',
            'error_rate', 'avg_bytes_per_request'
        ]
        
        for col in expected_columns:
            assert col in features.columns
        
        assert len(features) == 3  # 3 jours
    
    def test_build_daily_security_features_calculations(self, sample_logs):
        """Vérifier les calculs des indicateurs."""
        features = build_daily_security_features(sample_logs)
        
        # Vérifier que nb_requests correspond
        assert features['nb_requests'].sum() == len(sample_logs)
        
        # Vérifier que nb_errors_5xx est correct
        actual_5xx = (sample_logs['status_code'] >= 500).sum()
        assert features['nb_errors_5xx'].sum() == actual_5xx
        
        # Vérifier que error_rate est cohérent
        for idx, row in features.iterrows():
            expected_rate = row['nb_errors_5xx'] / row['nb_requests']
            assert abs(row['error_rate'] - expected_rate) < 0.001
    
    def test_add_security_label_normal_day(self):
        """Vérifier qu'un jour normal est correctement labellisé."""
        features = pd.DataFrame({
            'date': [datetime(2024, 1, 1)],
            'nb_requests': [1000],
            'nb_errors_5xx': [5],
            'latency_mean_ms': [200],
            'latency_p95_ms': [400]
        })
        
        labeled = add_security_label(features)
        
        assert 'label' in labeled.columns
        assert labeled.iloc[0]['label'] == 0  # Normal
    
    def test_add_security_label_anomaly_day(self):
        """Vérifier qu'un jour anormal est correctement labellisé."""
        features = pd.DataFrame({
            'date': [datetime(2024, 1, 1)],
            'nb_requests': [50],  # Trop peu de requêtes
            'nb_errors_5xx': [15],  # Trop d'erreurs
            'latency_mean_ms': [600],  # Latence élevée
            'latency_p95_ms': [1000]
        })
        
        labeled = add_security_label(features)
        
        assert labeled.iloc[0]['label'] == 1  # Anormal
    
    def test_custom_config(self):
        """Vérifier que la configuration personnalisée fonctionne."""
        config = SecurityFeatureConfig(
            max_mean_latency_ms=1000,
            max_5xx_errors=20,
            min_requests_threshold=10,
            max_requests_threshold=5000
        )
        
        features = pd.DataFrame({
            'date': [datetime(2024, 1, 1)],
            'nb_requests': [3000],
            'nb_errors_5xx': [15],
            'latency_mean_ms': [800],
            'latency_p95_ms': [1200]
        })
        
        labeled = add_security_label(features, config=config)
        
        # Avec cette config, ce jour devrait être normal
        assert labeled.iloc[0]['label'] == 0
    
    def test_generate_synthetic_logs(self):
        """Vérifier la génération de logs synthétiques."""
        logs = generate_synthetic_logs(n_days=5, avg_requests_per_day=500)
        
        assert len(logs) > 0
        assert 'timestamp' in logs.columns
        assert 'status_code' in logs.columns
        assert 'latency_ms' in logs.columns
        assert 'endpoint' in logs.columns
        
        # Vérifier les types
        assert pd.api.types.is_datetime64_any_dtype(logs['timestamp'])
        assert pd.api.types.is_integer_dtype(logs['status_code'])
        assert pd.api.types.is_float_dtype(logs['latency_ms'])
        
        # Vérifier les plages de valeurs
        assert logs['status_code'].between(200, 502).all()
        assert (logs['latency_ms'] > 0).all()


class TestSecurityFeatureConfig:
    """Tests pour la configuration des features de sécurité."""
    
    def test_default_config(self):
        """Vérifier les valeurs par défaut."""
        config = SecurityFeatureConfig()
        
        assert config.max_mean_latency_ms == 500
        assert config.max_5xx_errors == 10
        assert config.min_requests_threshold == 100
        assert config.max_requests_threshold == 10000
    
    def test_custom_config_values(self):
        """Vérifier l'initialisation avec des valeurs personnalisées."""
        config = SecurityFeatureConfig(
            max_mean_latency_ms=1000,
            max_5xx_errors=50,
            min_requests_threshold=10,
            max_requests_threshold=50000
        )
        
        assert config.max_mean_latency_ms == 1000
        assert config.max_5xx_errors == 50
        assert config.min_requests_threshold == 10
        assert config.max_requests_threshold == 50000