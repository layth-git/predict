"""Tests unitaires pour l'API FastAPI."""

import pytest
from fastapi.testclient import TestClient
import numpy as np

from src.api import app


client = TestClient(app)


class TestAPIEndpoints:
    """Tests pour les endpoints de l'API."""
    
    def test_root_endpoint(self):
        """Vérifier l'endpoint racine."""
        response = client.get("/")
        
        assert response.status_code == 200
        data = response.json()
        assert "message" in data
        assert "version" in data
        assert "endpoints" in data
    
    def test_health_endpoint(self):
        """Vérifier l'endpoint de santé."""
        response = client.get("/health")
        
        assert response.status_code == 200
        data = response.json()
        assert data["status"] == "healthy"
        assert "timestamp" in data
        assert "model_loaded" in data
        assert "security_model_loaded" in data
    
    def test_ready_endpoint(self):
        """Vérifier l'endpoint de readiness."""
        response = client.get("/ready")
        
        # Peut être 200 ou 503 selon le chargement des modèles
        assert response.status_code in [200, 503]
        data = response.json()
        assert "status" in data
        assert "timestamp" in data
    
    def test_predict_endpoint_structure(self):
        """Vérifier la structure de l'endpoint predict."""
        test_data = {
            "ca_total": 15000.0,
            "nb_commandes": 320
        }
        
        response = client.post("/predict", json=test_data)
        
        # Vérifier que la structure de réponse est correcte
        if response.status_code == 200:
            data = response.json()
            assert "prediction_ca_jour_suivant" in data
            assert "model_version" in data
            assert "timestamp" in data
            assert "inputs" in data
            assert data["inputs"] == test_data
        else:
            # Accepter 500 si les modèles ne sont pas chargés
            assert response.status_code == 500
    
    def test_predict_endpoint_validation(self):
        """Vérifier la validation des données d'entrée."""
        # Données invalides (type incorrect)
        invalid_data = {
            "ca_total": "not_a_number",  # Doit être un float
            "nb_commandes": 320
        }
        
        response = client.post("/predict", json=invalid_data)
        assert response.status_code == 422  # Validation error
    
    def test_security_predict_endpoint_structure(self):
        """Vérifier la structure de l'endpoint predict_security."""
        test_data = {
            "nb_requests": 1000,
            "nb_errors_5xx": 5,
            "latency_mean_ms": 150.5,
            "latency_p95_ms": 300.0
        }
        
        response = client.post("/predict_security", json=test_data)
        
        # Vérifier que la structure de réponse est correcte
        if response.status_code == 200:
            data = response.json()
            assert "prob_attack" in data
            assert "is_anomalous" in data
            assert "level" in data
            assert "timestamp" in data
            assert "threshold_used" in data
            assert data["level"] in ["normal", "suspect", "critique"]
        else:
            # Accepter 500 si les modèles ne sont pas chargés
            assert response.status_code == 500
    
    def test_security_predict_validation(self):
        """Vérifier la validation des données de sécurité."""
        # Données invalides (valeurs négatives)
        invalid_data = {
            "nb_requests": -100,  # Doit être positif
            "nb_errors_5xx": 5,
            "latency_mean_ms": 150.5,
            "latency_p95_ms": 300.0
        }
        
        response = client.post("/predict_security", json=invalid_data)
        assert response.status_code == 422  # Validation error
    
    def test_monitoring_stats_endpoint(self):
        """Vérifier l'endpoint de statistiques de monitoring."""
        response = client.get("/monitoring/stats")
        
        assert response.status_code == 200
        data = response.json()
        
        # Peut retourner un message ou des stats
        if "message" in data:
            assert data["message"] == "Aucune donnée de monitoring disponible"
        else:
            assert "total_predictions" in data
            assert "by_endpoint" in data
            assert "recent_predictions" in data
            assert "timestamp" in data


class TestAPIErrorHandling:
    """Tests pour la gestion des erreurs de l'API."""
    
    def test_nonexistent_endpoint(self):
        """Vérifier qu'un endpoint inexistant retourne 404."""
        response = client.get("/nonexistent")
        assert response.status_code == 404
    
    def test_invalid_json(self):
        """Vérifier qu'un JSON invalide retourne une erreur."""
        response = client.post("/predict", data="invalid json")
        assert response.status_code == 422  # Unprocessable Entity
    
    def test_missing_required_fields(self):
        """Vérifier que les champs requis sont validés."""
        # Données incomplètes
        incomplete_data = {
            "ca_total": 15000.0
            # nb_commandes manquant
        }
        
        response = client.post("/predict", json=incomplete_data)
        assert response.status_code == 422  # Validation error