"""Script pour tester l'API localement."""

import sys
import os

# Fix pour les imports
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import requests
import json
from datetime import datetime

BASE_URL = "http://localhost:8000"

def test_all_endpoints():
    """Teste tous les endpoints de l'API."""
    print("🧪 Test complet de l'API MLOps")
    print("=" * 60)
    
    results = []
    
    # 1. Test de la racine
    print("1. Testing / (page d'accueil)...")
    try:
        resp = requests.get(f"{BASE_URL}/", timeout=5)
        results.append(("GET /", resp.status_code, "OK" if resp.status_code == 200 else "FAILED"))
        print(f"   ✅ Status: {resp.status_code}")
    except Exception as e:
        results.append(("GET /", "ERROR", str(e)))
        print(f"   ❌ Erreur: {e}")
    
    # 2. Test health
    print("\n2. Testing /health...")
    try:
        resp = requests.get(f"{BASE_URL}/health", timeout=5)
        data = resp.json()
        results.append(("GET /health", resp.status_code, data.get("status", "UNKNOWN")))
        print(f"   ✅ Status: {resp.status_code}")
        print(f"   ✅ Health: {data.get('status')}")
        print(f"   ✅ Model loaded: {data.get('model_loaded')}")
    except Exception as e:
        results.append(("GET /health", "ERROR", str(e)))
        print(f"   ❌ Erreur: {e}")
    
    # 3. Test ready
    print("\n3. Testing /ready...")
    try:
        resp = requests.get(f"{BASE_URL}/ready", timeout=5)
        data = resp.json()
        results.append(("GET /ready", resp.status_code, data.get("status", "UNKNOWN")))
        print(f"   ✅ Status: {resp.status_code}")
        print(f"   ✅ Status: {data.get('status')}")
    except Exception as e:
        results.append(("GET /ready", "ERROR", str(e)))
        print(f"   ❌ Erreur: {e}")
    
    # 4. Test predict
    print("\n4. Testing /predict...")
    test_data = {
        "ca_total": 15000.0,
        "nb_commandes": 320,
        "nb_produits": 450,
        "panier_moyen": 46.88
    }
    try:
        resp = requests.post(f"{BASE_URL}/predict", json=test_data, timeout=10)
        if resp.status_code == 200:
            data = resp.json()
            results.append(("POST /predict", resp.status_code, f"Prediction: {data.get('prediction_ca_jour_suivant', 0):.2f}"))
            print(f"   ✅ Status: {resp.status_code}")
            print(f"   ✅ Prediction: {data.get('prediction_ca_jour_suivant'):.2f} €")
            print(f"   ✅ Model version: {data.get('model_version')}")
        else:
            results.append(("POST /predict", resp.status_code, resp.text[:50]))
            print(f"   ❌ Status: {resp.status_code}")
            print(f"   ❌ Error: {resp.text}")
    except Exception as e:
        results.append(("POST /predict", "ERROR", str(e)))
        print(f"   ❌ Erreur: {e}")
    
    # 5. Test security predict
    print("\n5. Testing /predict_security...")
    security_data = {
        "nb_requests": 1000,
        "nb_errors_5xx": 15,
        "latency_mean_ms": 600.5,
        "latency_p95_ms": 1200.0
    }
    try:
        resp = requests.post(f"{BASE_URL}/predict_security", json=security_data, timeout=10)
        if resp.status_code == 200:
            data = resp.json()
            results.append(("POST /predict_security", resp.status_code, f"Level: {data.get('level')}"))
            print(f"   ✅ Status: {resp.status_code}")
            print(f"   ✅ Probability: {data.get('prob_attack'):.3f}")
            print(f"   ✅ Level: {data.get('level')}")
            print(f"   ✅ Anomalous: {data.get('is_anomalous')}")
        else:
            results.append(("POST /predict_security", resp.status_code, resp.text[:50]))
            print(f"   ❌ Status: {resp.status_code}")
            print(f"   ❌ Error: {resp.text}")
    except Exception as e:
        results.append(("POST /predict_security", "ERROR", str(e)))
        print(f"   ❌ Erreur: {e}")
    
    # 6. Test monitoring stats
    print("\n6. Testing /monitoring/stats...")
    try:
        resp = requests.get(f"{BASE_URL}/monitoring/stats", timeout=5)
        data = resp.json()
        results.append(("GET /monitoring/stats", resp.status_code, f"Predictions: {data.get('total_predictions', 0)}"))
        print(f"   ✅ Status: {resp.status_code}")
        print(f"   ✅ Total predictions: {data.get('total_predictions', 0)}")
    except Exception as e:
        results.append(("GET /monitoring/stats", "ERROR", str(e)))
        print(f"   ❌ Erreur: {e}")
    
    # 7. Test docs
    print("\n7. Testing /docs (Swagger UI)...")
    try:
        resp = requests.get(f"{BASE_URL}/docs", timeout=5)
        results.append(("GET /docs", resp.status_code, "OK" if resp.status_code == 200 else "FAILED"))
        print(f"   ✅ Status: {resp.status_code}")
        print(f"   📚 Docs available at: {BASE_URL}/docs")
    except Exception as e:
        results.append(("GET /docs", "ERROR", str(e)))
        print(f"   ❌ Erreur: {e}")
    
    # Résumé
    print("\n" + "=" * 60)
    print("📊 RÉSUMÉ DES TESTS")
    print("=" * 60)
    
    for endpoint, status, info in results:
        status_icon = "✅" if status == 200 or status == "OK" else "❌"
        print(f"{status_icon} {endpoint:25} | Status: {status:10} | {info}")
    
    success_count = sum(1 for _, status, _ in results if status == 200 or "OK" in str(status))
    total_count = len(results)
    
    print("\n" + "=" * 60)
    print(f"🎯 Résultat: {success_count}/{total_count} tests réussis")
    
    if success_count == total_count:
        print("✅ Tous les tests ont réussi!")
    else:
        print("⚠️  Certains tests ont échoué")
    
    print("\n🔗 Liens utiles:")
    print(f"   • Documentation: {BASE_URL}/docs")
    print(f"   • Redoc: {BASE_URL}/redoc")
    print(f"   • OpenAPI: {BASE_URL}/openapi.json")
    print(f"   • Health: {BASE_URL}/health")
    
    return success_count == total_count


if __name__ == "__main__":
    print("🔧 Test de l'API MLOps")
    print("Assurez-vous que l'API est en cours d'exécution sur http://localhost:8000")
    print("=" * 60)
    
    try:
        success = test_all_endpoints()
        if not success:
            sys.exit(1)
    except KeyboardInterrupt:
        print("\n⏹️  Test interrompu par l'utilisateur")
        sys.exit(0)
    except Exception as e:
        print(f"\n❌ Erreur lors du test: {e}")
        sys.exit(1)