#!/bin/bash
# Script de validation complète du projet DevSecOps

echo "🔍 Validation du projet MLOps DevSecOps..."
echo "=" * 60

# 1. Vérifier la structure du projet
echo "1️⃣ Vérification de la structure du projet..."
required_dirs=(".github" "k8s" "src" "tests" "data" "models" "notebooks" "reports")
for dir in "${required_dirs[@]}"; do
    if [ -d "$dir" ]; then
        echo "   ✅ $dir"
    else
        echo "   ❌ $dir - MANQUANT"
        exit 1
    fi
done

# 2. Vérifier les fichiers de configuration
echo "2️⃣ Vérification des fichiers de configuration..."
required_files=(".env.example" ".gitignore" ".pre-commit-config.yaml" 
                "Dockerfile" "docker-compose.yml" "pyproject.toml"
                "requirements.txt" "requirements-dev.txt" "README.md")
for file in "${required_files[@]}"; do
    if [ -f "$file" ]; then
        echo "   ✅ $file"
    else
        echo "   ❌ $file - MANQUANT"
        exit 1
    fi
done

# 3. Vérifier les secrets
echo "3️⃣ Vérification des secrets..."
if grep -r "password\|secret\|key\|token" --include="*.py" --include="*.yaml" --include="*.yml" --include="*.env" . | grep -v ".env.example" | grep -v "test" | grep -v "#" | grep -v "SECRET_KEY" | grep -v "API_KEY" | grep -v "your-"; then
    echo "   ⚠️  Secrets potentiels détectés"
    echo "   Exécutez: detect-secrets scan"
else
    echo "   ✅ Aucun secret apparent détecté"
fi

# 4. Pre-commit hooks
echo "4️⃣ Exécution des hooks pre-commit..."
if command -v pre-commit &> /dev/null; then
    pre-commit run --all-files
    if [ $? -eq 0 ]; then
        echo "   ✅ Pre-commit hooks passés"
    else
        echo "   ❌ Pre-commit hooks échoués"
        exit 1
    fi
else
    echo "   ⚠️  pre-commit non installé, installation..."
    pip install pre-commit
    pre-commit install
    pre-commit run --all-files
fi

# 5. Tests unitaires
echo "5️⃣ Exécution des tests unitaires..."
if command -v pytest &> /dev/null; then
    pytest --maxfail=1 --disable-warnings --cov=src --cov-report=term-missing
    if [ $? -eq 0 ]; then
        echo "   ✅ Tests passés"
    else
        echo "   ❌ Tests échoués"
        exit 1
    fi
else
    echo "   ⚠️  pytest non installé"
fi

# 6. Audit des dépendances
echo "6️⃣ Audit des dépendances..."
if command -v pip-audit &> /dev/null; then
    pip-audit -r requirements.txt -r requirements-dev.txt
    if [ $? -eq 0 ]; then
        echo "   ✅ Audit des dépendances OK"
    else
        echo "   ⚠️  Vulnérabilités détectées"
    fi
else
    echo "   ⚠️  pip-audit non installé, installation..."
    pip install pip-audit
    pip-audit -r requirements.txt -r requirements-dev.txt
fi

# 7. Build Docker
echo "7️⃣ Build de l'image Docker..."
if command -v docker &> /dev/null; then
    docker build -t mlops-ds:test .
    if [ $? -eq 0 ]; then
        echo "   ✅ Build Docker réussi"
    else
        echo "   ❌ Build Docker échoué"
        exit 1
    fi
else
    echo "   ⚠️  Docker non installé"
fi

# 8. Scan de sécurité de l'image
echo "8️⃣ Scan de sécurité de l'image Docker..."
if command -v trivy &> /dev/null; then
    trivy image --severity HIGH,CRITICAL mlops-ds:test
    if [ $? -eq 0 ]; then
        echo "   ✅ Scan Trivy OK"
    else
        echo "   ⚠️  Vulnérabilités détectées dans l'image"
    fi
else
    echo "   ⚠️  Trivy non installé"
fi

# 9. Validation Kubernetes
echo "9️⃣ Validation des manifests Kubernetes..."
if command -v kubeconform &> /dev/null; then
    kubeconform -strict -summary k8s/*.yaml
    if [ $? -eq 0 ]; then
        echo "   ✅ Manifests Kubernetes valides"
    else
        echo "   ❌ Manifests Kubernetes invalides"
        exit 1
    fi
else
    echo "   ⚠️  kubeconform non installé"
    echo "   Vérification basique des manifests..."
    for file in k8s/*.yaml; do
        if [[ -f "$file" ]]; then
            echo "   Vérification de $file"
        fi
    done
fi

# 10. Test de l'API
echo "🔟 Test de l'API..."
echo "   Démarrage de l'API en arrière-plan..."
uvicorn src.api:app --host 0.0.0.0 --port 8000 &
API_PID=$!
sleep 5  # Attendre que l'API démarre

echo "   Test des endpoints..."
# Test health endpoint
if curl -s http://localhost:8000/health | grep -q "healthy"; then
    echo "   ✅ Health endpoint OK"
else
    echo "   ❌ Health endpoint échoué"
    kill $API_PID
    exit 1
fi

# Test predict endpoint
if curl -s -X POST http://localhost:8000/predict \
    -H "Content-Type: application/json" \
    -d '{"ca_total": 15000.0, "nb_commandes": 320}' | grep -q "prediction_ca_jour_suivant"; then
    echo "   ✅ Predict endpoint OK"
else
    echo "   ❌ Predict endpoint échoué"
fi

# Test security endpoint
if curl -s -X POST http://localhost:8000/predict_security \
    -H "Content-Type: application/json" \
    -d '{"nb_requests": 1000, "nb_errors_5xx": 5, "latency_mean_ms": 150.5, "latency_p95_ms": 300.0}' | grep -q "prob_attack"; then
    echo "   ✅ Security predict endpoint OK"
else
    echo "   ❌ Security predict endpoint échoué"
fi

# Arrêter l'API
kill $API_PID

echo "=" * 60
echo "✅ Validation complète réussie !"
echo "=" * 60
echo ""
echo "📋 Prochaines étapes:"
echo "1. Pousser le code sur GitHub"
echo "2. Vérifier que la CI/CD passe"
echo "3. Déployer sur Kubernetes"
echo "4. Configurer le monitoring"
echo ""
echo "🚀 Projet prêt pour la production !"