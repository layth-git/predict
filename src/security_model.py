"""Modèle de sécurité pour la détection d'anomalies."""

import joblib
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import (accuracy_score, precision_score, 
                           recall_score, f1_score, roc_auc_score,
                           confusion_matrix, average_precision_score)
from typing import Tuple, Dict, Any, Optional, List

from src.config import MODEL_PATH, RANDOM_SEED
from src.logger import get_logger

logger = get_logger(__name__)


def train_security_model(
    X: np.ndarray,
    y: np.ndarray,
    test_size: float = 0.3,
    n_estimators: int = 200,
    class_weight: str = 'balanced'
) -> Tuple[RandomForestClassifier, Dict[str, Any]]:
    """Entraîner un modèle de détection d'anomalies.
    
    Args:
        X: Features
        y: Labels (0=normal, 1=anomaly)
        test_size: Proportion pour le test set
        n_estimators: Nombre d'arbres dans la forêt
        class_weight: Poids des classes ('balanced' recommandé pour données déséquilibrées)
    
    Returns:
        Tuple (modèle entraîné, métriques d'évaluation)
    
    Raises:
        ValueError: Si les données ne contiennent qu'une seule classe
    """
    logger.info("Entraînement du modèle de sécurité")
    
    # Vérifier que les deux classes sont présentes
    unique_classes = np.unique(y)
    if len(unique_classes) < 2:
        error_msg = f"Les données ne contiennent qu'une seule classe ({unique_classes[0]}). " \
                    "Au moins deux classes sont nécessaires pour entraîner un modèle de classification."
        logger.error(error_msg)
        raise ValueError(error_msg)
    
    logger.info(f"Classes présentes dans les données: {unique_classes}")
    logger.info(f"Distribution des classes: {np.bincount(y)}")
    
    # Split train/test
    try:
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, 
            test_size=test_size, 
            stratify=y,
            random_state=RANDOM_SEED
        )
    except ValueError as e:
        logger.warning(f"Stratification impossible: {e}. Split sans stratification.")
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, 
            test_size=test_size,
            random_state=RANDOM_SEED
        )
    
    logger.info(f"Train set: {len(X_train)} échantillons")
    logger.info(f"Test set: {len(X_test)} échantillons")
    logger.info(f"Distribution train: Normal={np.sum(y_train == 0)}, Anormal={np.sum(y_train == 1)}")
    logger.info(f"Distribution test: Normal={np.sum(y_test == 0)}, Anormal={np.sum(y_test == 1)}")
    
    # Vérifier que les deux classes sont présentes dans l'ensemble d'entraînement
    unique_train_classes = np.unique(y_train)
    if len(unique_train_classes) < 2:
        error_msg = f"L'ensemble d'entraînement ne contient qu'une seule classe ({unique_train_classes[0]})."
        logger.error(error_msg)
        raise ValueError(error_msg)
    
    # Entraîner le modèle
    model = RandomForestClassifier(
        n_estimators=n_estimators,
        random_state=RANDOM_SEED,
        class_weight=class_weight,
        n_jobs=-1,
        verbose=1
    )
    
    logger.info("Début de l'entraînement...")
    model.fit(X_train, y_train)
    logger.info("Entraînement terminé")
    
    # Évaluation
    y_pred = model.predict(X_test)
    
    # Gérer le cas où predict_proba peut retourner une seule colonne
    try:
        y_proba_all = model.predict_proba(X_test)
        
        # Vérifier la forme de predict_proba
        if y_proba_all.shape[1] < 2:
            logger.warning(f"predict_proba ne retourne qu'une seule colonne. Shape: {y_proba_all.shape}")
            logger.warning(f"Classes du modèle: {model.classes_}")
            
            # Créer les probabilités manuellement
            if model.classes_[0] == 0:
                # Le modèle prédit seulement la classe 0
                y_proba = np.zeros(len(y_test))  # Probabilité de la classe 1 (anomalie)
            else:
                # Le modèle prédit seulement la classe 1
                y_proba = np.ones(len(y_test))  # Probabilité de la classe 1 (anomalie)
        else:
            # Cas normal: deux classes
            y_proba = y_proba_all[:, 1]  # Probabilité de la classe 1 (anomalie)
    except Exception as e:
        logger.error(f"Erreur lors de predict_proba: {e}")
        # Fallback: utiliser les prédictions directes comme probabilités
        y_proba = y_pred.astype(float)
    
    # Calcul des métriques avec gestion des cas limites
    try:
        roc_auc = roc_auc_score(y_test, y_proba) if len(np.unique(y_test)) > 1 else 0.5
        pr_auc = average_precision_score(y_test, y_proba) if len(np.unique(y_test)) > 1 else y_test.mean()
    except Exception as e:
        logger.warning(f"Erreur lors du calcul des métriques AUC: {e}")
        roc_auc = 0.5
        pr_auc = y_test.mean() if len(y_test) > 0 else 0
    
    metrics = {
        'accuracy': accuracy_score(y_test, y_pred),
        'precision': precision_score(y_test, y_pred, zero_division=0),
        'recall': recall_score(y_test, y_pred, zero_division=0),
        'f1': f1_score(y_test, y_pred, zero_division=0),
        'roc_auc': roc_auc,
        'pr_auc': pr_auc,
        'confusion_matrix': confusion_matrix(y_test, y_pred).tolist(),
        'test_set_distribution': {
            'normal': int(np.sum(y_test == 0)),
            'anomaly': int(np.sum(y_test == 1))
        }
    }
    
    # Importance des features
    if hasattr(model, 'feature_importances_'):
        metrics['feature_importance'] = model.feature_importances_.tolist()
    
    logger.info("Métriques du modèle de sécurité:")
    logger.info(f"  Accuracy: {metrics['accuracy']:.4f}")
    logger.info(f"  Precision: {metrics['precision']:.4f}")
    logger.info(f"  Recall: {metrics['recall']:.4f}")
    logger.info(f"  F1-Score: {metrics['f1']:.4f}")
    logger.info(f"  ROC-AUC: {metrics['roc_auc']:.4f}")
    logger.info(f"  PR-AUC: {metrics['pr_auc']:.4f}")
    
    cm = metrics['confusion_matrix']
    if len(cm) == 2 and len(cm[0]) == 2:
        tn, fp, fn, tp = cm[0][0], cm[0][1], cm[1][0], cm[1][1]
        logger.info(f"Matrice de confusion: TN={tn}, FP={fp}, FN={fn}, TP={tp}")
    else:
        logger.info(f"Matrice de confusion: {cm}")
    
    return model, metrics


def find_optimal_threshold(
    y_true: np.ndarray,
    y_proba: np.ndarray,
    cost_fn: float = 100.0,  # Coût d'un faux négatif (rater une anomalie)
    cost_fp: float = 1.0     # Coût d'un faux positif (fausse alerte)
) -> Tuple[float, float]:
    """Trouver le seuil optimal basé sur les coûts métier.
    
    Args:
        y_true: Labels réels
        y_proba: Probabilités prédites
        cost_fn: Coût d'un faux négatif
        cost_fp: Coût d'un faux positif
    
    Returns:
        Tuple (seuil_optimal, coût_minimal)
    """
    logger.info("Recherche du seuil optimal")
    
    # Vérifier que les deux classes sont présentes
    unique_classes = np.unique(y_true)
    if len(unique_classes) < 2:
        logger.warning("Une seule classe présente dans y_true. Retour du seuil par défaut.")
        return 0.5, 0.0
    
    thresholds = np.linspace(0.01, 0.99, 99)  # 0.01 à 0.99 par pas de 0.01
    costs = []
    
    for thr in thresholds:
        y_pred = (y_proba >= thr).astype(int)
        
        try:
            tn, fp, fn, tp = confusion_matrix(y_true, y_pred).ravel()
        except ValueError:
            # Si confusion_matrix.ravel() échoue, calculer manuellement
            tn = np.sum((y_true == 0) & (y_pred == 0))
            fp = np.sum((y_true == 0) & (y_pred == 1))
            fn = np.sum((y_true == 1) & (y_pred == 0))
            tp = np.sum((y_true == 1) & (y_pred == 1))
        
        total_cost = fn * cost_fn + fp * cost_fp
        costs.append(total_cost)
    
    if len(costs) > 0:
        best_idx = np.argmin(costs)
        optimal_threshold = thresholds[best_idx]
        min_cost = costs[best_idx]
    else:
        optimal_threshold = 0.5
        min_cost = 0.0
    
    logger.info(f"Seuil optimal: {optimal_threshold:.3f}")
    logger.info(f"Coût minimal: {min_cost:.2f}")
    
    return optimal_threshold, min_cost


def load_security_model(model_path: Optional[str] = None):
    """Charger un modèle de sécurité sauvegardé.
    
    Args:
        model_path: Chemin vers le modèle, utilise MODEL_PATH par défaut
    
    Returns:
        Modèle chargé
    
    Raises:
        FileNotFoundError: Si le modèle n'existe pas
        Exception: Pour toute autre erreur
    """
    if model_path is None:
        model_path = MODEL_PATH
    
    logger.info(f"Chargement du modèle de sécurité depuis {model_path}")
    
    try:
        model = joblib.load(model_path)
        logger.info("Modèle de sécurité chargé avec succès")
        logger.info(f"Classes du modèle: {model.classes_}")
        return model
    except FileNotFoundError:
        logger.error(f"Fichier modèle non trouvé: {model_path}")
        raise
    except Exception as e:
        logger.error(f"Erreur lors du chargement du modèle: {str(e)}")
        raise


def save_security_model(model, model_path: Optional[str] = None):
    """Sauvegarder un modèle de sécurité.
    
    Args:
        model: Modèle à sauvegarder
        model_path: Chemin de sauvegarde, utilise MODEL_PATH par défaut
    
    Raises:
        Exception: Si la sauvegarde échoue
    """
    if model_path is None:
        model_path = MODEL_PATH
    
    logger.info(f"Sauvegarde du modèle de sécurité dans {model_path}")
    
    try:
        joblib.dump(model, model_path)
        logger.info("Modèle de sécurité sauvegardé avec succès")
        logger.info(f"Classes sauvegardées: {model.classes_}")
    except Exception as e:
        logger.error(f"Erreur lors de la sauvegarde du modèle: {str(e)}")
        raise


def predict_with_threshold(
    model: RandomForestClassifier,
    X: np.ndarray,
    threshold: float = 0.5
) -> Tuple[np.ndarray, np.ndarray]:
    """Prédire avec un seuil personnalisé.
    
    Args:
        model: Modèle entraîné
        X: Données à prédire
        threshold: Seuil de décision
    
    Returns:
        Tuple (prédictions binaires, probabilités)
    """
    try:
        y_proba_all = model.predict_proba(X)
        
        if y_proba_all.shape[1] < 2:
            # Cas où le modèle n'a qu'une classe
            if model.classes_[0] == 0:
                y_proba = np.zeros(len(X))  # Probabilité de la classe 1
            else:
                y_proba = np.ones(len(X))  # Probabilité de la classe 1
        else:
            # Cas normal
            y_proba = y_proba_all[:, 1]
        
        y_pred = (y_proba >= threshold).astype(int)
        return y_pred, y_proba
    except Exception as e:
        logger.error(f"Erreur lors de la prédiction: {e}")
        # Retourner des prédictions par défaut
        return np.zeros(len(X), dtype=int), np.zeros(len(X))


if __name__ == "__main__":
    # Exemple d'utilisation
    from src.security_features import generate_synthetic_logs, build_daily_security_features, add_security_label
    
    print("=== Démonstration du modèle de sécurité ===")
    
    # Générer des données synthétiques avec plus d'anomalies pour assurer deux classes
    logs = generate_synthetic_logs(n_days=60, avg_requests_per_day=1000, anomaly_prob=0.25)
    features = build_daily_security_features(logs)
    data = add_security_label(features)
    
    # Préparer les données
    X = data[['nb_requests', 'nb_errors_5xx', 'latency_mean_ms', 'latency_p95_ms']].values
    y = data['label'].values
    
    print(f"\nDonnées générées:")
    print(f"  Nombre total d'échantillons: {len(X)}")
    print(f"  Nombre de features: {X.shape[1]}")
    print(f"  Distribution des classes: Normal={np.sum(y == 0)}, Anomaly={np.sum(y == 1)}")
    
    if len(np.unique(y)) < 2:
        print("\n⚠️ ATTENTION: Les données ne contiennent qu'une seule classe!")
        print("   Ajustez anomaly_prob dans generate_synthetic_logs()")
    else:
        # Entraîner le modèle
        try:
            model, metrics = train_security_model(X, y)
            
            # Trouver le seuil optimal
            X_train, X_test, y_train, y_test = train_test_split(
                X, y, test_size=0.3, stratify=y, random_state=RANDOM_SEED
            )
            
            y_pred_test, y_proba_test = predict_with_threshold(model, X_test)
            optimal_threshold, min_cost = find_optimal_threshold(y_test, y_proba_test)
            
            print(f"\nRésultats:")
            print(f"  Seuil optimal: {optimal_threshold:.3f}")
            print(f"  Coût minimal: {min_cost:.2f}")
            print(f"  Accuracy: {metrics['accuracy']:.4f}")
            print(f"  F1-Score: {metrics['f1']:.4f}")
            
            # Sauvegarder le modèle
            save_security_model(model)
            
        except ValueError as e:
            print(f"\n❌ Erreur: {e}")