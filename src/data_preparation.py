"""Pipeline ETL pour la préparation des données."""

import pandas as pd
import numpy as np
from datetime import datetime
from pathlib import Path
import logging
from typing import Tuple

from src.config import RAW_DATA_PATH, PROCESSED_DATA_PATH

# Configuration du logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s"
)
logger = logging.getLogger(__name__)


def load_raw_data(file_path: Path) -> pd.DataFrame:
    """Charge les données brutes depuis un fichier CSV."""
    logger.info(f"Chargement des données depuis {file_path}")
    try:
        df = pd.read_csv(file_path)
        logger.info(f"Données chargées: {len(df)} lignes, {len(df.columns)} colonnes")
        logger.info(f"Colonnes: {list(df.columns)}")
        return df
    except FileNotFoundError:
        logger.error(f"Fichier non trouvé: {file_path}")
        raise
    except Exception as e:
        logger.error(f"Erreur lors du chargement: {str(e)}")
        raise


def add_synthetic_dates(df: pd.DataFrame) -> pd.DataFrame:
    """Ajoute des dates synthétiques aux données."""
    logger.info("Ajout de dates synthétiques")
    start_date = datetime(2024, 1, 1)
    end_date = datetime(2024, 1, 30)
    date_range = pd.date_range(start=start_date, end=end_date, freq='D')
    n_dates = len(date_range)
    n_rows = len(df)
    dates = np.tile(date_range, n_rows // n_dates + 1)[:n_rows]
    df = df.copy()
    df['order_date'] = pd.to_datetime(dates[:len(df)])
    logger.info(f"Dates ajoutées: de {df['order_date'].min()} à {df['order_date'].max()}")
    return df


def calculate_daily_features(df: pd.DataFrame) -> pd.DataFrame:
    """Calcule les indicateurs quotidiens."""
    logger.info("Calcul des features quotidiennes")
    
    # Déterminer la colonne prix
    price_column = next((col for col in df.columns if 'price' in col.lower() or 'purchase' in col.lower()), None)
    if price_column is None:
        df['Purchase Price'] = np.random.uniform(10, 500, len(df))
        price_column = 'Purchase Price'
        logger.warning(f"Colonne de prix non trouvée. Création synthétique: {price_column}")
    
    # Regrouper par jour
    df['order_date_only'] = df['order_date'].dt.date
    daily_features = df.groupby('order_date_only').agg(
        ca_total=(price_column, 'sum'),
        nb_commandes=(price_column, 'count')
    ).reset_index()
    daily_features['date'] = pd.to_datetime(daily_features['order_date_only'])
    daily_features = daily_features.drop(columns=['order_date_only'])
    
    logger.info(f"Features calculées: {len(daily_features)} jours")
    return daily_features


def create_labels(df: pd.DataFrame) -> pd.DataFrame:
    """Crée les labels (CA du jour suivant)."""
    logger.info("Création des labels")
    df = df.sort_values('date').reset_index(drop=True)
    df['label'] = df['ca_total'].shift(-1)
    df = df.dropna(subset=['label'])
    logger.info(f"Labels créés: {len(df)} jours avec labels")
    return df


def save_processed_data(df: pd.DataFrame, output_path: Path) -> None:
    """Sauvegarde les données traitées."""
    logger.info(f"Sauvegarde des données traitées dans {output_path}")
    df.to_parquet(output_path, index=False)
    logger.info("Données sauvegardées avec succès")


def run_pipeline() -> None:
    """Exécute le pipeline ETL complet."""
    logger.info("Début du pipeline ETL")
    try:
        df_raw = load_raw_data(RAW_DATA_PATH)
        df_with_dates = add_synthetic_dates(df_raw)
        df_features = calculate_daily_features(df_with_dates)
        df_final = create_labels(df_features)
        save_processed_data(df_final, PROCESSED_DATA_PATH)
        
        logger.info("=" * 50)
        logger.info("RÉSUMÉ DU PIPELINE ETL")
        logger.info("=" * 50)
        logger.info(f"Jours traités: {len(df_final)}")
        logger.info(f"Colonnes: {list(df_final.columns)}")
        logger.info(f"Période: {df_final['date'].min()} - {df_final['date'].max()}")
        logger.info(f"CA total moyen: {df_final['ca_total'].mean():.2f}")
        logger.info(f"Commandes moyennes/jour: {df_final['nb_commandes'].mean():.2f}")
        logger.info("=" * 50)
        
    except Exception as e:
        logger.error(f"Erreur dans le pipeline: {str(e)}")
        raise


if __name__ == "__main__":
    run_pipeline()
