"""
Pipeline ETL : raw/ventes_ecommerce.csv → processed/features_daily.parquet
"""

import logging
from pathlib import Path

import pandas as pd

# ------------------------------------------------------------------
# Configuration
# ------------------------------------------------------------------
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

RAW_DATA = Path("data/raw/ventes_ecommerce.csv")
PROCESSED_DATA = Path("data/processed/features_daily.parquet")


# ------------------------------------------------------------------
def run_pipeline():
    if not RAW_DATA.exists():
        raise FileNotFoundError(f"❌ Fichier introuvable : {RAW_DATA}")

    logger.info("📥 Chargement données brutes")
    df = pd.read_csv(RAW_DATA)

    # Colonnes attendues dans le CSV brut
    REQUIRED_RAW_COLS = {
        "date",
        "montant_commande",
        "quantite"
    }

    missing = REQUIRED_RAW_COLS - set(df.columns)
    if missing:
        raise ValueError(f"❌ Colonnes manquantes dans le CSV brut : {missing}")

    # ------------------------------------------------------------------
    logger.info("🔧 Agrégation journalière")
    df["date"] = pd.to_datetime(df["date"])

    daily = (
        df.groupby(df["date"].dt.date)
        .agg(
            ca_total=("montant_commande", "sum"),
            nb_commandes=("montant_commande", "count"),
            nb_produits=("quantite", "sum"),
        )
        .reset_index(drop=True)
    )

    daily["panier_moyen"] = daily["ca_total"] / daily["nb_commandes"]

    # ------------------------------------------------------------------
    PROCESSED_DATA.parent.mkdir(parents=True, exist_ok=True)
    daily.to_parquet(PROCESSED_DATA, index=False)

    logger.info("✅ features_daily.parquet généré avec succès")
    logger.info(f"Colonnes finales : {list(daily.columns)}")


# ------------------------------------------------------------------
if __name__ == "__main__":
    run_pipeline()
