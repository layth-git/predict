"""Configuration du logging structuré."""

import json
import logging
from datetime import datetime
from typing import Any, Dict

from src.config import LOG_LEVEL


class CustomJSONFormatter(logging.Formatter):
    """Formatter qui sérialise les logs au format JSON."""
    
    def format(self, record: logging.LogRecord) -> str:
        log_data: Dict[str, Any] = {
            "timestamp": datetime.utcnow().isoformat(),
            "level": record.levelname,
            "logger": record.name,
            "message": record.getMessage(),
            "module": record.module,
            "function": record.funcName,
            "line": record.lineno,
        }
        
        # Ajouter les extra fields s'ils existent
        if hasattr(record, 'extra'):
            log_data.update(record.extra)
        
        # Gérer les exceptions
        if record.exc_info:
            log_data["exception"] = self.formatException(record.exc_info)
        
        # Extraire les arguments supplémentaires
        extra_data = {}
        for key, value in record.__dict__.items():
            if key not in logging.LogRecord.__dict__ and not key.startswith('_'):
                extra_data[key] = value
        
        if extra_data:
            log_data["extra"] = extra_data
        
        return json.dumps(log_data, ensure_ascii=False)


def get_logger(name: str, level: str = None) -> logging.Logger:
    """Retourner un logger configuré avec sortie JSON sur stdout."""
    if level is None:
        level = LOG_LEVEL
    
    logger = logging.getLogger(name)
    
    # Éviter les doublons de handlers
    if logger.handlers:
        return logger
    
    logger.setLevel(getattr(logging, level.upper(), logging.INFO))
    
    # Handler pour stdout
    handler = logging.StreamHandler()
    handler.setFormatter(CustomJSONFormatter())
    
    logger.addHandler(handler)
    logger.propagate = False  # Éviter la double journalisation
    
    return logger


# Créer un logger par défaut
logger = get_logger(__name__)