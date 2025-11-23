"""
SentiSarc - Sistema de Análise de Sentimentos com Detecção de Sarcasmo
"""

__version__ = "1.0.0"
__author__ = "Seu Nome"
__email__ = "seu-email@exemplo.com"

# Exporta componentes principais para facilitar importação
from .models import SentimentAnalyzer, SarcasmDetector

__all__ = [
    "SentimentAnalyzer",
    "SarcasmDetector",
]
