"""
Configurações compartilhadas para pytest
Fixtures globais disponíveis para todos os testes
"""

import pytest
import sys
from pathlib import Path

# Adiciona src ao path para importações
sys.path.insert(0, str(Path(__file__).parent.parent))


@pytest.fixture
def sample_texts():
    """Textos de exemplo para testes."""
    return {
        "positive": "Adorei este produto, é excelente!",
        "negative": "Péssimo atendimento, muito ruim.",
        "neutral": "O produto chegou no prazo.",
        "sarcastic": "Adorei esperar 3 horas no trânsito, melhor coisa do mundo!!!",
        "not_sarcastic": "O filme foi muito bom, recomendo!"
    }


@pytest.fixture
def api_client():
    """Cliente de teste para a API."""
    from fastapi.testclient import TestClient
    from app.main import app
    return TestClient(app)


@pytest.fixture(scope="session")
def sentiment_analyzer():
    """Instância compartilhada do analisador de sentimentos."""
    from src.models.sentiment_analyzer import SentimentAnalyzer
    return SentimentAnalyzer()


@pytest.fixture(scope="session")
def sarcasm_detector():
    """Instância compartilhada do detector de sarcasmo."""
    from src.models.sarcasm_detector import SarcasmDetector
    return SarcasmDetector()