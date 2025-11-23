"""
Testes automatizados para a API SentiSarc
"""

import pytest
from fastapi.testclient import TestClient
from app.main import app
import sys
import os

# Adiciona o diretório raiz ao path
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

client = TestClient(app)


# ==================== Fixtures ====================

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


# ==================== Testes de Health ====================

def test_root_endpoint():
    """Testa endpoint raiz."""
    response = client.get("/")
    assert response.status_code == 200
    assert "message" in response.json()
    assert "version" in response.json()


def test_health_check():
    """Testa health check."""
    response = client.get("/api/v1/health")
    assert response.status_code == 200
    data = response.json()
    assert "status" in data
    assert "models_loaded" in data
    assert data["status"] in ["healthy", "initializing"]


# ==================== Testes de Análise Completa ====================

def test_analyze_positive_text(sample_texts):
    """Testa análise de texto positivo."""
    response = client.post(
        "/api/v1/analyze",
        json={
            "text": sample_texts["positive"],
            "language": "pt",
            "detect_sarcasm": True,
            "return_all_scores": True
        }
    )
    
    assert response.status_code == 200
    data = response.json()
    
    # Verifica estrutura da resposta
    assert "sentiment" in data
    assert "sarcasm" in data
    assert "processing_time_ms" in data
    assert "timestamp" in data
    
    # Verifica sentimento
    assert data["sentiment"]["label"] in ["positivo", "neutro", "negativo"]
    assert 0 <= data["sentiment"]["confidence"] <= 1
    assert "scores" in data["sentiment"]
    
    # Verifica sarcasmo
    assert "is_sarcastic" in data["sarcasm"]
    assert isinstance(data["sarcasm"]["is_sarcastic"], bool)
    assert 0 <= data["sarcasm"]["confidence"] <= 1


def test_analyze_sarcastic_text(sample_texts):
    """Testa detecção de sarcasmo."""
    response = client.post(
        "/api/v1/analyze",
        json={
            "text": sample_texts["sarcastic"],
            "language": "pt",
            "detect_sarcasm": True
        }
    )
    
    assert response.status_code == 200
    data = response.json()
    
    # Deve detectar sarcasmo
    # Nota: não podemos garantir 100% mas testamos a estrutura
    assert "sarcasm" in data
    assert "indicators" in data["sarcasm"]
    assert isinstance(data["sarcasm"]["indicators"], list)


def test_analyze_without_sarcasm(sample_texts):
    """Testa análise sem detecção de sarcasmo."""
    response = client.post(
        "/api/v1/analyze",
        json={
            "text": sample_texts["positive"],
            "language": "pt",
            "detect_sarcasm": False
        }
    )
    
    assert response.status_code == 200
    data = response.json()
    assert data["sarcasm"] is None


# ==================== Testes de Validação ====================

def test_empty_text():
    """Testa texto vazio."""
    response = client.post(
        "/api/v1/analyze",
        json={
            "text": "",
            "language": "pt"
        }
    )
    assert response.status_code == 422  # Validation error


def test_text_too_long():
    """Testa texto muito longo."""
    long_text = "a" * 10000
    response = client.post(
        "/api/v1/analyze",
        json={
            "text": long_text,
            "language": "pt"
        }
    )
    assert response.status_code == 422


def test_invalid_language():
    """Testa idioma inválido."""
    response = client.post(
        "/api/v1/analyze",
        json={
            "text": "Test text",
            "language": "invalid"
        }
    )
    assert response.status_code == 422


# ==================== Testes de Endpoints Específicos ====================

def test_sentiment_only_endpoint(sample_texts):
    """Testa endpoint de apenas sentimento."""
    response = client.post(
        "/api/v1/sentiment",
        json={
            "text": sample_texts["positive"],
            "language": "pt"
        }
    )
    
    assert response.status_code == 200
    data = response.json()
    assert "label" in data
    assert "confidence" in data
    assert "processing_time_ms" in data


def test_sarcasm_only_endpoint(sample_texts):
    """Testa endpoint de apenas sarcasmo."""
    response = client.post(
        "/api/v1/sarcasm",
        json={
            "text": sample_texts["sarcastic"],
            "language": "pt"
        }
    )
    
    assert response.status_code == 200
    data = response.json()
    assert "is_sarcastic" in data
    assert "confidence" in data
    assert "indicators" in data


# ==================== Testes de Batch ====================

def test_batch_analysis(sample_texts):
    """Testa análise em batch."""
    response = client.post(
        "/api/v1/analyze/batch",
        json={
            "texts": [
                sample_texts["positive"],
                sample_texts["negative"],
                sample_texts["neutral"]
            ],
            "language": "pt",
            "detect_sarcasm": True
        }
    )
    
    assert response.status_code == 200
    data = response.json()
    
    assert "results" in data
    assert "total_processed" in data
    assert len(data["results"]) == 3
    
    # Verifica cada resultado
    for result in data["results"]:
        assert "sentiment" in result
        assert "sarcasm" in result


def test_batch_too_many_texts():
    """Testa batch com muitos textos."""
    texts = ["texto"] * 101  # Máximo é 100
    response = client.post(
        "/api/v1/analyze/batch",
        json={
            "texts": texts,
            "language": "pt"
        }
    )
    assert response.status_code == 422


# ==================== Testes Multi-idioma ====================

@pytest.mark.parametrize("language,text", [
    ("pt", "Este produto é excelente!"),
    ("en", "This product is excellent!"),
    ("es", "Este producto es excelente!"),
])
def test_multilingual_support(language, text):
    """Testa suporte a múltiplos idiomas."""
    response = client.post(
        "/api/v1/analyze",
        json={
            "text": text,
            "language": language
        }
    )
    
    assert response.status_code == 200
    data = response.json()
    assert data["sentiment"]["language"] == language


# ==================== Testes de Informações ====================

def test_model_info_endpoint():
    """Testa endpoint de informações dos modelos."""
    response = client.get("/api/v1/models/info")
    assert response.status_code == 200
    data = response.json()
    
    assert "sentiment_model" in data
    assert "sarcasm_model" in data
    
    # Verifica informações do modelo de sentimento
    assert "model_name" in data["sentiment_model"]
    assert "device" in data["sentiment_model"]
    assert "supported_languages" in data["sentiment_model"]


# ==================== Testes de Performance ====================

def test_response_time(sample_texts):
    """Testa tempo de resposta."""
    response = client.post(
        "/api/v1/analyze",
        json={
            "text": sample_texts["positive"],
            "language": "pt"
        }
    )
    
    assert response.status_code == 200
    data = response.json()
    
    # Verifica que o tempo de processamento foi registrado
    assert "processing_time_ms" in data
    assert data["processing_time_ms"] > 0
    
    # Idealmente deve ser rápido (menos de 2 segundos)
    # Mas pode variar dependendo do hardware
    assert data["processing_time_ms"] < 5000, "Resposta muito lenta"


# ==================== Testes de Casos Especiais ====================

def test_text_with_emojis():
    """Testa texto com emojis."""
    response = client.post(
        "/api/v1/analyze",
        json={
            "text": "Adorei! 😍🎉",
            "language": "pt"
        }
    )
    assert response.status_code == 200


def test_text_with_special_characters():
    """Testa texto com caracteres especiais."""
    response = client.post(
        "/api/v1/analyze",
        json={
            "text": "Produto @#$% muito caro!!!",
            "language": "pt"
        }
    )
    assert response.status_code == 200


def test_text_with_urls():
    """Testa texto com URLs."""
    response = client.post(
        "/api/v1/analyze",
        json={
            "text": "Confira em https://example.com esse produto incrível!",
            "language": "pt"
        }
    )
    assert response.status_code == 200


# ==================== Testes de Documentação ====================

def test_openapi_schema():
    """Testa se o schema OpenAPI está disponível."""
    response = client.get("/openapi.json")
    assert response.status_code == 200
    schema = response.json()
    assert "openapi" in schema
    assert "info" in schema
    assert "paths" in schema


def test_docs_page():
    """Testa se a página de documentação está acessível."""
    response = client.get("/docs")
    assert response.status_code == 200


# ==================== Executar Testes ====================

if __name__ == "__main__":
    pytest.main([__file__, "-v", "--tb=short"])