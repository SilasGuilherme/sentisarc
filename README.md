# 🎭 SentiSarc - Análise de Sentimentos com Detecção de Sarcasmo

[![Python 3.9+](https://img.shields.io/badge/python-3.9+-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.104+-green.svg)](https://fastapi.tiangolo.com/)

Sistema avançado de NLP para análise de sentimentos em múltiplos idiomas (Português, Inglês, Espanhol) com capacidade de detectar sarcasmo e ironia no texto.

## 🚀 Características Principais

- **Análise Multi-Idioma**: Suporta PT-BR, EN e ES
- **Detecção de Sarcasmo**: Algoritmo baseado em contexto semântico
- **API REST**: Pronta para produção com FastAPI
- **Docker Ready**: Deploy simplificado com Docker/Docker Compose
- **Pipeline de Treinamento**: Reproduzível e documentado
- **Testes Automatizados**: Coverage > 80%

## 🏗️ Arquitetura

```
sentisarc/
├── app/                      # API FastAPI
│   ├── main.py              # Entrypoint da API
│   ├── models.py            # Modelos Pydantic
│   └── routes/              # Endpoints
├── src/
│   ├── models/              # Modelos de ML
│   │   ├── sentiment_analyzer.py
│   │   └── sarcasm_detector.py
│   ├── preprocessing/       # Limpeza e tokenização
│   ├── feature_extraction/  # Embeddings e features
│   └── utils/               # Funções auxiliares
├── notebooks/               # Jupyter notebooks para experimentação
├── tests/                   # Testes unitários e integração
├── data/                    # Datasets (não versionado)
├── models/                  # Modelos treinados (não versionado)
├── configs/                 # Arquivos de configuração
└── scripts/                 # Scripts de treino e deploy
```

## 📋 Pré-requisitos

- Python 3.9+
- pip ou poetry
- Docker (opcional)
- Git

## 🔧 Instalação

### Método 1: Ambiente Virtual (Recomendado)

```bash
# Clone o repositório
git clone https://github.com/SilasGuilherme/sentisarc.git
cd sentisarc

# Crie ambiente virtual
python -m venv venv
source venv/bin/activate  # Linux/Mac
# ou
venv\Scripts\activate     # Windows

# Instale dependências
pip install -r requirements.txt

# Baixe os modelos necessários
python scripts/download_models.py
```

### Método 2: Docker

```bash
# Clone e entre no diretório
git clone https://github.com/SilasGuilherme/sentisarc.git
cd sentisarc

# Build e run
docker-compose up --build
```

## 🎯 Quick Start

### Uso Básico (Python)

```python
from src.models.sentiment_analyzer import SentimentAnalyzer
from src.models.sarcasm_detector import SarcasmDetector

# Inicialize os modelos
sentiment = SentimentAnalyzer()
sarcasm = SarcasmDetector()

# Analise um texto
texto = "Adorei esperar 3 horas no trânsito, melhor parte do dia!"

resultado_sentimento = sentiment.analyze(texto, lang='pt')
resultado_sarcasmo = sarcasm.detect(texto, lang='pt')

print(f"Sentimento: {resultado_sentimento['label']}")
print(f"Confiança: {resultado_sentimento['confidence']:.2f}")
print(f"Sarcasmo detectado: {resultado_sarcasmo['is_sarcastic']}")
```

### API REST

```bash
# Inicie o servidor
uvicorn app.main:app --reload --host 0.0.0.0 --port 8000
```

**Exemplo de requisição:**

```bash
curl -X POST "http://localhost:8000/api/v1/analyze" \
  -H "Content-Type: application/json" \
  -d '{
    "text": "Que dia maravilhoso, só choveu durante meu casamento!",
    "language": "pt",
    "detect_sarcasm": true
  }'
```

**Resposta:**

```json
{
  "sentiment": {
    "label": "negativo",
    "confidence": 0.87,
    "scores": {
      "positivo": 0.08,
      "neutro": 0.05,
      "negativo": 0.87
    }
  },
  "sarcasm": {
    "is_sarcastic": true,
    "confidence": 0.92,
    "indicators": ["contraste semântico", "palavras positivas + contexto negativo"]
  },
  "language": "pt",
  "processing_time_ms": 145
}
```

## 🧪 Testes

```bash
# Execute todos os testes
pytest

# Com coverage
pytest --cov=src --cov=app --cov-report=html

# Testes específicos
pytest tests/test_sentiment.py -v
```

## 🎓 Treinamento

### Dataset

O projeto utiliza datasets públicos:
- **Sentimentos**: Twitter Sentiment (Kaggle)
- **Sarcasmo**: News Headlines Dataset for Sarcasm Detection
- **PT-BR**: TweetSentBR, B2W Reviews

```bash
# Baixe os datasets
python scripts/download_datasets.py

# Pré-processe os dados
python scripts/preprocess_data.py --config configs/preprocessing.yaml

# Treine o modelo
python scripts/train.py --config configs/training.yaml
```

### Configuração de Treinamento

```yaml
# configs/training.yaml
model:
  architecture: "transformer"
  base_model: "xlm-roberta-base"  # Multi-idioma
  max_length: 256
  
training:
  epochs: 10
  batch_size: 32
  learning_rate: 2e-5
  weight_decay: 0.01
  
sarcasm_detection:
  use_contrastive_learning: true
  temperature: 0.07
  negative_samples: 5
```

## 📊 Performance

| Métrica | Sentimentos | Sarcasmo |
|---------|-------------|----------|
| Accuracy | 89.3% | 84.7% |
| F1-Score | 0.88 | 0.83 |
| Precision | 0.90 | 0.85 |
| Recall | 0.87 | 0.81 |

## 🔬 Metodologia Inovadora

### Detecção de Sarcasmo

Nossa abordagem combina:

1. **Análise de Contraste Semântico**: Detecta palavras positivas em contextos negativos
2. **Embeddings Contextuais**: Utiliza XLM-RoBERTa para capturar nuances
3. **Padrões Linguísticos**: Identifica marcadores como "super", "adorei", emojis
4. **Pontuação e Ênfase**: Analisa uso de pontuação exagerada (!!!, ???)

```python
# Exemplo de feature extraction
def extract_sarcasm_features(text, embeddings):
    features = {
        'sentiment_contrast': calculate_contrast_score(text),
        'intensifiers': count_intensifiers(text),
        'punctuation_pattern': analyze_punctuation(text),
        'emoji_sentiment_mismatch': check_emoji_mismatch(text),
        'semantic_incongruence': measure_incongruence(embeddings)
    }
    return features
```

## 🚀 Deploy em Produção

### Heroku

```bash
heroku create sentisarc-api
heroku config:set MODEL_PATH=models/production/
git push heroku main
```

### Docker + Cloud Run (GCP)

```bash
# Build
docker build -t sentisarc:latest .

# Tag
docker tag sentisarc gcr.io/[PROJECT-ID]/sentisarc

# Push
docker push gcr.io/[PROJECT-ID]/sentisarc

# Deploy
gcloud run deploy sentisarc \
  --image gcr.io/[PROJECT-ID]/sentisarc \
  --platform managed \
  --region us-central1 \
  --allow-unauthenticated
```

## 📚 Documentação da API

Acesse `http://localhost:8000/docs` para documentação interativa (Swagger UI).

Endpoints principais:

- `POST /api/v1/analyze` - Análise completa
- `POST /api/v1/sentiment` - Apenas sentimento
- `POST /api/v1/sarcasm` - Apenas sarcasmo
- `GET /api/v1/health` - Health check
- `GET /api/v1/models/info` - Informações dos modelos

## 🤝 Contribuindo

1. Fork o projeto
2. Crie uma branch (`git checkout -b feature/MinhaFeature`)
3. Commit suas mudanças (`git commit -m 'Adiciona MinhaFeature'`)
4. Push para a branch (`git push origin feature/MinhaFeature`)
5. Abra um Pull Request

## 📝 Licença

Este projeto está sob a licença MIT. Veja [LICENSE](LICENSE) para mais detalhes.

## 👥 Autores

- Silas Guilherme - [@SilasGuilherme](https://github.com/SilasGuilherme)

## 🙏 Agradecimentos

- Hugging Face pela biblioteca Transformers
- FastAPI pela excelente framework
- Comunidade Python de NLP

## 📧 Contato

Para questões e suporte: [silasguilherme.projetos@gmail.com](mailto:silasguilherme.projetos@gmail.com)

---

**⭐ Se este projeto foi útil, deixe uma estrela no GitHub!**