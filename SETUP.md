# 🔧 Guia de Configuração Completo - SentiSarc

Este guia fornece instruções detalhadas para configurar o projeto SentiSarc do zero.

## 📋 Índice

1. [Pré-requisitos](#pré-requisitos)
2. [Instalação Local](#instalação-local)
3. [Configuração com Docker](#configuração-com-docker)
4. [Variáveis de Ambiente](#variáveis-de-ambiente)
5. [Treinamento de Modelos](#treinamento-de-modelos)
6. [Deploy em Produção](#deploy-em-produção)
7. [Troubleshooting](#troubleshooting)

---

## 🎯 Pré-requisitos

### Software Necessário

- **Python 3.9+** ([Download](https://www.python.org/downloads/))
- **Git** ([Download](https://git-scm.com/downloads))
- **Docker** (opcional) ([Download](https://www.docker.com/get-started))
- **CUDA** (opcional, para GPU) ([Download](https://developer.nvidia.com/cuda-downloads))

### Hardware Recomendado

- **CPU**: 4+ cores
- **RAM**: 8GB mínimo, 16GB recomendado
- **Disco**: 5GB de espaço livre
- **GPU**: Opcional, mas recomendado para treino (NVIDIA com CUDA)

---

## 💻 Instalação Local

### Passo 1: Clone o Repositório

```bash
git clone https://github.com/SilasGuilherme/sentisarc.git
cd sentisarc
```

### Passo 2: Crie um Ambiente Virtual

**Linux/Mac:**
```bash
python3 -m venv venv
source venv/bin/activate
```

**Windows:**
```bash
python -m venv venv
venv\Scripts\activate
```

### Passo 3: Instale as Dependências

```bash
# Upgrade pip
pip install --upgrade pip

# Instale dependências
pip install -r requirements.txt
```

**Nota:** A instalação pode levar alguns minutos para baixar todas as dependências.

### Passo 4: Baixe os Modelos

Execute o script para baixar os modelos pré-treinados:

```bash
python scripts/download_models.py
```

Ou baixe manualmente via Python:

```python
from transformers import AutoTokenizer, AutoModelForSequenceClassification, AutoModel

# Modelo de sentimentos
AutoTokenizer.from_pretrained(
    'cardiffnlp/twitter-xlm-roberta-base-sentiment',
    cache_dir='./models/cache'
)
AutoModelForSequenceClassification.from_pretrained(
    'cardiffnlp/twitter-xlm-roberta-base-sentiment',
    cache_dir='./models/cache'
)

# Modelo para sarcasmo
AutoTokenizer.from_pretrained('xlm-roberta-base', cache_dir='./models/cache')
AutoModel.from_pretrained('xlm-roberta-base', cache_dir='./models/cache')
```

### Passo 5: Configure as Variáveis de Ambiente

Crie um arquivo `.env` na raiz do projeto:

```bash
cp .env.example .env
```

Edite o arquivo `.env`:

```env
# Ambiente
ENVIRONMENT=development

# Logging
LOG_LEVEL=INFO
LOG_FILE=logs/sentisarc.log

# Modelos
MODEL_CACHE_DIR=./models/cache
SENTIMENT_MODEL=cardiffnlp/twitter-xlm-roberta-base-sentiment
SARCASM_MODEL=xlm-roberta-base

# API
API_HOST=0.0.0.0
API_PORT=8000
API_WORKERS=4

# Rate limiting (opcional)
RATE_LIMIT_ENABLED=false
RATE_LIMIT_PER_MINUTE=60
```

### Passo 6: Execute os Testes

```bash
# Teste básico
pytest tests/ -v

# Com coverage
pytest tests/ --cov=src --cov=app --cov-report=html

# Abra o relatório de coverage
# Linux/Mac: open htmlcov/index.html
# Windows: start htmlcov/index.html
```

### Passo 7: Inicie a API

```bash
# Modo desenvolvimento (com reload)
uvicorn app.main:app --reload --host 0.0.0.0 --port 8000

# Modo produção
uvicorn app.main:app --host 0.0.0.0 --port 8000 --workers 4
```

Acesse:
- **API**: http://localhost:8000
- **Documentação**: http://localhost:8000/docs
- **ReDoc**: http://localhost:8000/redoc

---

## 🐳 Configuração com Docker

### Método Rápido: Docker Compose

```bash
# Build e run
docker-compose up --build

# Em background
docker-compose up -d --build

# Verificar logs
docker-compose logs -f

# Parar containers
docker-compose down
```

A API estará disponível em http://localhost:8000

### Método Manual: Docker

```bash
# Build da imagem
docker build -t sentisarc:latest .

# Run container
docker run -d \
  --name sentisarc-api \
  -p 8000:8000 \
  -v $(pwd)/logs:/app/logs \
  sentisarc:latest

# Verificar logs
docker logs -f sentisarc-api

# Parar container
docker stop sentisarc-api
```

### Docker com GPU (NVIDIA)

```bash
# Build com suporte a GPU
docker build -f Dockerfile.gpu -t sentisarc:gpu .

# Run com GPU
docker run --gpus all \
  -p 8000:8000 \
  sentisarc:gpu
```

---

## 🔐 Variáveis de Ambiente

### Arquivo .env Completo

```env
# ==================== Ambiente ====================
ENVIRONMENT=development  # development, production, testing

# ==================== Logging ====================
LOG_LEVEL=INFO  # DEBUG, INFO, WARNING, ERROR, CRITICAL
LOG_FILE=logs/sentisarc.log
LOG_FORMAT=json  # json, text

# ==================== Modelos ====================
MODEL_CACHE_DIR=./models/cache
SENTIMENT_MODEL=cardiffnlp/twitter-xlm-roberta-base-sentiment
SARCASM_MODEL=xlm-roberta-base
USE_GPU=false  # true se GPU disponível

# ==================== API ====================
API_HOST=0.0.0.0
API_PORT=8000
API_WORKERS=4
API_TIMEOUT=60
MAX_REQUEST_SIZE=10485760  # 10MB

# ==================== Rate Limiting ====================
RATE_LIMIT_ENABLED=true
RATE_LIMIT_PER_MINUTE=60
RATE_LIMIT_BURST=10

# ==================== CORS ====================
CORS_ORIGINS=["*"]
CORS_ALLOW_CREDENTIALS=true

# ==================== Monitoramento ====================
ENABLE_METRICS=true
METRICS_PORT=9090

# ==================== Cache ====================
CACHE_ENABLED=true
CACHE_TTL=3600  # 1 hora
REDIS_URL=redis://localhost:6379  # Opcional

# ==================== Sentry (opcional) ====================
SENTRY_DSN=
SENTRY_ENVIRONMENT=development
```

---

## 🎓 Treinamento de Modelos

### Preparação dos Dados

```bash
# Baixe datasets
python scripts/download_datasets.py

# Pré-processe dados
python scripts/preprocess_data.py \
  --input data/raw \
  --output data/processed \
  --config configs/preprocessing.yaml
```

### Treinamento

```bash
# Treine modelo de sentimentos
python scripts/train_sentiment.py \
  --config configs/training_sentiment.yaml \
  --data data/processed/sentiment \
  --output models/sentiment_custom

# Treine modelo de sarcasmo
python scripts/train_sarcasm.py \
  --config configs/training_sarcasm.yaml \
  --data data/processed/sarcasm \
  --output models/sarcasm_custom
```

### Avaliação

```bash
# Avalie modelos
python scripts/evaluate.py \
  --model models/sentiment_custom \
  --test-data data/processed/test \
  --output results/evaluation.json
```

---

## 🚀 Deploy em Produção

### Heroku

```bash
# Login
heroku login

# Crie app
heroku create sentisarc-api

# Configure variáveis
heroku config:set ENVIRONMENT=production
heroku config:set LOG_LEVEL=WARNING

# Deploy
git push heroku main

# Escale workers
heroku ps:scale web=2

# Logs
heroku logs --tail
```

### Google Cloud Run

```bash
# Configure projeto
gcloud config set project YOUR_PROJECT_ID

# Build imagem
gcloud builds submit --tag gcr.io/YOUR_PROJECT_ID/sentisarc

# Deploy
gcloud run deploy sentisarc \
  --image gcr.io/YOUR_PROJECT_ID/sentisarc \
  --platform managed \
  --region us-central1 \
  --allow-unauthenticated \
  --memory 2Gi \
  --cpu 2
```

### AWS EC2

```bash
# SSH para instância
ssh -i key.pem ubuntu@YOUR_EC2_IP

# Clone e configure
git clone https://github.com/SilasGuilherme/sentisarc.git
cd sentisarc

# Docker compose
docker-compose up -d

# Configure nginx reverse proxy
sudo cp nginx.conf /etc/nginx/sites-available/sentisarc
sudo ln -s /etc/nginx/sites-available/sentisarc /etc/nginx/sites-enabled/
sudo systemctl restart nginx
```

### DigitalOcean App Platform

```bash
# Configure via doctl CLI
doctl apps create --spec .do/app.yaml

# Ou use a interface web:
# 1. Connect GitHub repo
# 2. Configure build: Dockerfile
# 3. Configure environment variables
# 4. Deploy
```

---

## 🔍 Troubleshooting

### Problema: Modelos não carregam

**Sintoma:**
```
ERROR: Error loading model: ...
```

**Solução:**
```bash
# Limpe cache
rm -rf models/cache

# Baixe novamente
python scripts/download_models.py

# Ou manualmente
python -c "from transformers import AutoModel; AutoModel.from_pretrained('xlm-roberta-base', cache_dir='./models/cache')"
```

### Problema: Out of Memory

**Sintoma:**
```
CUDA out of memory
```

**Solução:**
```python
# Em src/models/sentiment_analyzer.py, force CPU:
self.device = "cpu"

# Ou reduza batch size
batch_size = 8  # ao invés de 32
```

### Problema: Porta já em uso

**Sintoma:**
```
ERROR: [Errno 48] Address already in use
```

**Solução:**
```bash
# Encontre processo
lsof -i :8000

# Mate processo
kill -9 PID

# Ou use outra porta
uvicorn app.main:app --port 8001
```

### Problema: Testes falhando

**Sintoma:**
```
FAILED tests/test_api.py::test_analyze_positive_text
```

**Solução:**
```bash
# Verifique se modelos estão baixados
ls -la models/cache

# Reinstale dependências
pip install -r requirements.txt --force-reinstall

# Execute teste específico com verbose
pytest tests/test_api.py::test_analyze_positive_text -vv
```

### Problema: Docker build muito lento

**Solução:**
```bash
# Use build cache
docker-compose build --parallel

# Ou pré-baixe modelos
docker build --build-arg DOWNLOAD_MODELS=false .
```

---

## 📞 Suporte

Se você encontrar problemas não cobertos neste guia:

1. Verifique as [Issues no GitHub](https://github.com/SilasGuilherme/sentisarc/issues)
2. Abra uma nova issue com:
   - Descrição do problema
   - Logs de erro
   - Versão do Python e SO
   - Passos para reproduzir
3. Entre em contato: [silasguilherme.projetos@gmail.com](mailto:silasguilherme.projetos@gmail.com)

---

## 🎉 Próximos Passos

Após configurar o projeto:

1. Leia a [Documentação da API](http://localhost:8000/docs)
2. Explore os [notebooks de exemplo](notebooks/)
3. Contribua com o projeto! Veja [CONTRIBUTING.md](CONTRIBUTING.md)
4. Compartilhe feedback e sugestões

**Bom desenvolvimento! 🚀**