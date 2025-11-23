# Multi-stage build para otimização
FROM python:3.9-slim as builder

# Variáveis de ambiente
ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

WORKDIR /app

# Instala dependências do sistema
RUN apt-get update && apt-get install -y \
    build-essential \
    git \
    && rm -rf /var/lib/apt/lists/*

# Copia requirements e instala dependências Python
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Stage final
FROM python:3.9-slim

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1

WORKDIR /app

# Copia dependências instaladas
COPY --from=builder /usr/local/lib/python3.9/site-packages /usr/local/lib/python3.9/site-packages
COPY --from=builder /usr/local/bin /usr/local/bin

# Copia código da aplicação
COPY . .

# Cria diretórios necessários
RUN mkdir -p models/cache data logs

# Baixa modelos necessários
RUN python -c "from transformers import AutoTokenizer, AutoModelForSequenceClassification, AutoModel; \
    AutoTokenizer.from_pretrained('cardiffnlp/twitter-xlm-roberta-base-sentiment', cache_dir='./models/cache'); \
    AutoModelForSequenceClassification.from_pretrained('cardiffnlp/twitter-xlm-roberta-base-sentiment', cache_dir='./models/cache'); \
    AutoTokenizer.from_pretrained('xlm-roberta-base', cache_dir='./models/cache'); \
    AutoModel.from_pretrained('xlm-roberta-base', cache_dir='./models/cache')"

# Expõe porta
EXPOSE 8000

# Healthcheck
HEALTHCHECK --interval=30s --timeout=10s --start-period=40s --retries=3 \
    CMD python -c "import requests; requests.get('http://localhost:8000/api/v1/health')"

# Comando de inicialização
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]