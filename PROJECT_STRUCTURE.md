# 📂 Estrutura Completa do Projeto SentiSarc

## 🗂️ Árvore de Diretórios

```
sentisarc/
│
├── .github/                          # Configurações do GitHub
│   └── workflows/
│       └── ci.yml                    # Pipeline CI/CD
│
├── app/                              # Aplicação FastAPI
│   ├── __init__.py
│   └── main.py                       # API principal
│
├── src/                              # Código fonte
│   ├── __init__.py
│   ├── models/                       # Modelos de ML
│   │   ├── __init__.py
│   │   ├── sentiment_analyzer.py    # Análise de sentimentos
│   │   └── sarcasm_detector.py      # Detecção de sarcasmo
│   │
│   ├── preprocessing/                # Pré-processamento
│   │   ├── __init__.py
│   │   ├── text_cleaner.py          # Limpeza de texto
│   │   └── tokenizer.py             # Tokenização customizada
│   │
│   ├── feature_extraction/           # Extração de features
│   │   ├── __init__.py
│   │   ├── embeddings.py            # Geração de embeddings
│   │   └── linguistic_features.py   # Features linguísticas
│   │
│   └── utils/                        # Utilitários
│       ├── __init__.py
│       ├── logger.py                # Configuração de logs
│       └── metrics.py               # Métricas de avaliação
│
├── tests/                            # Testes automatizados
│   ├── __init__.py
│   ├── test_api.py                  # Testes da API
│   ├── test_sentiment.py            # Testes de sentimento
│   ├── test_sarcasm.py              # Testes de sarcasmo
│   └── conftest.py                  # Configurações pytest
│
├── notebooks/                        # Jupyter notebooks
│   ├── 01_exploratory_analysis.ipynb
│   ├── 02_model_training.ipynb
│   ├── 03_evaluation.ipynb
│   └── 04_examples.ipynb
│
├── scripts/                          # Scripts utilitários
│   ├── download_models.py           # Download de modelos
│   ├── download_datasets.py         # Download de datasets
│   ├── preprocess_data.py           # Pré-processamento
│   ├── train_sentiment.py           # Treino sentimento
│   ├── train_sarcasm.py             # Treino sarcasmo
│   ├── evaluate.py                  # Avaliação de modelos
│   └── deploy.py                    # Script de deploy
│
├── configs/                          # Arquivos de configuração
│   ├── preprocessing.yaml           # Config pré-processamento
│   ├── training_sentiment.yaml      # Config treino sentimento
│   ├── training_sarcasm.yaml        # Config treino sarcasmo
│   └── production.yaml              # Config produção
│
├── data/                            # Dados (não versionado)
│   ├── raw/                         # Dados brutos
│   ├── processed/                   # Dados processados
│   ├── train/                       # Dados de treino
│   ├── validation/                  # Dados de validação
│   └── test/                        # Dados de teste
│
├── models/                          # Modelos (não versionado)
│   ├── cache/                       # Cache de modelos HuggingFace
│   ├── sentiment_custom/            # Modelo custom de sentimento
│   ├── sarcasm_custom/              # Modelo custom de sarcasmo
│   └── production/                  # Modelos em produção
│
├── logs/                            # Logs (não versionado)
│   ├── app.log
│   ├── training.log
│   └── errors.log
│
├── examples/                        # Exemplos de uso
│   ├── usage_examples.py           # Exemplos Python
│   ├── api_examples.sh             # Exemplos curl
│   └── integration_example.py      # Exemplo de integração
│
├── docs/                           # Documentação adicional
│   ├── API.md                      # Documentação da API
│   ├── MODELS.md                   # Documentação dos modelos
│   ├── TRAINING.md                 # Guia de treinamento
│   └── DEPLOYMENT.md               # Guia de deploy
│
├── docker/                         # Arquivos Docker extras
│   ├── Dockerfile.gpu              # Dockerfile com GPU
│   └── nginx.conf                  # Configuração nginx
│
├── .env.example                    # Exemplo de variáveis de ambiente
├── .gitignore                      # Arquivos ignorados pelo git
├── .dockerignore                   # Arquivos ignorados pelo Docker
├── .pre-commit-config.yaml         # Config pre-commit hooks
├── Dockerfile                      # Dockerfile principal
├── docker-compose.yml              # Docker Compose
├── requirements.txt                # Dependências Python
├── requirements-dev.txt            # Dependências de desenvolvimento
├── setup.py                        # Setup do pacote
├── pyproject.toml                  # Configuração Poetry/Black/etc
├── pytest.ini                      # Configuração pytest
├── README.md                       # Documentação principal
├── SETUP.md                        # Guia de setup
├── PROJECT_STRUCTURE.md            # Este arquivo
├── CONTRIBUTING.md                 # Guia de contribuição
├── LICENSE                         # Licença MIT
└── CHANGELOG.md                    # Histórico de mudanças
```

## 📝 Descrição dos Componentes Principais

### 🎯 Core (Núcleo)

| Arquivo | Descrição |
|---------|-----------|
| `src/models/sentiment_analyzer.py` | Análise de sentimentos usando XLM-RoBERTa |
| `src/models/sarcasm_detector.py` | Detecção de sarcasmo com múltiplas estratégias |
| `app/main.py` | API REST com FastAPI |

### 🧪 Testes

| Arquivo | Descrição |
|---------|-----------|
| `tests/test_api.py` | Testes da API (endpoints, validação) |
| `tests/test_sentiment.py` | Testes do analisador de sentimentos |
| `tests/test_sarcasm.py` | Testes do detector de sarcasmo |

### 🛠️ Scripts

| Script | Função |
|--------|--------|
| `download_models.py` | Baixa modelos do HuggingFace Hub |
| `download_datasets.py` | Baixa datasets para treino |
| `preprocess_data.py` | Pré-processa dados brutos |
| `train_sentiment.py` | Treina modelo de sentimentos |
| `train_sarcasm.py` | Treina modelo de sarcasmo |
| `evaluate.py` | Avalia performance dos modelos |

### 📊 Configurações

| Arquivo | Propósito |
|---------|-----------|
| `configs/preprocessing.yaml` | Parâmetros de pré-processamento |
| `configs/training_*.yaml` | Hiperparâmetros de treino |
| `configs/production.yaml` | Configurações de produção |

## 🚀 Criando os Arquivos

### Passo 1: Estrutura Básica

```bash
# Crie o projeto
mkdir sentisarc
cd sentisarc

# Crie diretórios principais
mkdir -p .github/workflows
mkdir -p app
mkdir -p src/{models,preprocessing,feature_extraction,utils}
mkdir -p tests
mkdir -p notebooks
mkdir -p scripts
mkdir -p configs
mkdir -p data/{raw,processed,train,validation,test}
mkdir -p models/{cache,sentiment_custom,sarcasm_custom,production}
mkdir -p logs
mkdir -p examples
mkdir -p docs
mkdir -p docker
```

### Passo 2: Arquivos __init__.py

```bash
# Crie arquivos __init__.py NECESSÁRIOS
touch src/__init__.py
touch src/models/__init__.py
touch src/preprocessing/__init__.py
touch src/feature_extraction/__init__.py
touch src/utils/__init__.py

# OPCIONAL: conftest.py para pytest (recomendado)
touch tests/conftest.py

# OPCIONAL: __init__.py para app e tests (não necessário)
# touch app/__init__.py
# touch tests/__init__.py
```

### Passo 3: Arquivos de Configuração

```bash
# Crie arquivos de configuração
touch .env.example
touch .gitignore
touch .dockerignore
touch .pre-commit-config.yaml
touch pyproject.toml
touch pytest.ini
```

### Passo 4: Copie os Arquivos Criados

Copie os arquivos que foram gerados anteriormente:

1. `README.md`
2. `SETUP.md`
3. `requirements.txt`
4. `Dockerfile`
5. `docker-compose.yml`
6. `app/main.py`
7. `src/models/sentiment_analyzer.py`
8. `src/models/sarcasm_detector.py`
9. `tests/test_api.py`
10. `.github/workflows/ci.yml`
11. `scripts/download_models.py`
12. `examples/usage_examples.py`

## 📦 Arquivos para .gitignore

```gitignore
# Crie arquivo .gitignore com:

# Python
__pycache__/
*.py[cod]
*$py.class
*.so
.Python
build/
develop-eggs/
dist/
downloads/
eggs/
.eggs/
lib/
lib64/
parts/
sdist/
var/
wheels/
*.egg-info/
.installed.cfg
*.egg

# Virtual Environment
venv/
ENV/
env/

# IDE
.vscode/
.idea/
*.swp
*.swo
*~

# Jupyter
.ipynb_checkpoints

# Models e Data
models/cache/
models/sentiment_custom/
models/sarcasm_custom/
data/raw/
data/processed/
*.pth
*.pkl
*.h5

# Logs
logs/
*.log

# Environment
.env
.env.local

# OS
.DS_Store
Thumbs.db

# Coverage
htmlcov/
.coverage
.coverage.*
coverage.xml
*.cover

# pytest
.pytest_cache/

# mypy
.mypy_cache/
```

## 🔧 Próximos Passos

1. **Inicialize Git**:
```bash
git init
git add .
git commit -m "Initial commit"
```

2. **Crie repositório no GitHub** e faça push

3. **Configure ambiente virtual**:
```bash
python -m venv venv
source venv/bin/activate  # Linux/Mac
pip install -r requirements.txt
```

4. **Baixe modelos**:
```bash
python scripts/download_models.py
```

5. **Execute testes**:
```bash
pytest tests/
```

6. **Inicie API**:
```bash
uvicorn app.main:app --reload
```

## 📚 Recursos Adicionais

- **Documentação da API**: http://localhost:8000/docs
- **Notebooks**: Explore `notebooks/` para exemplos
- **Exemplos de código**: Veja `examples/`
- **Guias**: Consulte arquivos em `docs/`

---

**🎉 Projeto pronto para desenvolvimento!**