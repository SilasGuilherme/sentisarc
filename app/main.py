"""
FastAPI Application - SentiSarc API
API REST para análise de sentimentos e detecção de sarcasmo
"""

from fastapi import FastAPI, HTTPException, Depends
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field, validator
from typing import Optional, List
from datetime import datetime
import time
from loguru import logger
import sys

# Configuração de logging
logger.remove()
logger.add(
    sys.stdout,
    format="<green>{time:YYYY-MM-DD HH:mm:ss}</green> | <level>{level: <8}</level> | <cyan>{name}</cyan>:<cyan>{function}</cyan> - <level>{message}</level>",
    level="INFO"
)

# Importa os modelos (assumindo que estão no path)
try:
    from src.models.sentiment_analyzer import SentimentAnalyzer
    from src.models.sarcasm_detector import SarcasmDetector
except ImportError:
    logger.warning("Rodando sem src no path, ajustando imports...")
    import os
    import sys
    sys.path.append(os.path.dirname(os.path.dirname(__file__)))
    from src.models.sentiment_analyzer import SentimentAnalyzer
    from src.models.sarcasm_detector import SarcasmDetector


# ==================== Modelos Pydantic ====================

class AnalysisRequest(BaseModel):
    """Request model para análise completa."""
    text: str = Field(..., min_length=1, max_length=5000, description="Texto para análise")
    language: str = Field(default="pt", description="Código do idioma (pt, en, es)")
    detect_sarcasm: bool = Field(default=True, description="Ativar detecção de sarcasmo")
    return_all_scores: bool = Field(default=True, description="Retornar scores de todas as classes")
    
    @validator('language')
    def validate_language(cls, v):
        if v not in ['pt', 'en', 'es']:
            raise ValueError('Idioma deve ser: pt, en ou es')
        return v
    
    class Config:
        json_schema_extra = {
            "example": {
                "text": "Adorei esperar 3 horas no trânsito!",
                "language": "pt",
                "detect_sarcasm": True,
                "return_all_scores": True
            }
        }


class BatchAnalysisRequest(BaseModel):
    """Request model para análise em batch."""
    texts: List[str] = Field(..., min_items=1, max_items=100)
    language: str = Field(default="pt")
    detect_sarcasm: bool = Field(default=True)
    
    @validator('texts')
    def validate_texts(cls, v):
        if len(v) > 100:
            raise ValueError('Máximo de 100 textos por requisição')
        for text in v:
            if len(text) > 5000:
                raise ValueError('Cada texto deve ter no máximo 5000 caracteres')
        return v


class SentimentResponse(BaseModel):
    """Response model para sentimento."""
    label: str
    confidence: float
    scores: Optional[dict] = None
    language: str


class SarcasmResponse(BaseModel):
    """Response model para sarcasmo."""
    is_sarcastic: bool
    confidence: float
    indicators: List[str]
    features: dict
    language: str


class AnalysisResponse(BaseModel):
    """Response model completo."""
    sentiment: SentimentResponse
    sarcasm: Optional[SarcasmResponse] = None
    processing_time_ms: float
    timestamp: str


class HealthResponse(BaseModel):
    """Response model para health check."""
    status: str
    version: str
    models_loaded: bool
    timestamp: str


class ModelInfoResponse(BaseModel):
    """Response model para informações dos modelos."""
    sentiment_model: dict
    sarcasm_model: dict


# ==================== App Configuration ====================

app = FastAPI(
    title="SentiSarc API",
    description="API para análise de sentimentos e detecção de sarcasmo em múltiplos idiomas",
    version="1.0.0",
    docs_url="/docs",
    redoc_url="/redoc"
)

# CORS
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ==================== Gerenciamento de Estado ====================

class ModelManager:
    """Gerencia instâncias dos modelos (singleton)."""
    
    _instance = None
    _sentiment_analyzer = None
    _sarcasm_detector = None
    _initialized = False
    
    def __new__(cls):
        if cls._instance is None:
            cls._instance = super(ModelManager, cls).__new__(cls)
        return cls._instance
    
    def initialize(self):
        """Inicializa os modelos (chamado no startup)."""
        if not self._initialized:
            logger.info("Inicializando modelos...")
            try:
                self._sentiment_analyzer = SentimentAnalyzer()
                self._sarcasm_detector = SarcasmDetector()
                self._initialized = True
                logger.success("Modelos inicializados com sucesso!")
            except Exception as e:
                logger.error(f"Erro ao inicializar modelos: {e}")
                raise
    
    @property
    def sentiment_analyzer(self) -> SentimentAnalyzer:
        if not self._initialized:
            self.initialize()
        return self._sentiment_analyzer
    
    @property
    def sarcasm_detector(self) -> SarcasmDetector:
        if not self._initialized:
            self.initialize()
        return self._sarcasm_detector
    
    @property
    def is_ready(self) -> bool:
        return self._initialized


model_manager = ModelManager()


# ==================== Dependency Injection ====================

def get_sentiment_analyzer() -> SentimentAnalyzer:
    """Dependency para obter o analisador de sentimentos."""
    return model_manager.sentiment_analyzer


def get_sarcasm_detector() -> SarcasmDetector:
    """Dependency para obter o detector de sarcasmo."""
    return model_manager.sarcasm_detector


# ==================== Event Handlers ====================

@app.on_event("startup")
async def startup_event():
    """Evento executado no startup da aplicação."""
    logger.info("🚀 Iniciando SentiSarc API...")
    model_manager.initialize()
    logger.success("✅ API pronta para receber requisições!")


@app.on_event("shutdown")
async def shutdown_event():
    """Evento executado no shutdown da aplicação."""
    logger.info("Encerrando SentiSarc API...")


# ==================== Endpoints ====================

@app.get("/", tags=["Root"])
async def root():
    """Endpoint raiz."""
    return {
        "message": "SentiSarc API - Análise de Sentimentos com Detecção de Sarcasmo",
        "version": "1.0.0",
        "docs": "/docs",
        "health": "/api/v1/health"
    }


@app.get("/api/v1/health", response_model=HealthResponse, tags=["Health"])
async def health_check():
    """
    Health check endpoint.
    
    Verifica se a API está funcionando e se os modelos estão carregados.
    """
    return HealthResponse(
        status="healthy" if model_manager.is_ready else "initializing",
        version="1.0.0",
        models_loaded=model_manager.is_ready,
        timestamp=datetime.utcnow().isoformat()
    )


@app.post("/api/v1/analyze", response_model=AnalysisResponse, tags=["Analysis"])
async def analyze_text(
    request: AnalysisRequest,
    sentiment_analyzer: SentimentAnalyzer = Depends(get_sentiment_analyzer),
    sarcasm_detector: SarcasmDetector = Depends(get_sarcasm_detector)
):
    """
    Analisa sentimento e opcionalmente detecta sarcasmo em um texto.
    
    - **text**: Texto para análise (1-5000 caracteres)
    - **language**: Idioma do texto (pt, en, es)
    - **detect_sarcasm**: Se deve detectar sarcasmo
    - **return_all_scores**: Se deve retornar scores de todas as classes
    
    Retorna análise completa com sentimento, sarcasmo e tempo de processamento.
    """
    start_time = time.time()
    
    try:
        # Análise de sentimento
        sentiment_result = sentiment_analyzer.analyze(
            request.text,
            lang=request.language,
            return_all_scores=request.return_all_scores
        )
        
        # Análise de sarcasmo (se solicitado)
        sarcasm_result = None
        if request.detect_sarcasm:
            sarcasm_result = sarcasm_detector.detect(
                request.text,
                lang=request.language
            )
        
        # Calcula tempo de processamento
        processing_time = (time.time() - start_time) * 1000  # em ms
        
        # Monta resposta
        response = AnalysisResponse(
            sentiment=SentimentResponse(**sentiment_result),
            sarcasm=SarcasmResponse(**sarcasm_result) if sarcasm_result else None,
            processing_time_ms=round(processing_time, 2),
            timestamp=datetime.utcnow().isoformat()
        )
        
        logger.info(f"Análise concluída em {processing_time:.2f}ms")
        
        return response
        
    except Exception as e:
        logger.error(f"Erro na análise: {e}")
        raise HTTPException(status_code=500, detail=f"Erro ao processar análise: {str(e)}")


@app.post("/api/v1/sentiment", tags=["Analysis"])
async def analyze_sentiment_only(
    request: AnalysisRequest,
    sentiment_analyzer: SentimentAnalyzer = Depends(get_sentiment_analyzer)
):
    """
    Analisa apenas o sentimento do texto (sem detecção de sarcasmo).
    
    Endpoint mais rápido para quando não é necessário detectar sarcasmo.
    """
    start_time = time.time()
    
    try:
        result = sentiment_analyzer.analyze(
            request.text,
            lang=request.language,
            return_all_scores=request.return_all_scores
        )
        
        processing_time = (time.time() - start_time) * 1000
        
        return {
            **result,
            "processing_time_ms": round(processing_time, 2),
            "timestamp": datetime.utcnow().isoformat()
        }
        
    except Exception as e:
        logger.error(f"Erro na análise de sentimento: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/api/v1/sarcasm", tags=["Analysis"])
async def detect_sarcasm_only(
    request: AnalysisRequest,
    sarcasm_detector: SarcasmDetector = Depends(get_sarcasm_detector)
):
    """
    Detecta apenas sarcasmo no texto (sem análise de sentimento).
    """
    start_time = time.time()
    
    try:
        result = sarcasm_detector.detect(
            request.text,
            lang=request.language
        )
        
        processing_time = (time.time() - start_time) * 1000
        
        return {
            **result,
            "processing_time_ms": round(processing_time, 2),
            "timestamp": datetime.utcnow().isoformat()
        }
        
    except Exception as e:
        logger.error(f"Erro na detecção de sarcasmo: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/api/v1/analyze/batch", tags=["Analysis"])
async def analyze_batch(
    request: BatchAnalysisRequest,
    sentiment_analyzer: SentimentAnalyzer = Depends(get_sentiment_analyzer),
    sarcasm_detector: SarcasmDetector = Depends(get_sarcasm_detector)
):
    """
    Analisa múltiplos textos em batch.
    
    Máximo de 100 textos por requisição.
    """
    start_time = time.time()
    
    try:
        # Análise de sentimentos em batch
        sentiment_results = sentiment_analyzer.analyze_batch(
            request.texts,
            lang=request.language
        )
        
        # Análise de sarcasmo (se solicitado)
        sarcasm_results = []
        if request.detect_sarcasm:
            sarcasm_results = sarcasm_detector.detect_batch(
                request.texts,
                lang=request.language
            )
        
        # Combina resultados
        results = []
        for i, sentiment in enumerate(sentiment_results):
            result = {
                "text": sentiment["text"],
                "sentiment": sentiment,
            }
            if request.detect_sarcasm and i < len(sarcasm_results):
                result["sarcasm"] = sarcasm_results[i]
            results.append(result)
        
        processing_time = (time.time() - start_time) * 1000
        
        return {
            "results": results,
            "total_processed": len(results),
            "processing_time_ms": round(processing_time, 2),
            "avg_time_per_text_ms": round(processing_time / len(results), 2),
            "timestamp": datetime.utcnow().isoformat()
        }
        
    except Exception as e:
        logger.error(f"Erro no batch: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/api/v1/models/info", response_model=ModelInfoResponse, tags=["Models"])
async def get_models_info(
    sentiment_analyzer: SentimentAnalyzer = Depends(get_sentiment_analyzer),
    sarcasm_detector: SarcasmDetector = Depends(get_sarcasm_detector)
):
    """
    Retorna informações sobre os modelos carregados.
    """
    return ModelInfoResponse(
        sentiment_model=sentiment_analyzer.get_model_info(),
        sarcasm_model={
            "model_name": sarcasm_detector.model_name,
            "device": sarcasm_detector.device,
            "threshold": sarcasm_detector.threshold,
            "supported_languages": ["pt", "en", "es"]
        }
    )


# ==================== Error Handlers ====================

@app.exception_handler(ValueError)
async def value_error_handler(request, exc):
    return JSONResponse(
        status_code=400,
        content={"detail": str(exc)}
    )


@app.exception_handler(Exception)
async def general_exception_handler(request, exc):
    logger.error(f"Erro não tratado: {exc}")
    return JSONResponse(
        status_code=500,
        content={"detail": "Erro interno do servidor"}
    )


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000, log_level="info")