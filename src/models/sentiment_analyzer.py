"""
Sentiment Analyzer - Análise de sentimentos multi-idioma
Utiliza XLM-RoBERTa fine-tuned para PT, EN, ES
"""

import torch
import numpy as np
from typing import Dict, List, Optional
from transformers import AutoTokenizer, AutoModelForSequenceClassification
from loguru import logger
import os


class SentimentAnalyzer:
    """
    Analisador de sentimentos usando transformers.
    
    Suporta três idiomas: português, inglês e espanhol.
    Classifica textos em: positivo, neutro, negativo.
    """
    
    LABEL_MAPPING = {
        0: "negativo",
        1: "neutro",
        2: "positivo"
    }
    
    SUPPORTED_LANGUAGES = ["pt", "en", "es"]
    
    def __init__(
        self,
        model_name: str = "cardiffnlp/twitter-xlm-roberta-base-sentiment",
        device: Optional[str] = None,
        cache_dir: Optional[str] = "./models/cache"
    ):
        """
        Inicializa o analisador de sentimentos.
        
        Args:
            model_name: Nome do modelo no Hugging Face Hub
            device: 'cuda', 'cpu' ou None (auto-detect)
            cache_dir: Diretório para cache dos modelos
        """
        self.model_name = model_name
        self.cache_dir = cache_dir
        
        # Detecta dispositivo automaticamente
        if device is None:
            self.device = "cuda" if torch.cuda.is_available() else "cpu"
        else:
            self.device = device
            
        logger.info(f"Inicializando SentimentAnalyzer no dispositivo: {self.device}")
        
        # Carrega tokenizer e modelo
        self._load_model()
        
    def _load_model(self):
        """Carrega o modelo e tokenizer do Hugging Face."""
        try:
            os.makedirs(self.cache_dir, exist_ok=True)
            
            logger.info(f"Carregando modelo: {self.model_name}")
            
            self.tokenizer = AutoTokenizer.from_pretrained(
                self.model_name,
                cache_dir=self.cache_dir
            )
            
            self.model = AutoModelForSequenceClassification.from_pretrained(
                self.model_name,
                cache_dir=self.cache_dir
            )
            
            self.model.to(self.device)
            self.model.eval()
            
            logger.success("Modelo carregado com sucesso!")
            
        except Exception as e:
            logger.error(f"Erro ao carregar modelo: {e}")
            raise
    
    def preprocess_text(self, text: str) -> str:
        """
        Pré-processa o texto antes da análise.
        
        Args:
            text: Texto a ser processado
            
        Returns:
            Texto processado
        """
        # Remove espaços extras
        text = " ".join(text.split())
        
        # Limita tamanho (modelo aceita até 512 tokens)
        if len(text) > 2000:
            text = text[:2000]
            logger.warning("Texto truncado para 2000 caracteres")
        
        return text
    
    def analyze(
        self,
        text: str,
        lang: str = "pt",
        return_all_scores: bool = False
    ) -> Dict:
        """
        Analisa o sentimento de um texto.
        
        Args:
            text: Texto para análise
            lang: Código do idioma (pt, en, es)
            return_all_scores: Se True, retorna scores de todas as classes
            
        Returns:
            Dicionário com label, confidence e opcionalmente scores
            
        Example:
            >>> analyzer = SentimentAnalyzer()
            >>> result = analyzer.analyze("Adorei este produto!")
            >>> print(result)
            {
                'label': 'positivo',
                'confidence': 0.95,
                'scores': {'negativo': 0.02, 'neutro': 0.03, 'positivo': 0.95}
            }
        """
        if lang not in self.SUPPORTED_LANGUAGES:
            logger.warning(f"Idioma {lang} não suportado, usando 'pt'")
            lang = "pt"
        
        # Pré-processa
        text = self.preprocess_text(text)
        
        # Tokeniza
        inputs = self.tokenizer(
            text,
            return_tensors="pt",
            truncation=True,
            padding=True,
            max_length=512
        ).to(self.device)
        
        # Inferência
        with torch.no_grad():
            outputs = self.model(**inputs)
            logits = outputs.logits
            probabilities = torch.softmax(logits, dim=1)[0]
        
        # Converte para numpy
        probs = probabilities.cpu().numpy()
        
        # Obtém predição
        predicted_class = int(np.argmax(probs))
        confidence = float(probs[predicted_class])
        label = self.LABEL_MAPPING[predicted_class]
        
        result = {
            "label": label,
            "confidence": confidence,
            "language": lang
        }
        
        # Adiciona todos os scores se solicitado
        if return_all_scores:
            result["scores"] = {
                self.LABEL_MAPPING[i]: float(probs[i])
                for i in range(len(probs))
            }
        
        return result
    
    def analyze_batch(
        self,
        texts: List[str],
        lang: str = "pt",
        batch_size: int = 32
    ) -> List[Dict]:
        """
        Analisa múltiplos textos em batch para melhor performance.
        
        Args:
            texts: Lista de textos
            lang: Código do idioma
            batch_size: Tamanho do batch
            
        Returns:
            Lista de dicionários com resultados
        """
        results = []
        
        # Processa em batches
        for i in range(0, len(texts), batch_size):
            batch = texts[i:i + batch_size]
            
            # Pré-processa batch
            processed_texts = [self.preprocess_text(t) for t in batch]
            
            # Tokeniza batch
            inputs = self.tokenizer(
                processed_texts,
                return_tensors="pt",
                truncation=True,
                padding=True,
                max_length=512
            ).to(self.device)
            
            # Inferência
            with torch.no_grad():
                outputs = self.model(**inputs)
                logits = outputs.logits
                probabilities = torch.softmax(logits, dim=1)
            
            # Processa resultados
            probs = probabilities.cpu().numpy()
            
            for j, prob in enumerate(probs):
                predicted_class = int(np.argmax(prob))
                confidence = float(prob[predicted_class])
                label = self.LABEL_MAPPING[predicted_class]
                
                results.append({
                    "text": batch[j][:100] + "..." if len(batch[j]) > 100 else batch[j],
                    "label": label,
                    "confidence": confidence,
                    "language": lang,
                    "scores": {
                        self.LABEL_MAPPING[k]: float(prob[k])
                        for k in range(len(prob))
                    }
                })
        
        logger.info(f"Analisados {len(texts)} textos")
        return results
    
    def get_model_info(self) -> Dict:
        """Retorna informações sobre o modelo."""
        return {
            "model_name": self.model_name,
            "device": self.device,
            "supported_languages": self.SUPPORTED_LANGUAGES,
            "labels": list(self.LABEL_MAPPING.values()),
            "parameters": sum(p.numel() for p in self.model.parameters())
        }


if __name__ == "__main__":
    # Teste básico
    analyzer = SentimentAnalyzer()
    
    # Testes em português
    textos_pt = [
        "Adorei este filme, incrível!",
        "Que produto horrível, péssima qualidade.",
        "O atendimento foi ok, nada de especial.",
        "Melhor compra que já fiz na vida!",
    ]
    
    print("\n=== Testes em Português ===")
    for texto in textos_pt:
        resultado = analyzer.analyze(texto, lang="pt", return_all_scores=True)
        print(f"\nTexto: {texto}")
        print(f"Sentimento: {resultado['label']} ({resultado['confidence']:.2%})")
        print(f"Scores: {resultado['scores']}")
    
    # Teste batch
    print("\n=== Teste Batch ===")
    resultados_batch = analyzer.analyze_batch(textos_pt)
    for r in resultados_batch:
        print(f"{r['text'][:50]}: {r['label']} ({r['confidence']:.2%})")
    
    # Info do modelo
    print("\n=== Informações do Modelo ===")
    info = analyzer.get_model_info()
    for k, v in info.items():
        print(f"{k}: {v}")