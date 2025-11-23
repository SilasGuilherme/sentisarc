"""
Sarcasm Detector - Detector inovador de sarcasmo e ironia
Combina análise semântica, padrões linguísticos e contraste contextual
"""

import torch
import numpy as np
import re
from typing import Dict, List, Tuple, Optional
from transformers import AutoTokenizer, AutoModel
from loguru import logger
import emoji


class SarcasmDetector:
    """
    Detector de sarcasmo usando múltiplas estratégias:
    
    1. Contraste Semântico: palavras positivas em contexto negativo
    2. Padrões Linguísticos: intensificadores, pontuação exagerada
    3. Análise de Embeddings: incongruência semântica
    4. Marcadores Culturais: expressões típicas de sarcasmo
    """
    
    # Marcadores de intensificação
    INTENSIFIERS = {
        "pt": ["super", "muito", "demais", "extremamente", "totalmente", "absolutamente", 
               "completamente", "ultra", "mega", "hiper"],
        "en": ["super", "very", "extremely", "totally", "absolutely", "completely",
               "ultra", "mega", "really", "so"],
        "es": ["super", "muy", "extremadamente", "totalmente", "absolutamente",
               "completamente", "ultra", "mega"]
    }
    
    # Palavras positivas que podem indicar sarcasmo
    POSITIVE_MARKERS = {
        "pt": ["adorei", "amei", "maravilhoso", "perfeito", "ótimo", "excelente",
               "fantástico", "incrível", "espetacular", "magnífico"],
        "en": ["loved", "amazing", "wonderful", "perfect", "great", "excellent",
               "fantastic", "incredible", "spectacular", "magnificent"],
        "es": ["adoré", "amé", "maravilloso", "perfecto", "óptimo", "excelente",
               "fantástico", "increíble", "espectacular", "magnífico"]
    }
    
    # Contextos negativos
    NEGATIVE_CONTEXTS = {
        "pt": ["esperar", "atraso", "problema", "falha", "erro", "ruim", "péssimo",
               "horrível", "pior", "demora", "lixo"],
        "en": ["wait", "delay", "problem", "failure", "error", "bad", "terrible",
               "horrible", "worst", "trash", "awful"],
        "es": ["esperar", "retraso", "problema", "falla", "error", "malo", "pésimo",
               "horrible", "peor", "demora", "basura"]
    }
    
    def __init__(
        self,
        model_name: str = "xlm-roberta-base",
        device: Optional[str] = None,
        threshold: float = 0.6
    ):
        """
        Inicializa o detector de sarcasmo.
        
        Args:
            model_name: Modelo para embeddings contextuais
            device: Dispositivo (cuda/cpu)
            threshold: Limiar de confiança para classificação
        """
        self.model_name = model_name
        self.threshold = threshold
        
        if device is None:
            self.device = "cuda" if torch.cuda.is_available() else "cpu"
        else:
            self.device = device
            
        logger.info(f"Inicializando SarcasmDetector no dispositivo: {self.device}")
        
        self._load_model()
        
    def _load_model(self):
        """Carrega modelo para embeddings."""
        try:
            self.tokenizer = AutoTokenizer.from_pretrained(self.model_name)
            self.model = AutoModel.from_pretrained(self.model_name)
            self.model.to(self.device)
            self.model.eval()
            
            logger.success("Modelo carregado com sucesso!")
        except Exception as e:
            logger.error(f"Erro ao carregar modelo: {e}")
            raise
    
    def _extract_features(self, text: str, lang: str = "pt") -> Dict[str, float]:
        """
        Extrai features linguísticas do texto.
        
        Args:
            text: Texto para análise
            lang: Idioma
            
        Returns:
            Dicionário com features extraídas
        """
        text_lower = text.lower()
        
        features = {}
        
        # 1. Contagem de intensificadores
        intensifiers = self.INTENSIFIERS.get(lang, self.INTENSIFIERS["pt"])
        features["intensifier_count"] = sum(
            1 for word in intensifiers if word in text_lower
        )
        
        # 2. Palavras positivas
        positive_words = self.POSITIVE_MARKERS.get(lang, self.POSITIVE_MARKERS["pt"])
        features["positive_word_count"] = sum(
            1 for word in positive_words if word in text_lower
        )
        
        # 3. Contexto negativo
        negative_contexts = self.NEGATIVE_CONTEXTS.get(lang, self.NEGATIVE_CONTEXTS["pt"])
        features["negative_context_count"] = sum(
            1 for word in negative_contexts if word in text_lower
        )
        
        # 4. Contraste (positivo + negativo juntos)
        features["semantic_contrast"] = (
            features["positive_word_count"] > 0 and 
            features["negative_context_count"] > 0
        )
        
        # 5. Pontuação exagerada
        features["excessive_punctuation"] = (
            text.count("!") > 2 or 
            text.count("?") > 2 or
            "!!!" in text or
            "???" in text
        )
        
        # 6. Emojis (análise de incongruência)
        emojis_in_text = emoji.emoji_count(text)
        features["has_emojis"] = emojis_in_text > 0
        
        # 7. Aspas ou ênfase
        features["has_quotes"] = '"' in text or "'" in text
        features["all_caps_words"] = len(re.findall(r'\b[A-Z]{2,}\b', text))
        
        # 8. Comprimento (sarcasmo tende a ser mais elaborado)
        features["text_length"] = len(text.split())
        
        return features
    
    def _calculate_semantic_incongruence(self, text: str) -> float:
        """
        Calcula incongruência semântica usando embeddings.
        
        Estratégia: divide o texto e compara similaridade das partes.
        Alta dissimilaridade pode indicar contraste sarcástico.
        """
        # Tokeniza
        inputs = self.tokenizer(
            text,
            return_tensors="pt",
            truncation=True,
            max_length=512,
            padding=True
        ).to(self.device)
        
        with torch.no_grad():
            outputs = self.model(**inputs)
            # Usa [CLS] token embedding
            embedding = outputs.last_hidden_state[:, 0, :].squeeze()
        
        # Divide o texto em duas partes
        words = text.split()
        if len(words) < 4:
            return 0.0
        
        mid = len(words) // 2
        first_half = " ".join(words[:mid])
        second_half = " ".join(words[mid:])
        
        # Embeddings das partes
        inputs_1 = self.tokenizer(first_half, return_tensors="pt", truncation=True, padding=True).to(self.device)
        inputs_2 = self.tokenizer(second_half, return_tensors="pt", truncation=True, padding=True).to(self.device)
        
        with torch.no_grad():
            emb_1 = self.model(**inputs_1).last_hidden_state[:, 0, :].squeeze()
            emb_2 = self.model(**inputs_2).last_hidden_state[:, 0, :].squeeze()
        
        # Calcula distância cosseno
        similarity = torch.nn.functional.cosine_similarity(
            emb_1.unsqueeze(0), 
            emb_2.unsqueeze(0)
        ).item()
        
        # Incongruência = 1 - similaridade
        incongruence = 1 - similarity
        
        return float(incongruence)
    
    def _calculate_sarcasm_score(self, features: Dict, incongruence: float) -> Tuple[float, List[str]]:
        """
        Calcula score de sarcasmo baseado nas features.
        
        Returns:
            (score, lista de indicadores detectados)
        """
        score = 0.0
        indicators = []
        
        # Contraste semântico é forte indicador
        if features["semantic_contrast"]:
            score += 0.35
            indicators.append("contraste semântico")
        
        # Intensificadores com contexto negativo
        if features["intensifier_count"] > 0 and features["negative_context_count"] > 0:
            score += 0.20
            indicators.append("intensificadores + contexto negativo")
        
        # Palavras positivas com contexto negativo
        if features["positive_word_count"] > 0 and features["negative_context_count"] > 0:
            score += 0.25
            indicators.append("palavras positivas + contexto negativo")
        
        # Pontuação exagerada
        if features["excessive_punctuation"]:
            score += 0.15
            indicators.append("pontuação exagerada")
        
        # Incongruência semântica alta
        if incongruence > 0.5:
            score += incongruence * 0.3
            indicators.append("incongruência semântica alta")
        
        # All caps (ênfase)
        if features["all_caps_words"] > 0:
            score += 0.10
            indicators.append("palavras em caixa alta")
        
        # Aspas (geralmente indicam ironia)
        if features["has_quotes"]:
            score += 0.10
            indicators.append("uso de aspas")
        
        # Normaliza score para [0, 1]
        score = min(score, 1.0)
        
        return score, indicators
    
    def detect(self, text: str, lang: str = "pt") -> Dict:
        """
        Detecta sarcasmo no texto.
        
        Args:
            text: Texto para análise
            lang: Código do idioma
            
        Returns:
            Dicionário com resultado da detecção
            
        Example:
            >>> detector = SarcasmDetector()
            >>> result = detector.detect("Adorei esperar 3 horas!")
            >>> print(result)
            {
                'is_sarcastic': True,
                'confidence': 0.85,
                'indicators': ['contraste semântico', 'pontuação exagerada'],
                'features': {...}
            }
        """
        # Extrai features linguísticas
        features = self._extract_features(text, lang)
        
        # Calcula incongruência semântica
        incongruence = self._calculate_semantic_incongruence(text)
        
        # Calcula score de sarcasmo
        score, indicators = self._calculate_sarcasm_score(features, incongruence)
        
        # Classifica
        is_sarcastic = score >= self.threshold
        
        result = {
            "is_sarcastic": is_sarcastic,
            "confidence": float(score),
            "indicators": indicators,
            "features": {
                "semantic_contrast": features["semantic_contrast"],
                "positive_words": features["positive_word_count"],
                "negative_context": features["negative_context_count"],
                "excessive_punctuation": features["excessive_punctuation"],
                "semantic_incongruence": float(incongruence)
            },
            "language": lang
        }
        
        return result
    
    def detect_batch(self, texts: List[str], lang: str = "pt") -> List[Dict]:
        """Detecta sarcasmo em múltiplos textos."""
        results = []
        
        for text in texts:
            try:
                result = self.detect(text, lang)
                results.append(result)
            except Exception as e:
                logger.error(f"Erro ao processar texto: {e}")
                results.append({
                    "is_sarcastic": False,
                    "confidence": 0.0,
                    "error": str(e)
                })
        
        return results


if __name__ == "__main__":
    # Testes
    detector = SarcasmDetector()
    
    textos_teste = [
        "Adorei esperar 3 horas no trânsito, melhor parte do dia!",
        "Que dia MARAVILHOSO, só choveu durante meu casamento!!!",
        "Super legal chegar atrasado por causa do ônibus.",
        "O produto é excelente, recomendo muito!",  # Sem sarcasmo
        "Muito obrigado pelo péssimo atendimento, vocês são 'ótimos'.",
        "Gostei do filme, valeu a pena!",  # Sem sarcasmo
    ]
    
    print("\n=== Testes de Detecção de Sarcasmo ===\n")
    
    for texto in textos_teste:
        resultado = detector.detect(texto)
        
        print(f"Texto: {texto}")
        print(f"Sarcasmo: {'SIM' if resultado['is_sarcastic'] else 'NÃO'}")
        print(f"Confiança: {resultado['confidence']:.2%}")
        print(f"Indicadores: {', '.join(resultado['indicators']) if resultado['indicators'] else 'nenhum'}")
        print(f"Features: {resultado['features']}")
        print("-" * 80)
        print()