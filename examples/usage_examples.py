"""
Exemplos de uso do SentiSarc
Demonstra diferentes formas de usar a biblioteca e API
"""

import requests
import json
from typing import List, Dict
import sys
import os

# Adiciona path para importar módulos
sys.path.append(os.path.dirname(os.path.dirname(__file__)))


# ==================== Exemplo 1: Uso Direto das Classes ====================

def exemplo_uso_direto():
    """Exemplo de uso direto das classes Python."""
    print("\n" + "="*80)
    print("EXEMPLO 1: Uso Direto das Classes Python")
    print("="*80 + "\n")
    
    from src.models.sentiment_analyzer import SentimentAnalyzer
    from src.models.sarcasm_detector import SarcasmDetector
    
    # Inicializa modelos
    print("Carregando modelos...")
    sentiment_analyzer = SentimentAnalyzer()
    sarcasm_detector = SarcasmDetector()
    print("✓ Modelos carregados!\n")
    
    # Textos para análise
    textos = [
        "Adorei este produto, é simplesmente perfeito!",
        "Que dia maravilhoso, só choveu o dia inteiro!!!",
        "O filme foi razoável, nada de especial.",
        "Péssimo atendimento, não recomendo.",
    ]
    
    for texto in textos:
        print(f"📝 Texto: {texto}")
        
        # Analisa sentimento
        sent_result = sentiment_analyzer.analyze(texto, lang="pt", return_all_scores=True)
        print(f"   Sentimento: {sent_result['label']} ({sent_result['confidence']:.2%})")
        print(f"   Scores: {sent_result['scores']}")
        
        # Detecta sarcasmo
        sarc_result = sarcasm_detector.detect(texto, lang="pt")
        print(f"   Sarcasmo: {'SIM' if sarc_result['is_sarcastic'] else 'NÃO'} ({sarc_result['confidence']:.2%})")
        if sarc_result['indicators']:
            print(f"   Indicadores: {', '.join(sarc_result['indicators'])}")
        print()


# ==================== Exemplo 2: Uso via API REST ====================

def exemplo_api_rest():
    """Exemplo de uso via API REST."""
    print("\n" + "="*80)
    print("EXEMPLO 2: Uso via API REST")
    print("="*80 + "\n")
    
    API_URL = "http://localhost:8000"
    
    # Verifica se API está rodando
    try:
        health = requests.get(f"{API_URL}/api/v1/health")
        if health.status_code != 200:
            print("⚠️  API não está rodando!")
            print("Inicie a API com: uvicorn app.main:app --reload")
            return
    except requests.exceptions.ConnectionError:
        print("⚠️  Não foi possível conectar à API!")
        print("Inicie a API com: uvicorn app.main:app --reload")
        return
    
    print("✓ API está rodando!\n")
    
    # Exemplo de requisição
    texto = "Adorei esperar 2 horas no atendimento, super eficiente!!!"
    
    payload = {
        "text": texto,
        "language": "pt",
        "detect_sarcasm": True,
        "return_all_scores": True
    }
    
    print(f"📝 Analisando: {texto}\n")
    
    response = requests.post(
        f"{API_URL}/api/v1/analyze",
        json=payload
    )
    
    if response.status_code == 200:
        result = response.json()
        
        print("Resultado:")
        print(json.dumps(result, indent=2, ensure_ascii=False))
        
        print(f"\n📊 Resumo:")
        print(f"   Sentimento: {result['sentiment']['label']}")
        print(f"   Confiança: {result['sentiment']['confidence']:.2%}")
        print(f"   Sarcasmo detectado: {result['sarcasm']['is_sarcastic']}")
        print(f"   Tempo de processamento: {result['processing_time_ms']:.0f}ms")
    else:
        print(f"❌ Erro: {response.status_code}")
        print(response.text)


# ==================== Exemplo 3: Análise em Batch ====================

def exemplo_batch():
    """Exemplo de análise em batch."""
    print("\n" + "="*80)
    print("EXEMPLO 3: Análise em Batch")
    print("="*80 + "\n")
    
    from src.models.sentiment_analyzer import SentimentAnalyzer
    from src.models.sarcasm_detector import SarcasmDetector
    
    analyzer = SentimentAnalyzer()
    detector = SarcasmDetector()
    
    # Múltiplos textos
    textos = [
        "Produto excelente, super recomendo!",
        "Péssima qualidade, não comprem.",
        "É ok, nada demais.",
        "Maravilhoso receber o produto quebrado!",
        "Entrega rápida e produto conforme descrito.",
    ]
    
    print(f"Analisando {len(textos)} textos...\n")
    
    # Batch de sentimentos
    sentiment_results = analyzer.analyze_batch(textos, lang="pt")
    sarcasm_results = detector.detect_batch(textos, lang="pt")
    
    print("Resultados:\n")
    for i, (sent, sarc) in enumerate(zip(sentiment_results, sarcasm_results)):
        print(f"{i+1}. {textos[i][:60]}...")
        print(f"   → {sent['label']} ({sent['confidence']:.0%}) | "
              f"Sarcasmo: {'SIM' if sarc['is_sarcastic'] else 'NÃO'} ({sarc['confidence']:.0%})")
    
    print(f"\n✓ {len(textos)} textos analisados!")


# ==================== Exemplo 4: Análise Multi-idioma ====================

def exemplo_multilingual():
    """Exemplo de análise em múltiplos idiomas."""
    print("\n" + "="*80)
    print("EXEMPLO 4: Análise Multi-idioma")
    print("="*80 + "\n")
    
    from src.models.sentiment_analyzer import SentimentAnalyzer
    
    analyzer = SentimentAnalyzer()
    
    textos_multilang = [
        ("pt", "Este produto é excelente!"),
        ("en", "This product is terrible!"),
        ("es", "Este producto es increíble!"),
        ("pt", "Péssimo, não recomendo."),
        ("en", "Great service, highly recommended!"),
        ("es", "Servicio horrible, no vuelvo más."),
    ]
    
    print("Analisando textos em diferentes idiomas:\n")
    
    for lang, texto in textos_multilang:
        result = analyzer.analyze(texto, lang=lang)
        flag = {"pt": "🇧🇷", "en": "🇺🇸", "es": "🇪🇸"}[lang]
        print(f"{flag} [{lang.upper()}] {texto}")
        print(f"   → {result['label']} ({result['confidence']:.0%})\n")


# ==================== Exemplo 5: Comparação de Sentimentos ====================

def exemplo_comparacao():
    """Compara sentimentos de diferentes versões de um texto."""
    print("\n" + "="*80)
    print("EXEMPLO 5: Comparação de Sentimentos")
    print("="*80 + "\n")
    
    from src.models.sentiment_analyzer import SentimentAnalyzer
    from src.models.sarcasm_detector import SarcasmDetector
    
    analyzer = SentimentAnalyzer()
    detector = SarcasmDetector()
    
    # Versões do mesmo contexto
    versoes = {
        "Direto": "O atendimento foi ruim.",
        "Sarcástico": "Que atendimento MARAVILHOSO, adorei esperar 3 horas!!!",
        "Intensificado": "O atendimento foi extremamente péssimo.",
        "Positivo": "O atendimento foi excelente!",
    }
    
    print("Comparando diferentes formas de expressar opinião:\n")
    
    for titulo, texto in versoes.items():
        sent = analyzer.analyze(texto, return_all_scores=True)
        sarc = detector.detect(texto)
        
        print(f"📝 {titulo}: \"{texto}\"")
        print(f"   Sentimento: {sent['label']} ({sent['confidence']:.0%})")
        print(f"   Sarcasmo: {sarc['confidence']:.0%}")
        print(f"   Scores: Pos={sent['scores']['positivo']:.2f} | "
              f"Neu={sent['scores']['neutro']:.2f} | "
              f"Neg={sent['scores']['negativo']:.2f}")
        print()


# ==================== Exemplo 6: Análise de Reviews ====================

def exemplo_analise_reviews():
    """Simula análise de reviews de produtos."""
    print("\n" + "="*80)
    print("EXEMPLO 6: Análise de Reviews de Produtos")
    print("="*80 + "\n")
    
    from src.models.sentiment_analyzer import SentimentAnalyzer
    from src.models.sarcasm_detector import SarcasmDetector
    import statistics
    
    analyzer = SentimentAnalyzer()
    detector = SarcasmDetector()
    
    # Simula reviews
    reviews = [
        "Produto excelente, superou minhas expectativas!",
        "Qualidade duvidosa, não vale o preço.",
        "Muito bom, recomendo!",
        "Péssimo, veio com defeito.",
        "Ótimo custo-benefício!",
        "Horrível, pior compra da minha vida.",
        "Produto ok, nada de especial.",
        "Maravilhoso! Chegou quebrado, adorei!!!",  # Sarcástico
    ]
    
    print(f"Analisando {len(reviews)} reviews...\n")
    
    resultados = []
    for review in reviews:
        sent = analyzer.analyze(review, return_all_scores=True)
        sarc = detector.detect(review)
        resultados.append({
            "texto": review,
            "sentimento": sent['label'],
            "confianca": sent['confidence'],
            "sarcasmo": sarc['is_sarcastic'],
            "score_positivo": sent['scores']['positivo']
        })
    
    # Estatísticas
    print("📊 Estatísticas Gerais:\n")
    
    total = len(resultados)
    positivos = sum(1 for r in resultados if r['sentimento'] == 'positivo')
    negativos = sum(1 for r in resultados if r['sentimento'] == 'negativo')
    neutros = sum(1 for r in resultados if r['sentimento'] == 'neutro')
    sarcasticos = sum(1 for r in resultados if r['sarcasmo'])
    
    print(f"Total de reviews: {total}")
    print(f"Positivos: {positivos} ({positivos/total*100:.1f}%)")
    print(f"Negativos: {negativos} ({negativos/total*100:.1f}%)")
    print(f"Neutros: {neutros} ({neutros/total*100:.1f}%)")
    print(f"Sarcásticos detectados: {sarcasticos}")
    
    # Score médio
    scores = [r['score_positivo'] for r in resultados if not r['sarcasmo']]
    if scores:
        print(f"\nScore médio (excl. sarcasmo): {statistics.mean(scores):.2f}")
    
    # Lista reviews problemáticos
    print("\n⚠️  Reviews que precisam atenção (sarcásticos):")
    for r in resultados:
        if r['sarcasmo']:
            print(f"   - \"{r['texto'][:60]}...\"")


# ==================== Exemplo 7: Integração com API Externa ====================

def exemplo_integracao_api():
    """Exemplo de como integrar com sua aplicação."""
    print("\n" + "="*80)
    print("EXEMPLO 7: Código de Integração")
    print("="*80 + "\n")
    
    codigo_exemplo = '''
# Exemplo de integração em sua aplicação

import requests

class SentiSarcClient:
    """Cliente para API SentiSarc."""
    
    def __init__(self, base_url="http://localhost:8000"):
        self.base_url = base_url
    
    def analyze(self, text, language="pt", detect_sarcasm=True):
        """Analisa texto."""
        response = requests.post(
            f"{self.base_url}/api/v1/analyze",
            json={
                "text": text,
                "language": language,
                "detect_sarcasm": detect_sarcasm,
                "return_all_scores": True
            }
        )
        return response.json()
    
    def analyze_batch(self, texts, language="pt"):
        """Analisa múltiplos textos."""
        response = requests.post(
            f"{self.base_url}/api/v1/analyze/batch",
            json={
                "texts": texts,
                "language": language,
                "detect_sarcasm": True
            }
        )
        return response.json()


# Uso
client = SentiSarcClient()

# Análise simples
result = client.analyze("Adorei este produto!")
print(f"Sentimento: {result['sentiment']['label']}")

# Análise batch
results = client.analyze_batch([
    "Produto excelente!",
    "Muito ruim.",
    "É ok."
])
print(f"Analisados: {results['total_processed']} textos")
'''
    
    print("Código exemplo para integração:")
    print(codigo_exemplo)


# ==================== Main ====================

def main():
    """Executa todos os exemplos."""
    print("\n" + "="*80)
    print("🎭 EXEMPLOS DE USO - SENTISARC")
    print("Sistema de Análise de Sentimentos com Detecção de Sarcasmo")
    print("="*80)
    
    exemplos = [
        ("1", "Uso Direto", exemplo_uso_direto),
        ("2", "API REST", exemplo_api_rest),
        ("3", "Batch", exemplo_batch),
        ("4", "Multi-idioma", exemplo_multilingual),
        ("5", "Comparação", exemplo_comparacao),
        ("6", "Reviews", exemplo_analise_reviews),
        ("7", "Integração", exemplo_integracao_api),
    ]
    
    print("\nEscolha um exemplo para executar:")
    for num, nome, _ in exemplos:
        print(f"  {num}. {nome}")
    print("  0. Executar todos")
    print("  q. Sair")
    
    escolha = input("\nSua escolha: ").strip()
    
    if escolha == "q":
        print("\nAté logo!")
        return
    
    if escolha == "0":
        for num, nome, func in exemplos:
            try:
                func()
            except Exception as e:
                print(f"\n❌ Erro no exemplo {num}: {e}\n")
    else:
        for num, nome, func in exemplos:
            if escolha == num:
                try:
                    func()
                except Exception as e:
                    print(f"\n❌ Erro: {e}\n")
                break
        else:
            print("\n❌ Opção inválida!")
    
    print("\n" + "="*80)
    print("✅ Exemplos concluídos!")
    print("="*80 + "\n")


if __name__ == "__main__":
    main()