"""
Script para baixar e cachear os modelos necessários
Executa antes da primeira utilização do sistema
"""

import os
import sys
from pathlib import Path
from loguru import logger

# Adiciona o diretório raiz ao path
sys.path.insert(0, str(Path(__file__).parent.parent))

def download_models():
    """Baixa todos os modelos necessários."""
    
    logger.info("🚀 Iniciando download dos modelos...")
    
    # Cria diretório de cache
    cache_dir = "./models/cache"
    os.makedirs(cache_dir, exist_ok=True)
    logger.info(f"📁 Diretório de cache: {cache_dir}")
    
    try:
        from transformers import (
            AutoTokenizer, 
            AutoModelForSequenceClassification,
            AutoModel
        )
        
        # ==================== Modelo de Sentimentos ====================
        logger.info("\n1️⃣  Baixando modelo de análise de sentimentos...")
        logger.info("   Modelo: cardiffnlp/twitter-xlm-roberta-base-sentiment")
        
        sentiment_model_name = "cardiffnlp/twitter-xlm-roberta-base-sentiment"
        
        logger.info("   ⬇️  Baixando tokenizer...")
        tokenizer = AutoTokenizer.from_pretrained(
            sentiment_model_name,
            cache_dir=cache_dir
        )
        logger.success("   ✅ Tokenizer baixado!")
        
        logger.info("   ⬇️  Baixando modelo...")
        model = AutoModelForSequenceClassification.from_pretrained(
            sentiment_model_name,
            cache_dir=cache_dir
        )
        logger.success("   ✅ Modelo de sentimentos baixado!")
        
        # ==================== Modelo para Sarcasmo ====================
        logger.info("\n2️⃣  Baixando modelo para detecção de sarcasmo...")
        logger.info("   Modelo: xlm-roberta-base")
        
        sarcasm_model_name = "xlm-roberta-base"
        
        logger.info("   ⬇️  Baixando tokenizer...")
        tokenizer_sarc = AutoTokenizer.from_pretrained(
            sarcasm_model_name,
            cache_dir=cache_dir
        )
        logger.success("   ✅ Tokenizer baixado!")
        
        logger.info("   ⬇️  Baixando modelo...")
        model_sarc = AutoModel.from_pretrained(
            sarcasm_model_name,
            cache_dir=cache_dir
        )
        logger.success("   ✅ Modelo de sarcasmo baixado!")
        
        # ==================== Verificação ====================
        logger.info("\n3️⃣  Verificando modelos...")
        
        cache_path = Path(cache_dir)
        cache_files = list(cache_path.rglob("*"))
        total_size = sum(f.stat().st_size for f in cache_files if f.is_file())
        total_size_mb = total_size / (1024 * 1024)
        
        logger.info(f"   📦 Total de arquivos: {len([f for f in cache_files if f.is_file()])}")
        logger.info(f"   💾 Tamanho total: {total_size_mb:.2f} MB")
        
        # ==================== Teste Rápido ====================
        logger.info("\n4️⃣  Executando teste rápido...")
        
        # Testa modelo de sentimentos
        test_text = "Este é um teste!"
        inputs = tokenizer(test_text, return_tensors="pt")
        outputs = model(**inputs)
        logger.success("   ✅ Modelo de sentimentos funcionando!")
        
        # Testa modelo de sarcasmo
        inputs_sarc = tokenizer_sarc(test_text, return_tensors="pt")
        outputs_sarc = model_sarc(**inputs_sarc)
        logger.success("   ✅ Modelo de sarcasmo funcionando!")
        
        logger.info("\n" + "="*60)
        logger.success("🎉 Todos os modelos foram baixados com sucesso!")
        logger.info("="*60)
        logger.info("\n📝 Próximos passos:")
        logger.info("   1. Execute os testes: pytest tests/")
        logger.info("   2. Inicie a API: uvicorn app.main:app --reload")
        logger.info("   3. Acesse: http://localhost:8000/docs")
        
        return True
        
    except Exception as e:
        logger.error(f"\n❌ Erro ao baixar modelos: {e}")
        logger.error("\n🔧 Possíveis soluções:")
        logger.error("   1. Verifique sua conexão com a internet")
        logger.error("   2. Tente novamente (pode ser problema temporário)")
        logger.error("   3. Verifique espaço em disco (necessário ~2GB)")
        logger.error("   4. Instale/atualize transformers: pip install -U transformers")
        return False


def check_dependencies():
    """Verifica se todas as dependências estão instaladas."""
    logger.info("🔍 Verificando dependências...")
    
    required_packages = [
        "torch",
        "transformers",
        "numpy",
    ]
    
    missing = []
    
    for package in required_packages:
        try:
            __import__(package)
            logger.success(f"   ✅ {package}")
        except ImportError:
            logger.error(f"   ❌ {package}")
            missing.append(package)
    
    if missing:
        logger.error(f"\n❌ Pacotes faltando: {', '.join(missing)}")
        logger.info("\n📦 Instale com: pip install -r requirements.txt")
        return False
    
    logger.success("\n✅ Todas as dependências estão instaladas!")
    return True


def main():
    """Função principal."""
    print("\n" + "="*60)
    print("🎭 SENTISARC - Download de Modelos")
    print("="*60 + "\n")
    
    # Verifica dependências
    if not check_dependencies():
        sys.exit(1)
    
    # Baixa modelos
    success = download_models()
    
    if not success:
        sys.exit(1)
    
    print("\n")


if __name__ == "__main__":
    main()