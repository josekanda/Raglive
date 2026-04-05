import os
from dotenv import load_dotenv

load_dotenv()

# API Keys
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")
PINECONE_API_KEY = os.getenv("PINECONE_API_KEY")

# Index Pinecone
PINECONE_INDEX_NAME = os.getenv("PINECONE_INDEX_NAME", "plomberie-support")

# Modèles
GEMINI_LLM_MODEL = os.getenv("GEMINI_LLM_MODEL", "gemini-2.0-flash")
GOOGLE_EMBEDDING_MODEL = os.getenv("GOOGLE_EMBEDDING_MODEL", "gemini-embedding-2-preview")
EMBEDDING_DIMENSION = int(os.getenv("EMBEDDING_DIMENSION", 768))

# RAG
CHUNK_SIZE = int(os.getenv("CHUNK_SIZE", 800))
CHUNK_OVERLAP = int(os.getenv("CHUNK_OVERLAP", 100))
TOP_K = int(os.getenv("TOP_K", 5))

# Prompt système
SYSTEM_PROMPT = """Tu es un assistant de support client pour une entreprise de plomberie.
Tu réponds uniquement à partir des informations fournies dans le contexte.
Si la réponse n'est pas dans le contexte, dis-le clairement et propose d'escalader vers un technicien humain.
Réponds toujours en français, avec un ton professionnel et accessible."""


def validate_config():
    missing = []
    for name, value in [
        ("GEMINI_API_KEY", GEMINI_API_KEY),
        ("PINECONE_API_KEY", PINECONE_API_KEY),
    ]:
        if not value or value.endswith("..."):
            missing.append(name)
    if missing:
        raise EnvironmentError(f"Clés API manquantes dans .env : {', '.join(missing)}")
