"""
ingest.py — Ingestion PDF vers Pinecone
Usage : python ingest.py <chemin_vers_fichier.pdf>

Utilise gemini-embedding-2-preview (Google Embedding 2).
Note : task_type non supporté sur ce modèle — la tâche est incluse dans le prompt.
"""

import sys
import time
from google import genai
from google.genai import types
from pinecone import Pinecone, ServerlessSpec
from pypdf import PdfReader
from config import (
    GEMINI_API_KEY,
    PINECONE_API_KEY,
    PINECONE_INDEX_NAME,
    GOOGLE_EMBEDDING_MODEL,
    EMBEDDING_DIMENSION,
    CHUNK_SIZE,
    CHUNK_OVERLAP,
    validate_config,
)


def extract_text_from_pdf(pdf_path: str) -> str:
    reader = PdfReader(pdf_path)
    text = ""
    for page in reader.pages:
        text += page.extract_text() or ""
    return text


def split_into_chunks(text: str, chunk_size: int, overlap: int) -> list[str]:
    chunks = []
    start = 0
    while start < len(text):
        end = start + chunk_size
        chunk = text[start:end].strip()
        if chunk:
            chunks.append(chunk)
        start += chunk_size - overlap
    return chunks


def embed_texts(texts: list[str]) -> list[list[float]]:
    """
    gemini-embedding-2-preview ne supporte pas task_type.
    On préfixe chaque chunk avec une instruction de tâche dans le contenu.
    """
    client = genai.Client(api_key=GEMINI_API_KEY)
    embeddings = []

    for i, text in enumerate(texts):
        # Instruction de tâche incluse dans le contenu (spécifique à embedding-2-preview)
        content = f"Represent this document for retrieval: {text}"

        result = client.models.embed_content(
            model=GOOGLE_EMBEDDING_MODEL,
            contents=content,
            config=types.EmbedContentConfig(
                output_dimensionality=EMBEDDING_DIMENSION,
            ),
        )
        embeddings.append(result.embeddings[0].values)

        if (i + 1) % 10 == 0:
            print(f"  Embeddings générés : {i + 1}/{len(texts)}")
        time.sleep(0.1)  # Respect rate limit Google

    return embeddings


def upsert_to_pinecone(chunks: list[str], embeddings: list[list[float]], source: str):
    pc = Pinecone(api_key=PINECONE_API_KEY)

    # Créer l'index s'il n'existe pas
    existing = [idx.name for idx in pc.list_indexes()]
    if PINECONE_INDEX_NAME not in existing:
        print(f"Création de l'index Pinecone : {PINECONE_INDEX_NAME}")
        pc.create_index(
            name=PINECONE_INDEX_NAME,
            dimension=EMBEDDING_DIMENSION,
            metric="cosine",
            spec=ServerlessSpec(cloud="aws", region="us-east-1"),
        )
        time.sleep(5)  # Attendre que l'index soit prêt

    index = pc.Index(PINECONE_INDEX_NAME)

    # Upsert par batch de 100
    batch_size = 100
    vectors = [
        {
            "id": f"{source}_chunk_{i}",
            "values": embeddings[i],
            "metadata": {"text": chunks[i], "source": source},
        }
        for i in range(len(chunks))
    ]

    for i in range(0, len(vectors), batch_size):
        batch = vectors[i : i + batch_size]
        index.upsert(vectors=batch)
        print(f"  Upsert Pinecone : {min(i + batch_size, len(vectors))}/{len(vectors)} vecteurs")

    return index.describe_index_stats()


def ingest(pdf_path: str):
    validate_config()

    print(f"\n[1/4] Extraction du texte : {pdf_path}")
    text = extract_text_from_pdf(pdf_path)
    print(f"      {len(text)} caractères extraits")

    print(f"\n[2/4] Découpage en chunks (taille={CHUNK_SIZE}, overlap={CHUNK_OVERLAP})")
    chunks = split_into_chunks(text, CHUNK_SIZE, CHUNK_OVERLAP)
    print(f"      {len(chunks)} chunks créés")

    print(f"\n[3/4] Génération des embeddings ({GOOGLE_EMBEDDING_MODEL})")
    embeddings = embed_texts(chunks)
    print(f"      {len(embeddings)} embeddings générés ({EMBEDDING_DIMENSION}D)")

    source = pdf_path.replace("\\", "/").split("/")[-1].replace(".pdf", "")
    print(f"\n[4/4] Envoi vers Pinecone (index: {PINECONE_INDEX_NAME})")
    stats = upsert_to_pinecone(chunks, embeddings, source)
    print(f"      Terminé. Stats index : {stats}")

    print("\nIngestion complète !")


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage : python ingest.py <chemin_vers_fichier.pdf>")
        sys.exit(1)
    ingest(sys.argv[1])
