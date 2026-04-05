"""
query.py — Moteur RAG : question → Pinecone → Gemini → Réponse
"""

from google import genai
from google.genai import types
from pinecone import Pinecone
from config import (
    GEMINI_API_KEY,
    PINECONE_API_KEY,
    PINECONE_INDEX_NAME,
    GOOGLE_EMBEDDING_MODEL,
    GEMINI_LLM_MODEL,
    EMBEDDING_DIMENSION,
    SYSTEM_PROMPT,
    TOP_K,
    validate_config,
)


def embed_query(question: str) -> list[float]:
    """
    gemini-embedding-2-preview : task_type non supporté.
    La tâche est indiquée via un préfixe dans le contenu.
    """
    client = genai.Client(api_key=GEMINI_API_KEY)
    content = f"Represent this query for searching relevant documents: {question}"

    result = client.models.embed_content(
        model=GOOGLE_EMBEDDING_MODEL,
        contents=content,
        config=types.EmbedContentConfig(
            output_dimensionality=EMBEDDING_DIMENSION,
        ),
    )
    return result.embeddings[0].values


def retrieve_context(question_embedding: list[float]) -> list[dict]:
    pc = Pinecone(api_key=PINECONE_API_KEY)
    index = pc.Index(PINECONE_INDEX_NAME)
    results = index.query(
        vector=question_embedding,
        top_k=TOP_K,
        include_metadata=True,
    )
    return results["matches"]


def build_context(matches: list[dict]) -> str:
    context_parts = []
    for match in matches:
        score = match["score"]
        text = match["metadata"]["text"]
        source = match["metadata"].get("source", "inconnu")
        context_parts.append(f"[Source: {source} | Score: {score:.2f}]\n{text}")
    return "\n\n---\n\n".join(context_parts)


def ask(question: str, conversation_history: list[dict] = None) -> str:
    validate_config()

    # 1. Embedding de la question
    question_embedding = embed_query(question)

    # 2. Recherche dans Pinecone
    matches = retrieve_context(question_embedding)

    if not matches:
        return "Je n'ai pas trouvé d'information pertinente dans la base de connaissances. Je vous recommande de contacter directement un technicien."

    # 3. Construction du contexte
    context = build_context(matches)

    # 4. Construction des messages pour Gemini
    client = genai.Client(api_key=GEMINI_API_KEY)

    # Historique de conversation formaté pour Gemini
    contents = []
    if conversation_history:
        for msg in conversation_history:
            role = "user" if msg["role"] == "user" else "model"
            contents.append(types.Content(role=role, parts=[types.Part(text=msg["content"])]))

    # Message courant avec contexte RAG
    user_message = (
        f"Contexte extrait de la base de connaissances :\n\n{context}\n\n"
        f"Question du client : {question}"
    )
    contents.append(types.Content(role="user", parts=[types.Part(text=user_message)]))

    response = client.models.generate_content(
        model=GEMINI_LLM_MODEL,
        contents=contents,
        config=types.GenerateContentConfig(
            system_instruction=SYSTEM_PROMPT,
            temperature=0.2,
        ),
    )

    return response.text
