"""
app.py — Interface web FastAPI pour le support client plomberie RAG
Lancer : python app.py
Accès  : http://localhost:8000
"""

from fastapi import FastAPI
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse
from pydantic import BaseModel
from query import ask

app = FastAPI()

# Historique de conversation en mémoire (par session simplifiée)
conversation_history: list[dict] = []


class ChatRequest(BaseModel):
    message: str
    reset: bool = False


class ChatResponse(BaseModel):
    answer: str


@app.post("/chat", response_model=ChatResponse)
async def chat(request: ChatRequest):
    global conversation_history

    if request.reset:
        conversation_history = []

    answer = ask(request.message, conversation_history)

    conversation_history.append({"role": "user", "content": request.message})
    conversation_history.append({"role": "assistant", "content": answer})

    # Garder les 20 derniers messages max
    if len(conversation_history) > 20:
        conversation_history = conversation_history[-20:]

    return ChatResponse(answer=answer)


@app.get("/")
async def root():
    return FileResponse("static/index.html")


app.mount("/static", StaticFiles(directory="static"), name="static")


if __name__ == "__main__":
    import uvicorn
    print("Support client plomberie — http://localhost:8000")
    uvicorn.run("app:app", host="0.0.0.0", port=8000, reload=False)
