"""
main.py — Interface CLI du support client plomberie RAG
"""

from query import ask


def main():
    print("=" * 55)
    print("   Support Client Plomberie — Assistant IA (RAG)")
    print("=" * 55)
    print("Tapez votre question ou 'quitter' pour terminer.\n")

    conversation_history = []

    while True:
        question = input("Vous : ").strip()

        if not question:
            continue

        if question.lower() in ("quitter", "exit", "quit"):
            print("Au revoir !")
            break

        print("\nAssistant : ", end="", flush=True)
        try:
            answer = ask(question, conversation_history)
            print(answer)

            # Mémoriser l'échange (sans le contexte RAG injecté)
            conversation_history.append({"role": "user", "content": question})
            conversation_history.append({"role": "assistant", "content": answer})

            # Garder les 10 derniers échanges max
            if len(conversation_history) > 20:
                conversation_history = conversation_history[-20:]

        except Exception as e:
            print(f"Erreur : {e}")

        print()


if __name__ == "__main__":
    main()
