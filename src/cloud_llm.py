

import requests

MODEL_NAME = "llama3.2:latest"
OLLAMA_CHAT_URL = "http://localhost:11434/api/chat"


def generate_cloud_response(prompt, conversation_history=None):

    messages = []

    if conversation_history:
        messages.extend(conversation_history)

    messages.append({
        "role": "user",
        "content": prompt
    })

    try:
        response = requests.post(
            OLLAMA_CHAT_URL,
            json={
                "model": MODEL_NAME,
                "messages": messages,
                "stream": False
            },
            timeout=180
        )

        response.raise_for_status()

        result = response.json()
        return result["message"]["content"]

    except requests.RequestException as exc:
        raise RuntimeError(
            f"Could not connect to local Ollama: {exc}"
        ) from exc
