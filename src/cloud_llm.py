
import os
import requests
import streamlit as st

GROQ_MODEL = "llama-3.3-70b-versatile"
GROQ_URL = "https://api.groq.com/openai/v1/chat/completions"

LOCAL_MODEL = "llama3.2:latest"
LOCAL_URL = "http://localhost:11434/api/chat"


def get_groq_key():
    try:
        key = st.secrets.get("GROQ_API_KEY", "")
    except Exception:
        key = ""

    return key or os.getenv("GROQ_API_KEY", "")


def generate_cloud_response(prompt, conversation_history=None):

    messages = []

    if conversation_history:
        messages.extend(conversation_history)

    messages.append({
        "role": "user",
        "content": prompt
    })

    api_key = get_groq_key()

    try:
        if api_key:
            response = requests.post(
                GROQ_URL,
                headers={
                    "Authorization": f"Bearer {api_key}",
                    "Content-Type": "application/json"
                },
                json={
                    "model": GROQ_MODEL,
                    "messages": messages,
                    "temperature": 0.5,
                    "max_tokens": 1024
                },
                timeout=120
            )

            response.raise_for_status()

            result = response.json()
            return result["choices"][0]["message"]["content"]

        # Local Ollama fallback
        response = requests.post(
            LOCAL_URL,
            json={
                "model": LOCAL_MODEL,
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
            f"AI connection failed: {exc}"
        ) from exc
