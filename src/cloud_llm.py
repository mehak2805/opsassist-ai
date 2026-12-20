
import os
import requests
import streamlit as st

GROQ_MODEL = "openai/gpt-oss-120b"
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
    messages = list(conversation_history or [])
    messages.append({
        "role": "user",
        "content": prompt
    })

    api_key = get_groq_key()

    if not api_key:
        raise RuntimeError("GROQ_API_KEY is missing.")

    try:
        response = requests.post(
            GROQ_URL,
            headers={
                "Authorization": f"Bearer {api_key.strip()}",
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

        if not response.ok:
            raise RuntimeError(
                f"Groq API Error {response.status_code}: "
                f"{response.text[:500]}"
            )

        result = response.json()
        return result["choices"][0]["message"]["content"]

    except requests.RequestException as exc:
        raise RuntimeError(
            f"Groq connection failed: {exc}"
        ) from exc
