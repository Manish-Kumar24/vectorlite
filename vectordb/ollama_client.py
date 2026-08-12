from __future__ import annotations
from typing import List, Optional
import requests


class OllamaClient:
    """Thin wrapper around the local Ollama REST API — port of OllamaClient in main.cpp.

    Install: https://ollama.com
    Models:  ollama pull nomic-embed-text
             ollama pull llama3.2
    """

    def __init__(self, host: str = "127.0.0.1", port: int = 11434):
        self.base_url = f"http://{host}:{port}"
        self.embed_model = "nomic-embed-text"
        self.gen_model = "llama3.2"

    def is_available(self) -> bool:
        try:
            r = requests.get(f"{self.base_url}/api/tags", timeout=2)
            return r.status_code == 200
        except requests.RequestException:
            return False

    def embed(self, text: str) -> List[float]:
        """Returns [] if Ollama is not running or the model isn't pulled."""
        try:
            r = requests.post(
                f"{self.base_url}/api/embeddings",
                json={"model": self.embed_model, "prompt": text},
                timeout=30,
            )
            if r.status_code != 200:
                return []
            return r.json().get("embedding", []) or []
        except requests.RequestException:
            return []

    def generate(self, prompt: str) -> str:
        """Returns an error string if Ollama is unavailable, same as the C++ version."""
        try:
            r = requests.post(
                f"{self.base_url}/api/generate",
                json={"model": self.gen_model, "prompt": prompt, "stream": False},
                timeout=180,
            )
            if r.status_code != 200:
                return "ERROR: Ollama unavailable. Run: ollama serve"
            return r.json().get("response", "")
        except requests.RequestException:
            return "ERROR: Ollama unavailable. Run: ollama serve"
