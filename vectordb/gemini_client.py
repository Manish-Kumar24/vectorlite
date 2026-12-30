from __future__ import annotations
from typing import List
import requests

BASE_URL = "https://generativelanguage.googleapis.com/v1beta/models"


class GeminiClient:
    """Hosted inference via Google's Gemini API (has a free tier).

    Same interface as OllamaClient (is_available / embed / generate).

    Requires GEMINI_API_KEY, created at https://aistudio.google.com/apikey
    Model ids change over time; override them with the GEMINI_EMBED_MODEL /
    GEMINI_GEN_MODEL env vars.
    """

    def __init__(
        self,
        api_key: str = "",
        embed_model: str = "gemini-embedding-001",
        gen_model: str = "gemini-3.5-flash-lite",
    ):
        self.api_key = api_key
        self.embed_model = embed_model
        self.gen_model = gen_model
        self.last_error = ""
        self._headers = {"x-goog-api-key": api_key}

    def is_available(self) -> bool:
        # Don't spend rate limit on a ping: "available" means a key is set.
        return bool(self.api_key)

    def _post(self, url: str, body: dict) -> dict:
        """Returns the parsed response, or {} with last_error set."""
        self.last_error = ""
        if not self.api_key:
            self.last_error = "GEMINI_API_KEY not set"
            return {}
        try:
            r = requests.post(url, headers=self._headers, json=body, timeout=60)
            if r.status_code != 200:
                self.last_error = f"{r.status_code}: {r.text[:300]}"
                print(f"Gemini API error {self.last_error}")
                return {}
            return r.json()
        except (requests.RequestException, ValueError) as e:
            self.last_error = type(e).__name__
            print(f"Gemini API request failed: {e}")
            return {}

    def embed(self, text: str) -> List[float]:
        data = self._post(
            f"{BASE_URL}/{self.embed_model}:embedContent",
            {"content": {"parts": [{"text": text}]}, "output_dimensionality": 768},
        )
        return (data.get("embedding") or {}).get("values") or []

    def generate(self, prompt: str) -> str:
        data = self._post(
            f"{BASE_URL}/{self.gen_model}:generateContent",
            {"contents": [{"parts": [{"text": prompt}]}]},
        )
        try:
            parts = data["candidates"][0]["content"]["parts"]
            answer = "".join(p.get("text", "") for p in parts if not p.get("thought"))
        except (KeyError, IndexError, TypeError):
            answer = ""
        return answer or f"ERROR: Gemini unavailable ({self.last_error or 'empty response'})"
