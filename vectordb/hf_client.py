from __future__ import annotations
from typing import List
import requests


class HFInferenceClient:
    """Hosted inference via Hugging Face's Inference Providers.
    Docs: https://huggingface.co/docs/inference-providers

    Same interface as OllamaClient (is_available / embed / generate), so it's
    a drop-in swap in server.py.

    Requires an HF_TOKEN — create one (Read scope is enough) at:
    https://huggingface.co/settings/tokens

    Notes:
    - Free tier is rate-limited (roughly a few hundred requests/hour) and
      restricted to smaller models. Cold starts on a model's first call in a
      while can take 10-30s — this is normal, not a bug.
    - Model availability on the free router changes over time. If a model
      id 404s or errors, check the live catalog at
      https://huggingface.co/docs/inference-providers and swap the
      HF_EMBED_MODEL / HF_GEN_MODEL env vars — no code changes needed.
    """

    def __init__(
        self,
        token: str = "",
        embed_model: str = "sentence-transformers/all-MiniLM-L6-v2",
        gen_model: str = "meta-llama/Llama-3.2-3B-Instruct",
    ):
        self.token = token
        self.embed_model = embed_model
        self.gen_model = gen_model
        self._headers = {"Authorization": f"Bearer {token}"} if token else {}

    def is_available(self) -> bool:
        # We don't want to burn a rate-limited request just to "ping" HF,
        # so availability here just means "a token is configured".
        return bool(self.token)

    def embed(self, text: str) -> List[float]:
        if not self.token:
            return []
        url = f"https://router.huggingface.co/hf-inference/models/{self.embed_model}/pipeline/feature-extraction"
        try:
            r = requests.post(
                url,
                headers=self._headers,
                json={"inputs": text, "options": {"wait_for_model": True}},
                timeout=30,
            )
            if r.status_code != 200:
                return []
            data = r.json()
            # feature-extraction can return [dims] or [tokens][dims] depending
            # on the model's pooling config — unwrap down to a flat vector.
            vec = data
            while isinstance(vec, list) and vec and isinstance(vec[0], list):
                vec = vec[0]
            return vec if isinstance(vec, list) else []
        except requests.RequestException:
            return []

    def generate(self, prompt: str) -> str:
        if not self.token:
            return "ERROR: HF_TOKEN not set"
        url = "https://router.huggingface.co/v1/chat/completions"
        try:
            r = requests.post(
                url,
                headers=self._headers,
                json={
                    "model": self.gen_model,
                    "messages": [{"role": "user", "content": prompt}],
                },
                timeout=60,
            )
            if r.status_code != 200:
                return f"ERROR: Hugging Face inference unavailable ({r.status_code}: {r.text[:200]})"
            data = r.json()
            return data["choices"][0]["message"]["content"]
        except requests.RequestException:
            return "ERROR: Hugging Face inference unavailable"
        except (KeyError, IndexError):
            return "ERROR: unexpected response shape from Hugging Face"