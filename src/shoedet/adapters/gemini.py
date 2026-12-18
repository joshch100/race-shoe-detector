"""Gemini names the shoe in each crop (Google Gen AI SDK; paid API).

Credentials: GEMINI_API_KEY (or GOOGLE_API_KEY). There is no default model: pass
--opt gemini.model=<model id>, plus --opt gemini.price_in=... --opt
gemini.price_out=... (US$ per million tokens) for costs. Not yet run against the
live API.
"""

from __future__ import annotations

from .frontier import FrontierNamer


class GeminiNamer(FrontierNamer):
    def __init__(self, model: str | None = None, brands=None, client=None,
                 price_in: float | None = None, price_out: float | None = None):
        if not model:
            raise ValueError("gemini needs a model: --opt gemini.model=<model id>")
        super().__init__(brands)
        if client is None:
            from google import genai

            client = genai.Client()
        self.client, self.model = client, model
        self.price_per_mtok = (price_in, price_out)
        self.info = {"provider": "google", "model": model}

    def _ask(self, jpeg: bytes) -> tuple[str, int, int]:
        response = self.client.models.generate_content(
            model=self.model,
            contents=[{"role": "user", "parts": [
                {"inline_data": {"mime_type": "image/jpeg", "data": jpeg}},
                {"text": self.prompt},
            ]}],
            config={"response_mime_type": "application/json", "response_schema": self.schema},
        )
        meta = response.usage_metadata
        return response.text or "", meta.prompt_token_count or 0, meta.candidates_token_count or 0
