"""GPT names the shoe in each crop (OpenAI SDK; paid API).

Credentials: OPENAI_API_KEY. There is no default model: pass
--opt gpt.model=<model id>, and --opt gpt.price_in=... --opt gpt.price_out=...
(US$ per million tokens) to get costs. Uses Chat Completions with a strict JSON
schema; not yet run against the live API.
"""

from __future__ import annotations

import base64

from .frontier import FrontierNamer


class GptNamer(FrontierNamer):
    def __init__(self, model: str | None = None, brands=None, client=None,
                 price_in: float | None = None, price_out: float | None = None):
        if not model:
            raise ValueError("gpt needs a model: --opt gpt.model=<model id>")
        super().__init__(brands)
        if client is None:
            from openai import OpenAI

            client = OpenAI()
        self.client, self.model = client, model
        self.price_per_mtok = (price_in, price_out)
        self.info = {"provider": "openai", "model": model}

    def _ask(self, jpeg: bytes) -> tuple[str, int, int]:
        url = "data:image/jpeg;base64," + base64.standard_b64encode(jpeg).decode("ascii")
        response = self.client.chat.completions.create(
            model=self.model,
            messages=[{"role": "user", "content": [
                {"type": "text", "text": self.prompt},
                {"type": "image_url", "image_url": {"url": url}},
            ]}],
            response_format={"type": "json_schema",
                             "json_schema": {"name": "shoe_brand", "schema": self.schema, "strict": True}},
        )
        text = response.choices[0].message.content or ""
        return text, response.usage.prompt_tokens, response.usage.completion_tokens
