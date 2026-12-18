"""Claude names the shoe in each crop (Anthropic SDK; paid API).

Credentials: `ant auth login`, or set ANTHROPIC_API_KEY. Default model
claude-opus-5-5 at Anthropic's list price of US$4 / US$20 per million input /
output tokens (checked 2026-11). Server-side refusal fallbacks are on, so a
declined crop is retried on a fallback model instead of failing.
"""

from __future__ import annotations

import base64

from .frontier import FrontierNamer

LIST_PRICES = {"claude-opus-5-5": (4.0, 20.0)}  # US$ per million tokens (input, output)


class ClaudeNamer(FrontierNamer):
    def __init__(self, model: str = "claude-opus-5-5", effort: str = "low", brands=None, client=None,
                 price_in: float | None = None, price_out: float | None = None, fallbacks: bool = True):
        super().__init__(brands)
        if client is None:
            import anthropic

            client = anthropic.Anthropic()
        self.client, self.model, self.effort, self.fallbacks = client, model, effort, fallbacks
        listed = LIST_PRICES.get(model, (None, None))
        self.price_per_mtok = (price_in if price_in is not None else listed[0],
                               price_out if price_out is not None else listed[1])
        self.info = {"provider": "anthropic", "model": model, "effort": effort, "fallbacks": fallbacks}

    def _ask(self, jpeg: bytes) -> tuple[str, int, int]:
        request = dict(
            model=self.model,
            max_tokens=4096,  # thinking is always on for Opus 5.5 and counts toward this
            output_config={"effort": self.effort, "format": {"type": "json_schema", "schema": self.schema}},
            messages=[{"role": "user", "content": [
                {"type": "image", "source": {"type": "base64", "media_type": "image/jpeg",
                                             "data": base64.standard_b64encode(jpeg).decode("ascii")}},
                {"type": "text", "text": self.prompt},
            ]}],
        )
        if self.fallbacks:
            response = self.client.beta.messages.create(
                betas=["server-side-fallback-2026-07-01"], fallbacks="default", **request)
        else:
            response = self.client.messages.create(**request)
        usage = response.usage
        if response.stop_reason == "refusal":
            return "", usage.input_tokens, usage.output_tokens
        text = next((b.text for b in response.content if b.type == "text"), "")
        return text, usage.input_tokens, usage.output_tokens
