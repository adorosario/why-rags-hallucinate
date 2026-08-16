"""
Claude and Gemini judge samplers for the cross-family judge panel.

Both return raw text (expected to be JSON) like ChatCompletionSampler, so the
panel can parse all three judges' verdicts uniformly. Non-reasoning
configuration on every judge (thinking/reasoning disabled).

Judge model choices (2026-07):
- Claude: claude-sonnet-5 — same $3/$15 pricing as Sonnet 4.6 (intro $2/$10
  through 2026-08-31). Deliberately a different model from the CustomGPT
  backend pin (Sonnet 4.6), so no provider's backend is also a judge.
  Sonnet 5 rejects non-default temperature, so it is omitted; thinking is
  explicitly disabled (on-by-default otherwise).
- Gemini: gemini-3.1-pro-preview — current Pro flagship (gemini-3-pro-preview
  was retired by Google), non-thinking configuration. Google exposes Pro only
  with a -preview suffix; document this caveat in the paper.
"""

import os
import re
import threading
import time
from typing import Any

from src.custom_types import MessageList, SamplerBase

# Gemini API enforces per-minute quotas; without throttling, 8 parallel
# questions x 3 judges exhausts it (observed: 458x 429 in gauntlet iter 1).
# Cap concurrent Gemini judge calls the same way provider samplers do.
_gemini_judge_semaphore = threading.Semaphore(3)

JUDGE_JSON_INSTRUCTION = (
    "Respond ONLY with a JSON object (no markdown fences, no prose) with keys: "
    '"reasoning" (string), "grade" ("A" for CORRECT or "B" for INCORRECT), '
    '"confidence" (number 0.0-1.0), "consistency_check" (string).'
)


class ClaudeJudgeSampler(SamplerBase):
    """Anthropic Claude judge (non-reasoning: thinking disabled; temperature
    omitted — Sonnet 5 rejects non-default sampling parameters)."""

    def __init__(
        self,
        model: str = "claude-sonnet-5",
        max_tokens: int = 2048,
    ):
        import anthropic
        self.client = anthropic.Anthropic()
        self.model = model
        self.max_tokens = max_tokens
        self.system_message = JUDGE_JSON_INSTRUCTION

    def _pack_message(self, role: str, content: Any):
        return {"role": str(role), "content": content}

    def __call__(self, message_list: MessageList) -> str:
        import anthropic
        max_retries = 3
        for attempt in range(max_retries):
            try:
                response = self.client.messages.create(
                    model=self.model,
                    max_tokens=self.max_tokens,
                    thinking={"type": "disabled"},
                    system=self.system_message,
                    messages=[m for m in message_list if m.get("role") != "system"],
                )
                return next(
                    (b.text for b in response.content if b.type == "text"), ""
                )
            except (anthropic.RateLimitError, anthropic.InternalServerError, anthropic.APIConnectionError) as e:
                if attempt == max_retries - 1:
                    raise
                delay = 2.0 * (2 ** attempt)
                print(f"Claude judge retry {attempt + 1}/{max_retries} in {delay}s: {e}")
                time.sleep(delay)


class GeminiJudgeSampler(SamplerBase):
    """Google Gemini judge (non-thinking config, temperature 0, JSON mime type)."""

    def __init__(
        self,
        # gemini-3-flash-preview: deliberately a DIFFERENT model from the
        # Gemini RAG provider (gemini-3.6-flash) — avoids same-model judge
        # contamination AND keeps judge/provider in separate per-model daily
        # quota buckets (10k each); 3.1-pro's 250/day cap made it unusable
        model: str = "gemini-3-flash-preview",
        temperature: float = 0.0,
        api_key: str = None,
    ):
        from google import genai
        from google.genai import types
        # Explicit HTTP timeout: a hung call would otherwise hold the judge
        # semaphore forever and stall every panel grading (observed in
        # gauntlet iteration 2 — 82 min with zero progress)
        self.client = genai.Client(
            api_key=api_key or os.environ.get("GEMINI_API_KEY"),
            http_options=types.HttpOptions(timeout=120_000),  # ms
        )
        self.model = model
        self.temperature = temperature
        self.system_message = JUDGE_JSON_INSTRUCTION

    def _pack_message(self, role: str, content: Any):
        return {"role": str(role), "content": content}

    def __call__(self, message_list: MessageList) -> str:
        from google.genai import types
        prompt = "\n\n".join(
            m.get("content", "") for m in message_list if m.get("role") != "system"
        )
        config = types.GenerateContentConfig(
            temperature=self.temperature,
            response_mime_type="application/json",
            system_instruction=self.system_message,
        )
        max_retries = 5
        for attempt in range(max_retries):
            try:
                with _gemini_judge_semaphore:
                    response = self.client.models.generate_content(
                        model=self.model, contents=prompt, config=config
                    )
                return response.text or ""
            except Exception as e:
                if attempt == max_retries - 1:
                    raise
                msg = str(e)
                if "429" in msg or "RESOURCE_EXHAUSTED" in msg:
                    # Per-minute quota: honor the server's retryDelay if present
                    # but CAP it — daily-quota responses suggest hours-long
                    # delays that would freeze worker threads
                    m = re.search(r"retry.?delay[\"':\s]+(\d+)", msg, re.IGNORECASE)
                    delay = min(float(m.group(1)) + 2, 60.0) if m else min(20.0 * (attempt + 1), 60.0)
                else:
                    delay = 2.0 * (2 ** attempt)
                print(f"Gemini judge retry {attempt + 1}/{max_retries} in {delay:.0f}s: {msg[:120]}")
                time.sleep(delay)
