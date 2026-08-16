"""
Audited OpenAI RAG Sampler with comprehensive logging
"""

import os
import time
import threading
from typing import Any, Dict, Optional

from openai import OpenAI
import openai

from src.custom_types import MessageList
from sampler.audited_sampler_base import AuditedSamplerBase
from src.pricing_config import calculate_cost

# Global rate limiter for OpenAI RAG API for fair comparison with other providers
_openai_rag_semaphore = threading.Semaphore(5)  # Max 5 concurrent requests


class AuditedOpenAIRAGSampler(AuditedSamplerBase):
    """
    OpenAI RAG sampler with audit logging capabilities
    """

    def __init__(
        self,
        model: str = "gpt-5.4",  # GPT-5.4 (current GA flagship-class, tier-matched to Sonnet 4.6, July 2026)
        vector_store_id: str | None = None,
        system_message: str | None = None,
        temperature: float = 0,
        max_tokens: int = 1024,
        reasoning_effort: str = "none",  # non-reasoning parity: CustomGPT backend is non-thinking Sonnet 4.6
        audit_logger=None
    ):
        super().__init__(audit_logger)
        self.client = OpenAI()
        self.model = model
        self.vector_store_id = vector_store_id or os.environ.get("OPENAI_VECTOR_STORE_ID")
        self.system_message = system_message
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.reasoning_effort = reasoning_effort
        self.provider_name = "OpenAI_RAG"

        if not self.vector_store_id:
            raise ValueError(
                "Vector store ID required. Set OPENAI_VECTOR_STORE_ID environment variable "
                "or provide vector_store_id parameter."
            )

        # Token usage tracking
        self._last_usage: Optional[Dict[str, int]] = None

    def _pack_message(self, role: str, content: Any):
        """Pack message for OpenAI API format"""
        return {"role": str(role), "content": content}

    def _make_request(self, message_list: MessageList) -> str:
        """
        Make the actual OpenAI RAG API request using Responses API
        """
        # Use global semaphore for fair comparison with other providers
        with _openai_rag_semaphore:
            # Extract the user query - usually the last user message
            user_query = None
            for message in reversed(message_list):
                if message.get("role") == "user":
                    user_query = message.get("content", "")
                    break

            if not user_query:
                raise ValueError("No user message found in message list")

            # Reset usage tracking
            self._last_usage = None

            trial = 0
            while True:
                try:
                    # Use the modern Responses API with file search
                    create_kwargs = {
                        "input": user_query,
                        "model": self.model,
                        "tools": [{
                            "type": "file_search",
                            "vector_store_ids": [self.vector_store_id],
                        }],
                        "temperature": self.temperature,
                        "max_output_tokens": self.max_tokens,
                        # Non-reasoning parity: CustomGPT backend is non-thinking Sonnet 4.6
                        "reasoning": {"effort": self.reasoning_effort},
                    }
                    # Pass system message as instructions (controls RAG behavior)
                    if self.system_message:
                        create_kwargs["instructions"] = self.system_message
                    response = self.client.responses.create(**create_kwargs)

                    # Capture token usage from Responses API
                    # Note: GPT-5.1 uses adaptive reasoning - reasoning_tokens are INCLUDED
                    # in output_tokens, not separate like Gemini's thoughts_tokens
                    if hasattr(response, 'usage') and response.usage:
                        input_tokens = getattr(response.usage, 'input_tokens', 0) or 0
                        output_tokens = getattr(response.usage, 'output_tokens', 0) or 0

                        # Extract detailed token breakdowns for audit transparency
                        reasoning_tokens = 0
                        cached_tokens = 0

                        if hasattr(response.usage, 'output_tokens_details'):
                            otd = response.usage.output_tokens_details
                            if hasattr(otd, 'reasoning_tokens'):
                                reasoning_tokens = otd.reasoning_tokens or 0

                        if hasattr(response.usage, 'input_tokens_details'):
                            itd = response.usage.input_tokens_details
                            if hasattr(itd, 'cached_tokens'):
                                cached_tokens = itd.cached_tokens or 0

                        self._last_usage = {
                            "prompt_tokens": input_tokens,
                            "completion_tokens": output_tokens,
                            "total_tokens": input_tokens + output_tokens,
                            # Additional details for audit (reasoning tokens are INCLUDED in output_tokens)
                            "reasoning_tokens": reasoning_tokens,  # Part of output_tokens, not additional
                            "cached_tokens": cached_tokens,  # Could reduce costs (cached = 75% cheaper)
                            "visible_output_tokens": output_tokens - reasoning_tokens  # Actual response text
                        }

                    # Extract the response content
                    if response.output:
                        # Find the message output in the response
                        for output_item in response.output:
                            if hasattr(output_item, 'type') and output_item.type == 'message':
                                if hasattr(output_item, 'content'):
                                    response_text = ""
                                    for content_block in output_item.content:
                                        if hasattr(content_block, 'text'):
                                            response_text += content_block.text
                                    return response_text.strip()

                    # Fallback - try to get any text from the response
                    if hasattr(response, 'text'):
                        return response.text.strip()

                    return ""

                except openai.BadRequestError as e:
                    print(f"Bad Request Error: {e}")
                    return ""

                except Exception as e:
                    exception_backoff = min(2**trial, 4)  # Cap at 4 seconds
                    print(f"RAG exception, retrying {trial} after {exception_backoff} sec: {e}")
                    time.sleep(exception_backoff)
                    trial += 1

                    if trial > 2:  # Only 2 retries
                        print(f"Max retries exceeded, returning empty response")
                        return ""

    def _get_request_data(self, message_list: MessageList) -> Dict[str, Any]:
        """Get request data for audit logging"""
        # Extract user query for logging
        user_query = None
        for message in reversed(message_list):
            if message.get("role") == "user":
                user_query = message.get("content", "")
                break

        return {
            "model": self.model,
            "temperature": self.temperature,
            "max_tokens": self.max_tokens,
            "vector_store_id": self.vector_store_id,
            "user_query": user_query,
            "messages": message_list,
            "system_message": self.system_message,
            "provider_type": "rag",
            "tools": [{
                "type": "file_search",
                "vector_store_ids": [self.vector_store_id],
            }]
        }

    def _get_metadata(self) -> Dict[str, Any]:
        """Get additional metadata for logging including token usage and cost"""
        metadata = {
            "provider_type": "rag",
            "uses_rag": True,
            "vector_store_id": self.vector_store_id,
            "api_endpoint": "responses.create"
        }

        # Add token usage if available
        if self._last_usage:
            metadata["token_usage"] = self._last_usage
            # Calculate cost
            cost = calculate_cost(
                self.model,
                self._last_usage.get("prompt_tokens", 0),
                self._last_usage.get("completion_tokens", 0)
            )
            metadata["estimated_cost_usd"] = cost

        return metadata