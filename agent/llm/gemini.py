"""
Gemini implementation of the LLMClient protocol.

Uses `google-generativeai` with function calling. Translates between our
provider-agnostic Message/ToolCall types and Gemini's native types.
"""
from __future__ import annotations

import logging
import uuid

import google.generativeai as genai
from google.generativeai.types import content_types

from agent.llm.base import LLMClient, LLMResponse, Message, ToolCall
from django.conf import settings
logger = logging.getLogger(__name__)


class GeminiClient:
    """Implements LLMClient using Google's Gemini API."""

    def __init__(self, api_key: str, model_name: str):
        if not api_key:
            raise ValueError("GEMINI_API_KEY is not set")
        genai.configure(api_key=api_key)
        self.model_name = model_name

    def chat(self, messages: list[Message], tools: list[dict]) -> LLMResponse:
        """Send the conversation + tool schemas to Gemini, return its response."""
        system_text, history = self._convert_messages(messages)
        gemini_tools = self._convert_tools(tools)

        # Only include tool_config when we have tools. Otherwise Gemini rejects
        # the request with "Function calling config is set without function_declarations."
        model_kwargs = {
            "model_name": self.model_name,
            "system_instruction": system_text or None,
            "generation_config": {
                "max_output_tokens": getattr(settings, "LLM_MAX_OUTPUT_TOKENS", 4096),
                "temperature": getattr(settings, "LLM_TEMPERATURE", 0.3),
            },
        }
        if gemini_tools:
            model_kwargs["tools"] = gemini_tools
            model_kwargs["tool_config"] = {"function_calling_config": {"mode": "AUTO"}}

        model = genai.GenerativeModel(**model_kwargs)

        try:
            response = model.generate_content(history)
        except Exception:
            logger.exception("Gemini call failed")
            raise

        return self._parse_response(response)

    # ------------------------------------------------------------------ #
    # Message format translation
    # ------------------------------------------------------------------ #

    def _convert_messages(self, messages: list[Message]) -> tuple[str, list[dict]]:
        """
        Split system prompt out, convert remaining messages to Gemini format.

        Gemini wants:
          - system_instruction passed separately to GenerativeModel(...)
          - 'user' role for human messages
          - 'model' role for assistant messages
          - 'function' role for tool results

        Tool calls inside assistant messages become 'function_call' parts.
        Tool results become 'function_response' parts.
        """
        system_text = ""
        history: list[dict] = []

        for msg in messages:
            if msg.role == "system":
                system_text = (system_text + "\n\n" + msg.content).strip()
                continue

            if msg.role == "user":
                history.append({"role": "user", "parts": [{"text": msg.content}]})

            elif msg.role == "assistant":
                parts: list[dict] = []
                if msg.content:
                    parts.append({"text": msg.content})
                for tc in msg.tool_calls:
                    parts.append({
                        "function_call": {
                            "name": tc.name,
                            "args": tc.arguments,
                        }
                    })
                if parts:
                    history.append({"role": "model", "parts": parts})

            elif msg.role == "tool":
                # Gemini matches function responses to calls by NAME (not id).
                # Output is wrapped in a "response" dict — keys are arbitrary.
                history.append({
                    "role": "function",
                    "parts": [{
                        "function_response": {
                            "name": msg.tool_name,
                            "response": {"result": msg.content},
                        }
                    }],
                })

        return system_text, history

    def _convert_tools(self, tools: list[dict]) -> list:
        """
        Convert our JSON Schema tool list to Gemini's FunctionDeclaration format.

        Our schemas look like {"name": ..., "description": ..., "parameters": {...}}
        which is the same shape OpenAI uses. Gemini's library accepts this
        directly via content_types.to_tool() if wrapped in {"function_declarations": [...]}.
        """
        if not tools:
            return []
        return [{"function_declarations": tools}]

    # ------------------------------------------------------------------ #
    # Response parsing
    # ------------------------------------------------------------------ #

    def _parse_response(self, response) -> LLMResponse:
        """Pull text, tool calls, and usage from Gemini's response object.

        Defensively handles proto type quirks: empty messages with truthy
        sub-fields, MapComposite to dict conversion, and oneof field defaults.
        """
        text_parts: list[str] = []
        tool_calls: list[ToolCall] = []
        finish_reason = "stop"

        try:
            candidate = response.candidates[0]
        except (AttributeError, IndexError):
            return LLMResponse(text="", finish_reason="error")

        # Map Gemini finish reason
        gemini_finish = getattr(candidate, "finish_reason", None)
        if gemini_finish is not None:
            finish_map = {
                1: "stop",
                2: "length",
                3: "safety",
                4: "recitation",
                5: "other",
                6: "blocklist",
                7: "prohibited_content",
                8: "spii",
                9: "malformed_function_call",
                10: "malformed_function_call",
                11: "other",
                12: "other",
            }
            try:
                finish_reason = finish_map.get(int(gemini_finish), str(gemini_finish))
            except (TypeError, ValueError):
                finish_reason = str(gemini_finish)

        content = getattr(candidate, "content", None)
        parts = getattr(content, "parts", None) if content else None

        if parts:
            for part in parts:
                # --- Text part ---
                # Use try/except in case proto raises on access
                try:
                    text_value = part.text
                except Exception:
                    text_value = ""
                if text_value:
                    text_parts.append(text_value)

                # --- Function call part ---
                # Don't rely on bool(fc) — empty proto messages can be falsy
                # even when their fields are populated. Check the name field
                # directly as the source of truth.
                try:
                    fc = part.function_call
                    fc_name = fc.name if fc is not None else ""
                except Exception:
                    fc = None
                    fc_name = ""

                if fc_name:
                    # Extract args defensively. MapComposite usually supports
                    # dict(), but if it doesn't, fall back to manual iteration.
                    args: dict = {}
                    try:
                        raw_args = fc.args
                        if raw_args is not None:
                            try:
                                args = dict(raw_args)
                            except (TypeError, ValueError):
                                # Manual iteration fallback
                                args = {k: raw_args[k] for k in raw_args}
                            args = _coerce_proto(args)
                    except Exception:
                        logger.exception("Failed to parse function_call.args for %s", fc_name)
                        args = {}

                    tool_calls.append(ToolCall(
                        id=f"call_{uuid.uuid4().hex[:8]}",
                        name=fc_name,
                        arguments=args,
                    ))

        if tool_calls:
            finish_reason = "tool_calls"

        tokens_in = 0
        tokens_out = 0
        usage = getattr(response, "usage_metadata", None)
        if usage:
            tokens_in = getattr(usage, "prompt_token_count", 0) or 0
            tokens_out = getattr(usage, "candidates_token_count", 0) or 0

        text = "".join(text_parts).strip()

        if not text and not tool_calls:
            logger.warning(
                "Gemini returned empty response: finish_reason=%s, tokens_out=%d",
                finish_reason, tokens_out,
            )
            # Surface malformed-function-call as a retryable error to the agent loop.
            # Without this, the loop just sees "empty" and quits.
            if finish_reason in ("malformed_function_call", "length"):
                # Return a text response that the agent loop will see and react to.
                # This is friendlier than raising — the loop can keep going.
                text = (
                    f"[LLM_INTERNAL_ERROR: {finish_reason}] "
                    f"The previous turn could not produce a valid response. "
                    f"Try a simpler or more specific tool call next."
                )
                finish_reason = "stop"  # so the loop doesn't immediately abort

        return LLMResponse(
            text=text,
            tool_calls=tool_calls,
            tokens_input=tokens_in,
            tokens_output=tokens_out,
            finish_reason=finish_reason,
        )
def _coerce_proto(value):
    """
    Recursively convert Gemini's proto Map/List types to plain dict/list/scalars.

    Without this, dict(fc.args) gives a dict whose values are still proto types,
    and json.dumps() blows up. We coerce on the way out.
    """
    # MapComposite and similar behave like dict/list but aren't.
    if hasattr(value, "items") and callable(value.items):
        return {k: _coerce_proto(v) for k, v in value.items()}
    if hasattr(value, "__iter__") and not isinstance(value, (str, bytes)):
        try:
            return [_coerce_proto(v) for v in value]
        except TypeError:
            pass
    return value