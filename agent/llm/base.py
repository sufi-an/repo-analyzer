"""
Provider-agnostic LLM client interface.

The agent loop talks to this protocol — never directly to Gemini, OpenAI,
or Claude. Swapping providers is implementing one new file under agent/llm/.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Protocol


@dataclass
class Message:
    """A single message in the conversation history."""
    role: str  # 'system' | 'user' | 'assistant' | 'tool'
    content: str = ""
    # For 'assistant' messages that requested tool calls
    tool_calls: list["ToolCall"] = field(default_factory=list)
    # For 'tool' messages — the result of a tool call
    tool_call_id: str | None = None
    tool_name: str | None = None


@dataclass
class ToolCall:
    """One tool invocation requested by the LLM."""
    id: str
    name: str
    arguments: dict[str, Any]


@dataclass
class LLMResponse:
    """What the LLM returns from a single chat() call."""
    # Free-form text the model produced (may be empty if it only called tools)
    text: str = ""
    # Tool calls the model wants to make this turn
    tool_calls: list[ToolCall] = field(default_factory=list)
    # Token usage — providers track this differently, we normalize to two ints
    tokens_input: int = 0
    tokens_output: int = 0
    # Why the model stopped: 'tool_calls' | 'stop' | 'length' | 'error' | etc.
    finish_reason: str = ""


class LLMClient(Protocol):
    """
    What the agent loop expects from any LLM provider.

    chat() takes the full message history (the loop manages it) plus the
    tool schemas (from the registry), and returns the model's next response.
    """

    def chat(
        self,
        messages: list[Message],
        tools: list[dict],   # JSON Schema list, registry-provided
    ) -> LLMResponse:
        ...