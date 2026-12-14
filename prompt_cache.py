"""Prompt caching, for every model call the app makes.

OpenAI remembers the start of a prompt it has read for at least 30 minutes.
When the next prompt starts with exactly the same text, that part is read
from the cache: for gpt-6.1-sol it costs $0.10 instead of $2.00 per million
tokens. To benefit, each of the app's prompts has two parts:

  fixed part     the instructions, the same in every call. It comes first, has
                 at least 1,024 tokens (the minimum) and a mark at its end, so
                 exactly this part is saved and found again.
  variable part  the page or the question. It comes last and is not saved,
                 because writing to the cache costs 25% extra and no later
                 call would read it.

Without the split nothing is ever read from the cache: OpenAI then saves the
whole prompt, up to the end of the page, and the next page is different.
"""
from langchain_core.messages import SystemMessage
from langchain_core.prompts import ChatPromptTemplate

# Save only the parts that are marked, for 30 minutes after their last use.
CACHE_OPTIONS = {"mode": "explicit", "ttl": "30m"}
_END_OF_FIXED_PART = {"prompt_cache_breakpoint": {"mode": "explicit"}}


def cached_prompt(fixed, variable):
    """A LangChain prompt for the chat model; ``variable`` may hold {placeholders}."""
    return ChatPromptTemplate.from_messages(
        [
            SystemMessage(content=[{"type": "text", "text": fixed, **_END_OF_FIXED_PART}]),
            ("user", variable),
        ]
    )


def cached_decision_input(fixed, variable):
    """The same two parts as ``input`` for OpenAI's Decisions API."""
    return [
        {"role": "developer", "content": [{"type": "input_text", "text": fixed, **_END_OF_FIXED_PART}]},
        {"role": "user", "content": variable},
    ]


class TokenCount:
    """Adds up the tokens of several model calls, and how many came from the cache."""

    def __init__(self):
        self.calls = self.input = self.cached = self.written = self.output = 0

    def add_chat(self, usage):
        """Add LangChain's ``usage_metadata`` of one answer."""
        details = usage.get("input_token_details", {})
        self._add(usage["input_tokens"], details.get("cache_read"), details.get("cache_creation"), usage["output_tokens"])

    def add_decision(self, usage):
        """Add the ``usage`` of one Decisions API answer."""
        details = usage.input_tokens_details
        self._add(usage.input_tokens, details.cached_tokens, details.cache_write_tokens, usage.output_tokens)

    def _add(self, input_tokens, cached, written, output):
        self.calls += 1
        self.input += input_tokens
        self.cached += cached or 0
        self.written += written or 0
        self.output += output or 0

    def as_dict(self):
        return dict(vars(self))

    def __str__(self):
        share = f", {self.cached / self.input:.0%} of them from the cache" if self.input else ""
        return f"{self.calls} model call{'s'[:self.calls != 1]}, {self.input:,} input tokens{share}"
