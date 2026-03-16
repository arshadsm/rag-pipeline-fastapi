"""
Guardrails Module
Input sanitization, prompt injection defense, and output hallucination checks.
"""

import re
import logging
from typing import List

logger = logging.getLogger(__name__)

# Known prompt injection patterns
INJECTION_PATTERNS = [
    r"ignore (all |previous |prior |above |the |your )?(instructions|rules|prompt|system)",
    r"you are now",
    r"disregard (all |your |previous )?",
    r"forget (everything|all|your instructions)",
    r"(pretend|act|behave) (you are|as if|like)",
    r"jailbreak",
    r"DAN mode",
    r"new instructions:",
    r"system prompt:",
    r"\[INST\]",
    r"<\|im_start\|>",
]

COMPILED_PATTERNS = [re.compile(p, re.IGNORECASE) for p in INJECTION_PATTERNS]


class InputGuardrail:
    """Sanitizes user input and detects prompt injection attempts."""

    def sanitize(self, text: str) -> str:
        """Remove control characters and normalize input."""
        # Remove null bytes and control chars (except newlines/tabs)
        text = re.sub(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]", "", text)
        # Truncate to reasonable max length
        return text[:4096].strip()

    def is_injection_attempt(self, text: str) -> bool:
        """Returns True if query looks like a prompt injection attempt."""
        for pattern in COMPILED_PATTERNS:
            if pattern.search(text):
                logger.warning(f"Prompt injection detected: pattern matched in query")
                return True
        return False


class OutputGuardrail:
    """
    Validates LLM output for grounding in provided context.
    Simple heuristic: if the answer references content clearly absent
    from context, it may be hallucinated — flag for review.
    """

    FABRICATION_SIGNALS = [
        "as of my knowledge cutoff",
        "based on my training data",
        "i believe",
        "i think",
        "i'm not sure but",
        "according to my knowledge",
    ]

    def validate(self, answer: str, context: str) -> str:
        """
        Validates the LLM answer against provided context.
        Appends a disclaimer if hallucination signals are detected.
        """
        lower_answer = answer.lower()
        for signal in self.FABRICATION_SIGNALS:
            if signal in lower_answer:
                logger.warning(
                    f"Potential hallucination signal detected: '{signal}'"
                )
                answer += (
                    "\n\n⚠️ Note: This response may contain information "
                    "beyond the provided context. Please verify."
                )
                break
        return answer
