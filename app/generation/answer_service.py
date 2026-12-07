"""Answer generation from retrieved context."""

from collections.abc import Iterator
import re

from google.genai import types

from app.config import settings
from app.generation.llm_client import GeminiAPIError, GeminiClient
from app.generation.prompts import (
    CASUAL_SYSTEM_INSTRUCTION,
    GROUNDING_SYSTEM_INSTRUCTION,
    REFUSAL_MESSAGE,
    casual_prompt,
    chat_prompt,
    format_context,
    query_rewrite_prompt,
    QUERY_REWRITE_SYSTEM_INSTRUCTION,
)
from app.schemas import ChatResponse, SearchResult

_CASUAL_MESSAGES = {
    "hi",
    "hello",
    "hey",
    "hiya",
    "hi there",
    "hello there",
    "hey there",
    "good morning",
    "good afternoon",
    "good evening",
    "how are you",
    "thanks",
    "thank you",
    "thanks a lot",
    "thank you so much",
    "appreciate it",
    "ok",
    "okay",
    "got it",
    "understood",
    "great",
    "cool",
    "bye",
    "goodbye",
}
_CASUAL_OPENERS = {
    "appreciate",
    "bye",
    "cool",
    "good",
    "got",
    "great",
    "hello",
    "hey",
    "hi",
    "hiya",
    "ok",
    "okay",
    "thank",
    "thanks",
}
_CASUAL_WORDS = {
    "a",
    "afternoon",
    "appreciate",
    "are",
    "bye",
    "cool",
    "evening",
    "good",
    "goodbye",
    "got",
    "great",
    "hello",
    "hey",
    "hi",
    "hiya",
    "how",
    "it",
    "later",
    "lot",
    "morning",
    "much",
    "ok",
    "okay",
    "see",
    "so",
    "thank",
    "thanks",
    "there",
    "understood",
    "you",
}
_FOLLOW_UP_REFERENCE = re.compile(
    r"\b(?:it|they|them|their|its|he|she|former|latter|previous|above|same)\b"
    r"|\b(?:this|that|these|those)\s+(?:mean|means|refer|refers|work|does|do|is|was|are|were)\b"
    r"|\b(?:first|second|third|next|last|other)\s+one\b"
    r"|\b(?:this|that|these|those|one|ones)\s*[?.!]*$"
)
_FOLLOW_UP_PHRASE = re.compile(
    r"^(?:and\s+)?(?:what|how)\s+about\b"
    r"|^(?:tell me more|explain further|elaborate|go deeper|expand on that)\b"
)


def _normalize_question(question: str) -> str:
    return " ".join(re.sub(r"[^\w\s]+", " ", question.casefold()).split())


class AnswerService:
    def __init__(self, client: GeminiClient):
        self.client = client

    def rewrite_query(self, question: str, history: str = "") -> str:
        normalized = _normalize_question(question)
        if not history.strip() or not self._needs_query_rewrite(normalized):
            return question.strip()
        response = self.client.generate(
            model=settings.chat_model,
            contents=query_rewrite_prompt(question, history),
            config=types.GenerateContentConfig(
                system_instruction=QUERY_REWRITE_SYSTEM_INSTRUCTION,
            ),
        )
        rewritten = (response.text or "").strip()
        if not rewritten:
            raise ValueError("Query rewriting returned an empty query")
        return rewritten

    def classify_intent(self, question: str, history: str = "") -> str:
        normalized = _normalize_question(question)
        words = normalized.split()
        obvious_social_message = (
            len(words) <= 8
            and bool(words)
            and words[0] in _CASUAL_OPENERS
            and all(word in _CASUAL_WORDS for word in words)
        )
        return (
            "CASUAL"
            if normalized in _CASUAL_MESSAGES or obvious_social_message
            else "NOTES"
        )

    @staticmethod
    def _needs_query_rewrite(question: str) -> bool:
        words = question.split()
        if not words:
            return False
        if len(words) <= 2 and words[0] in {"why", "how", "what", "which"}:
            return True
        return bool(
            _FOLLOW_UP_REFERENCE.search(question)
            or _FOLLOW_UP_PHRASE.search(question)
        )

    def stream_casual(self, question: str, history: str = "") -> Iterator[str]:
        try:
            response = self.client.stream(
                model=settings.chat_model,
                contents=casual_prompt(question, history),
                config=types.GenerateContentConfig(
                    system_instruction=CASUAL_SYSTEM_INSTRUCTION,
                ),
            )
            for chunk in response:
                if chunk.text:
                    yield chunk.text
        except GeminiAPIError as error:
            raise RuntimeError(str(error)) from error

    def stream_answer(
        self, question: str, sources: list[SearchResult], history: str = ""
    ) -> Iterator[str]:
        if not sources:
            yield REFUSAL_MESSAGE
            return
        try:
            response = self.client.stream(
                model=settings.chat_model,
                contents=chat_prompt(format_context(sources), history, question),
                config=types.GenerateContentConfig(
                    system_instruction=GROUNDING_SYSTEM_INSTRUCTION,
                ),
            )
            for chunk in response:
                if chunk.text:
                    yield chunk.text
        except GeminiAPIError as error:
            raise RuntimeError(str(error)) from error

    def answer(
        self, question: str, sources: list[SearchResult], history: str = ""
    ) -> ChatResponse:
        content = self.validate_answer("".join(self.stream_answer(question, sources, history)))
        return ChatResponse(content, sources)
    @staticmethod
    def validate_answer(content: str) -> str:
        normalized = content.strip()
        if not normalized or normalized.lower().startswith("i could not find"):
            return REFUSAL_MESSAGE
        return normalized
