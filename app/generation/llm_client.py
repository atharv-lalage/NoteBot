"""LangChain Gemini generation adapter and Google Gemini embedding client."""

import time
from collections.abc import Iterator
from types import SimpleNamespace
from typing import Any, Callable, Optional

from google import genai
from google.genai.errors import APIError, ClientError, ServerError
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_core.runnables import Runnable
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_google_genai.chat_models import ChatGoogleGenerativeAIError

from app.config import settings

_GENERATION_ERRORS = (APIError, ChatGoogleGenerativeAIError)


class GeminiAPIError(RuntimeError):
    """A Gemini generation error with a user-facing, actionable message."""


class GeminiClient:
    def __init__(self, api_key: Optional[str] = None):
        key = api_key or settings.gemini_api_key
        if not key:
            raise ValueError("GEMINI_API_KEY is not configured")
        self._client = genai.Client(api_key=key)
        self._model = ChatGoogleGenerativeAI(
            model=settings.chat_model,
            google_api_key=key,
            max_retries=1,
        )

    @property
    def model(self) -> ChatGoogleGenerativeAI:
        return self._model

    def _call(self, operation: Callable[..., Any], *args: Any, **kwargs: Any) -> Any:
        for attempt in range(settings.max_retries):
            try:
                return operation(*args, **kwargs)
            except (ClientError, ServerError):
                if attempt == settings.max_retries - 1:
                    raise
                time.sleep((attempt + 1) * 3)

    @staticmethod
    def _request(
        kwargs: dict[str, Any],
    ) -> tuple[list[Any], dict[str, Any]]:
        requested_model = kwargs.pop("model", None)
        if requested_model is not None and requested_model != settings.chat_model:
            raise ValueError(
                f"Requested Gemini model {requested_model!r} does not match "
                f"configured CHAT_MODEL {settings.chat_model!r}"
            )

        contents = kwargs.pop("contents")
        config = kwargs.pop("config", None)
        if kwargs:
            unexpected = ", ".join(sorted(kwargs))
            raise TypeError(f"Unexpected Gemini request options: {unexpected}")
        if not isinstance(contents, str):
            raise TypeError("Gemini text-generation contents must be a string")

        messages: list[Any] = []
        system_instruction = getattr(config, "system_instruction", None)
        if system_instruction:
            messages.append(SystemMessage(content=system_instruction))
        messages.append(HumanMessage(content=contents))

        options: dict[str, Any] = {}
        for name in ("response_mime_type", "response_schema"):
            value = getattr(config, name, None)
            if value is not None:
                options[name] = value
        return messages, options

    @staticmethod
    def _text_from_content(content: Any) -> str:
        if isinstance(content, str):
            return content
        if not isinstance(content, list):
            return ""
        return "".join(
            block["text"]
            for block in content
            if isinstance(block, dict)
            and block.get("type") == "text"
            and isinstance(block.get("text"), str)
        )

    @staticmethod
    def _api_error(error: Exception) -> GeminiAPIError:
        model = settings.chat_model
        details = str(error)
        if isinstance(error, APIError) and error.code in {400, 401, 403, 404}:
            message = (
                f"Gemini API rejected configured model {model!r} or its credentials. "
                f"Check CHAT_MODEL, GEMINI_API_KEY, and model access. Details: {details}"
            )
        elif isinstance(error, ChatGoogleGenerativeAIError):
            message = (
                f"Gemini API rejected a generation request for configured model "
                f"{model!r}. Details: {details}"
            )
        else:
            message = (
                "The Gemini model is temporarily unavailable. "
                "Please try again in a moment."
            )
        return GeminiAPIError(message)

    def _invoke_with_retry(self, operation: Callable[[], Any]) -> Any:
        retries = max(1, settings.max_retries)
        for attempt in range(retries):
            try:
                return operation()
            except _GENERATION_ERRORS as error:
                if attempt == retries - 1:
                    raise self._api_error(error) from error
                time.sleep((attempt + 1) * 3)
        raise RuntimeError("Gemini generation retry loop exited unexpectedly")

    def invoke_chain(self, chain: Runnable, values: dict[str, Any]) -> Any:
        return self._invoke_with_retry(lambda: chain.invoke(values))

    def generate(self, **kwargs: Any) -> Any:
        messages, options = self._request(kwargs)
        response = self._invoke_with_retry(
            lambda: self._model.invoke(messages, **options)
        )
        return SimpleNamespace(text=self._text_from_content(response.content))

    def stream(self, **kwargs: Any) -> Iterator[Any]:
        messages, options = self._request(kwargs)
        retries = max(1, settings.max_retries)
        for attempt in range(retries):
            emitted_text = False
            try:
                for chunk in self._model.stream(messages, **options):
                    text = self._text_from_content(chunk.content)
                    if text:
                        emitted_text = True
                        yield SimpleNamespace(text=text)
                return
            except _GENERATION_ERRORS as error:
                if emitted_text or attempt == retries - 1:
                    raise self._api_error(error) from error
                time.sleep((attempt + 1) * 3)

    def embed_content(self, **kwargs: Any) -> Any:
        return self._call(self._client.models.embed_content, **kwargs)
