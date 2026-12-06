"""Flashcard generation use case."""

from langchain_core.output_parsers import PydanticOutputParser
from langchain_core.prompts import PromptTemplate
from pydantic import BaseModel, Field

from app.generation.llm_client import GeminiClient
from app.schemas import Flashcard
from app.services.structured_output import invoke_output_chain


class FlashcardSet(BaseModel):
    flashcards: list[Flashcard] = Field(min_length=1)


_FLASHCARD_PROMPT = PromptTemplate.from_template(
    """Generate exactly {count} flashcards from these notes. Each card must include
question, answer, difficulty, and source_pages. source_pages must contain only integer
page numbers present in the [Document page N] markers. Do not include email addresses,
authors, or any other values in source_pages.
Follow these output-format instructions exactly:
{format_instructions}

NOTES:
{notes}"""
)


class FlashcardService:
    def __init__(self, client: GeminiClient):
        self.client = client
        self.parser = PydanticOutputParser(pydantic_object=FlashcardSet)

    def generate(self, notes: str, count: int = 5) -> list[Flashcard]:
        chain = _FLASHCARD_PROMPT | self.client.model | self.parser
        flashcard_set = invoke_output_chain(
            self.client,
            chain,
            {
                "count": count,
                "notes": notes,
                "format_instructions": self.parser.get_format_instructions(),
            },
            "FlashcardSet",
        )
        if len(flashcard_set.flashcards) != count:
            raise ValueError(f"Generated flashcards must contain exactly {count} cards")
        return flashcard_set.flashcards
