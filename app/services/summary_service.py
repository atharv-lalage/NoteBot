"""Summary generation using a LangChain Pydantic output parser."""

from langchain_core.output_parsers import PydanticOutputParser
from langchain_core.prompts import PromptTemplate

from app.generation.llm_client import GeminiClient
from app.schemas import Summary
from app.services.structured_output import invoke_output_chain

_SUMMARY_PROMPT = PromptTemplate.from_template(
    """Analyze the notes below and return a summary with these fields:
title (string), summary (string), key_topics (array of strings), difficulty (one of
beginner, intermediate, advanced), and study_tips (array of strings).
Follow these output-format instructions exactly:
{format_instructions}

NOTES:
{notes}"""
)


class SummaryService:
    def __init__(self, client: GeminiClient):
        self.client = client
        self.parser = PydanticOutputParser(pydantic_object=Summary)

    def generate(self, notes: str) -> Summary:
        chain = _SUMMARY_PROMPT | self.client.model | self.parser
        return invoke_output_chain(
            self.client,
            chain,
            {
                "notes": notes,
                "format_instructions": self.parser.get_format_instructions(),
            },
            "Summary",
        )
