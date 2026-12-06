"""Helpers for invoking parser-backed structured output chains."""

from typing import Any

from langchain_core.exceptions import OutputParserException
from langchain_core.runnables import Runnable


def invoke_output_chain(
    client: Any,
    chain: Runnable,
    values: dict[str, Any],
    output_name: str,
) -> Any:
    try:
        return client.invoke_chain(chain, values)
    except OutputParserException as error:
        raise ValueError(f"Generated {output_name} failed validation") from error
