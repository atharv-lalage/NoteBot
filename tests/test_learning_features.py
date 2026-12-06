from typing import Any

import pytest
from langchain_core.messages import AIMessage
from langchain_core.runnables import RunnableLambda

from app.schemas import Flashcard, Quiz, QuizQuestion, Summary
from app.services.flashcard_service import FlashcardService
from app.services.quiz_service import QuizService
from app.services.summary_service import SummaryService


class FakeClient:
    def __init__(self, payload: str) -> None:
        self.prompts: list[str] = []
        self.model = RunnableLambda(self._respond)
        self.payload = payload

    def _respond(self, prompt: Any) -> AIMessage:
        self.prompts.append(prompt.to_string())
        return AIMessage(content=self.payload)

    def invoke_chain(self, chain: RunnableLambda, values: dict[str, object]) -> object:
        return chain.invoke(values)


def test_summary_output_is_pydantic_validated() -> None:
    client = FakeClient(
        '{"title":"Systems","summary":"A review","key_topics":["Processes"],'
        '"difficulty":"beginner","study_tips":["Review scheduling"]}'
    )
    result = SummaryService(client).generate("notes")

    assert isinstance(result, Summary)
    assert result.title == "Systems"
    assert result.difficulty == "beginner"
    assert "Follow these output-format instructions exactly:" in client.prompts[0]
    assert "key_topics" in client.prompts[0]


def test_malformed_summary_output_raises_clear_validation_error() -> None:
    with pytest.raises(ValueError, match="Generated Summary failed validation"):
        SummaryService(FakeClient("not valid JSON")).generate("notes")


def test_flashcards_include_difficulty_and_source_pages() -> None:
    result = FlashcardService(
        FakeClient(
            '{"flashcards":[{"question":"What is a process?","answer":"A program in execution",'
            '"difficulty":"easy","source_pages":[2]}]}'
        )
    ).generate("notes", 1)

    assert isinstance(result[0], Flashcard)
    assert result[0].difficulty == "easy"
    assert result[0].source_pages == [2]


def test_flashcards_reject_wrong_generated_count() -> None:
    with pytest.raises(ValueError, match="exactly 2 cards"):
        FlashcardService(
            FakeClient(
                '{"flashcards":[{"question":"What is a process?","answer":"A program",'
                '"difficulty":"easy","source_pages":[2]}]}'
            )
        ).generate("notes", 2)


def test_quiz_generation_returns_validated_quiz() -> None:
    quiz = QuizService(
        FakeClient(
            '{"questions":[{"question":"Which option?","question_type":"multiple_choice",'
            '"options":["A","B"],"correct_answer":"A","explanation":"A is supported.",'
            '"difficulty":"easy","source_pages":[1]}]}'
        )
    ).generate("notes", 1)

    assert isinstance(quiz, Quiz)
    assert quiz.questions[0].correct_answer == "A"
    assert quiz.questions[0].source_pages == [1]


def test_quiz_validates_answers_and_calculates_score() -> None:
    quiz = Quiz(
        questions=[
            QuizQuestion(
                question="Which option?",
                question_type="multiple_choice",
                options=["A", "B"],
                correct_answer="A",
                explanation="A is correct.",
                source_pages=[1],
            ),
            QuizQuestion(
                question="Name it.",
                question_type="short_answer",
                correct_answer="virtual memory",
                explanation="It manages memory.",
                source_pages=[3],
            ),
        ]
    )

    score = QuizService.score(quiz, {0: "A", 1: "Virtual   Memory"})

    assert score.score == 2
    assert score.total == 2
    assert score.percentage == 100
    assert score.correct_answers == [0, 1]


def test_quiz_rejects_invalid_multiple_choice_output() -> None:
    with pytest.raises(ValueError, match="valid options"):
        QuizService(
            FakeClient(
                '{"questions":[{"question":"Q","question_type":"multiple_choice",'
                '"options":["A","B"],"correct_answer":"C","explanation":"E",'
                '"difficulty":"easy","source_pages":[1]}]}'
            )
        ).generate("notes", 1)


def test_quiz_rejects_wrong_question_count() -> None:
    with pytest.raises(ValueError, match="exactly 2 questions"):
        QuizService(
            FakeClient(
                '{"questions":[{"question":"Q","question_type":"short_answer",'
                '"options":[],"correct_answer":"A","explanation":"E",'
                '"difficulty":"easy","source_pages":[1]}]}'
            )
        ).generate("notes", 2)


def test_quiz_rejects_options_for_short_answer() -> None:
    with pytest.raises(ValueError, match="must not include options"):
        QuizService(
            FakeClient(
                '{"questions":[{"question":"Q","question_type":"short_answer",'
                '"options":["A"],"correct_answer":"A","explanation":"E",'
                '"difficulty":"easy","source_pages":[1]}]}'
            )
        ).generate("notes", 1)
