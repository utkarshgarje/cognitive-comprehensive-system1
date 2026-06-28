from langchain_core.prompts import PromptTemplate, ChatPromptTemplate
from langchain_core.language_models import BaseLanguageModel
from langchain_core.runnables import Runnable

from langchain_core.output_parsers import (
    StrOutputParser,
    JsonOutputParser,
    PydanticOutputParser
)

from pydantic import BaseModel, Field

from rag.data_models import (
    FlashCard,
    FlashCards,
    QuestionAndAnswer,
    QuestionsAndAnswers,
    Subjects
)

from .prompts import (
    CLEAN_TRANSCRIPT_TEMPLATE,
    FLASHCARDS_TEMPLATE,
    QUIZ_TEMPLATE,
    MEDQUIZ_TEMPLATE,
    DIFQUIZ_TEMPLATE,
    SUBJECTS_TEMPLATE,
    TRANSCRIPT_SUMMARY_TEMPLATE
)


def create_chat_chain(llm: BaseLanguageModel) -> Runnable:
    """
    General chat chain.
    Returns plain text response.
    """
    prompt = ChatPromptTemplate.from_messages([
        ("system", "You are a helpful assistant."),
        ("user", "{input}")
    ])

    chain = (
        prompt
        | llm
        | StrOutputParser()
    ).with_config(
        run_name="ChatChain"
    )

    return chain


def create_transcript_summary_chain(llm: BaseLanguageModel) -> Runnable:
    """
    Generates transcript summary.
    Returns plain text summary.
    """
    chain = (
        PromptTemplate.from_template(
            TRANSCRIPT_SUMMARY_TEMPLATE
        )
        | llm
        | StrOutputParser()
    ).with_config(
        run_name="SummaryChain"
    )

    return chain


def create_flashcard_chain(llm: BaseLanguageModel) -> Runnable:
    """
    Generates structured flashcards.
    Returns FlashCards Pydantic object.
    """
    parser = PydanticOutputParser(
        pydantic_object=FlashCards
    )

    chain = (
        PromptTemplate.from_template(
            FLASHCARDS_TEMPLATE
        )
        | llm
        | parser
    ).with_config(
        run_name="FlashcardChain"
    )

    return chain


def create_quiz_chain(llm: BaseLanguageModel) -> Runnable:
    """
    Easy quiz generation.
    """
    parser = PydanticOutputParser(
        pydantic_object=QuestionsAndAnswers
    )

    chain = (
        PromptTemplate.from_template(
            QUIZ_TEMPLATE
        )
        | llm
        | parser
    ).with_config(
        run_name="QuizChain"
    )

    return chain


def create_medium_quiz_chain(llm: BaseLanguageModel) -> Runnable:
    """
    Medium difficulty quiz generation.
    """
    parser = PydanticOutputParser(
        pydantic_object=QuestionsAndAnswers
    )

    chain = (
        PromptTemplate.from_template(
            MEDQUIZ_TEMPLATE
        )
        | llm
        | parser
    ).with_config(
        run_name="MediumQuizChain"
    )

    return chain


def create_difficult_quiz_chain(llm: BaseLanguageModel) -> Runnable:
    """
    Difficult quiz generation.
    """
    parser = PydanticOutputParser(
        pydantic_object=QuestionsAndAnswers
    )

    chain = (
        PromptTemplate.from_template(
            DIFQUIZ_TEMPLATE
        )
        | llm
        | parser
    ).with_config(
        run_name="DifficultQuizChain"
    )

    return chain


def create_subjects_chain(llm: BaseLanguageModel) -> Runnable:
    """
    Extract subjects/topics.
    Returns JSON.
    """
    parser = JsonOutputParser(
        pydantic_object=Subjects
    )

    chain = (
        PromptTemplate.from_template(
            SUBJECTS_TEMPLATE
        )
        | llm
        | parser
    ).with_config(
        run_name="SubjectsChain"
    )

    return chain


def create_clean_transcript_chain(llm: BaseLanguageModel) -> Runnable:
    """
    Cleans combined transcript summary.
    Returns plain text.
    """
    chain = (
        PromptTemplate.from_template(
            CLEAN_TRANSCRIPT_TEMPLATE
        )
        | llm
        | StrOutputParser()
    ).with_config(
        run_name="CleanTranscriptChain"
    )

    return chain