"""
Tests that the user context is extracted once per session and kept in the state (CORE-948).

The agent is re-instantiated for every request. The user context used to be extracted again,
with an unbounded LLM call, on every turn of the preference step, which made turns take minutes.

LLM calls are mocked, so these tests are safe for CI.
"""

from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from app.agent.agent_types import AgentInput
from app.agent.experience import WorkType, Timeline
from app.agent.experience.experience_entity import ExperienceEntity
from app.agent.preference_elicitation_agent.agent import PreferenceElicitationAgent, ConversationResponse
from app.agent.preference_elicitation_agent.state import PreferenceElicitationAgentState
from app.agent.preference_elicitation_agent.types import UserContext
from app.agent.preference_elicitation_agent.user_context_extractor import UserContextExtractor
from app.conversation_memory.conversation_memory_types import ConversationContext, ConversationHistory


@pytest.fixture(autouse=True)
def _block_gcp_auth():
    """Prevent GeminiGenerativeLLM from attempting GCP auth in unit tests."""
    with patch("common_libs.llm.generative_models.get_genai_client", return_value=MagicMock()):
        yield


_PREWARM = "app.agent.preference_elicitation_agent.agent.PreferenceElicitationAgent._prewarm_next_vignette"
_EXPERIENCE_QUESTIONS = ("app.agent.preference_elicitation_agent.agent.PreferenceElicitationAgent"
                         "._handle_experience_questions_phase")


def _experiences() -> list[ExperienceEntity]:
    return [ExperienceEntity(
        uuid="exp-1",
        experience_title="Shop Assistant",
        normalized_experience_title=None,
        company="Mama Mboga Stores",
        location="Mombasa",
        timeline=Timeline(start="2021", end="2023"),
        work_type=WorkType.FORMAL_SECTOR_WAGED_EMPLOYMENT,
    )]


def _extracted_context() -> UserContext:
    return UserContext(
        current_role="Shop Assistant",
        industry="Retail",
        experience_level="junior",
        key_experiences=["Mama Mboga Stores"],
        background_summary="Two years serving customers in a shop.",
        all_backgrounds=["Shop Assistant | Retail"],
    )


def _new_agent(state: PreferenceElicitationAgentState, extracted: UserContext) -> tuple[PreferenceElicitationAgent, AsyncMock]:
    """A fresh agent, as built for every request, with its context extractor mocked."""
    agent = PreferenceElicitationAgent()
    agent.set_state(state)
    extract_context = AsyncMock(return_value=extracted)
    agent._context_extractor.extract_context = extract_context
    return agent, extract_context


def _context() -> ConversationContext:
    history = ConversationHistory()
    return ConversationContext(all_history=history, history=history, summary="")


class TestUserContextIsKeptInState:

    @pytest.mark.asyncio
    async def test_extracted_context_is_saved_in_state(self):
        # GIVEN a session with experiences and no user context yet
        state = PreferenceElicitationAgentState(session_id=1, initial_experiences_snapshot=_experiences())
        given_context = _extracted_context()
        agent, extract_context = _new_agent(state, given_context)

        # WHEN the user context is extracted
        await agent._extract_user_context()

        # THEN it is extracted once
        extract_context.assert_awaited_once()
        # AND the agent and the state both have it
        assert agent._user_context == given_context
        assert state.user_context == given_context

    @pytest.mark.asyncio
    async def test_later_requests_reuse_the_context_without_calling_the_llm(self):
        # GIVEN a session whose user context was extracted on an earlier request
        given_context = _extracted_context()
        state = PreferenceElicitationAgentState(session_id=1, initial_experiences_snapshot=_experiences(),
                                                user_context=given_context,
                                                conversation_phase="BWS")
        # AND a fresh agent, as built for every request
        agent, extract_context = _new_agent(state, UserContext(current_role="should not be used"))

        # WHEN the agent handles the user's next message
        with patch.object(agent, "_handle_bws_phase",
                          AsyncMock(return_value=(ConversationResponse(reasoning="r", message="m", finished=False), []))):
            await agent.execute(AgentInput(message="hello"), _context())

        # THEN the user context is not extracted again
        extract_context.assert_not_awaited()
        # AND the agent uses the context from the state
        assert agent._user_context == given_context

    @pytest.mark.asyncio
    async def test_failed_extraction_is_retried_once_on_a_later_turn(self):
        # GIVEN a session with experiences
        state = PreferenceElicitationAgentState(session_id=1, initial_experiences_snapshot=_experiences())
        # AND the extraction failed and fell back to the default context on the first request
        first_agent, first_extract = _new_agent(state, UserContext())
        await first_agent._extract_user_context()
        first_extract.assert_awaited_once()
        assert state.user_context is None

        # WHEN a fresh agent handles the next request, and the extraction works this time
        second_agent, second_extract = _new_agent(state, _extracted_context())
        await second_agent._extract_user_context()

        # THEN the extraction is run again
        second_extract.assert_awaited_once()
        # AND its result is kept for the rest of the session
        assert second_agent._user_context == _extracted_context()
        assert state.user_context == _extracted_context()

    @pytest.mark.asyncio
    async def test_failed_extraction_is_not_retried_on_every_turn(self):
        # GIVEN a session with experiences
        state = PreferenceElicitationAgentState(session_id=1, initial_experiences_snapshot=_experiences())
        # AND the extraction failed on the first two requests
        for _ in range(2):
            agent, extract_context = _new_agent(state, UserContext())
            await agent._extract_user_context()
            extract_context.assert_awaited_once()

        # WHEN a fresh agent handles the next request
        third_agent, third_extract = _new_agent(state, _extracted_context())
        await third_agent._extract_user_context()

        # THEN the extraction is not run again
        third_extract.assert_not_awaited()
        # AND the default context is used
        assert third_agent._user_context == UserContext()

    @pytest.mark.asyncio
    @patch(_PREWARM, new_callable=AsyncMock)
    @patch(_EXPERIENCE_QUESTIONS, new_callable=AsyncMock)
    async def test_first_turn_extracts_the_context_only_once(self, mock_experience_questions: AsyncMock, _mock_prewarm: AsyncMock):
        # GIVEN a new preference session with experiences
        mock_experience_questions.return_value = (ConversationResponse(reasoning="r", message="m", finished=False), [])
        state = PreferenceElicitationAgentState(session_id=1, initial_experiences_snapshot=_experiences())
        agent, extract_context = _new_agent(state, _extracted_context())

        # WHEN the agent handles the first turn
        await agent.execute(AgentInput(message=""), _context())

        # THEN the user context is extracted exactly once
        extract_context.assert_awaited_once()
        assert state.user_context == _extracted_context()


class TestUserContextPersistence:

    def test_user_context_survives_a_save_and_load(self):
        # GIVEN a state with a user context
        given_state = PreferenceElicitationAgentState(session_id=1, user_context=_extracted_context(),
                                                      user_context_extraction_attempts=1)

        # WHEN it is saved and loaded again
        actual_state = PreferenceElicitationAgentState.from_document(given_state.model_dump())

        # THEN the user context and the number of attempts are the same
        assert actual_state.user_context == given_state.user_context
        assert actual_state.user_context_extraction_attempts == 1

    def test_session_saved_before_the_field_existed_has_no_user_context(self):
        # GIVEN a document saved before the user context was kept in the state
        given_document = PreferenceElicitationAgentState(session_id=1).model_dump()
        del given_document["user_context"]
        del given_document["user_context_extraction_attempts"]

        # WHEN it is loaded
        actual_state = PreferenceElicitationAgentState.from_document(given_document)

        # THEN it has no user context, so it will be extracted once on the next turn
        assert actual_state.user_context is None


class TestUserContextExtractorConfig:

    def test_extraction_reply_is_capped(self):
        # GIVEN a user context extractor
        extractor = UserContextExtractor(llm=MagicMock())

        # THEN its LLM caps the length of the reply
        assert extractor._llm.generation_config.get("max_output_tokens") == 3000
