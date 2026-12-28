from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from app.agent.agent_types import AgentInput
from app.agent.experience.experience_entity import ExperienceEntity, ResponsibilitiesData
from app.agent.explore_experiences_agent_director import ConversationPhase, DiveInPhase, ExperienceState, \
    ExploreExperiencesAgentDirector, ExploreExperiencesAgentDirectorState
from app.agent.linking_and_ranking_pipeline import ExperiencePipelineConfig
from app.agent.linking_and_ranking_pipeline.cluster_responsibilities_tool.cluster_responsibilties_tool import \
    ClusterResponsibilitiesResponse
from app.conversation_memory.conversation_memory_types import ConversationContext
from app.countries import Country
from app.i18n.translation_service import get_i18n_manager
from app.i18n.types import Locale
from common_libs.test_utilities import get_random_session_id

_DIRECTOR_MODULE = "app.agent.explore_experiences_agent_director"
_PIPELINE_MODULE = "app.agent.linking_and_ranking_pipeline.experience_pipeline"


@pytest.fixture(autouse=True)
def set_locale():
    get_i18n_manager().set_locale(Locale.EN_US)


class TestExploreExperiencesAgentDirector:
    """
    Tests for the explore experiences agent director
    """

    @pytest.mark.asyncio
    async def test_execute_continues_from_linking_and_ranking_for_an_experience_without_a_work_type(self):
        # GIVEN an experience with responsibilities, but without a work type
        given_experience = ExperienceEntity(
            experience_title="Selling tomatoes",
            work_type=None,
            responsibilities=ResponsibilitiesData(responsibilities=["I sell tomatoes"]),
        )
        # AND a saved conversation that stopped at linking and ranking the given experience
        given_saved_state = ExploreExperiencesAgentDirectorState(
            session_id=get_random_session_id(),
            country_of_user=Country.KENYA,
            experiences_state={given_experience.uuid: ExperienceState(dive_in_phase=DiveInPhase.LINKING_RANKING,
                                                                      experience=given_experience)},
            current_experience_uuid=given_experience.uuid,
            conversation_phase=ConversationPhase.DIVE_IN,
        ).model_dump()
        given_state = ExploreExperiencesAgentDirectorState.from_document(given_saved_state)
        # AND a conversation history
        given_conversation_manager = MagicMock()
        given_conversation_manager.update_history = AsyncMock()
        given_conversation_manager.get_conversation_context = AsyncMock(return_value=ConversationContext())

        with patch(f"{_DIRECTOR_MODULE}.CollectExperiencesAgent"), \
                patch(f"{_DIRECTOR_MODULE}.SkillsExplorerAgent") as mock_skills_explorer_agent, \
                patch(f"{_DIRECTOR_MODULE}.ExperienceSummarizer") as mock_summarizer, \
                patch(f"{_PIPELINE_MODULE}.ClusterResponsibilitiesTool") as mock_cluster_tool, \
                patch(f"{_PIPELINE_MODULE}.InferOccupationTool"), \
                patch(f"{_PIPELINE_MODULE}.SkillLinkingTool"), \
                patch(f"{_PIPELINE_MODULE}.PickTopSkillsTool"):
            mock_summarizer.return_value.execute = AsyncMock(return_value="foo summary")
            mock_cluster_tool.return_value.execute = AsyncMock(
                return_value=ClusterResponsibilitiesResponse(clusters=[], llm_stats=[]))
            given_director = ExploreExperiencesAgentDirector(
                conversation_manager=given_conversation_manager,
                search_services=MagicMock(),
                experience_pipeline_config=ExperiencePipelineConfig(),
            )
            given_director.set_state(given_state)

            # WHEN the user sends their next message
            actual_output = await given_director.execute(AgentInput(message="hello"), ConversationContext())

        # THEN expect the experience to be processed
        actual_experience_state = given_state.experiences_state[given_experience.uuid]
        assert actual_experience_state.dive_in_phase == DiveInPhase.PROCESSED
        assert given_state.current_experience_uuid is None
        # AND the experience to be added to the explored experiences, still without a work type
        assert [experience.uuid for experience in given_state.explored_experiences] == [given_experience.uuid]
        assert given_state.explored_experiences[0].work_type is None
        # AND the user to not be asked about the experience again
        mock_skills_explorer_agent.return_value.execute.assert_not_called()
        # AND the conversation to move on to the next step
        assert actual_output.finished is True
