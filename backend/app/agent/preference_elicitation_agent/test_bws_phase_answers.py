"""
Tests for how the BWS phase handles answers to its cards (CORE-948).

An answer counts only for the card it was given on: an answer to an older card (e.g. one
re-enabled after a page reload) is not counted as the answer to the pending task, and the
pending card is shown again. When an answer can't be read, the pending card is shown again
instead of a plain text reply.

No LLM is involved in the BWS phase, so these tests are safe for CI.
"""

import json
from unittest.mock import MagicMock, patch

import pytest

from app.agent.preference_elicitation_agent import bws_utils
from app.agent.preference_elicitation_agent.agent import PreferenceElicitationAgent
from app.agent.preference_elicitation_agent.state import PreferenceElicitationAgentState
from app.conversation_memory.conversation_memory_types import ConversationContext, ConversationHistory


@pytest.fixture(autouse=True)
def _block_gcp_auth():
    """Prevent GeminiGenerativeLLM from attempting GCP auth in unit tests."""
    with patch("common_libs.llm.generative_models.get_genai_client", return_value=MagicMock()):
        yield


def _context() -> ConversationContext:
    history = ConversationHistory()
    return ConversationContext(all_history=history, history=history, summary="")


def _agent_waiting_for_task(task_index: int) -> tuple[PreferenceElicitationAgent, PreferenceElicitationAgentState]:
    """An agent in the BWS phase that has shown the card for task_index and waits for its answer."""
    tasks = bws_utils.load_wa_tasks()
    responses = [
        {"task_id": i, "alts": tasks[i]["items"], "best": tasks[i]["items"][0], "worst": tasks[i]["items"][1]}
        for i in range(task_index)
    ]
    state = PreferenceElicitationAgentState(
        session_id=1,
        conversation_phase="BWS",
        bws_tasks_completed=task_index + 1,
        bws_responses=responses,
    )
    agent = PreferenceElicitationAgent()
    agent.set_state(state)
    return agent, state


def _answer(task_id, task_index: int) -> str:
    items = bws_utils.load_wa_tasks()[task_index]["items"]
    payload = {"type": "bws_response", "best": items[0], "worst": items[-1]}
    if task_id is not None:
        payload["task_id"] = task_id
    return json.dumps(payload)


class TestBWSPhaseAnswers:

    @pytest.mark.asyncio
    async def test_answer_to_the_pending_card_is_counted(self):
        # GIVEN the user has been shown the card for task 4
        agent, state = _agent_waiting_for_task(4)

        # WHEN they answer that card
        response, _ = await agent._handle_bws_phase(_answer("4", 4), _context())

        # THEN the answer is saved for task 4
        assert len(state.bws_responses) == 5
        assert state.bws_responses[-1]["task_id"] == 4
        # AND they are shown the card for task 5
        assert response.metadata["task_id"] == "5"
        assert state.bws_tasks_completed == 6

    @pytest.mark.asyncio
    async def test_answer_without_task_id_is_counted_for_the_pending_card(self):
        # GIVEN the user has been shown the card for task 4
        agent, state = _agent_waiting_for_task(4)

        # WHEN an answer for that card's items comes without a task_id (an older client)
        response, _ = await agent._handle_bws_phase(_answer(None, 4), _context())

        # THEN it is saved for task 4, as before
        assert state.bws_responses[-1]["task_id"] == 4
        assert response.metadata["task_id"] == "5"

    @pytest.mark.asyncio
    @pytest.mark.parametrize("old_task_index", [0, 3])
    async def test_answer_to_an_older_card_is_not_counted(self, old_task_index: int):
        # GIVEN the user has been shown the card for task 4
        agent, state = _agent_waiting_for_task(4)
        given_responses = list(state.bws_responses)

        # WHEN they answer an older card again, e.g. after reloading the page
        response, _ = await agent._handle_bws_phase(_answer(str(old_task_index), old_task_index), _context())

        # THEN no answer is saved
        assert state.bws_responses == given_responses
        # AND they are shown the card for task 4 again
        assert response.metadata["task_id"] == "4"
        assert response.metadata["task_number"] == 5
        assert [a["wa_id"] for a in response.metadata["alternatives"]] == bws_utils.load_wa_tasks()[4]["items"]
        # AND task 4 is still the one waiting for an answer
        assert state.bws_tasks_completed == 5

    @pytest.mark.asyncio
    async def test_answer_to_an_older_card_with_the_pending_cards_items_is_not_counted(self):
        # GIVEN the user has been shown the card for task 4
        agent, state = _agent_waiting_for_task(4)
        given_responses = list(state.bws_responses)

        # WHEN an answer claims to be for task 3 but names items that task 4 also has
        response, _ = await agent._handle_bws_phase(_answer("3", 4), _context())

        # THEN it isn't counted as the answer to task 4
        assert state.bws_responses == given_responses
        assert response.metadata["task_id"] == "4"

    @pytest.mark.asyncio
    async def test_unreadable_answer_shows_the_pending_card_again(self):
        # GIVEN the user has been shown the card for task 4
        agent, state = _agent_waiting_for_task(4)
        given_responses = list(state.bws_responses)

        # WHEN their answer can't be read
        response, _ = await agent._handle_bws_phase("I'm not sure", _context())

        # THEN no answer is saved
        assert state.bws_responses == given_responses
        # AND the card for task 4 is shown again, so they can answer it
        assert response.metadata["task_id"] == "4"
        assert state.bws_tasks_completed == 5
