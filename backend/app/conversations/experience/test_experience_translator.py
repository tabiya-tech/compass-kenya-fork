from unittest.mock import AsyncMock, MagicMock

import pytest
import pytest_mock

from app.conversations.experience.experience_translator import (
    ExperienceTranslationResponse,
    translate_experience_text_to_english,
)

_MODULE = "app.conversations.experience.experience_translator"


def _mock_llm(mocker: pytest_mock.MockerFixture, response: ExperienceTranslationResponse | None) -> AsyncMock:
    mocker.patch(f"{_MODULE}.GeminiGenerativeLLM", return_value=MagicMock())
    call_llm = AsyncMock(return_value=(response, []))
    mocker.patch(f"{_MODULE}.LLMCaller.call_llm", new=call_llm)
    return call_llm


class TestTranslateExperienceTextToEnglish:
    @pytest.mark.asyncio
    async def test_translates_regardless_of_backend_locale(self, mocker: pytest_mock.MockerFixture):
        # GIVEN a Swahili summary and title
        # (the backend locale is the deployment default, which says nothing about the language the text was written in)
        call_llm = _mock_llm(mocker, ExperienceTranslationResponse(summary_en="I sold milk", title_en="Milk Seller"))

        # WHEN translating
        actual_summary, actual_title = await translate_experience_text_to_english(
            summary="Niliuza maziwa", normalized_experience_title="Muuzaji wa Maziwa")

        # THEN the LLM is called and the English versions are returned
        call_llm.assert_awaited_once()
        assert actual_summary == "I sold milk"
        assert actual_title == "Milk Seller"

    @pytest.mark.asyncio
    async def test_skips_llm_when_both_inputs_empty(self, mocker: pytest_mock.MockerFixture):
        # GIVEN no summary and no title
        call_llm = _mock_llm(mocker, None)

        # WHEN translating
        actual = await translate_experience_text_to_english(summary=None, normalized_experience_title="  ")

        # THEN the inputs are returned unchanged and the LLM is not called
        assert actual == (None, "  ")
        call_llm.assert_not_awaited()

    @pytest.mark.asyncio
    async def test_keeps_empty_fields_empty(self, mocker: pytest_mock.MockerFixture):
        # GIVEN only a title
        _mock_llm(mocker, ExperienceTranslationResponse(summary_en="filler", title_en="Milk Seller"))

        # WHEN translating
        actual_summary, actual_title = await translate_experience_text_to_english(
            summary=None, normalized_experience_title="Muuzaji wa Maziwa")

        # THEN the empty summary is not replaced by model filler
        assert actual_summary is None
        assert actual_title == "Milk Seller"

    @pytest.mark.asyncio
    async def test_falls_back_to_source_on_llm_failure(self, mocker: pytest_mock.MockerFixture):
        # GIVEN the LLM fails
        _mock_llm(mocker, None)

        # WHEN translating
        actual = await translate_experience_text_to_english(
            summary="Niliuza maziwa", normalized_experience_title="Muuzaji wa Maziwa")

        # THEN the source strings are returned
        assert actual == ("Niliuza maziwa", "Muuzaji wa Maziwa")
