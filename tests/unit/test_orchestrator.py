"""Tests for ModelOrchestrator."""

from unittest.mock import AsyncMock, patch

import pytest

from src.core.exceptions import LLMProviderError
from src.core.orchestrator import ModelOrchestrator, ModelQueryResult, OrchestratorResult
from src.llm.providers import ICompletionProvider, LLMResponse


class MockProvider(ICompletionProvider):
    """Mock LLM provider for testing."""

    def __init__(self, responses: dict[str, LLMResponse | Exception] | None = None) -> None:
        self._responses = responses or {}

    async def complete(
        self,
        prompt: str,
        model: str,
        system_prompt: str | None = None,
        temperature: float = 0.0,
        max_tokens: int = 1024,
    ) -> LLMResponse:
        if model in self._responses:
            response = self._responses[model]
            if isinstance(response, Exception):
                raise response
            return response

        # Default response
        return LLMResponse(
            model=model,
            content='{"answer": 42}',
            tokens_prompt=50,
            tokens_completion=20,
            latency_ms=100.0,
        )


class TestModelQueryResult:
    """Tests for ModelQueryResult dataclass."""

    def test_successful_result(self) -> None:
        """Create successful query result."""
        response = LLMResponse(
            model="llama3",
            content="test",
            tokens_prompt=10,
            tokens_completion=5,
            latency_ms=50.0,
        )
        result = ModelQueryResult(model="llama3", success=True, response=response)

        assert result.success is True
        assert result.response is not None
        assert result.error is None

    def test_failed_result(self) -> None:
        """Create failed query result."""
        result = ModelQueryResult(model="llama3", success=False, error="Connection failed")

        assert result.success is False
        assert result.response is None
        assert result.error == "Connection failed"


class TestOrchestratorResult:
    """Tests for OrchestratorResult dataclass."""

    def test_successful_responses_property(self) -> None:
        """successful_responses should filter to only successful results."""
        response1 = LLMResponse(
            model="llama3", content="test1", tokens_prompt=10, tokens_completion=5, latency_ms=50.0
        )
        response2 = LLMResponse(
            model="mistral", content="test2", tokens_prompt=10, tokens_completion=5, latency_ms=50.0
        )

        result = OrchestratorResult(
            results={
                "llama3": ModelQueryResult(model="llama3", success=True, response=response1),
                "mistral": ModelQueryResult(model="mistral", success=True, response=response2),
                "phi3": ModelQueryResult(model="phi3", success=False, error="Timeout"),
            },
            successful_count=2,
            failed_count=1,
        )

        successful = result.successful_responses

        assert len(successful) == 2
        assert "llama3" in successful
        assert "mistral" in successful
        assert "phi3" not in successful

    def test_empty_results(self) -> None:
        """Empty results should return empty successful_responses."""
        result = OrchestratorResult()

        assert result.successful_responses == {}
        assert result.successful_count == 0
        assert result.failed_count == 0


class TestModelOrchestrator:
    """Tests for ModelOrchestrator."""

    @pytest.fixture
    def mock_settings(self) -> None:
        """Patch get_settings to avoid config loading."""
        with patch("src.core.orchestrator.get_settings") as mock:
            mock.return_value.default_models = ["llama3", "mistral"]
            yield mock

    @pytest.mark.asyncio
    async def test_query_all_models_success(self, mock_settings: None) -> None:
        """All models respond successfully."""
        provider = MockProvider()
        orchestrator = ModelOrchestrator(provider)

        result = await orchestrator.query_models(
            prompt="What is 6 * 7?", models=["llama3", "mistral"]
        )

        assert result.successful_count == 2
        assert result.failed_count == 0
        assert "llama3" in result.results
        assert "mistral" in result.results
        assert result.results["llama3"].success is True
        assert result.results["mistral"].success is True

    @pytest.mark.asyncio
    async def test_query_with_model_failure(self, mock_settings: None) -> None:
        """One model fails, others succeed."""
        responses = {
            "llama3": LLMResponse(
                model="llama3",
                content='{"answer": 42}',
                tokens_prompt=50,
                tokens_completion=20,
                latency_ms=100.0,
            ),
            "mistral": LLMProviderError("mistral", "Connection refused"),
        }
        provider = MockProvider(responses)
        orchestrator = ModelOrchestrator(provider)

        result = await orchestrator.query_models(
            prompt="What is 6 * 7?", models=["llama3", "mistral"]
        )

        assert result.successful_count == 1
        assert result.failed_count == 1
        assert result.results["llama3"].success is True
        assert result.results["mistral"].success is False
        assert "Connection refused" in result.results["mistral"].error

    @pytest.mark.asyncio
    async def test_query_uses_default_models_when_none_provided(
        self, mock_settings: None
    ) -> None:
        """Should use default models from settings when none provided."""
        provider = MockProvider()
        orchestrator = ModelOrchestrator(provider)

        result = await orchestrator.query_models(prompt="What is 6 * 7?")

        # Should use default models from mock_settings
        assert result.successful_count == 2

    @pytest.mark.asyncio
    async def test_query_captures_latency(self, mock_settings: None) -> None:
        """Total latency should be captured."""
        provider = MockProvider()
        orchestrator = ModelOrchestrator(provider)

        result = await orchestrator.query_models(
            prompt="What is 6 * 7?", models=["llama3"]
        )

        assert result.total_latency_ms > 0

    @pytest.mark.asyncio
    async def test_all_models_fail(self, mock_settings: None) -> None:
        """All models fail should still return result with failure counts."""
        responses = {
            "llama3": LLMProviderError("llama3", "Error 1"),
            "mistral": LLMProviderError("mistral", "Error 2"),
        }
        provider = MockProvider(responses)
        orchestrator = ModelOrchestrator(provider)

        result = await orchestrator.query_models(
            prompt="What is 6 * 7?", models=["llama3", "mistral"]
        )

        assert result.successful_count == 0
        assert result.failed_count == 2
        assert result.successful_responses == {}

    @pytest.mark.asyncio
    async def test_unexpected_exception_handled(self, mock_settings: None) -> None:
        """Unexpected exceptions should be caught and reported."""
        responses = {
            "llama3": RuntimeError("Unexpected error"),
        }
        provider = MockProvider(responses)
        orchestrator = ModelOrchestrator(provider)

        result = await orchestrator.query_models(
            prompt="What is 6 * 7?", models=["llama3"]
        )

        assert result.failed_count == 1
        assert "Unexpected error" in result.results["llama3"].error
