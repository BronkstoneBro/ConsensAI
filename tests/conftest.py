"""Pytest configuration and shared fixtures."""

import pytest

from src.models.math_task import MathSolution, MathTask, Difficulty, Category
from src.llm.providers import LLMResponse


@pytest.fixture
def sample_math_solution() -> MathSolution:
    """Single math solution fixture."""
    return MathSolution(
        answer=42.0,
        steps=["Step 1: Calculate", "Step 2: Get result"],
        method="arithmetic",
        confidence=0.95,
    )


@pytest.fixture
def unanimous_solutions() -> dict[str, MathSolution]:
    """Three models agreeing on the same answer."""
    return {
        "llama3": MathSolution(answer=42.0, confidence=0.9),
        "mistral": MathSolution(answer=42.0, confidence=0.85),
        "phi3": MathSolution(answer=42.0, confidence=0.92),
    }


@pytest.fixture
def majority_solutions() -> dict[str, MathSolution]:
    """Three models with 2 agreeing, 1 dissenting."""
    return {
        "llama3": MathSolution(answer=42.0, confidence=0.9),
        "mistral": MathSolution(answer=42.0, confidence=0.85),
        "phi3": MathSolution(answer=43.0, confidence=0.8),
    }


@pytest.fixture
def split_solutions() -> dict[str, MathSolution]:
    """Four models split 2-2."""
    return {
        "llama3": MathSolution(answer=42.0, confidence=0.9),
        "mistral": MathSolution(answer=42.0, confidence=0.85),
        "phi3": MathSolution(answer=43.0, confidence=0.8),
        "gemma": MathSolution(answer=43.0, confidence=0.88),
    }


@pytest.fixture
def disagreement_solutions() -> dict[str, MathSolution]:
    """Three models all with different answers."""
    return {
        "llama3": MathSolution(answer=42.0, confidence=0.9),
        "mistral": MathSolution(answer=43.0, confidence=0.85),
        "phi3": MathSolution(answer=44.0, confidence=0.8),
    }


@pytest.fixture
def sample_math_task() -> MathTask:
    """Sample math task fixture."""
    return MathTask(
        id="test_001",
        question="What is 6 * 7?",
        correct_answer=42.0,
        difficulty=Difficulty.EASY,
        category=Category.ARITHMETIC,
        tags=["multiplication"],
    )


@pytest.fixture
def sample_llm_response() -> LLMResponse:
    """Sample LLM response fixture."""
    return LLMResponse(
        content='{"answer": 42, "steps": ["6 * 7 = 42"], "method": "multiplication", "confidence": 0.95}',
        model="llama3",
        latency_ms=150.0,
        tokens_prompt=50,
        tokens_completion=30,
    )
