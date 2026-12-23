"""Tests for Pydantic models validation."""

import pytest
from pydantic import ValidationError

from src.models.math_task import Category, Difficulty, MathSolution, MathTask
from src.models.response import AgreementLevel, BenchmarkModelStats, ConsensusResult, ModelResult


class TestMathTask:
    """Tests for MathTask model."""

    def test_valid_math_task(self) -> None:
        """Create valid MathTask."""
        task = MathTask(
            id="test_001",
            question="What is 6 * 7?",
            correct_answer=42.0,
            difficulty=Difficulty.EASY,
            category=Category.ARITHMETIC,
            tags=["multiplication"],
        )

        assert task.id == "test_001"
        assert task.correct_answer == 42.0
        assert task.difficulty == Difficulty.EASY
        assert task.category == Category.ARITHMETIC

    def test_math_task_default_tags(self) -> None:
        """MathTask should have empty tags by default."""
        task = MathTask(
            id="test_001",
            question="What is 2 + 2?",
            correct_answer=4.0,
            difficulty=Difficulty.EASY,
            category=Category.ARITHMETIC,
        )

        assert task.tags == []

    def test_math_task_missing_required_field(self) -> None:
        """MathTask should raise error on missing required field."""
        with pytest.raises(ValidationError):
            MathTask(
                id="test_001",
                question="What is 2 + 2?",
                # missing correct_answer
                difficulty=Difficulty.EASY,
                category=Category.ARITHMETIC,
            )

    def test_difficulty_enum_values(self) -> None:
        """Test all Difficulty enum values."""
        assert Difficulty.EASY.value == "easy"
        assert Difficulty.MEDIUM.value == "medium"
        assert Difficulty.HARD.value == "hard"

    def test_category_enum_values(self) -> None:
        """Test all Category enum values."""
        assert Category.ARITHMETIC.value == "arithmetic"
        assert Category.ALGEBRA.value == "algebra"
        assert Category.LOGIC.value == "logic"
        assert Category.GEOMETRY.value == "geometry"


class TestMathSolution:
    """Tests for MathSolution model."""

    def test_valid_math_solution(self) -> None:
        """Create valid MathSolution."""
        solution = MathSolution(
            answer=42.0,
            steps=["Step 1", "Step 2"],
            method="calculation",
            confidence=0.95,
        )

        assert solution.answer == 42.0
        assert len(solution.steps) == 2
        assert solution.confidence == 0.95

    def test_math_solution_defaults(self) -> None:
        """MathSolution should have sensible defaults."""
        solution = MathSolution(answer=42.0)

        assert solution.steps == []
        assert solution.method == ""
        assert solution.confidence == 1.0

    def test_confidence_validation_min(self) -> None:
        """Confidence cannot be less than 0."""
        with pytest.raises(ValidationError):
            MathSolution(answer=42.0, confidence=-0.1)

    def test_confidence_validation_max(self) -> None:
        """Confidence cannot be greater than 1."""
        with pytest.raises(ValidationError):
            MathSolution(answer=42.0, confidence=1.1)

    def test_confidence_boundary_values(self) -> None:
        """Confidence boundary values should be valid."""
        solution_min = MathSolution(answer=42.0, confidence=0.0)
        solution_max = MathSolution(answer=42.0, confidence=1.0)

        assert solution_min.confidence == 0.0
        assert solution_max.confidence == 1.0


class TestConsensusResult:
    """Tests for ConsensusResult model."""

    def test_valid_consensus_result(self) -> None:
        """Create valid ConsensusResult."""
        result = ConsensusResult(
            answer=42.0,
            confidence=0.9,
            agreement=AgreementLevel.UNANIMOUS,
            correct=True,
        )

        assert result.answer == 42.0
        assert result.confidence == 0.9
        assert result.agreement == AgreementLevel.UNANIMOUS
        assert result.correct is True

    def test_consensus_result_none_answer(self) -> None:
        """ConsensusResult can have None answer."""
        result = ConsensusResult(
            answer=None,
            confidence=0.0,
            agreement=AgreementLevel.DISAGREEMENT,
        )

        assert result.answer is None
        assert result.correct is None

    def test_agreement_level_enum_values(self) -> None:
        """Test all AgreementLevel enum values."""
        assert AgreementLevel.UNANIMOUS.value == "unanimous"
        assert AgreementLevel.MAJORITY.value == "majority"
        assert AgreementLevel.SPLIT.value == "split"
        assert AgreementLevel.DISAGREEMENT.value == "disagreement"


class TestModelResult:
    """Tests for ModelResult model."""

    def test_valid_model_result(self) -> None:
        """Create valid ModelResult."""
        result = ModelResult(
            model="llama3",
            answer=42.0,
            raw_response='{"answer": 42}',
            steps=["Step 1"],
            latency_ms=150.0,
            tokens_prompt=50,
            tokens_completion=20,
        )

        assert result.model == "llama3"
        assert result.answer == 42.0
        assert result.latency_ms == 150.0

    def test_model_result_with_error(self) -> None:
        """ModelResult can have error instead of answer."""
        result = ModelResult(
            model="llama3",
            answer=None,
            raw_response="",
            latency_ms=0.0,
            tokens_prompt=0,
            tokens_completion=0,
            error="Connection timeout",
        )

        assert result.answer is None
        assert result.error == "Connection timeout"


class TestBenchmarkModelStats:
    """Tests for BenchmarkModelStats model."""

    def test_valid_benchmark_stats(self) -> None:
        """Create valid BenchmarkModelStats."""
        stats = BenchmarkModelStats(
            accuracy=0.92,
            avg_latency_ms=200.0,
            avg_tokens=50.0,
            total_tasks=100,
            correct=92,
            incorrect=8,
            errors=0,
        )

        assert stats.accuracy == 0.92
        assert stats.total_tasks == 100
        assert stats.correct == 92

    def test_accuracy_validation_min(self) -> None:
        """Accuracy cannot be less than 0."""
        with pytest.raises(ValidationError):
            BenchmarkModelStats(
                accuracy=-0.1,
                avg_latency_ms=100.0,
                avg_tokens=50.0,
                total_tasks=10,
                correct=5,
                incorrect=5,
            )

    def test_accuracy_validation_max(self) -> None:
        """Accuracy cannot be greater than 1."""
        with pytest.raises(ValidationError):
            BenchmarkModelStats(
                accuracy=1.1,
                avg_latency_ms=100.0,
                avg_tokens=50.0,
                total_tasks=10,
                correct=5,
                incorrect=5,
            )

    def test_errors_default_zero(self) -> None:
        """Errors should default to 0."""
        stats = BenchmarkModelStats(
            accuracy=0.9,
            avg_latency_ms=100.0,
            avg_tokens=50.0,
            total_tasks=10,
            correct=9,
            incorrect=1,
        )

        assert stats.errors == 0
