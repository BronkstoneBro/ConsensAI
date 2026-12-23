"""Tests for consensus analysis strategies."""

import pytest

from src.core.consensus import (
    ConsensusAnalyzer,
    ExactMatchStrategy,
    MajorityVoteStrategy,
    WeightedConfidenceStrategy,
)
from src.models.math_task import MathSolution
from src.models.response import AgreementLevel


class TestExactMatchStrategy:
    """Tests for ExactMatchStrategy."""

    def test_unanimous_agreement(self, unanimous_solutions: dict[str, MathSolution]) -> None:
        """All models agree -> unanimous, confidence=1.0."""
        strategy = ExactMatchStrategy()
        result = strategy.analyze(unanimous_solutions)

        assert result.answer == 42.0
        assert result.confidence == 1.0
        assert result.agreement == AgreementLevel.UNANIMOUS
        assert result.method == "exact_match"

    def test_majority_agreement(self, majority_solutions: dict[str, MathSolution]) -> None:
        """2 out of 3 agree -> majority."""
        strategy = ExactMatchStrategy()
        result = strategy.analyze(majority_solutions)

        assert result.answer == 42.0
        assert result.confidence == pytest.approx(2 / 3, rel=0.01)
        assert result.agreement == AgreementLevel.MAJORITY

    def test_split_agreement(self, split_solutions: dict[str, MathSolution]) -> None:
        """2-2 split -> split agreement."""
        strategy = ExactMatchStrategy()
        result = strategy.analyze(split_solutions)

        assert result.agreement == AgreementLevel.SPLIT
        assert result.confidence == 0.5

    def test_disagreement(self, disagreement_solutions: dict[str, MathSolution]) -> None:
        """All different answers -> disagreement."""
        strategy = ExactMatchStrategy()
        result = strategy.analyze(disagreement_solutions)

        assert result.agreement == AgreementLevel.DISAGREEMENT
        assert result.confidence == pytest.approx(1 / 3, rel=0.01)

    def test_empty_solutions(self) -> None:
        """Empty input -> disagreement with no answer."""
        strategy = ExactMatchStrategy()
        result = strategy.analyze({})

        assert result.answer is None
        assert result.confidence == 0.0
        assert result.agreement == AgreementLevel.DISAGREEMENT

    def test_tolerance_grouping(self) -> None:
        """Answers within tolerance should be grouped together."""
        strategy = ExactMatchStrategy(tolerance=0.01)
        solutions = {
            "model1": MathSolution(answer=42.001, confidence=0.9),
            "model2": MathSolution(answer=42.002, confidence=0.9),
            "model3": MathSolution(answer=42.003, confidence=0.9),
        }
        result = strategy.analyze(solutions)

        assert result.agreement == AgreementLevel.UNANIMOUS
        assert result.confidence == 1.0

    def test_single_model(self) -> None:
        """Single model should return unanimous."""
        strategy = ExactMatchStrategy()
        solutions = {"model1": MathSolution(answer=42.0, confidence=0.9)}
        result = strategy.analyze(solutions)

        assert result.answer == 42.0
        assert result.agreement == AgreementLevel.UNANIMOUS
        assert result.confidence == 1.0


class TestMajorityVoteStrategy:
    """Tests for MajorityVoteStrategy."""

    def test_unanimous_agreement(self, unanimous_solutions: dict[str, MathSolution]) -> None:
        """All models agree -> unanimous."""
        strategy = MajorityVoteStrategy()
        result = strategy.analyze(unanimous_solutions)

        assert result.answer == 42.0
        assert result.confidence == 1.0
        assert result.agreement == AgreementLevel.UNANIMOUS

    def test_majority_agreement(self, majority_solutions: dict[str, MathSolution]) -> None:
        """2 out of 3 agree -> majority."""
        strategy = MajorityVoteStrategy()
        result = strategy.analyze(majority_solutions)

        assert result.answer == 42.0
        assert result.agreement == AgreementLevel.MAJORITY

    def test_rounding_precision(self) -> None:
        """Answers should be rounded to specified precision."""
        strategy = MajorityVoteStrategy(precision=0)
        solutions = {
            "model1": MathSolution(answer=42.4, confidence=0.9),
            "model2": MathSolution(answer=42.3, confidence=0.9),
            "model3": MathSolution(answer=43.0, confidence=0.9),
        }
        result = strategy.analyze(solutions)

        # 42.4 and 42.3 round to 42, so 2 votes for 42
        assert result.answer == 42.0
        assert result.agreement == AgreementLevel.MAJORITY

    def test_empty_solutions(self) -> None:
        """Empty input -> disagreement."""
        strategy = MajorityVoteStrategy()
        result = strategy.analyze({})

        assert result.answer is None
        assert result.agreement == AgreementLevel.DISAGREEMENT


class TestWeightedConfidenceStrategy:
    """Tests for WeightedConfidenceStrategy."""

    def test_unanimous_agreement(self, unanimous_solutions: dict[str, MathSolution]) -> None:
        """All models agree -> unanimous."""
        strategy = WeightedConfidenceStrategy()
        result = strategy.analyze(unanimous_solutions)

        assert result.answer == 42.0
        assert result.agreement == AgreementLevel.UNANIMOUS

    def test_higher_confidence_wins(self) -> None:
        """Answer with higher confidence weight should win."""
        strategy = WeightedConfidenceStrategy()
        solutions = {
            "model1": MathSolution(answer=42.0, confidence=0.5),
            "model2": MathSolution(answer=43.0, confidence=0.9),
        }
        result = strategy.analyze(solutions)

        # 43.0 has higher confidence weight
        assert result.answer == 43.0
        assert result.agreement == AgreementLevel.SPLIT

    def test_accumulated_confidence(self) -> None:
        """Multiple models with same answer accumulate confidence."""
        strategy = WeightedConfidenceStrategy()
        solutions = {
            "model1": MathSolution(answer=42.0, confidence=0.4),
            "model2": MathSolution(answer=42.0, confidence=0.4),
            "model3": MathSolution(answer=43.0, confidence=0.7),
        }
        result = strategy.analyze(solutions)

        # 42.0 has 0.4 + 0.4 = 0.8 total weight vs 0.7 for 43.0
        assert result.answer == 42.0
        assert result.agreement == AgreementLevel.MAJORITY

    def test_empty_solutions(self) -> None:
        """Empty input -> disagreement."""
        strategy = WeightedConfidenceStrategy()
        result = strategy.analyze({})

        assert result.answer is None
        assert result.agreement == AgreementLevel.DISAGREEMENT


class TestConsensusAnalyzer:
    """Tests for ConsensusAnalyzer unified interface."""

    def test_exact_match_strategy(self, unanimous_solutions: dict[str, MathSolution]) -> None:
        """Test using exact_match strategy."""
        analyzer = ConsensusAnalyzer()
        result = analyzer.analyze(unanimous_solutions, strategy="exact_match")

        assert result.method == "exact_match"
        assert result.answer == 42.0

    def test_majority_vote_strategy(self, unanimous_solutions: dict[str, MathSolution]) -> None:
        """Test using majority_vote strategy."""
        analyzer = ConsensusAnalyzer()
        result = analyzer.analyze(unanimous_solutions, strategy="majority_vote")

        assert result.method == "majority_vote"
        assert result.answer == 42.0

    def test_weighted_confidence_strategy(self, unanimous_solutions: dict[str, MathSolution]) -> None:
        """Test using weighted_confidence strategy."""
        analyzer = ConsensusAnalyzer()
        result = analyzer.analyze(unanimous_solutions, strategy="weighted_confidence")

        assert result.method == "weighted_confidence"
        assert result.answer == 42.0

    def test_unknown_strategy_raises_error(self, unanimous_solutions: dict[str, MathSolution]) -> None:
        """Unknown strategy should raise ValueError."""
        analyzer = ConsensusAnalyzer()

        with pytest.raises(ValueError, match="Unknown strategy"):
            analyzer.analyze(unanimous_solutions, strategy="unknown_strategy")

    def test_auto_analyze_uses_exact_match_first(
        self, unanimous_solutions: dict[str, MathSolution]
    ) -> None:
        """auto_analyze should use exact_match first."""
        analyzer = ConsensusAnalyzer()
        result = analyzer.auto_analyze(unanimous_solutions)

        assert result.method == "exact_match"

    def test_auto_analyze_fallback_on_disagreement(
        self, disagreement_solutions: dict[str, MathSolution]
    ) -> None:
        """auto_analyze should fallback to weighted_confidence on disagreement."""
        analyzer = ConsensusAnalyzer()
        result = analyzer.auto_analyze(disagreement_solutions)

        # Should fallback to weighted_confidence
        assert result.method == "weighted_confidence"
