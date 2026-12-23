"""Tests for ResponseParser (structured output extraction)."""

import pytest

from src.llm.structured import ResponseParser


class TestExtractJson:
    """Tests for JSON extraction from LLM responses."""

    def test_pure_json(self) -> None:
        """Parse pure JSON string."""
        text = '{"answer": 42, "confidence": 0.95}'
        result = ResponseParser.extract_json(text)

        assert result is not None
        assert result["answer"] == 42
        assert result["confidence"] == 0.95

    def test_json_with_whitespace(self) -> None:
        """Parse JSON with leading/trailing whitespace."""
        text = '  \n  {"answer": 42}  \n  '
        result = ResponseParser.extract_json(text)

        assert result is not None
        assert result["answer"] == 42

    def test_json_code_block(self) -> None:
        """Extract JSON from markdown code block."""
        text = """
        Here is the solution:
        ```json
        {"answer": 42, "steps": ["step1", "step2"]}
        ```
        """
        result = ResponseParser.extract_json(text)

        assert result is not None
        assert result["answer"] == 42
        assert result["steps"] == ["step1", "step2"]

    def test_generic_code_block(self) -> None:
        """Extract JSON from generic markdown code block."""
        text = """
        ```
        {"answer": 42}
        ```
        """
        result = ResponseParser.extract_json(text)

        assert result is not None
        assert result["answer"] == 42

    def test_json_embedded_in_text(self) -> None:
        """Extract JSON object embedded in text."""
        text = 'The answer is {"answer": 42, "method": "calculation"} as shown above.'
        result = ResponseParser.extract_json(text)

        assert result is not None
        assert result["answer"] == 42
        assert result["method"] == "calculation"

    def test_invalid_json_returns_none(self) -> None:
        """Invalid JSON should return None."""
        text = "This is not JSON at all"
        result = ResponseParser.extract_json(text)

        assert result is None

    def test_malformed_json_returns_none(self) -> None:
        """Malformed JSON should return None."""
        text = '{"answer": 42, "incomplete'
        result = ResponseParser.extract_json(text)

        assert result is None


class TestExtractNumber:
    """Tests for number extraction from text."""

    def test_answer_prefix(self) -> None:
        """Extract number after 'answer:' prefix."""
        text = "The answer: 42"
        result = ResponseParser.extract_number(text)

        assert result == 42.0

    def test_equals_sign(self) -> None:
        """Extract number after equals sign."""
        text = "6 * 7 = 42"
        result = ResponseParser.extract_number(text)

        assert result == 42.0

    def test_number_at_end(self) -> None:
        """Extract number at end of string."""
        text = "The result is 42"
        result = ResponseParser.extract_number(text)

        assert result == 42.0

    def test_negative_number(self) -> None:
        """Extract negative number."""
        text = "The answer is -15"
        result = ResponseParser.extract_number(text)

        assert result == -15.0

    def test_decimal_number(self) -> None:
        """Extract decimal number."""
        text = "Result = 3.14159"
        result = ResponseParser.extract_number(text)

        assert result == pytest.approx(3.14159)

    def test_no_number_returns_none(self) -> None:
        """No number in text should return None."""
        text = "No numbers here!"
        result = ResponseParser.extract_number(text)

        assert result is None


class TestParseMathSolution:
    """Tests for MathSolution parsing."""

    def test_parse_complete_json(self) -> None:
        """Parse complete MathSolution JSON."""
        text = '''
        ```json
        {
            "answer": 42,
            "steps": ["6 * 7 = 42"],
            "method": "multiplication",
            "confidence": 0.95
        }
        ```
        '''
        result = ResponseParser.parse_math_solution(text)

        assert result is not None
        assert result.answer == 42.0
        assert result.steps == ["6 * 7 = 42"]
        assert result.method == "multiplication"
        assert result.confidence == 0.95

    def test_parse_minimal_json(self) -> None:
        """Parse JSON with only answer field."""
        text = '{"answer": 42}'
        result = ResponseParser.parse_math_solution(text)

        assert result is not None
        assert result.answer == 42.0
        assert result.steps == []
        assert result.confidence == 1.0

    def test_fallback_to_number_extraction(self) -> None:
        """Fall back to number extraction when JSON fails."""
        text = "After calculation, the answer is 42."
        result = ResponseParser.parse_math_solution(text)

        assert result is not None
        assert result.answer == 42.0
        assert result.confidence == 0.5  # Lower confidence for fallback
        assert result.method == "extracted from text"

    def test_no_extractable_data_returns_none(self) -> None:
        """Return None when nothing can be extracted."""
        text = "I cannot solve this problem."
        result = ResponseParser.parse_math_solution(text)

        assert result is None

    def test_json_with_string_answer_converted_to_float(self) -> None:
        """String answer in JSON should be converted to float."""
        text = '{"answer": "42"}'
        result = ResponseParser.parse_math_solution(text)

        assert result is not None
        assert result.answer == 42.0

    def test_json_missing_answer_uses_zero(self) -> None:
        """JSON without answer field should use 0."""
        text = '{"steps": ["some step"], "method": "calculation"}'
        result = ResponseParser.parse_math_solution(text)

        assert result is not None
        assert result.answer == 0.0

    def test_real_world_llm_response(self) -> None:
        """Test with realistic LLM response format."""
        text = """
        Let me solve this step by step.

        First, I'll calculate 15% of 80.

        ```json
        {
            "answer": 12,
            "steps": [
                "Convert 15% to decimal: 15/100 = 0.15",
                "Multiply: 0.15 * 80 = 12"
            ],
            "method": "percentage calculation",
            "confidence": 0.98
        }
        ```

        Therefore, 15% of 80 is 12.
        """
        result = ResponseParser.parse_math_solution(text)

        assert result is not None
        assert result.answer == 12.0
        assert len(result.steps) == 2
        assert result.confidence == 0.98
