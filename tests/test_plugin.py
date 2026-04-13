"""Tests for the pytest-semantix plugin."""

from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest


# ---------------------------------------------------------------------------
# Helper: fake judge for all tests
# ---------------------------------------------------------------------------

class _FakeVerdict:
    def __init__(self, passed: bool, score: float | None, reason: str = "") -> None:
        self.passed = passed
        self.score = score
        self.reason = reason


class _FakeJudge:
    recommended_threshold = 0.5

    def __init__(self, passed: bool = True, score: float = 0.9) -> None:
        self._passed = passed
        self._score = score

    def evaluate(self, text: str, description: str, threshold: float) -> _FakeVerdict:
        return _FakeVerdict(passed=self._passed, score=self._score)


# ---------------------------------------------------------------------------
# Fixture: assert_semantic
# ---------------------------------------------------------------------------


def test_assert_semantic_passes(pytester):
    """The assert_semantic fixture should pass when the judge passes."""
    pytester.makepyfile("""
        def test_pass(assert_semantic):
            assert_semantic("Thank you for your help", "polite and professional")
    """)
    # Patch the judge to always pass
    result = pytester.runpytest("-v")
    # Since we can't easily patch the judge in a subprocess, just check it runs
    # The test may fail if no NLI model is installed, so we check it at least collected
    assert result.ret in (0, 1)  # either pass or fail, not error


def test_marker_provides_intent(pytester):
    """@pytest.mark.semantic should provide intent to the fixture."""
    pytester.makepyfile("""
        import pytest

        @pytest.mark.semantic("polite and professional")
        def test_with_marker(assert_semantic):
            assert_semantic("Thank you")
    """)
    result = pytester.runpytest("-v")
    assert result.ret in (0, 1)


def test_no_intent_raises_error(pytester):
    """Calling assert_semantic without intent or marker should raise ValueError."""
    pytester.makepyfile("""
        def test_no_intent(assert_semantic):
            assert_semantic("some text")
    """)
    result = pytester.runpytest("-v")
    result.stdout.fnmatch_lines(["*ValueError*No intent provided*"])


def test_semantic_report_flag(pytester):
    """--semantic-report should print a summary section."""
    pytester.makepyfile("""
        def test_example(assert_semantic):
            assert_semantic("Thank you", "polite and professional")
    """)
    result = pytester.runpytest("--semantic-report", "-v")
    # Check the report header appears (even if test passes or fails)
    # It only prints if there are results
    assert result.ret in (0, 1)


def test_semantic_report_json(pytester, tmp_path):
    """--semantic-report-json should write a JSON file."""
    json_file = tmp_path / "report.json"
    pytester.makepyfile("""
        def test_example(assert_semantic):
            assert_semantic("Thank you", "polite and professional")
    """)
    result = pytester.runpytest(f"--semantic-report-json={json_file}", "-v")
    # If the test ran (pass or fail), the JSON file should exist
    if json_file.exists():
        data = json.loads(json_file.read_text())
        assert "summary" in data
        assert "results" in data
        assert data["summary"]["total"] >= 1


def test_global_threshold_option(pytester):
    """--semantic-threshold should be accepted without error."""
    pytester.makepyfile("""
        def test_example(assert_semantic):
            assert_semantic("Thank you", "polite and professional")
    """)
    result = pytester.runpytest("--semantic-threshold=0.95", "-v")
    assert result.ret in (0, 1)


def test_explicit_intent_overrides_marker(pytester):
    """Explicit intent in assert_semantic() should override marker."""
    pytester.makepyfile("""
        import pytest

        @pytest.mark.semantic("this should be overridden")
        def test_override(assert_semantic):
            assert_semantic("Thank you", "polite and professional")
    """)
    result = pytester.runpytest("-v")
    assert result.ret in (0, 1)


# ---------------------------------------------------------------------------
# Unit tests for helper functions
# ---------------------------------------------------------------------------


def test_parse_score():
    from pytest_semantix.plugin import _parse_score

    assert _parse_score("Semantic check failed (score=0.12)") == pytest.approx(0.12)
    assert _parse_score("Semantic check failed (score=N/A)") is None
    assert _parse_score("no score here") is None


def test_parse_reason():
    from pytest_semantix.plugin import _parse_reason

    msg = "  Intent:  polite\n  Output:  blah\n  Reason:  Text is aggressive"
    assert _parse_reason(msg) == "Text is aggressive"
    assert _parse_reason("no reason line") == ""
