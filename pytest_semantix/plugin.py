"""pytest plugin — register markers, fixtures, CLI options, and report hooks."""

from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import pytest


# ---------------------------------------------------------------------------
# Internal state
# ---------------------------------------------------------------------------

@dataclass
class SemanticResult:
    """Stores the result of a single semantic assertion."""

    nodeid: str
    intent: str
    passed: bool
    score: float | None = None
    reason: str = ""
    duration_ms: float = 0.0


@dataclass
class SemanticReport:
    """Collects all semantic results across the test session."""

    results: list[SemanticResult] = field(default_factory=list)

    @property
    def total(self) -> int:
        return len(self.results)

    @property
    def passed(self) -> int:
        return sum(1 for r in self.results if r.passed)

    @property
    def failed(self) -> int:
        return sum(1 for r in self.results if not r.passed)


# ---------------------------------------------------------------------------
# pytest hooks
# ---------------------------------------------------------------------------

def pytest_addoption(parser: pytest.Parser) -> None:
    group = parser.getgroup("semantix", "Semantic LLM output testing")
    group.addoption(
        "--semantic-report",
        action="store_true",
        default=False,
        help="Print a summary of all semantic assertions after the test session.",
    )
    group.addoption(
        "--semantic-report-json",
        type=str,
        default=None,
        metavar="PATH",
        help="Write semantic assertion results to a JSON file.",
    )
    group.addoption(
        "--semantic-threshold",
        type=float,
        default=None,
        metavar="FLOAT",
        help="Global default threshold for semantic assertions (0.0–1.0).",
    )


def pytest_configure(config: pytest.Config) -> None:
    config.addinivalue_line(
        "markers",
        "semantic(intent): mark a test as a semantic assertion test. "
        "The intent is a plain-English description of what the output should mean.",
    )
    # Attach report collector to config so fixtures can access it
    config._semantic_report = SemanticReport()


def pytest_unconfigure(config: pytest.Config) -> None:
    report: SemanticReport = getattr(config, "_semantic_report", None)
    if report is None or report.total == 0:
        return

    # Terminal summary
    if config.getoption("--semantic-report", default=False):
        _print_terminal_report(config, report)

    # JSON report
    json_path = config.getoption("--semantic-report-json", default=None)
    if json_path:
        _write_json_report(json_path, report)


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture
def assert_semantic(request: pytest.FixtureRequest):
    """Fixture that wraps semantix.testing.assert_semantic with result tracking.

    Usage::

        def test_polite(assert_semantic):
            response = my_llm("be polite")
            assert_semantic(response, "polite and professional")
    """
    from semantix.testing import assert_semantic as _assert_semantic

    config = request.config
    report: SemanticReport = config._semantic_report
    global_threshold = config.getoption("--semantic-threshold", default=None)

    # Check for @pytest.mark.semantic marker
    marker = request.node.get_closest_marker("semantic")
    marker_intent = marker.args[0] if marker and marker.args else None

    def _wrapper(
        output: str,
        intent: str | Any | None = None,
        *,
        judge: Any = None,
        threshold: float | None = None,
    ) -> None:
        # Resolve intent: explicit param > marker > error
        resolved_intent = intent if intent is not None else marker_intent
        if resolved_intent is None:
            raise ValueError(
                "No intent provided. Pass intent as second argument or use "
                "@pytest.mark.semantic('intent description')."
            )

        # Resolve threshold: explicit param > global CLI > None (let semantix decide)
        resolved_threshold = threshold if threshold is not None else global_threshold

        start = time.perf_counter()
        try:
            _assert_semantic(
                output,
                resolved_intent,
                judge=judge,
                threshold=resolved_threshold,
            )
            elapsed = (time.perf_counter() - start) * 1000
            report.results.append(
                SemanticResult(
                    nodeid=request.node.nodeid,
                    intent=resolved_intent if isinstance(resolved_intent, str) else resolved_intent.__doc__ or str(resolved_intent),
                    passed=True,
                    duration_ms=elapsed,
                )
            )
        except AssertionError as e:
            elapsed = (time.perf_counter() - start) * 1000
            # Parse score and reason from the error message
            msg = str(e)
            score = _parse_score(msg)
            reason = _parse_reason(msg)
            report.results.append(
                SemanticResult(
                    nodeid=request.node.nodeid,
                    intent=resolved_intent if isinstance(resolved_intent, str) else resolved_intent.__doc__ or str(resolved_intent),
                    passed=False,
                    score=score,
                    reason=reason,
                    duration_ms=elapsed,
                )
            )
            raise

    return _wrapper


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _parse_score(msg: str) -> float | None:
    """Extract score from 'Semantic check failed (score=0.12)' message."""
    try:
        start = msg.index("score=") + 6
        end = msg.index(")", start)
        val = msg[start:end]
        return None if val == "N/A" else float(val)
    except (ValueError, IndexError):
        return None


def _parse_reason(msg: str) -> str:
    """Extract reason from '  Reason:  ...' line."""
    for line in msg.splitlines():
        if line.strip().startswith("Reason:"):
            return line.strip().removeprefix("Reason:").strip()
    return ""


def _print_terminal_report(config: pytest.Config, report: SemanticReport) -> None:
    """Print a human-readable summary table."""
    writer = config.get_terminal_writer()
    writer.sep("=", "semantic assertion report", bold=True)
    writer.line(f"  Total: {report.total}  |  Passed: {report.passed}  |  Failed: {report.failed}")
    writer.line("")

    for r in report.results:
        status = "PASS" if r.passed else "FAIL"
        score_str = f"{r.score:.2f}" if r.score is not None else "—"
        line = f"  [{status}] {r.nodeid}"
        if not r.passed:
            line += f"  (score={score_str})"
            if r.reason:
                line += f"  {r.reason}"
        line += f"  [{r.duration_ms:.0f}ms]"

        if r.passed:
            writer.line(line, green=True)
        else:
            writer.line(line, red=True)

    writer.line("")
    writer.sep("=", bold=True)


def _write_json_report(path: str, report: SemanticReport) -> None:
    """Write results to a JSON file."""
    data = {
        "summary": {
            "total": report.total,
            "passed": report.passed,
            "failed": report.failed,
        },
        "results": [
            {
                "nodeid": r.nodeid,
                "intent": r.intent,
                "passed": r.passed,
                "score": r.score,
                "reason": r.reason,
                "duration_ms": round(r.duration_ms, 2),
            }
            for r in report.results
        ],
    }
    Path(path).write_text(json.dumps(data, indent=2))
