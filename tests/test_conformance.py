"""The test that matters: does the installed command obey the contract?

Everything else in this suite tests the science. This tests the interface, and
it is the one a reviewer should look at first -- a tool that gets the science
right and the contract wrong corrupts a shared cache, and that failure is silent.
"""

from __future__ import annotations

import shutil

import pytest

pytestmark = pytest.mark.conformance

COMMAND = "tcat-reduce"
DECLARED_AS = "tcat-reduce"


@pytest.fixture(scope="module")
def report():
    if shutil.which(COMMAND) is None:
        pytest.skip(f"{COMMAND} is not installed; run `pip install -e .` first")
    from tcat_tool.conform import conform

    return conform(COMMAND, declared_as=DECLARED_AS)


def test_the_tool_conforms(report):
    assert report.ok, "\n" + report.render()


def test_stdout_carries_exactly_one_artifact_id(report):
    check = next(c for c in report.checks if "exactly one line" in c.rule)
    assert check.passed, check.detail


def test_ids_are_deterministic(report):
    check = next(c for c in report.checks if "deterministic" in c.rule)
    assert check.passed, check.detail


def test_a_changed_hashed_parameter_changes_the_id(report):
    check = next(c for c in report.checks if "changed hashed parameter" in c.rule)
    assert check.passed, check.detail


def test_dry_run_does_no_work(report):
    check = next(c for c in report.checks if "commits no artifact" in c.rule)
    assert check.passed, check.detail


def test_the_declaration_we_implement_exists():
    from tcat_tool.declare import tool

    assert tool(DECLARED_AS)["name"] == DECLARED_AS


def test_our_hashed_parameters_match_the_declaration():
    """The hub says which parameters are hashed; this tool folds in exactly
    those, each when given (a dry run needs none)."""
    from tcat_tool.declare import hashed_parameters

    from tcat_reduce.cli import REDUCE

    declared = set(hashed_parameters(DECLARED_AS))
    parser = REDUCE.build_parser()
    args = parser.parse_args(["--in", "spec-x-2026-01-01-abcdef", "--in", "fit-x-2026-01-01-abcdef",
                              "--method", "limit-ladder", "--target-parameters", "4",
                              "--step-tolerance", "0.001", "--max-candidates", "4",
                              "--dry-run"])
    implemented = set(REDUCE.hashed_parameters(args, {}))
    assert declared == implemented, (declared, implemented)
