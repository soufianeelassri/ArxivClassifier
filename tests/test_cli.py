"""Tests for src.cli — CLI command registration and argument parsing."""

from __future__ import annotations

import pytest
from click.testing import CliRunner

from src.cli import cli


@pytest.fixture
def runner() -> CliRunner:
    return CliRunner()


class TestCLIGroup:
    """Tests for the CLI command group registration."""

    def test_help_runs(self, runner: CliRunner) -> None:
        result = runner.invoke(cli, ["--help"])
        assert result.exit_code == 0
        assert "SciBERT" in result.output

    def test_version(self, runner: CliRunner) -> None:
        result = runner.invoke(cli, ["--version"])
        assert result.exit_code == 0
        assert "1.0.0" in result.output

    def test_preprocess_help(self, runner: CliRunner) -> None:
        result = runner.invoke(cli, ["preprocess", "--help"])
        assert result.exit_code == 0
        assert "--config" in result.output
        assert "--skip-download" in result.output

    def test_train_help(self, runner: CliRunner) -> None:
        result = runner.invoke(cli, ["train", "--help"])
        assert result.exit_code == 0
        assert "--config" in result.output
        assert "--override" in result.output or "-o" in result.output

    def test_evaluate_help(self, runner: CliRunner) -> None:
        result = runner.invoke(cli, ["evaluate", "--help"])
        assert result.exit_code == 0
        assert "--model-dir" in result.output
        assert "--split" in result.output

    def test_predict_help(self, runner: CliRunner) -> None:
        result = runner.invoke(cli, ["predict", "--help"])
        assert result.exit_code == 0
        assert "--model-dir" in result.output
        assert "--text" in result.output
        assert "--input-csv" in result.output

    def test_visualize_help(self, runner: CliRunner) -> None:
        result = runner.invoke(cli, ["visualize", "--help"])
        assert result.exit_code == 0
        assert "--model-dir" in result.output

    def test_run_experiment_help(self, runner: CliRunner) -> None:
        result = runner.invoke(cli, ["run-experiment", "--help"])
        assert result.exit_code == 0
        assert "--config" in result.output
        assert "--skip-download" in result.output

    def test_all_commands_registered(self, runner: CliRunner) -> None:
        result = runner.invoke(cli, ["--help"])
        expected_commands = ["preprocess", "train", "evaluate", "predict", "visualize", "run-experiment"]
        for cmd in expected_commands:
            assert cmd in result.output, f"Command '{cmd}' not found in CLI help"

    def test_unknown_command_fails(self, runner: CliRunner) -> None:
        result = runner.invoke(cli, ["nonexistent"])
        assert result.exit_code != 0
