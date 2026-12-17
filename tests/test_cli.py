"""Tests for the CLI module."""

import pytest

from translator.cli import __version__, main, resolve_engine


class TestVersion:
    def test_flag_exits_zero(self):
        with pytest.raises(SystemExit) as exc:
            main(["--version"])
        assert exc.value.code == 0

    def test_variable_is_set(self):
        assert __version__ is not None
        assert __version__ != "unknown"
        assert isinstance(__version__, str)


class TestMainErrors:
    def test_missing_input_exits_code_2(self):
        with pytest.raises(SystemExit) as exc:
            main([])
        assert exc.value.code == 2

    def test_bad_engine(self):
        with pytest.raises(SystemExit) as exc:
            main(["--engine", "nope", "in.epub"])
        assert exc.value.code == 2


class TestResolveEngine:
    """resolve_engine auto-detection."""

    def test_returns_given_name_when_not_auto(self):
        assert resolve_engine("gemini") == "gemini"

    def test_auto_detects_from_env(self, monkeypatch):
        monkeypatch.setenv("AZURE_TRANSLATOR_KEY", "k")
        assert resolve_engine("auto") == "azure"

    def test_auto_prefers_azure_over_gemini(self, monkeypatch):
        monkeypatch.setenv("AZURE_TRANSLATOR_KEY", "k")
        monkeypatch.setenv("GEMINI_API_KEY", "k")
        assert resolve_engine("auto") == "azure"

    def test_auto_detects_openrouter(self, monkeypatch):
        for var in (
            "AZURE_TRANSLATOR_KEY",
            "GEMINI_API_KEY",
            "DEEPSEEK_API_KEY",
            "DASHSCOPE_API_KEY",
            "GOOGLE_TRANSLATE_API_KEY",
            "DEEPL_API_KEY",
        ):
            monkeypatch.delenv(var, raising=False)
        monkeypatch.setenv("OPENROUTER_API_KEY", "k")
        assert resolve_engine("auto") == "openrouter"

    def test_auto_raises_when_no_key(self, monkeypatch):
        for var in (
            "AZURE_TRANSLATOR_KEY",
            "GEMINI_API_KEY",
            "DEEPSEEK_API_KEY",
            "DASHSCOPE_API_KEY",
            "GOOGLE_TRANSLATE_API_KEY",
            "DEEPL_API_KEY",
            "OPENROUTER_API_KEY",
        ):
            monkeypatch.delenv(var, raising=False)
        with pytest.raises(RuntimeError, match="No translation API key found"):
            resolve_engine("auto")


class TestBatchFlags:
    def test_gemini_without_batch_flag_stays_synchronous(self, monkeypatch):
        from unittest.mock import patch

        monkeypatch.setenv("GEMINI_API_KEY", "gm")
        with patch("translator.cli.translate_epub") as mock_run:
            main(["in.epub", "-e", "gemini", "--creativity", "0.3"])

        assert mock_run.call_args.args[2] == "gemini"
        assert mock_run.call_args.kwargs["batch"] is False
        assert mock_run.call_args.kwargs["no_wait"] is False

    def test_batch_auto_prefers_gemini_when_key_present(self, monkeypatch):
        from unittest.mock import patch

        monkeypatch.setenv("AZURE_TRANSLATOR_KEY", "az")
        monkeypatch.setenv("GEMINI_API_KEY", "gm")
        with patch("translator.cli.translate_epub") as mock_run:
            main(["in.epub", "--batch", "--no-wait"])

        assert mock_run.call_args.args[2] == "gemini"
        assert mock_run.call_args.kwargs["batch"] is True
        assert mock_run.call_args.kwargs["no_wait"] is True

    def test_batch_auto_falls_back_to_openrouter(self, monkeypatch):
        from unittest.mock import patch

        for var in (
            "AZURE_TRANSLATOR_KEY",
            "GEMINI_API_KEY",
            "DEEPSEEK_API_KEY",
            "DASHSCOPE_API_KEY",
            "GOOGLE_TRANSLATE_API_KEY",
            "DEEPL_API_KEY",
        ):
            monkeypatch.delenv(var, raising=False)
        monkeypatch.setenv("OPENROUTER_API_KEY", "or")
        with (
            patch("translator.cli.load_dotenv"),
            patch("translator.cli.translate_epub") as mock_run,
        ):
            main(["in.epub", "--batch"])

        assert mock_run.call_args.args[2] == "openrouter"
        assert mock_run.call_args.kwargs["batch"] is True
