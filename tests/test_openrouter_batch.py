"""Tests for OpenRouter Batch API support."""

import json
from pathlib import Path
from unittest.mock import MagicMock, Mock, patch

import pytest
import requests

from translator.engines import openrouter
from translator.epub_translator import translate_epub

_ENV_VARS = (
    "OPENROUTER_MODEL",
    "OPENROUTER_API_BASE",
    "OPENROUTER_MAX_TOKENS",
    "OPENROUTER_REASONING",
    "OPENROUTER_SITE_URL",
    "OPENROUTER_SITE_NAME",
)


def _ok_result(translations: list[str]) -> dict:
    return {
        "custom_id": "k1",
        "response": {
            "status_code": 200,
            "body": {
                "choices": [
                    {
                        "message": {
                            "role": "assistant",
                            "content": json.dumps({"translations": translations}),
                        },
                        "finish_reason": "stop",
                    }
                ]
            },
        },
        "error": None,
    }


@pytest.fixture
def clean_env(monkeypatch):
    monkeypatch.setenv("OPENROUTER_API_KEY", "test-key")
    for var in _ENV_VARS:
        monkeypatch.delenv(var, raising=False)


@pytest.fixture(autouse=True)
def no_cancel_event(monkeypatch):
    from translator.engines import base

    monkeypatch.setattr(base, "_cancel_event", None)


class TestOpenRouterBatchClient:
    def test_request_body_strips_batch_suffix(self, clean_env, monkeypatch):
        monkeypatch.setenv("OPENROUTER_MODEL", "google/gemini-3.5-flash-lite:batch")
        body = openrouter.build_openrouter_request_body(["Hello"], creativity=0.2)

        assert body["model"] == "google/gemini-3.5-flash-lite"
        assert body["temperature"] == pytest.approx(0.2)
        assert body["response_format"] == {"type": "json_object"}
        assert '"texts": ["Hello"]' in body["messages"][0]["content"]

    def test_request_body_sizes_max_tokens_to_batch(self, clean_env, monkeypatch):
        monkeypatch.setenv("OPENROUTER_MAX_TOKENS", "8192")

        small = openrouter.build_openrouter_request_body(["Hello"])
        medium = openrouter.build_openrouter_request_body(["x" * 10_000])
        huge = openrouter.build_openrouter_request_body(["x" * 20_000])

        assert small["max_tokens"] == openrouter._MIN_MAX_TOKENS
        assert small["max_tokens"] < medium["max_tokens"] < huge["max_tokens"]
        assert huge["max_tokens"] == 8192

    def test_request_body_respects_max_tokens_cap(self, clean_env, monkeypatch):
        monkeypatch.setenv("OPENROUTER_MAX_TOKENS", "2048")

        body = openrouter.build_openrouter_request_body(["x" * 10_000])

        assert body["max_tokens"] == 2048

    def test_submit_batch_builds_expected_payload(self, clean_env, monkeypatch):
        monkeypatch.setenv("OPENROUTER_MODEL", "google/gemini-3.5-flash-lite:batch")
        resp = Mock()
        resp.ok = True
        resp.status_code = 202
        resp.json.return_value = {"id": "batch-123"}

        body = openrouter.build_openrouter_request_body(["Hello"])
        with patch.object(openrouter.http_session, "post", return_value=resp) as post:
            batch_id = openrouter.submit_openrouter_batch([("ch:1:0", body)])

        assert batch_id == "batch-123"
        assert post.call_args.args[0] == "https://openrouter.ai/api/v1/batches"
        assert post.call_args.kwargs["headers"]["Authorization"] == "Bearer test-key"
        sent = post.call_args.kwargs["json"]
        assert sent["endpoint"] == "/v1/chat/completions"
        assert sent["model"] == "google/gemini-3.5-flash-lite"
        assert sent["requests"] == [{"custom_id": "ch:1:0", "body": body}]

    def test_submit_batch_reports_error_body(self, clean_env):
        resp = Mock()
        resp.ok = False
        resp.status_code = 400
        resp.text = '{"error":{"message":"model has no batch variant"}}'

        with (
            patch.object(openrouter.http_session, "post", return_value=resp),
            pytest.raises(RuntimeError, match="model has no batch variant"),
        ):
            openrouter.submit_openrouter_batch([("k", {"messages": []})])

    def test_wait_polls_until_completed(self, clean_env):
        pending = {"id": "batch-1", "status": "in_progress"}
        done = {"id": "batch-1", "status": "completed", "results": []}

        with (
            patch.object(
                openrouter.http_session,
                "get",
                side_effect=[
                    _json_response(pending),
                    _json_response(done),
                ],
            ),
            patch("translator.engines.openrouter.time.sleep") as mock_sleep,
        ):
            result = openrouter.wait_for_openrouter_batch("batch-1", poll_interval=5)

        assert result == done
        mock_sleep.assert_called_once_with(5)

    def test_wait_raises_on_failed_batch(self, clean_env):
        failed = {
            "id": "batch-bad",
            "status": "failed",
            "error": {"message": "quota exceeded"},
        }
        with (
            patch.object(
                openrouter.http_session,
                "get",
                return_value=_json_response(failed),
            ),
            pytest.raises(RuntimeError, match="quota exceeded"),
        ):
            openrouter.wait_for_openrouter_batch("batch-bad", poll_interval=1)

    def test_wait_does_not_retry_permanent_http_error(self, clean_env):
        resp = Mock()
        resp.status_code = 404
        resp.raise_for_status.side_effect = requests.exceptions.HTTPError(
            "404 Not Found", response=resp
        )
        with (
            patch.object(openrouter.http_session, "get", return_value=resp),
            pytest.raises(RuntimeError, match="poll failed \\(404\\)"),
        ):
            openrouter.wait_for_openrouter_batch("batch-missing", poll_interval=1)

    def test_parse_results_handles_successes_and_failures(self):
        job_data = {
            "results": [
                _ok_result(["Xin chào"]),
                {
                    "custom_id": "k2",
                    "response": None,
                    "error": {"message": "bad request"},
                },
                {
                    "custom_id": "k3",
                    "response": {"status_code": 200, "body": {"choices": []}},
                    "error": None,
                },
            ]
        }
        parsed = openrouter.parse_openrouter_batch_results(
            job_data, ["k1", "k2", "k3", "k4"]
        )
        assert parsed == {
            "k1": ["Xin chào"],
            "k2": None,
            "k3": None,
            "k4": None,
        }


def _json_response(payload: dict) -> Mock:
    resp = Mock()
    resp.status_code = 200
    resp.json.return_value = payload
    resp.raise_for_status.return_value = None
    return resp


class TestOpenRouterBatchWorkflow:
    def test_submit_no_wait_then_resume_collect(self, tmp_path, monkeypatch):
        monkeypatch.setenv("OPENROUTER_API_KEY", "test-key")
        input_path = str(tmp_path / "book.epub")
        output_path = str(tmp_path / "book_vi.epub")
        Path(input_path).write_bytes(b"fake-epub")

        ch1 = MagicMock()
        ch1.get_id.return_value = "ch1"
        ch1.get_name.return_value = "OEBPS/ch01.xhtml"
        ch1.get_content.return_value = b"<html><body><p>Hello world</p></body></html>"

        book = MagicMock()
        book.items = []
        book.spine = [("ch1", True)]
        book.toc = []
        book.get_items.return_value = []
        book.get_items_of_type.return_value = [ch1]

        with (
            patch("translator.epub_translator.epub.read_epub", return_value=book),
            patch("translator.epub_translator.epub.write_epub") as mock_write,
            patch("translator.epub_translator._repack_epub"),
            patch(
                "translator.engines.openrouter.submit_openrouter_batch",
                return_value="batch-overnight-1",
            ) as mock_submit,
        ):
            translate_epub(
                input_path,
                output_path,
                engine="openrouter",
                batch=True,
                no_wait=True,
            )

        mock_submit.assert_called_once()
        mock_write.assert_not_called()
        batch_file = Path(output_path + ".batch.json")
        assert batch_file.exists()
        saved = json.loads(batch_file.read_text(encoding="utf-8"))
        assert saved["batch_name"] == "batch-overnight-1"
        assert saved["keys"] == ["ch:OEBPS/ch01.xhtml:0"]

        job_data = {
            "id": "batch-overnight-1",
            "status": "completed",
            "request_counts": {"total": 1, "completed": 1, "failed": 0},
            "results": [
                {
                    "custom_id": "ch:OEBPS/ch01.xhtml:0",
                    "response": {
                        "status_code": 200,
                        "body": {
                            "choices": [
                                {
                                    "message": {
                                        "content": json.dumps(
                                            {"translations": ["Xin chào thế giới"]}
                                        )
                                    }
                                }
                            ]
                        },
                    },
                    "error": None,
                }
            ],
        }
        with (
            patch("translator.epub_translator.epub.read_epub", return_value=book),
            patch("translator.epub_translator.epub.write_epub") as mock_write2,
            patch("translator.epub_translator._repack_epub"),
            patch("translator.engines.openrouter.submit_openrouter_batch") as submit,
            patch(
                "translator.engines.openrouter.wait_for_openrouter_batch",
                return_value=job_data,
            ) as mock_wait,
        ):
            translate_epub(
                input_path,
                output_path,
                engine="openrouter",
                batch=True,
            )

        submit.assert_not_called()
        mock_wait.assert_called_once()
        mock_write2.assert_called_once()
        assert not batch_file.exists()
        cache = json.loads(
            Path(output_path + ".cache.json").read_text(encoding="utf-8")
        )
        assert "Xin chào thế giới" in cache["OEBPS/ch01.xhtml"]

    def test_batch_rejects_unsupported_engine(self, tmp_path):
        with pytest.raises(ValueError, match="gemini or --engine openrouter"):
            translate_epub(
                str(tmp_path / "in.epub"),
                str(tmp_path / "out.epub"),
                engine="deepseek",
                batch=True,
            )
