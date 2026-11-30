"""Tests for Gemini Batch API support."""

import json
from pathlib import Path
from unittest.mock import MagicMock, Mock, patch

import pytest

from translator.engines import gemini
from translator.epub_translator import translate_epub
from translator.html_translator import translate_html


def _ok_candidate(translations: list[str], prompt_tok: int = 10, out_tok: int = 20):
    return {
        "candidates": [
            {
                "content": {
                    "parts": [{"text": json.dumps({"translations": translations})}]
                },
                "finishReason": "STOP",
            }
        ],
        "usageMetadata": {
            "promptTokenCount": prompt_tok,
            "candidatesTokenCount": out_tok,
        },
    }


class TestGeminiBatchClient:
    def test_submit_batch_builds_expected_payload(self, monkeypatch):
        monkeypatch.setenv("GEMINI_API_KEY", "secret-key")
        monkeypatch.setenv("GEMINI_MODEL", "gemini-3.5-flash-lite")

        resp = Mock()
        resp.status_code = 200
        resp.json.return_value = {"name": "batches/job-123"}
        resp.raise_for_status.return_value = None

        req_body = gemini.build_gemini_request_body(["Hello world"])
        with patch.object(gemini.http_session, "post", return_value=resp) as post:
            batch_name = gemini.submit_gemini_batch(
                [("ch:1:0", req_body)], display_name="my-book"
            )

        assert batch_name == "batches/job-123"
        assert (
            post.call_args.args[0]
            == "https://generativelanguage.googleapis.com/v1beta/models/"
            "gemini-3.5-flash-lite:batchGenerateContent"
        )

    def test_submit_batch_strips_models_prefix(self, monkeypatch):
        monkeypatch.setenv("GEMINI_API_KEY", "secret-key")
        monkeypatch.setenv("GEMINI_MODEL", "models/gemini-4-hydrogen")

        resp = Mock()
        resp.ok = True
        resp.status_code = 200
        resp.json.return_value = {"name": "batches/job-456"}

        req_body = gemini.build_gemini_request_body(["Hello world"])
        with patch.object(gemini.http_session, "post", return_value=resp) as post:
            gemini.submit_gemini_batch([("ch:1:0", req_body)], display_name="my-book")

        assert (
            post.call_args.args[0]
            == "https://generativelanguage.googleapis.com/v1beta/models/"
            "gemini-4-hydrogen:batchGenerateContent"
        )
        assert post.call_args.kwargs["headers"]["x-goog-api-key"] == "secret-key"
        sent = json.loads(post.call_args.kwargs["data"].decode("utf-8"))
        assert sent["batch"]["displayName"] == "my-book"
        inlined = sent["batch"]["inputConfig"]["requests"]["requests"]
        assert len(inlined) == 1
        assert inlined[0]["metadata"] == {"key": "ch:1:0"}
        assert inlined[0]["request"] == req_body

    def test_wait_for_batch_polls_until_succeeded(self, monkeypatch):
        from translator.engines import base as base_mod

        monkeypatch.setenv("GEMINI_API_KEY", "secret-key")
        monkeypatch.setattr(base_mod, "_cancel_event", None)

        pending = Mock()
        pending.status_code = 200
        pending.json.return_value = {
            "name": "batches/job-1",
            "metadata": {"state": "JOB_STATE_RUNNING"},
            "done": False,
        }
        pending.raise_for_status.return_value = None

        done = Mock()
        done.status_code = 200
        done.json.return_value = {
            "name": "batches/job-1",
            "metadata": {"state": "JOB_STATE_SUCCEEDED"},
            "done": True,
            "response": {"inlinedResponses": {"responses": []}},
        }
        done.raise_for_status.return_value = None

        with (
            patch.object(gemini.http_session, "get", side_effect=[pending, done]),
            patch("translator.engines.gemini.time.sleep") as mock_sleep,
        ):
            result = gemini.wait_for_gemini_batch("batches/job-1", poll_interval=5)

        assert result["done"] is True
        mock_sleep.assert_called_once_with(5)

    def test_wait_for_batch_raises_on_failure(self, monkeypatch):
        monkeypatch.setenv("GEMINI_API_KEY", "secret-key")
        failed = Mock()
        failed.status_code = 200
        failed.json.return_value = {
            "name": "batches/bad",
            "metadata": {"state": "JOB_STATE_FAILED"},
            "done": True,
            "error": {"message": "Quota exceeded"},
        }
        failed.raise_for_status.return_value = None

        with (
            patch.object(gemini.http_session, "get", return_value=failed),
            pytest.raises(RuntimeError, match="JOB_STATE_FAILED"),
        ):
            gemini.wait_for_gemini_batch("batches/bad", poll_interval=1)

    def test_parse_batch_responses_handles_both_schemas_and_errors(self):
        gemini.reset_gemini_usage()
        try:
            job_data = {
                "output": {
                    "inlinedResponses": {
                        "inlinedResponses": [
                            {
                                "metadata": {"key": "k2"},
                                "response": _ok_candidate(["Hai"], 15, 25),
                            },
                            {
                                "metadata": {"key": "k1"},
                                "error": {"code": 3, "message": "bad item"},
                            },
                        ]
                    }
                }
            }
            parsed = gemini.parse_gemini_batch_responses(job_data, ["k1", "k2"])
            assert parsed == {"k1": None, "k2": ["Hai"]}
            assert gemini.get_gemini_usage() == (15, 25)
        finally:
            gemini.reset_gemini_usage()

    def test_batch_pricing_is_half_of_standard(self):
        std = gemini.estimate_gemini_cost(10_000, model="gemini-3.5-flash-lite")
        bat = gemini.estimate_gemini_cost(
            10_000, model="gemini-3.5-flash-lite", batch=True
        )
        assert bat == pytest.approx(std * 0.5)

        gemini.reset_gemini_usage()
        try:
            gemini._accumulate_usage(
                {
                    "usageMetadata": {
                        "promptTokenCount": 1000,
                        "candidatesTokenCount": 1000,
                    }
                }
            )
            std_actual = gemini.actual_gemini_cost(model="gemini-3.5-flash-lite")
            bat_actual = gemini.actual_gemini_cost(
                model="gemini-3.5-flash-lite", batch=True
            )
            assert bat_actual == pytest.approx(std_actual * 0.5)
        finally:
            gemini.reset_gemini_usage()


class TestPretranslatedHtmlFallback:
    def test_uses_pretranslated_and_falls_back_only_on_bad_batches(
        self, mock_engines, mock_engine_config
    ):
        html = (
            b"<html><body>"
            b"<p>First paragraph is translated.</p>"
            b"<p>Second paragraph failed in batch.</p>"
            b"</body></html>"
        )
        mock_engine_config.elem_limit = 1
        called_with = []

        def sync_fallback(texts, **_kwargs):
            called_with.append(list(texts))
            return ["Đoạn thứ hai được dịch đồng bộ."]

        mock_engine_config.translate = sync_fallback

        result, _ = translate_html(
            html,
            "test",
            pretranslated_batches=[
                ["Đoạn thứ nhất đã dịch."],
                None,
            ],
        )
        out = result.decode("utf-8")
        assert "Đoạn thứ nhất đã dịch." in out
        assert "Đoạn thứ hai được dịch đồng bộ." in out
        assert called_with == [["Second paragraph failed in batch."]]


class TestEpubBatchWorkflow:
    def test_submit_no_wait_then_resume_collect(self, tmp_path, monkeypatch):
        monkeypatch.setenv("GEMINI_API_KEY", "secret-key")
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
                "translator.engines.gemini.submit_gemini_batch",
                return_value="batches/overnight-1",
            ) as mock_submit,
        ):
            translate_epub(
                input_path,
                output_path,
                engine="gemini",
                batch=True,
                no_wait=True,
            )

        mock_submit.assert_called_once()
        mock_write.assert_not_called()
        batch_file = Path(output_path + ".batch.json")
        assert batch_file.exists()
        saved = json.loads(batch_file.read_text(encoding="utf-8"))
        assert saved["batch_name"] == "batches/overnight-1"
        assert saved["keys"] == ["ch:OEBPS/ch01.xhtml:0"]

        # Next morning: resume and collect without re-submitting.
        job_data = {
            "name": "batches/overnight-1",
            "done": True,
            "metadata": {"state": "JOB_STATE_SUCCEEDED"},
            "response": {
                "inlinedResponses": {
                    "responses": [
                        {
                            "metadata": {"key": "ch:OEBPS/ch01.xhtml:0"},
                            "response": _ok_candidate(["Xin chào thế giới"]),
                        }
                    ]
                }
            },
        }
        with (
            patch("translator.epub_translator.epub.read_epub", return_value=book),
            patch("translator.epub_translator.epub.write_epub") as mock_write2,
            patch("translator.epub_translator._repack_epub"),
            patch("translator.engines.gemini.submit_gemini_batch") as mock_submit2,
            patch(
                "translator.engines.gemini.wait_for_gemini_batch",
                return_value=job_data,
            ) as mock_wait,
        ):
            translate_epub(
                input_path,
                output_path,
                engine="gemini",
                batch=True,
            )

        mock_submit2.assert_not_called()
        mock_wait.assert_called_once()
        mock_write2.assert_called_once()
        assert not batch_file.exists()
        cache = json.loads(
            Path(output_path + ".cache.json").read_text(encoding="utf-8")
        )
        assert "Xin chào thế giới" in cache["OEBPS/ch01.xhtml"]

    def test_batch_rejects_non_gemini_engine(self, tmp_path):
        with pytest.raises(ValueError, match="gemini"):
            translate_epub(
                str(tmp_path / "in.epub"),
                str(tmp_path / "out.epub"),
                engine="deepseek",
                batch=True,
            )
