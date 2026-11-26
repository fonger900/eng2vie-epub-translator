"""Core translation logic tests."""

from unittest.mock import MagicMock, patch

import pytest

from translator.html_translator import TranslationIncompleteError, translate_html


class TestTranslateHtml:
    """translate_html with shared mock engine fixture."""

    def test_basic_translation(self, mock_engines, simple_html):
        result, char_count = translate_html(simple_html, "test")
        result_str = result.decode("utf-8")
        assert "VI: Hello world" in result_str
        assert char_count > 0

    def test_progress_callback(self, mock_engines, simple_html):
        calls = []

        def cb(batch_num, total_batches, batch_chars):
            calls.append((batch_num, total_batches, batch_chars))

        translate_html(simple_html, "test", progress_cb=cb)
        assert len(calls) > 0
        n, t, c = calls[0]
        assert isinstance(n, int)
        assert isinstance(t, int)
        assert isinstance(c, int)

    def test_empty_input(self, mock_engines):
        result, char_count = translate_html(b"", "test")
        assert result == b""
        assert char_count == 0

    def test_no_translatable_content(self, mock_engines):
        html = b'<html><body><img src="x.jpg" alt=""/></body></html>'
        result, char_count = translate_html(html, "test")
        assert result == html
        assert char_count == 0

    def test_batching_respects_char_limit(self):
        """With a tiny char_limit, texts should be split across batches."""
        cfg = MagicMock()
        cfg.char_limit = 10
        cfg.elem_limit = 50
        call_count = 0

        def translate(texts, **_kwargs):
            nonlocal call_count
            call_count += 1
            return [f"T{i}" for i in range(len(texts))]

        cfg.translate = translate

        with patch("translator.html_translator.ENGINES") as eng:
            eng.__getitem__.return_value = cfg
            html = b"<html><body><p>AAAA</p><p>BBBB</p><p>CCCC</p></body></html>"
            translate_html(html, "x")

        assert call_count >= 2  # at least 2 batches due to small char_limit

    def test_batching_respects_elem_limit(self):
        """With elem_limit=2, three paragraphs should produce 2 batches."""
        cfg = MagicMock()
        cfg.char_limit = 10_000
        cfg.elem_limit = 2
        batch_sizes = []

        def translate(texts, **_kwargs):
            batch_sizes.append(len(texts))
            return [f"T{i}" for i in range(len(texts))]

        cfg.translate = translate

        with patch("translator.html_translator.ENGINES") as eng:
            eng.__getitem__.return_value = cfg
            html = b"<html><body><p>A</p><p>B</p><p>C</p></body></html>"
            translate_html(html, "x")

        assert batch_sizes == [2, 1]

    def test_emphasis_tags_preserved(self, mock_engines, mock_engine_config):
        """Emphasis tags in source should be passed to the engine and preserved."""
        html = b"<p>Hello <em>world</em>!</p>"
        seen_texts = []

        def capture(texts, **_kwargs):
            seen_texts.extend(texts)
            return [
                t.replace("Hello", "Xin chào").replace("world", "thế giới")
                for t in texts
            ]

        mock_engine_config.translate = capture

        result, _ = translate_html(html, "test")
        result_str = result.decode("utf-8")
        assert "<em>thế giới</em>" in result_str

    def test_literal_angle_bracket_in_translation(
        self, mock_engines, mock_engine_config
    ):
        """Literal '<' in translated text (from LLM) should not break XML parsing.

        Source uses &lt; which BeautifulSoup decodes to '<'. The mock engine
        returns a translation containing '<' — the reassembly must escape it
        so it survives XML encoding as &lt;.
        """
        html = (
            b"<html><body><p>Technical note: x &lt; y is always true</p></body></html>"
        )

        def tricky_translate(texts, **_kwargs):
            return [t.replace("x < y is always true", "x < y luôn đúng") for t in texts]

        mock_engine_config.translate = tricky_translate

        result, _ = translate_html(html, "test")
        result_str = result.decode("utf-8")
        assert "x &lt; y luôn đúng" in result_str

    def test_literal_ampersand_in_translation(self, mock_engines, mock_engine_config):
        """Literal '&' in translated text should survive XML parsing as &amp;."""
        html = b"<html><body><p>Rock &amp; roll music</p></body></html>"

        def tricky_translate(texts, **_kwargs):
            return [t.replace("Rock & roll", "Rock & nhạc") for t in texts]

        mock_engine_config.translate = tricky_translate

        result, _ = translate_html(html, "test")
        result_str = result.decode("utf-8")
        assert "Rock &amp; nhạc" in result_str


class TestTranslateHtmlFallback:
    """translate_html fallback behaviour when the API returns wrong counts."""

    def test_mismatched_count_bisects(self, mock_engines, mock_engine_config):
        """When engine returns wrong count, fallback should bisect and retry."""
        html = b"<html><body><p>A</p><p>B</p></body></html>"
        call_log = []

        def flaky(texts, **_kwargs):
            call_log.append(len(texts))
            if len(texts) == 2:
                return ["only_one"]  # wrong count
            return [f"VI: {t}" for t in texts]

        mock_engine_config.translate = flaky

        result, _ = translate_html(html, "test")
        assert call_log == [2, 2, 1, 1]  # first 2 fails → retry @2 → two singles
        assert b"VI: A" in result
        assert b"VI: B" in result

    def test_single_element_failure_raises(self, mock_engines, mock_engine_config):
        """A passage that cannot be translated must fail, not stay English."""
        html = b"<p>Keep me</p>"

        def fail(_texts, **_kwargs):
            raise RuntimeError("API error")

        mock_engine_config.translate = fail

        with pytest.raises(TranslationIncompleteError):
            translate_html(html, "test")

    def test_echoed_source_is_retried_individually(
        self, mock_engines, mock_engine_config
    ):
        """When a batch echoes English, only the echoed item is re-requested."""
        html = (
            b"<html><body>"
            b"<p>First paragraph that must be translated.</p>"
            b"<p>Second paragraph that must be translated.</p>"
            b"</body></html>"
        )
        calls = []

        def flaky(texts, **_kwargs):
            calls.append(list(texts))
            if len(texts) == 2:
                return [texts[0], "Đoạn thứ hai phải được dịch."]
            return ["Đoạn thứ nhất phải được dịch."]

        mock_engine_config.translate = flaky

        result, _ = translate_html(html, "test")
        text = result.decode("utf-8")
        assert "Đoạn thứ nhất" in text
        assert "Đoạn thứ hai" in text
        assert calls == [
            [
                "First paragraph that must be translated.",
                "Second paragraph that must be translated.",
            ],
            ["First paragraph that must be translated."],
        ]

    def test_echoed_source_raises_when_retry_also_echoes(
        self, mock_engines, mock_engine_config
    ):
        """An engine that keeps returning English must not be accepted."""
        html = b"<p>This English paragraph is long enough to be detected.</p>"
        mock_engine_config.translate = lambda texts, **_kwargs: list(texts)

        with pytest.raises(TranslationIncompleteError):
            translate_html(html, "test")

    def test_mixed_english_attribution_is_retried(
        self, mock_engines, mock_engine_config
    ):
        """A leftover English speech tag must trigger a retry, not be accepted."""
        html = b"<p>This paragraph is long enough to need translation.</p>"
        calls = []

        def flaky(texts, **_kwargs):
            calls.append(list(texts))
            if len(calls) == 1:
                return ['"Thôi đi, Mẹ," Jason said.']
            return ['"Thôi đi, Mẹ," Jason nói.']

        mock_engine_config.translate = flaky

        result, _ = translate_html(html, "test")
        text = result.decode("utf-8")
        assert "Jason nói" in text
        assert "said" not in text
        assert len(calls) == 2

    def test_mixed_english_attribution_raises_when_retry_fails(
        self, mock_engines, mock_engine_config
    ):
        """Persistent mixed-language output must fail the chapter."""
        html = b"<p>This paragraph is long enough to need translation.</p>"
        mock_engine_config.translate = lambda texts, **_kwargs: [
            '"Thôi đi, Mẹ," Jason said.' for _ in texts
        ]

        with pytest.raises(TranslationIncompleteError):
            translate_html(html, "test")

    def test_empty_output_raises(self, mock_engines, mock_engine_config):
        """Empty model output must not wipe out a paragraph."""
        html = b"<p>This paragraph must not become empty.</p>"
        mock_engine_config.translate = lambda texts, **_kwargs: ["   " for _ in texts]

        with pytest.raises(TranslationIncompleteError):
            translate_html(html, "test")
