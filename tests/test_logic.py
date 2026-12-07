import pytest

from app import captions, ingest, llm, pipeline


def test_chunk_text_keeps_sentences_whole():
    text = " ".join(f"Sentence number {i} is here." for i in range(40))
    chunks = captions.chunk_text(text, limit=100)
    assert all(len(c) <= 100 for c in chunks)
    assert " ".join(chunks) == text


def test_word_timings_cover_each_chunk_exactly():
    words = captions.word_timings([("Hello there, world.", 0.0, 2.0), ("Next bit", 2.5, 3.5)])
    assert [w for w, _, _ in words] == ["Hello", "there,", "world.", "Next", "bit"]
    assert words[0][1] == 0.0 and words[2][2] == pytest.approx(2.0)
    assert words[3][1] == 2.5 and words[-1][2] == pytest.approx(3.5)
    assert all(a < b for _, a, b in words)


def test_group_words_breaks_on_punctuation_and_length():
    words = [(w, i, i + 1) for i, w in enumerate("Big O, tells you how runtime grows forever".split())]
    groups = [" ".join(w for w, _, _ in g) for g in captions.group_words(words)]
    assert groups[0] == "Big O,"
    assert all(len(g.split()) <= captions.MAX_WORDS for g in groups)


def test_ass_escapes_override_braces():
    ass = captions.build_ass([("{\\evil}", 0, 1)], "Title {x}", 720, 1280)
    assert "{\\evil}" not in ass and "Title (x)" in ass
    assert captions.ts(3661.5) == "1:01:01.50"


def test_clean_script_strips_markup_and_caps_length():
    s = pipeline.clean_script("**Hook!** See https://x.y now 🎉. " + "word " * 300 + "end.", 50)
    assert "*" not in s and "http" not in s and "🎉" not in s
    assert len(s.split()) <= 51


def test_split_chunks_limits_count_and_size():
    text = "\n\n".join("x" * 5000 for _ in range(60))
    chunks = pipeline.split_chunks(text)
    assert len(chunks) == pipeline.MAX_CHUNKS
    assert all(len(c) <= pipeline.CHUNK_CHARS for c in chunks)


def test_parse_json_handles_fences_and_prose():
    assert llm.parse_json('```json\n{"a": 1}\n```') == {"a": 1}
    assert llm.parse_json('Sure! {"a": 2} hope it helps') == {"a": 2}
    with pytest.raises(ValueError):
        llm.parse_json("no json here")


def test_ingest_rejects_short_and_extracts_html():
    with pytest.raises(ingest.InputError):
        ingest.clean("too short")
    html = (
        "<html><script>var x=1</script><nav>Menu</nav><p>Gradient descent " + "moves downhill. " * 10 + "</p>"
    )
    text = ingest.html_text(html)
    assert "var x" not in text and "Menu" not in text and "Gradient descent" in text


@pytest.mark.parametrize(
    "url", ["http://127.0.0.1/", "http://localhost:3000/", "http://10.0.0.5/", "ftp://x.org"]
)
def test_ingest_blocks_private_urls(url):
    with pytest.raises(ingest.InputError):
        ingest.from_url(url)


def test_file_type_check():
    with pytest.raises(ingest.InputError):
        ingest.from_file("slides.pptx", b"PK..")
    assert "Fourier" in ingest.from_file("notes.md", ("Fourier series decompose signals. " * 5).encode())
